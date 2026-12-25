"""CPU tests of qwen_avatar.trace_05a (the 05a data trace): synthetic landmark sequences in which exactly one link of
video -> raw -> retarget -> composed loses the mouth; the verdict must name that link and no earlier one.

    python tools/dev/test_trace_05a_cpu.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))

from qwen_avatar import trace_05a as T  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")


N = 200
rng = np.random.default_rng(0)


def envelope():
    """speech bursts with pauses (25 fps): 4 s talk / 0.8 s pause."""
    t = np.arange(N)
    talk = ((t // 20) % 6) != 5
    syl = 0.5 + 0.5 * np.sin(2 * np.pi * t / 6.0)
    return np.where(talk, 0.2 + syl, 0.002)


def landmarks(open_sig, width=None, brow=None):
    """[N,68,2] face with outer eye corners 1.0 apart, inner lips `open_sig` apart."""
    n = len(open_sig)
    lm = np.zeros((n, 68, 2))
    lm[:, :, 0] = np.linspace(0, 1, 68)
    lm[:, 36] = [0.0, 0.0]
    lm[:, 45] = [1.0, 0.0]
    for i, j in T.FM.INNER_PAIRS:
        lm[:, i, 1] = 1.0
        lm[:, j, 1] = 1.0 + np.asarray(open_sig)
    w = 0.6 if width is None else width
    lm[:, 48, 0], lm[:, 54, 0] = 0.2, 0.2 + np.asarray(w)
    b = 0.3 if brow is None else brow
    lm[:, list(T.FM.BROWS), 1] = -np.asarray(b)[..., None] if np.ndim(b) else -b
    return lm


ENV = envelope()
TRUE_OPEN = np.clip(0.06 * (ENV - 0.1), 0, None) + 0.004 * rng.standard_normal(N)   # mouth follows the speech


def sigs(open_sig):
    return T.face_signals(landmarks(open_sig, width=0.6 + 0.02 * rng.standard_normal(N),
                                    brow=0.3 + 0.01 * rng.standard_normal(N)))


def clip(group, video, raw, retarget, adapter, composed):
    ref = sigs(video)
    src = {"video": T.measure_source(ref, ENV, None)}
    for k, o in (("raw", raw), ("retarget", retarget), ("adapter", adapter), ("composed", composed)):
        src[k] = T.measure_source(sigs(o), ENV, ref)
    return {"group": group, "sources": src}


def noisy(x, s=0.003):
    return x + s * rng.standard_normal(N)


def scenario(group, **kw):
    base = {"video": TRUE_OPEN, "raw": noisy(TRUE_OPEN), "retarget": noisy(TRUE_OPEN),
            "adapter": noisy(TRUE_OPEN), "composed": noisy(TRUE_OPEN)}
    base.update(kw)
    return [clip(group, **{k: (v() if callable(v) else v) for k, v in base.items()}) for _ in range(3)]


def main() -> int:
    print("1 · healthy chain")
    s = T.summarize(scenario("happy"))
    v = T.verdict(s)
    check("1a healthy: no broken link", v["earliest"] is None, str(v["findings"][:1]))
    check("1b raw reproduces the video mouth", s["happy"]["raw"]["open_corr"] > 0.9, f"{s['happy']['raw']['open_corr']:.2f}")
    check("1c video lip-sync vs audio measured", s["happy"]["video"]["audio_hp"] > 0.5, f"{s['happy']['video']['audio_hp']:.2f}")

    print("2 · retarget holds the mouth open (the shape seen in the F0 renders of happy / surprise / disgust)")
    held = lambda: noisy(0.05 + 0.3 * TRUE_OPEN)                     # noqa: E731
    s = T.summarize(scenario("happy", retarget=held))
    v = T.verdict(s)
    check("2a earliest = retarget", v["earliest"] == "retarget", str(v["findings"]))
    check("2b pause shift reported", s["happy"]["retarget"]["pause_shift"] > 1.0, f"{s['happy']['retarget']['pause_shift']:.2f}")

    print("3 · the dataset video itself does not follow its audio")
    junk = lambda: np.abs(0.03 * rng.standard_normal(N))             # noqa: E731
    vid = junk()
    s = T.summarize(scenario("sad", video=vid, raw=noisy(vid), retarget=noisy(vid), composed=noisy(vid)))
    v = T.verdict(s)
    check("3a weak loudness proxy = a note, never a broken link", v["earliest"] is None and "Loudness is a weak proxy" in v["findings"][0],
          str(v["findings"][:1]))

    print("4 · video shifted by 4 frames against its audio (alignment)")
    late = np.roll(TRUE_OPEN, 4)
    s = T.summarize(scenario("angry", video=late, raw=noisy(late), retarget=noisy(late), composed=noisy(late)))
    v = T.verdict(s)
    check("4a lag against the loudness -> note only", v["first_break"]["angry"] is None and "note" in v["findings"][0],
          f"lag {s['angry']['video']['audio_lag']:+.1f}")

    print("5 · raw latents lose the mouth (encoder / renderer)")
    s = T.summarize(scenario("surprise", raw=junk, retarget=junk))
    v = T.verdict(s)
    check("5a earliest = latent", v["earliest"] == "latent", str(v["findings"][:1]))

    print("6 · composition (adapter + offset) holds the mouth open, data fine")
    s = T.summarize(scenario("disgust", composed=held))
    v = T.verdict(s)
    check("6a earliest = composition", v["earliest"] == "composition", str(v["findings"][:1]))

    print("7 · several emotions: earliest link across the chain; markdown renders")
    clips = scenario("happy", retarget=held) + scenario("disgust", composed=held) + scenario("neutral")
    s = T.summarize(clips)
    v = T.verdict(s)
    check("7a per-emotion breaks", v["first_break"] == {"disgust": "composition", "happy": "retarget", "neutral": None},
          str(v["first_break"]))
    check("7b earliest = retarget (comes before composition)", v["earliest"] == "retarget")
    md = T.report_markdown({"meta": {"n_clips": 9, "seconds": 1.0, "retarget": {"mode": "mean"}}, "summary": s, "verdict": v})
    check("7c markdown has every source row + verdict", "RETARGETED" in md and "Earliest broken link" in md and "| all |" in md)
    check("7d neutral is never judged on composition", v["first_break"]["neutral"] is None)

    print("8 · a motionless mouth is not a pass")
    flat = np.full(N, 0.02)
    s = T.summarize(scenario("sad", retarget=lambda: flat.copy()))
    v = T.verdict(s)
    check("8a frozen retargeted mouth -> retarget", v["first_break"]["sad"] == "retarget", str(v["findings"][:1]))

    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} PASS" + (f"  FAILED: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
