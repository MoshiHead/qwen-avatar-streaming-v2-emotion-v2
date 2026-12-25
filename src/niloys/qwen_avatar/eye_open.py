"""Eyes of the emotion teacher (QWEN_EMOTION_V8): find its blink frames, and gate the trained pack on open eyes.

Why. The PersonaPlex emotion generator blinks by itself, at moments its noise decides, not the audio: on the approved test
video the eyes are shut in 35 % of the sad and 34 % of the angry frames (happy 15, disgust 13, surprise 5, neutral 3). A
regression on that motion learns the AVERAGE eyelid: V7 showed sad / angry with half-shut eyes all the time. Rendered proof on
the old video's own motion (visible eye, open = 2.7): mean of all sad frames 0.59, mean without the blink frames 2.46; angry
1.56 / 2.38. The runtime adds its own blinks (blink_motion.pt), so the LoRA must not learn any: the blink frames get no loss.
Nothing in the motion itself is edited, so brows, mouth and timing of every other frame stay the teacher's.

    python -m qwen_avatar.eye_open mask --data DATA --teacher TEACHER_DIR --renderer renderer_avatar_ft.ckpt --ref ref.jpeg
        renders a sample of teacher frames, measures the visible eye, fits latent -> visible eye, checks it on held-out frames,
        then writes TEACHER_DIR/eyes.npz (<name> -> bool [6, 2n], True = usable frame) and eyes.json. Exit 4 = not reliable.
    python -m qwen_avatar.eye_open gate --base .. --pack .. --teacher TEACHER_DIR --renderer .. --mimi .. --ref .. --wav .. --out eye_gate.json
        Exit 3 = an emotion does not open its eyes like the teacher does between blinks.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_NILOYS = str(Path(__file__).resolve().parent.parent)
if _NILOYS not in sys.path:
    sys.path.insert(0, _NILOYS)

NAMES = ("neutral", "happy", "sad", "angry", "surprise", "disgust")
BOX = (0.24, 0.34, 0.76, 0.485)       # x0, y0, x1, y1 of the eyes (frame fractions of this avatar, as the stage tests)
CLOSED = 0.6                          # visible eye below this share of the emotion's open level = blink / closing eyelid
DILATE = 2                            # frames on each side: the eyelid is already moving there
MIN_ACC = 0.85                        # balanced accuracy of the blink detector on held-out frames
MIN_OPEN = 0.40                       # the teacher's own open eye / its neutral open eye (approved video: 0.51 .. 1.44)
MIN_RATIO = 0.75                      # gate. Expected of a correct pack: sad 0.91, angry 0.87. Real videos: V7 sad 0.08, angry 0.61 (rejected); disgust 1.02, happy 1.04 (fine)


def _score(frames_u8) -> np.ndarray:
    """RGB uint8 [N,H,W,3] -> blue minus red inside the eye box: skin is strongly red, iris and white of the eye are not."""
    f = np.asarray(frames_u8)
    h, w = f.shape[1:3]
    x0, y0, x1, y1 = BOX
    c = f[:, int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)].astype(np.float32)
    return c[..., 2] - c[..., 0]


def eye_threshold(ref_u8) -> float:
    """Colour threshold eye / skin of this avatar: 35 % of the way from the eye's to the skin's level on ref.jpeg."""
    s = _score(ref_u8[None])[0].ravel()
    eye, skin = np.percentile(s, 99), np.median(s)
    if eye - skin < 20:
        raise SystemExit("[eyes] the eyes of the avatar image cannot be told from its skin by colour: no reliable eye measurement")
    return float(eye - 0.35 * (eye - skin))


def visible_eye(frames_u8, thr: float) -> np.ndarray:
    """[N] visible eye area, % of the eye box."""
    return (_score(frames_u8) > thr).reshape(len(frames_u8), -1).mean(1) * 100.0


def _phi(x, e, mu, sd):
    z = (x - mu) / sd
    i, j = np.triu_indices(z.shape[1])
    return np.concatenate([np.ones((len(z), 1)), z, z[:, i] * z[:, j], np.eye(len(NAMES))[e]], 1)


class EyeProbe:
    """Ridge regression (32-d motion + products + emotion) -> visible eye relative to the emotion's open level."""

    def fit(self, x, e, y, lam: float = 10.0):
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        A = _phi(x, e, self.mu, self.sd)
        self.w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)
        return self

    def __call__(self, x, e):
        return _phi(x, e, self.mu, self.sd) @ self.w


def open_levels(y, e) -> dict:
    """The teacher's open eye per emotion: 80th percentile of its frames (blinks are at the bottom of the distribution)."""
    return {n: float(np.percentile(y[e == i], 80)) for i, n in enumerate(NAMES)}


def detector(x, e, y, seed: int = 0):
    """Fit on 3/4 of the rendered frames, test on the rest. -> (probe on all frames, report)."""
    lv = open_levels(y, e)
    r = np.clip(y / np.array([max(lv[n], 1e-3) for n in NAMES])[e], 0, 1.2)
    k = np.random.default_rng(seed).permutation(len(x))
    te, tr = k[: len(k) // 4], k[len(k) // 4:]
    p, t = EyeProbe().fit(x[tr], e[tr], r[tr])(x[te], e[te]) < CLOSED, r[te] < CLOSED
    hit, rej = float(p[t].mean()) if t.any() else float("nan"), float((~p[~t]).mean())
    rep = {"frames": len(x), "open_level": lv, "closed_share": {n: float((r[e == i] < CLOSED).mean()) for i, n in enumerate(NAMES)},
           "blinks_found": hit, "open_kept": rej, "balanced_accuracy": (hit + rej) / 2, "held_out_closed": int(t.sum())}
    squint = [n for n, v in lv.items() if v <= 0 or v < MIN_OPEN * lv["neutral"]]      # then "as open as the teacher" would mean shut
    rep["teacher_never_open"] = squint
    rep["pass"] = bool(not squint and np.isfinite(rep["balanced_accuracy"]) and rep["balanced_accuracy"] >= MIN_ACC and t.sum() >= 20)
    return EyeProbe().fit(x, e, r), rep


def usable(rel, dilate: int = DILATE) -> np.ndarray:
    """relative visible eye [F] -> True where the eyelid is neither shut nor within `dilate` frames of a blink."""
    c = np.asarray(rel) < CLOSED
    return np.convolve(np.pad(c, dilate, mode="edge").astype(int), np.ones(2 * dilate + 1, int), "valid") == 0


def load_eyes(folder) -> dict:
    """name -> bool [6, n, 2]. Refuses a missing / failed eye analysis."""
    j, z = Path(folder) / "eyes.json", Path(folder) / "eyes.npz"
    if not (j.exists() and z.exists() and json.loads(j.read_text()).get("pass")):
        raise SystemExit(f"[emotion] {folder} has no passed eye analysis (eyes.json): run `python -m qwen_avatar.eye_open mask` first. "
                         "Without it the LoRA learns the teacher's average eyelid (half-shut eyes, V7 sad / angry)")
    with np.load(z) as d:
        return {k: d[k].reshape(len(NAMES), -1, 2) for k in d.files}


def _renderer(a, dev):
    """The full renderer WITHOUT the runtime blink, frames as uint8 RGB."""
    from qwen_avatar.train_emotion_renderer import Teacher
    T = Teacher(a.renderer, a.ref, None, dev, blink_mode="none", tone_fix=True)

    def draw(m):
        m = torch.as_tensor(np.asarray(m, np.float32))
        return np.concatenate([(T.render(m[i:i + 8]) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy() for i in range(0, len(m), 8)])
    ref = (T.ref[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    return draw, eye_threshold(ref)


def cmd_mask(a) -> int:
    from qwen_avatar.dataset import atomic_write_text
    from qwen_avatar.emotion_data import load_index
    from qwen_avatar.emotion_teacher import load_teacher
    dev, out = torch.device(a.device if torch.cuda.is_available() else "cpu"), Path(a.teacher)
    clips = load_index(Path(a.data))["clips"]
    draw, thr = _renderer(a, dev)
    rng = np.random.default_rng(0)
    pick = [clips[int(i)] for i in rng.choice(len(clips), min(a.sample_clips, len(clips)), replace=False)]
    X, E = [], []
    for c in pick:
        m = load_teacher(out, c["name"], int(c["n"])).reshape(6, -1, 32)
        for e in range(6):
            f = rng.choice(m.shape[1], min(a.per_clip, m.shape[1]), replace=False)
            X.append(m[e, f]); E += [e] * len(f)
    X, E = np.concatenate(X), np.array(E)
    Y = np.concatenate([visible_eye(draw(X[i:i + 256]), thr) for i in range(0, len(X), 256)])
    probe, rep = detector(X.astype(np.float64), E, Y)
    rep["threshold"], rep["renderer"] = thr, str(a.renderer)
    if rep["teacher_never_open"]:
        print(f"[eyes] the teacher itself does not open its eyes in: {rep['teacher_never_open']}")
    masks, used = {}, np.zeros((6, 2))
    if rep["pass"]:
        for c in clips:
            m = load_teacher(out, c["name"], int(c["n"])).reshape(6, -1, 32).astype(np.float64)
            k = np.stack([usable(probe(m[e], np.full(m.shape[1], e))) for e in range(6)])
            masks[c["name"]] = k
            used += np.stack([k.sum(1), np.full(6, k.shape[1])], 1)
        rep["usable_share"] = {n: float(used[i, 0] / used[i, 1]) for i, n in enumerate(NAMES)}
        rep["pass"] = min(rep["usable_share"].values()) >= 0.2          # enough open-eye frames left to learn every emotion
        np.savez_compressed(out / "eyes.npz", **masks)
    atomic_write_text(out / "eyes.json", json.dumps(rep, indent=1))
    print(f"[eyes] blink detector on held-out frames: balanced accuracy {rep['balanced_accuracy']:.3f} (needed {MIN_ACC}), blinks found "
          f"{rep['blinks_found']:.2f}, open frames kept {rep['open_kept']:.2f}")
    for n in NAMES:
        print(f"    {n:9s} teacher eyes shut in {100 * rep['closed_share'][n]:3.0f} % of the frames | open level {rep['open_level'][n]:.2f} | "
              f"frames used for training {100 * rep.get('usable_share', {}).get(n, float('nan')):.0f} %")
    print(f"[eyes] {'PASS' if rep['pass'] else 'FAILED: do not train on this teacher motion'}", flush=True)
    return 0 if rep["pass"] else 4


def verdict(median_eye: dict, open_level: dict, min_ratio: float = MIN_RATIO) -> dict:
    ratio = {n: median_eye.get(n, float("nan")) / open_level[n] for n in NAMES}
    bad = [n for n, v in ratio.items() if not (np.isfinite(v) and v >= min_ratio)]
    return {"median_eye": median_eye, "open_level": open_level, "ratio": ratio, "min_ratio": min_ratio, "failed": bad, "pass": not bad}


def cmd_gate(a) -> int:
    from types import SimpleNamespace
    from qwen_avatar.emotion import load_emotion_student
    from qwen_avatar.features import load_audio, load_mimi_encoder
    from qwen_avatar.stage_test_videos import emotion_label, motions_for_clip
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    lv = json.loads((Path(a.teacher) / "eyes.json").read_text())["open_level"]
    model, _c, bp, ep = load_emotion_student(a.base, a.pack, dev, verbose=False)
    mimi = load_mimi_encoder(a.mimi, dev)
    draw, thr = _renderer(a, dev)
    V = {n: [] for n in NAMES}
    for w in a.wav:
        raw, order, _g, _o = motions_for_clip(model, bp, mimi, load_audio(w)[: int(a.seconds * 24_000)], SimpleNamespace(cfg=None, offset=None),
                                              ep.get("defaults") or {}, list(NAMES), dev)
        for i, e in enumerate(order):
            if emotion_label(e) in V:
                V[emotion_label(e)].append(visible_eye(draw(raw[i][::2].numpy()), thr))
    v = verdict({n: float(np.median(np.concatenate(x))) for n, x in V.items() if x}, lv, a.min_ratio)
    Path(a.out).write_text(json.dumps({**v, "wavs": a.wav}, indent=1))
    print(f"[eye_gate] visible eye (runtime blink off), median over the clips; needed >= {a.min_ratio:g} x the teacher's open eye")
    for n in NAMES:
        print(f"    {n:9s} {v['median_eye'].get(n, float('nan')):5.2f} of {lv[n]:5.2f}  ratio {v['ratio'][n]:.2f}{'  <-- FAIL' if n in v['failed'] else ''}")
    sys.stdout.flush()
    return 0 if v["pass"] else 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m, g = sub.add_parser("mask"), sub.add_parser("gate")
    for p in (m, g):
        p.add_argument("--teacher", required=True)
        p.add_argument("--renderer", required=True, help="full renderer (stage A)")
        p.add_argument("--ref", required=True)
        p.add_argument("--device", default="cuda")
    m.add_argument("--data", required=True)
    m.add_argument("--sample_clips", type=int, default=250)
    m.add_argument("--per_clip", type=int, default=4, help="rendered frames per clip and emotion")
    g.add_argument("--base", required=True)
    g.add_argument("--pack", required=True)
    g.add_argument("--mimi", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--wav", nargs="+", required=True)
    g.add_argument("--seconds", type=float, default=12.0)
    g.add_argument("--min_ratio", type=float, default=MIN_RATIO)
    a = ap.parse_args(argv)
    return cmd_mask(a) if a.cmd == "mask" else cmd_gate(a)


if __name__ == "__main__":
    sys.exit(main())
