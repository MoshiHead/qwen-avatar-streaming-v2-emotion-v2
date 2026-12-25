"""T1 - READ-ONLY end-to-end data trace of notebook 05a: where does the motion first lose the real mouth?

Every later stage (B1 motion bank, 05b emotion LoRA, 05c B2) learns from the motion that 05a Section 7 writes to
<WORK>/data. This tool follows held-out dataset clips through EVERY transformation of that motion and measures each one
against the only real ground truth there is: the ORIGINAL dataset video (videos_512/<stem>.mp4) with its own audio.

    S0 video      the dataset frames themselves                        (the dataset's own lip-sync / alignment)
    S1 raw        <name>.raw.npy   motion/<stem>.pt latents            -> original full renderer on ref.jpeg
    S2 retarget   <name>.motion.npy  avatar_mean + (m - neutral mean)  -> original full renderer   (= the 05b/B1 data)
    S3 raw_ft     S1 on the stage A fine-tuned renderer   (optional, --ft)
    S4 adapter    the EXISTING adapter on the clip's audio              -> original full renderer   (base generator)
    S5 composed   S4 + the clip emotion's peak offset eased in          -> original full renderer   (= the 05a test videos)

Per source, from 68-point landmarks of the rendered frames (qwen_avatar.face_metrics):
    vs video   mouth-opening correlation with the VIDEO's mouth (raw + high-passed, best lag), opening level shift and
               pause-opening shift in units of the video's own mouth std, mouth-width / brow-height correlation
    vs audio   the articulation report of the stage tests (hp corr + lag, speech / pause opening, d')

The verdict walks the chain S0 -> S1 -> S2 -> S5 and names the FIRST link where the mouth is lost. Nothing is trained or
modified; only --out is written.

    python -m qwen_avatar.trace_05a --data /workspace/qwen_emotion/data --dataset /workspace/emotion_dataset \\
        --full weights/renderer.ckpt --ref weights/ref.jpeg --base weights/adapter/.../final.pt \\
        --narrow weights/renderer_narrow.pt --mimi weights/mimi.safetensors \\
        [--ft /workspace/qwen_emotion/renderer_ft/renderer_avatar_ft.ckpt] --out /workspace/qwen_emotion/trace_05a
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from qwen_avatar import face_metrics as FM
from qwen_avatar import lipsync_metrics as LM

STEP = 1920                      # 80 ms of 24 kHz audio = 2 motion / video frames
NAMES = {0: "neutral", 1: "happy", 2: "sad", 3: "angry", 4: "surprise", 5: "disgust"}
SOURCES = ("video", "raw", "retarget", "raw_ft", "adapter", "composed")
LABELS = {"video": "dataset VIDEO", "raw": "raw latents | full", "retarget": "RETARGETED (05b data) | full",
          "raw_ft": "raw latents | stage A", "adapter": "adapter | full", "composed": "adapter+offset (05a test) | full"}

TH = {
    "video_min_hp": 0.25,        # the dataset video's own mouth must follow its audio at least this well ...
    "video_max_lag": 2,          # ... within +-2 frames (80 ms); otherwise data prep / the dataset is misaligned
    "repro_min_corr": 0.70,      # raw latents on the renderer must reproduce the video's mouth (corr of the openings)
    "link_drop": 0.10,           # a link that loses more than this much mouth correlation (vs the previous one) breaks
    "level_shift_max": 0.75,     # |opening level shift| in video-mouth std units
    "pause_shift_max": 0.75,     # |pause-opening shift| in video-mouth std units (mouth held open / shut in pauses)
    "amp_keep_min": 0.5,         # a link that keeps less than half of the previous mouth movement breaks
    "min_clips": 2,
}


# ---------------------------------------------------------------- pure measurement (unit-tested on CPU)

def face_signals(lm) -> dict:
    """landmarks [N,68,2] -> per-frame opening / width / brow height (inter-ocular units)."""
    s = FM.face_scale(lm)
    return {"open": FM.mouth_opening(lm, s), "width": FM.mouth_width(lm, s), "brow": FM.brow_height(lm, s)}


def vs_reference(sig: dict, ref: dict, env, max_lag: int = 4, hp_win: int = 25) -> dict:
    """How well one source reproduces the reference (video) face, frame by frame."""
    o, r = np.asarray(sig["open"], np.float64), np.asarray(ref["open"], np.float64)
    n = min(o.size, r.size)
    o, r = o[:n], r[:n]
    sd = max(float(r.std()), 1e-6)
    lag, best, c0, _ = LM.lag_scan(o, r, max_lag)
    hlag, hbest, hc0, _ = LM.lag_scan(LM.highpass(o, hp_win), LM.highpass(r, hp_win), max_lag)
    _, silence = FM.speech_masks(np.asarray(env, np.float64)[:n])
    silence = silence[:n]
    pause = float((o[silence].mean() - r[silence].mean()) / sd) if silence.sum() >= 5 else float("nan")
    if float(o.std()) < LM.MOTIONLESS_STD or float(LM.highpass(o, hp_win).std()) < LM.MOTIONLESS_STD:
        c0 = best = hbest = 0.0            # a frozen mouth is the WORST reproduction, never an undefined (skipped) one
        lag = hlag = 0
    return {"open_corr0": c0, "open_corr": best, "open_lag": lag, "open_hp_corr": hbest, "open_hp_lag": hlag,
            "level_shift": float((o.mean() - r.mean()) / sd), "pause_shift": pause,
            "amp_ratio": float(o.std() / sd),
            "width_corr": LM.pearson(sig["width"][:n], ref["width"][:n]),
            "brow_corr": LM.pearson(sig["brow"][:n], ref["brow"][:n])}


def measure_source(sig: dict, env, ref: dict | None) -> dict:
    out = {"audio": FM.articulation_report(sig["open"], env)}
    if ref is not None:
        out["video"] = vs_reference(sig, ref, env)
    return out


def _nanmean(xs):
    v = [float(x) for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def summarize(clips: list) -> dict:
    """clips: [{"group": emotion, "sources": {src: measure_source(...)}}] -> {group|"all": {src: means}}."""
    groups = sorted({c["group"] for c in clips}) + ["all"]
    out = {}
    for g in groups:
        cs = [c for c in clips if g == "all" or c["group"] == g]
        row = {}
        for s in SOURCES:
            ms = [c["sources"][s] for c in cs if s in c["sources"]]
            if not ms:
                continue
            a = [m["audio"] for m in ms]
            r = {"n": len(ms),
                 "audio_hp": _nanmean(x["corr"]["hp_best_corr"] for x in a),
                 "audio_lag": _nanmean(x["corr"]["hp_best_lag_frames"] for x in a),
                 "dprime": _nanmean(x["dprime"] for x in a),
                 "open_mean": _nanmean(x["open_mean"] for x in a),
                 "silence_open": _nanmean(x["silence_open"] for x in a)}
            v = [m["video"] for m in ms if "video" in m]
            if v:
                for k in ("open_corr", "open_hp_corr", "open_lag", "level_shift", "pause_shift", "amp_ratio",
                          "width_corr", "brow_corr"):
                    r[k] = _nanmean(x[k] for x in v)
            row[s] = r
        out[g] = row
    return out


def verdict(summary: dict, th: dict = TH) -> dict:
    """Walk video -> raw -> retarget -> composed per emotion; the first link that loses the mouth is the root cause.
    -> {"first_break": {group: link | None}, "findings": [str], "earliest": link | None}"""
    order = ["latent", "retarget", "composition"]
    first, findings = {}, []
    for g, row in summary.items():
        if g == "all":
            continue
        brk = None
        v = row.get("video")
        if v and v["n"] >= th["min_clips"]:
            if not (v["audio_hp"] >= th["video_min_hp"]) or abs(v["audio_lag"]) > th["video_max_lag"]:
                # NOT a break: loudness is a bad lip-sync judge for emotional speech. The first version called this
                # "dataset", but SyncNet scores the same videos as well as the adapter (happy LSE-C 8.3 vs 8.4).
                findings.append(f"[{g}] note: the dataset video's mouth follows the LOUDNESS of its audio {v['audio_hp']:.2f} "
                                f"(hp corr) at lag {v['audio_lag']:+.1f} frames. Loudness is a weak proxy for emotional "
                                f"speech; judge the data's lip-sync with SyncNet (qwen_avatar.syncnet_eval) or by eye")
        r = row.get("raw")
        if brk is None and r and "open_corr" in r:
            if not (r["open_corr"] >= th["repro_min_corr"]):
                brk = "latent"
                findings.append(f"[{g}] LATENT: the raw motion latents drawn on ref.jpeg reproduce the video's mouth only "
                                f"{r['open_corr']:.2f}: the frozen motion encoder / renderer loses the mouth")
        t = row.get("retarget")
        if brk is None and r and t and "open_corr" in t:
            drop = r["open_corr"] - t["open_corr"]
            bad = [f"mouth corr {r['open_corr']:.2f} -> {t['open_corr']:.2f}"] if drop > th["link_drop"] else []
            if t.get("amp_ratio", 1.0) < th["amp_keep_min"] * r.get("amp_ratio", 1.0):
                bad.append(f"mouth movement {r.get('amp_ratio', 0):.2f} -> {t['amp_ratio']:.2f}x the video's")
            if abs(t["level_shift"] - r.get("level_shift", 0.0)) > th["level_shift_max"]:
                bad.append(f"opening level {r.get('level_shift', 0):+.2f} -> {t['level_shift']:+.2f} video-std")
            if np.isfinite(t.get("pause_shift", np.nan)) and \
                    abs(t["pause_shift"] - r.get("pause_shift", 0.0)) > th["pause_shift_max"]:
                bad.append(f"pause opening {r.get('pause_shift', 0):+.2f} -> {t['pause_shift']:+.2f} video-std")
            if bad:
                brk = "retarget"
                findings.append(f"[{g}] RETARGET: moving the data into the avatar's motion space "
                                f"(avatar_mean + (m - neutral mean)) changes the rendered mouth: " + "; ".join(bad) +
                                ". Every 05b / B1 / B2 stage trains on this retargeted motion.")
        c = row.get("composed")
        if brk is None and r and c and "open_corr" in c and g != "neutral":
            ad = row.get("adapter", {})
            if (c.get("open_corr", 0) < ad.get("open_corr", 0) - th["link_drop"]) or \
                    (np.isfinite(c.get("pause_shift", np.nan)) and abs(c["pause_shift"]) > th["pause_shift_max"]):
                brk = "composition"
                findings.append(f"[{g}] COMPOSITION: adapter + constant expression offset reproduces the video's mouth "
                                f"{c.get('open_corr', float('nan')):.2f} (adapter alone {ad.get('open_corr', float('nan')):.2f}), "
                                f"pause opening {c.get('pause_shift', float('nan')):+.2f} video-std")
        first[g] = brk
    hits = [first[g] for g in first if first[g]]
    earliest = min(hits, key=order.index) if hits else None
    if not hits:
        findings.append("no link of the chain loses the mouth beyond the thresholds")
    return {"first_break": first, "earliest": earliest, "findings": findings, "thresholds": dict(th)}


def report_markdown(rep: dict) -> str:
    s, v = rep["summary"], rep["verdict"]
    L = ["# T1 · 05a data trace (read-only)", "",
         f"clips: {rep['meta'].get('n_clips')} | seconds: {rep['meta'].get('seconds')} | retarget of this data: "
         f"`{rep['meta'].get('retarget')}`", "",
         "Reference = the ORIGINAL dataset video. `mouth vs video` = correlation of the landmark mouth opening with the "
         "video's (1 = identical); shifts are in units of the video mouth's own std; `pause` = opening in the audio's "
         "pauses. `audio hp` / `lag` / `d'` = articulation against the loudness (as in the stage tests).", "",
         "| emotion | source | mouth vs video | hp | lag | level shift | pause shift | amp | width | brows | audio hp | audio lag | d' |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x, p=2: "n/a" if x is None or not np.isfinite(x) else f"{x:+.{p}f}"   # noqa: E731
    for g, row in s.items():
        for src in SOURCES:
            if src not in row:
                continue
            r = row[src]
            L.append(f"| {g} | {LABELS[src]} | {f(r.get('open_corr'))} | {f(r.get('open_hp_corr'))} | "
                     f"{f(r.get('open_lag'), 1)} | {f(r.get('level_shift'))} | {f(r.get('pause_shift'))} | "
                     f"{f(r.get('amp_ratio'))} | {f(r.get('width_corr'))} | {f(r.get('brow_corr'))} | "
                     f"{f(r['audio_hp'])} | {f(r['audio_lag'], 1)} | {f(r['dprime'])} |")
    L += ["", "## Verdict", "", f"**Earliest broken link:** `{v['earliest']}`", ""]
    L += [f"- {x}" for x in v["findings"]]
    L += ["", "Links: `latent` (motion encoder + renderer) -> "
          "`retarget` (05a Section 7 data prep) -> `composition` (adapter + offset, the 05a test videos).",
          "", "Proxies: landmarks see lip geometry, not teeth or visemes. Watch the trace videos next to these numbers."]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- GPU part

def _read_video(path: Path, n_frames: int) -> tuple[np.ndarray, float]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fr = []
    while len(fr) < n_frames:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f, (512, 512))[..., ::-1])
    cap.release()
    if not fr:
        raise RuntimeError(f"{path}: no frames decoded")
    return np.ascontiguousarray(np.stack(fr)), fps


def _video_path(root: Path, stem: str) -> Path | None:
    from qwen_avatar.emotion_data import VIDEO_DIRS, VIDEO_EXTS
    for d in VIDEO_DIRS:
        for e in VIDEO_EXTS:
            p = root / d / f"{stem}{e}"
            if p.exists():
                return p
    return None


def _pick(idx: dict, per_emotion: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    by = {}
    for c in idx["clips"]:
        if c.get("val"):
            by.setdefault(int(c["emotion"]), []).append(c)
    out = []
    for e in sorted(by):
        cs = by[e]
        out += [cs[i] for i in rng.permutation(len(cs))[:per_emotion]]
    return out


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="05a emotion data (<WORK>/data with index.json)")
    ap.add_argument("--dataset", required=True, help="the raw emotion dataset root (videos_512/)")
    ap.add_argument("--full", required=True, help="ORIGINAL full renderer (weights/renderer.ckpt)")
    ap.add_argument("--ft", default="", help="stage A fine-tuned renderer (optional)")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--base", required=True, help="the existing adapter pack (final.pt)")
    ap.add_argument("--narrow", required=True, help="renderer_narrow.pt (only to build the adapter engine)")
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_emotion", type=int, default=3)
    ap.add_argument("--max_seconds", type=float, default=8.0)
    ap.add_argument("--videos", type=int, default=6)
    ap.add_argument("--tile", type=int, default=320)
    ap.add_argument("--imtalker_dir", default=str(Path(__file__).resolve().parents[2] / "imtalker"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = _parse_args(argv)
    import torch
    from qwen_avatar.emotion_data import load_index
    from qwen_avatar.emotion_preview import _label
    from qwen_avatar.engine import AudioMotionEngine
    from qwen_avatar.preview import write_video
    from qwen_avatar.teacher_videos import emotion_motions, render_seq, to_tile
    from qwen_avatar.train_emotion_renderer import Teacher

    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data, root = Path(a.data), Path(a.dataset)
    idx = load_index(data)
    offs = (idx.get("offsets") or {}).get("peak")
    nmax = int(a.max_seconds / 0.08)
    jobs = []
    for c in _pick(idx, a.per_emotion, a.seed):
        vp = _video_path(root, c["stem"])
        if vp is None:
            print(f"[T1] {c['stem']}: no video in {root}, skipped", flush=True)
            continue
        n = min(int(c["n"]), nmax)
        jobs.append({"name": c["name"], "stem": c["stem"], "group": NAMES[int(c["emotion"])], "eid": int(c["emotion"]),
                     "video_path": vp, "pcm": np.load(data / f"{c['name']}.audio.npy")[: n * STEP],
                     "raw": np.load(data / f"{c['name']}.raw.npy")[:n].reshape(-1, 32),
                     "retarget": np.load(data / f"{c['name']}.motion.npy")[:n].reshape(-1, 32)})
    if not jobs:
        raise SystemExit("[T1] no held-out clip with its original video: check --dataset")
    print(f"[T1] {len(jobs)} held-out clips | device {dev}", flush=True)

    engine = AudioMotionEngine(a.base, a.narrow, a.mimi, device=str(dev), warmup=False)
    for j in jobs:
        engine.reset()
        ad = engine.run_clip(j["pcm"].astype(np.float32) / 32768.0).reshape(-1, 32)
        F_ = min(len(ad), len(j["raw"]))
        j["adapter"] = ad[:F_]
        j["composed"] = (emotion_motions(ad[:F_], offs, 1.0)[NAMES[j["eid"]]] if offs is not None and j["eid"]
                         else ad[:F_].copy())
    del engine
    torch.cuda.empty_cache() if dev.type == "cuda" else None

    frames = {j["name"]: {} for j in jobs}
    for j in jobs:
        frames[j["name"]]["video"], fps = _read_video(j["video_path"], len(j["raw"]))
        j["video_fps"] = fps
    plan = [(a.full, ("raw", "retarget", "adapter", "composed"))]
    if a.ft and Path(a.ft).exists():
        plan.append((a.ft, ("raw_ft",)))
    for ckpt, srcs in plan:
        teacher = Teacher(ckpt, a.ref, None, dev, a.imtalker_dir, "none")
        for j in jobs:
            for s in srcs:
                mo = j["raw" if s == "raw_ft" else s]
                frames[j["name"]][s] = to_tile(render_seq(teacher, mo, 0, dev), 512)
        del teacher
        torch.cuda.empty_cache() if dev.type == "cuda" else None
        print(f"[T1] rendered with {Path(ckpt).name}", flush=True)

    ext = FM.LandmarkExtractor(device=str(dev))
    clips = []
    for k, j in enumerate(jobs):
        fr = frames[j["name"]]
        n = min(len(v) for v in fr.values())
        env = LM.audio_envelope(j["pcm"], n)
        sig = {}
        for s, v in fr.items():
            ext.detect_box(v[0])
            lm, conf, _ = ext.frames(v[:n])
            sig[s] = face_signals(lm)
            sig[s]["conf"] = float(conf.mean())
        res = {"name": j["name"], "group": j["group"], "video_fps": j["video_fps"], "n_frames": n,
               "conf": {s: sig[s]["conf"] for s in sig},
               "sources": {s: measure_source(sig[s], env, None if s == "video" else sig["video"]) for s in sig}}
        clips.append(res)
        print(f"[T1] {k + 1}/{len(jobs)} {j['name']:28s} {j['group']:9s} mouth-vs-video " + " ".join(
            f"{s}={res['sources'][s]['video']['open_corr']:.2f}" for s in SOURCES
            if s in res["sources"] and "video" in res["sources"][s]), flush=True)
        if k < a.videos:
            order = [s for s in SOURCES if s in fr]
            import torch.nn.functional as F
            cols = []
            for s in order:
                t = torch.from_numpy(fr[s][:n]).permute(0, 3, 1, 2).float()
                t = F.interpolate(t, size=(a.tile, a.tile), mode="bilinear", align_corners=False, antialias=True)
                u = t.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
                cols.append(np.stack([_label(u[i].copy(), LABELS[s]) for i in range(n)]))
            write_video(out / f"t1_{k:02d}_{j['group']}_{j['name']}.mp4", np.concatenate(cols, 2),
                        j["pcm"][: (n // 2) * STEP])
    summary = summarize(clips)
    rep = {"meta": {"n_clips": len(clips), "device": str(dev), "seconds": round(time.time() - t0, 1),
                    "retarget": {k: (idx.get("retarget") or {}).get(k) for k in ("mode", "shift")}, "data": str(data), "dataset": str(root), "full": a.full,
                    "ft": a.ft, "video_fps": sorted({c["video_fps"] for c in clips})},
           "summary": summary, "verdict": verdict(summary), "clips": clips}
    (out / "trace_report.json").write_text(json.dumps(rep, indent=1, default=float))
    (out / "trace_report.md").write_text(report_markdown(rep), encoding="utf-8")
    print("\n" + report_markdown(rep), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
