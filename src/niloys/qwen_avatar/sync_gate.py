"""Audio-visual lip-sync gate (SyncNet LSE-C) of an emotion pack against the original adapter, same audio, same renderer.

Why not the loudness correlation used before: an emotional mouth (smile, open surprise) follows the LOUDNESS badly and is
still in sync. On the dataset's happy clips loudness says 0.36 vs 0.47 for the adapter (= "weak data"), SyncNet says 8.3 vs
8.4 (= equally good), which is what a viewer sees. Calibration of the ratio emotion / neutral LSE-C on real outputs:
approved PersonaPlex videos 0.99-1.06 in every emotion; rejected 05b v5: happy 0.75, disgust 0.84, sad 0.85.

    python -m qwen_avatar.sync_gate --base final.pt --pack emotion_adapter.pt --renderer renderer_early.pt \
        --mimi mimi.safetensors --ref ref.jpeg --syncnet syncnet_v2.model --wav a.wav [b.wav ...] --out sync_gate.json
Exit code 0 = pass, 3 = an emotion loses lip-sync.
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

from qwen_avatar import syncnet_eval as SN  # noqa: E402

MIN_RATIO = 0.90          # between the approved videos (>= 0.99) and the rejected ones (<= 0.85)


class Scorer:
    def __init__(self, weights, ref, device, model=None, box=None):
        self.net = SN.SyncNetScorer(weights, device, model=model)
        if box is None:
            from PIL import Image
            from qwen_avatar.face_metrics import LandmarkExtractor
            img = np.asarray(Image.open(ref).convert("RGB").resize((512, 512), Image.LANCZOS))
            box = LandmarkExtractor(device=str(device)).detect_box(img)
        self.box = box

    def score_motions(self, motions: dict, pcm24k, render) -> dict:
        """{name: motion [F,32]} + the clip's 24 kHz audio -> {name: {"conf", "offset", "min_dist"}}."""
        au = SN.to_int16_16k(pcm24k, 24_000)
        ae, out = None, {}
        for k, m in motions.items():
            crops = SN.crop_faces(render(m), self.box)
            n = SN.n_windows_for(len(crops), len(au))
            ae = self.net.audio_embed(au, n) if ae is None or len(ae) != n else ae
            r = self.net.score(self.net.video_embed(crops, n), ae)
            out[k] = {"conf": r["conf"], "offset": r["offset"], "min_dist": r["min_dist"]}
        return out


def render_full(teacher, motion, device):
    from qwen_avatar.teacher_videos import render_seq, to_tile
    return to_tile(render_seq(teacher, motion, 0, device), 512)


def verdict(rows: list, ref: str, min_ratio: float = MIN_RATIO) -> dict:
    """Mean LSE-C per source over the clips; every source must keep >= min_ratio x the reference's on the same clips."""
    names = [k for k in rows[0]] if rows else []
    conf = {k: float(np.mean([r[k]["conf"] for r in rows])) for k in names}
    lag = {k: float(np.median([r[k]["offset"] for r in rows])) for k in names}
    base = conf.get(ref, float("nan"))
    ratio = {k: conf[k] / base if base > 0 else float("nan") for k in names if k != ref}
    failed = [k for k, v in ratio.items() if not (np.isfinite(v) and v >= min_ratio)]     # NaN never passes
    return {"reference": ref, "clips": len(rows), "lse_c": conf, "offset": lag, "ratio": ratio, "min_ratio": min_ratio,
            "failed": failed, "pass": bool(ratio) and not failed}


def table(v: dict) -> str:
    L = [f"SyncNet lip-sync over {v['clips']} clip(s); needed: LSE-C >= {v['min_ratio']:g} x {v['reference']}"]
    L += [f"    {k:10s} LSE-C {c:5.2f}  offset {v['offset'][k]:+.0f}" +
          ("  (reference)" if k == v["reference"] else f"  ratio {v['ratio'][k]:.2f}{'  <-- FAIL' if k in v['failed'] else ''}")
          for k, c in v["lse_c"].items()]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--renderer", required=True)
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wav", nargs="+", required=True)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--min_ratio", type=float, default=MIN_RATIO)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from types import SimpleNamespace
    from qwen_avatar.emotion import load_emotion_student
    from qwen_avatar.emotion_preview import load_renderer, render_motion
    from qwen_avatar.features import load_audio, load_mimi_encoder
    from qwen_avatar.stage_test_videos import EMOTION_ORDER, emotion_label, motions_for_clip
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    model, _c, bp, ep = load_emotion_student(a.base, a.pack, dev, verbose=False)
    D, _ = load_renderer(a.renderer, dev, ref=a.ref)
    mimi = load_mimi_encoder(a.mimi, dev)
    S = Scorer(a.syncnet, a.ref, dev)

    def render(m):
        return (render_motion(D, m).clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()
    rows = []
    for w in a.wav:
        pcm = load_audio(w)[: int(a.seconds * 24_000)]
        raw, order, _cfg, _off = motions_for_clip(model, bp, mimi, pcm, SimpleNamespace(cfg=None, offset=None),
                                                  ep.get("defaults") or {}, list(EMOTION_ORDER), dev)
        rows.append(S.score_motions({emotion_label(e): raw[i] for i, e in enumerate(order)}, pcm, render))
    v = verdict(rows, "original", a.min_ratio)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({**v, "wavs": a.wav, "rows": rows}, indent=1))
    print("[sync_gate] " + table(v), flush=True)
    return 0 if v["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
