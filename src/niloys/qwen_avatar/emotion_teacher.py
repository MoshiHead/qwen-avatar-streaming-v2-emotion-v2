"""Emotion TEACHER motion for 05b (QWEN_EMOTION_V7): the PersonaPlex emotion generator speaks the training audio.

The generator of IMTalker_Personaplex_emotion_train_avatar (base generator.ckpt + merged live style LoRA + emotion LoRA,
audio guidance 3, emotion guidance 4, no prime / offset = the "p0_o0_ecfg4" videos the user approved) keeps its lip-sync
in every emotion (SyncNet LSE-C 9.4-10.1, neutral 9.5), while adding an expression displacement to the base adapter's
neutral motion loses it (happy: 7.5-9.2 -> 4.4). So the emotion rows are DISTILLED from that generator, the same way the
base adapter itself was distilled from the PersonaPlex motion student:

    <out>/<name>.npy   float32 [6, n, 2, 32]   raw motion for the clip's audio under each emotion id 0..5
    <out>/teacher.json  settings + input fingerprints (written last: its presence = complete)

Every clip gets all six emotions on the SAME audio, so the label is the only difference between the rows.

    python -m qwen_avatar.emotion_teacher --data WORK/data --ckpt emotion_adapter_final.pt --generator generator.ckpt \
        --style style.ckpt --wav2vec wav2vec2-base-960h --renderer renderer.ckpt --ref ref.jpeg --out WORK/teacher
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

_NILOYS = Path(__file__).resolve().parent.parent
if str(_NILOYS) not in sys.path:
    sys.path.insert(0, str(_NILOYS))
SRC = _NILOYS.parent
E_ALL = 6
NAMES = ("neutral", "happy", "sad", "angry", "surprise", "disgust")


def import_generator():
    """`generator` = src/imtalker_emotion/generator (patched FM / FMT / train_lora) + src/imtalker/generator (wav2vec2,
    options): one namespace package, the patched folder first."""
    for p in (SRC / "imtalker", SRC / "imtalker_emotion"):
        if str(p) in sys.path:
            sys.path.remove(str(p))
        sys.path.insert(0, str(p))
    from generator import FM, train_lora
    if not hasattr(FM, "EmotionConditioner"):
        raise RuntimeError(f"{FM.__file__} has no emotion support: src/imtalker_emotion must come first on sys.path")
    return FM, train_lora


def flat_state(path) -> dict:
    """Checkpoint -> flat FMGenerator state (buffers of state_dict overlaid with the EMA weights; test_emotions.py)."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)

    def strip(raw):
        if isinstance(raw.get("model"), dict):
            raw = raw["model"]
        return {k.replace("model.", "", 1) if k.startswith("model.") else k: v for k, v in raw.items()}
    if isinstance(ck.get("adapter_state_dict"), dict):                 # emotion_adapter_final.pt (Step 12 export)
        return strip(ck["adapter_state_dict"])
    out = {}
    for key in ("state_dict", "ema_state_dict"):
        if isinstance(ck.get(key), dict):
            out.update(strip(ck[key]))
    return out or strip(ck.get("model", ck))


def load_generator(base, style, emotion, device, *, rank=32, alpha=64.0, style_rank=64, style_alpha=128.0, seed=42, opt=None):
    """base -> merged style LoRA -> emotion LoRA + trained weights (the order of the approved videos). Strict: every
    base weight, every style target and every emotion / LoRA tensor must be found."""
    FM, TL = import_generator()
    if opt is None:
        from generator.options.base_options import BaseOptions
        opt = BaseOptions().initialize(argparse.ArgumentParser()).parse_args([])
    opt.rank, opt.fix_noise_seed, opt.seed, opt.skip_fm_audio_encoder = str(device), True, int(seed), True
    model = FM.FMGenerator(opt)
    miss, _ = model.load_state_dict(flat_state(base), strict=False)
    miss = [k for k in miss if not k.startswith("emotion_conditioner.") and k in dict(model.named_parameters())]
    if miss:
        raise SystemExit(f"[teacher] {base}: {len(miss)} generator weights missing, e.g. {miss[:4]}")
    st = flat_state(style)
    targets = sorted(k[: -len(".lora_A.weight")] for k in st if k.endswith(".lora_A.weight"))
    if not targets:
        raise SystemExit(f"[teacher] {style}: no LoRA tensors")
    for t in targets:
        w = TL._get_child(model, t).weight
        w.data += (float(style_alpha) / style_rank) * (st[f"{t}.lora_B.weight"] @ st[f"{t}.lora_A.weight"]).to(w.dtype)
    TL.apply_emotion_lora_to_model(model, rank=rank, alpha=alpha, dropout=0.0)
    if emotion:
        es = flat_state(emotion)
        need = [k for k in model.state_dict() if k.startswith("emotion_conditioner.") or ".lora_" in k]
        bad = [k for k in need if k not in es and k != "emotion_conditioner.latent_offsets"]     # offsets are not used
        if bad:
            raise SystemExit(f"[teacher] {emotion} is not the EMOTION_V3+ adapter of train_emotion_lora.ipynb: "
                             f"{len(bad)} tensors missing, e.g. {bad[:4]}")
        model.load_state_dict({k: es[k] for k in need if k in es}, strict=False)
        if float(model.state_dict()[next(k for k in need if ".lora_B." in k)].abs().max()) == 0:
            raise SystemExit(f"[teacher] {emotion}: the emotion LoRA is untrained (all-zero B)")
    return model.to(device).float().eval()


class AudioFeatures:
    """16 kHz speech -> 25 fps wav2vec2 last hidden state [T,768], exactly generator/test_emotions.py prepare_inputs."""

    def __init__(self, path, device):
        import_generator()
        from generator.wav2vec2 import Wav2VecModel
        from transformers import Wav2Vec2FeatureExtractor
        self.pre = Wav2Vec2FeatureExtractor.from_pretrained(str(path), local_files_only=True)
        self.net = Wav2VecModel.from_pretrained(str(path), local_files_only=True).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, pcm24k: np.ndarray, frames: int) -> torch.Tensor:
        from scipy.signal import resample_poly
        x = pcm24k.astype(np.float32) / 32768.0 if pcm24k.dtype.kind in "iu" else pcm24k.astype(np.float32)
        x = resample_poly(x, 2, 3).astype(np.float32)
        x = self.pre(x, sampling_rate=16000, return_tensors="pt").input_values[0]
        n = int(frames * 640)
        x = x[:n] if x.shape[0] >= n else torch.cat([x, x[-1:].expand(n - x.shape[0])])
        return self.net(x[None].to(self.device), seq_len=frames, output_hidden_states=False).last_hidden_state[0]


@torch.no_grad()
def speak(model, feats: list, ref_x, emotions=range(E_ALL), a_cfg=3.0, e_cfg=4.0, nfe=10, seed=42) -> list:
    """[T_i,768] features of several clips -> list of [E, T_i, 32] raw motion (all emotions of all clips in one batch;
    shorter clips are padded with their last frame, as FMGenerator.sample pads its last window)."""
    emotions = list(emotions)
    T, dev = max(f.shape[0] for f in feats), ref_x.device
    A = torch.stack([torch.cat([f, f[-1:].expand(T - f.shape[0], -1)]) for f in feats]).to(dev)
    A = A.repeat_interleave(len(emotions), 0)
    ids = torch.tensor(emotions * len(feats), device=dev)
    data = {"ref_x": ref_x.reshape(1, -1).expand(A.shape[0], -1), "a_feat": A, "gaze": None, "pose": None, "cam": None,
            "emotion_id": ids, "emotion_cfg_scale": float(e_cfg), "emotion_prime_scale": 0.0, "emotion_offset_scale": 0.0}
    m = model.sample(data, a_cfg_scale=float(a_cfg), nfe=int(nfe), seed=int(seed)).float().cpu()
    m = m.view(len(feats), len(emotions), T, 32)
    return [m[i, :, : f.shape[0]] for i, f in enumerate(feats)]


def groups_by_length(lengths: list, max_clips: int) -> list:
    """Indices sorted by length, cut into groups of <= max_clips whose padding stays below one 50-frame window."""
    order, out = sorted(range(len(lengths)), key=lambda i: lengths[i]), []
    for i in order:
        if out and len(out[-1]) < max_clips and math.ceil(lengths[i] / 50) == math.ceil(lengths[out[-1][0]] / 50):
            out[-1].append(i)
        else:
            out.append([i])
    return out


def load_teacher(folder, name: str, n: int):
    """[6,n,2,32] float32 or None (missing / other length)."""
    p = Path(folder) / f"{name}.npy"
    if not p.exists():
        return None
    m = np.load(p)
    return m[:, :n].astype(np.float32) if m.shape[0] == E_ALL and m.shape[1] >= n else None


def _args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="05a emotion data (index.json + <name>.audio.npy)")
    ap.add_argument("--ckpt", required=True, help="the old emotion LoRA: emotion_adapter_final.pt or checkpoints/best.ckpt")
    ap.add_argument("--generator", required=True)
    ap.add_argument("--style", required=True, help="live-winner style LoRA (merged first, as in the approved videos)")
    ap.add_argument("--wav2vec", required=True)
    ap.add_argument("--renderer", required=True, help="ORIGINAL renderer.ckpt (its frozen encoder gives the reference latent)")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--a_cfg", type=float, default=3.0)
    ap.add_argument("--e_cfg", type=float, default=4.0)
    ap.add_argument("--nfe", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_clips", type=int, default=16, help="clips per batch (x 6 emotions x 3 guidance branches)")
    ap.add_argument("--syncnet", default="", help="syncnet_v2.model: check the teacher's lip-sync on held-out clips")
    ap.add_argument("--check_clips", type=int, default=12)
    ap.add_argument("--min_ratio", type=float, default=0.90)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = _args(argv)
    from qwen_avatar.emotion import file_sha256
    from qwen_avatar.emotion_data import load_index
    from qwen_avatar.dataset import atomic_save_npy, atomic_write_text
    from qwen_avatar.train_emotion_renderer import Teacher
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = load_index(data)["clips"]
    spec = {"format": 1, "a_cfg": a.a_cfg, "e_cfg": a.e_cfg, "nfe": a.nfe, "seed": a.seed, "prime": 0, "offset": 0,
            "ckpt_sha256": file_sha256(a.ckpt), "generator_sha256": file_sha256(a.generator),
            "style_sha256": file_sha256(a.style), "ref_sha256": file_sha256(a.ref)}
    sp = out / "spec.json"
    if sp.exists() and json.loads(sp.read_text()) != spec:                   # never mix two teachers in one folder
        raise SystemExit(f"[teacher] {out} holds motion of another teacher / other settings: use a new --out folder")
    atomic_write_text(sp, json.dumps(spec, indent=1))
    todo = [c for c in clips if load_teacher(out, c["name"], int(c["n"])) is None]
    print(f"[teacher] {len(clips)} clips, {len(todo)} to generate | {Path(a.ckpt).name} | audio cfg {a.a_cfg:g}, "
          f"emotion cfg {a.e_cfg:g}, nfe {a.nfe} | {dev}", flush=True)
    R = Teacher(a.renderer, a.ref, None, dev, str(SRC / "imtalker"), "none")
    ref_x = R.ref_x.reshape(1, 32).float()
    if todo:
        gen = load_generator(a.generator, a.style, a.ckpt, dev, seed=a.seed)
        wav = AudioFeatures(a.wav2vec, dev)
        G, t0, done = groups_by_length([2 * int(c["n"]) for c in todo], a.batch_clips), time.time(), 0
        for g in G:
            cs = [todo[i] for i in g]
            fs = [wav(np.load(data / f"{c['name']}.audio.npy")[: int(c["n"]) * 1920], 2 * int(c["n"])) for c in cs]
            for c, m in zip(cs, speak(gen, fs, ref_x, a_cfg=a.a_cfg, e_cfg=a.e_cfg, nfe=a.nfe, seed=a.seed)):
                if not bool(torch.isfinite(m).all()):
                    raise SystemExit(f"[teacher] non-finite motion for {c['name']}")
                atomic_save_npy(out / f"{c['name']}.npy", m.reshape(E_ALL, int(c["n"]), 2, 32).numpy())
            done += len(cs)
            if done // 200 != (done - len(cs)) // 200 or done == len(todo):
                print(f"[teacher] {done}/{len(todo)} clips, {time.time() - t0:.0f} s", flush=True)
        del gen, wav
    rep = {"spec": spec, "clips": len(clips)}
    if a.syncnet:
        from qwen_avatar import sync_gate as SG
        val = ([c for c in clips if c.get("val")] or clips)[:: max(1, len([c for c in clips if c.get("val")]) // a.check_clips)]
        rows = []
        S = SG.Scorer(a.syncnet, a.ref, dev)
        for c in val[: a.check_clips]:
            n = min(int(c["n"]), 100)
            pcm = np.load(data / f"{c['name']}.audio.npy")[: n * 1920]
            mo = {"dataset": np.load(data / f"{c['name']}.raw.npy")[:n].reshape(-1, 32)}
            mo.update({NAMES[e]: load_teacher(out, c["name"], n)[e].reshape(-1, 32) for e in range(E_ALL)})
            rows.append(S.score_motions(mo, pcm, lambda m: SG.render_full(R, m, dev)))
        rep["sync"] = SG.verdict(rows, "dataset", a.min_ratio)
        print("[teacher] " + SG.table(rep["sync"]), flush=True)
    atomic_write_text(out / "teacher.json", json.dumps(rep, indent=1))
    if a.syncnet and not rep["sync"]["pass"]:
        print("[teacher] GATE FAILED: the teacher itself does not lip-sync in every emotion; do not distil it", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
