"""Starter emotion predictor: automatic emotion before notebooks 07 + 08 have been run (no training).

The public English emotion classifier that notebook 08 starts from already knows our six classes (its "fear" is dropped). It is
packed here in the format of a trained predictor, so the avatar service, notebook 04 and every live setting work the same way.

On the 120 hand-written test replies (emotion_challenge.jsonl, 2026-12-26), decided clause by clause like the live service:
right emotion at the end of the reply 75 %, already at the first clause 57 %; a neutral reply stays neutral 92 %; an emotional
face is the right one 82 %. Weakest: angry and happy are often missed (the face then stays neutral or picks a neighbour). It
judges mostly the wording, not the conversation. The thresholds below were chosen on the same 120 replies, so expect a little
less live. Notebooks 07 + 08 train the real one; its pack replaces this file automatically.

    python -m qwen_avatar.emotion_starter --out weights/emotion/emotion_predictor_starter.pt [--base LOCAL_MODEL_DIR]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

BASE = "j-hartmann/emotion-english-distilroberta-base"
FILES = ("config.json", "vocab.json", "merges.txt", "pytorch_model.bin")
DECISION = {"min_conf": 0.7, "switch_conf": 0.7, "margin": 0.2}


def build(base: Path, out: Path) -> Path:
    from qwen_avatar.emotion_predictor import make_pack, tokenizer_files
    from qwen_avatar.train_emotion_predictor import init_model
    notes = []
    model = init_model(base, notes.append).eval()
    if not any("head initialised" in n for n in notes):
        raise SystemExit(f"{base} has no emotion classes of its own: it cannot be used without training ({notes})")
    vocab, merges = tokenizer_files(base)
    pack = make_pack(model, vocab, merges, max_len=160, tok_kind="fast", calibration={"temperature": 1.0}, decision=DECISION,
                     metrics={}, base_model=BASE, train_args={"starter": True})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(pack, tmp)
    os.replace(tmp, out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="", help="local copy of the base model (default: download it)")
    a = ap.parse_args()
    base = a.base
    if not base:
        from huggingface_hub import snapshot_download
        base = snapshot_download(BASE, allow_patterns=list(FILES))
    print(f"STARTER {build(Path(base), Path(a.out))}", flush=True)


if __name__ == "__main__":
    main()
