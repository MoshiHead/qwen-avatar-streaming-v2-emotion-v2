"""Starter emotion predictor: a small, quick training (notebook 04 does it by itself, no notebook 07 / 08 needed).

Why it is trained (2026-12-26). The first starter was the public classifier as it is. Live it missed angry, surprise and disgust:
it knows single sentences only, so Aiden's polite reply decided ("My landlord kept my deposit." alone = angry 0.68, together with
"I'm sorry to hear that." = sad 0.94), and it splits "I won the lottery!" between happy and surprise. No threshold repairs that.

The face must fit what the USER just told Aiden. emotion_seed.jsonl holds hand-written user messages with that label; here each is
combined with replies that say nothing about the emotion (the same polite sentences for sad / angry / disgust, the same
congratulations for happy / surprise) and with a random earlier reply, so the classifier has to read the user's message.
Check: emotion_challenge_live.jsonl (120 messages with polite replies, none of them in the training data).

    python -m qwen_avatar.emotion_starter --out weights/emotion/emotion_predictor_starter_v2.pt [--base DIR] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

BASE = "j-hartmann/emotion-english-distilroberta-base"
FILES = ("config.json", "vocab.json", "merges.txt", "pytorch_model.bin")
HERE = Path(__file__).resolve().parent
SEED_FILE, CHECK_FILE = HERE / "emotion_seed.jsonl", HERE / "emotion_challenge_live.jsonl"

SORRY = ("I'm sorry to hear that.", "I'm sorry to hear that. That must be difficult.", "I'm so sorry.", "That must be really frustrating.",
         "I'm sorry that happened. Would you like to talk about it?", "That sounds unpleasant.", "That's not right. You could report it.",
         "I understand. Let me know how I can help.", "You should contact them and explain what happened.",
         "Oh no. Are you okay?", "That's awful. What happened next?", "I'm sorry about that. Try to take care of it soon.")
GLAD = ("Congratulations!", "Wow, well done!", "Wow, that's great. Congratulations!", "Congratulations! That's wonderful news.", "That's great. How did that happen?", "That's incredible news.",
        "That's nice. Tell me more.", "That sounds exciting.", "That's amazing. How do you feel?", "That's interesting. What did you do?",
        "Good for you.", "Well done. What are you going to do now?")
PLAIN = ("Sure. Give me a moment.", "It depends, but here is the short answer.", "Okay. Is there anything else you need?",
         "It usually takes about an hour.", "The answer is about twelve hundred.", "Here is what you need to do. Start with the basics.",
         "Good question. It works in three steps.", "Yes, that's right.", "No problem. I can help with that.",
         "I'm sorry, I can't check that right now.", "That's interesting. Many people ask about it.", "Sorry about that. Here it is again.",
         "Never do that without checking the label first.", "Most people get this wrong, but it's the second one.")
REPLIES = {"sad": SORRY, "angry": SORRY, "disgust": SORRY, "happy": GLAD, "surprise": GLAD + SORRY[-3:-1], "neutral": PLAIN}


def write_dataset(out: Path, copies: int = 3, seed: int = 5) -> dict:
    """train / val jsonl; every 9th message (all its copies) goes to val."""
    rnd = random.Random(seed)
    rows = [json.loads(x) for x in SEED_FILE.read_text(encoding="utf-8").splitlines() if x.strip()]
    before = [""] * 20 + list(SORRY + GLAD + PLAIN)
    split, nth = {"train": [], "val": []}, {}
    for r in rows:
        k = nth[r["emotion"]] = nth.get(r["emotion"], -1) + 1
        for c in range(copies if k % 9 else 1):
            split["val" if k % 9 == 0 else "train"].append(
                {"id": f"seed_{r['emotion']}_{k:03d}_{c}", "emotion": r["emotion"], "user": r["user"], "prev": rnd.choice(before),
                 "response": rnd.choice(REPLIES[r["emotion"]])})
    for name, part in split.items():
        rnd.shuffle(part)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in part), encoding="utf-8")
    return {k: len(v) for k, v in split.items()}


def build(base: Path, out: Path, device: str = "cuda", epochs: float = 4.0) -> dict:
    """Trains, checks on the live-style messages and writes the pack. Returns the check's scores."""
    from qwen_avatar import train_emotion_predictor as T
    work = Path(tempfile.mkdtemp(prefix="emo_starter_"))
    argv = sys.argv
    try:
        print(f"[starter] {write_dataset(work)}", flush=True)
        sys.argv = ["train_emotion_predictor", "--data", str(work), "--base", str(base), "--base_name", BASE, "--out", str(work / "run"),
                    "--epochs", str(epochs), "--batch", "16", "--user_drop", "0", "--prev_drop", "0", "--max_len", "160", "--eval_every", "100",
                    "--ckpt_every", "100000", "--resume", "never", "--device", device, "--min_conf_floor", "0.5", "--challenge", str(CHECK_FILE)]
        T.main()
        m = json.loads((work / "run" / "metrics.json").read_text())["metrics"]["challenge/first"]
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        shutil.copyfile(work / "run" / "export" / "emotion_predictor.pt", tmp)
        os.replace(tmp, out)
        return {"accuracy": round(m["accuracy"], 3), **{k: v["recall"] for k, v in m["per_class"].items()}}
    finally:
        sys.argv = argv
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="", help="local copy of the base model (default: download it)")
    ap.add_argument("--device", default="cuda", help="cuda (falls back to the CPU, ~4 min) | cpu")
    a = ap.parse_args()
    base = a.base
    if not base:
        from huggingface_hub import snapshot_download
        base = snapshot_download(BASE, allow_patterns=list(FILES))
    print("STARTER " + json.dumps({"file": a.out, "check": build(Path(base), Path(a.out), a.device)}), flush=True)


if __name__ == "__main__":
    main()
