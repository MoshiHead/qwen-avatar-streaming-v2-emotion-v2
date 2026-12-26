"""Starter emotion predictor: a small, quick training (notebook 04 does it by itself, no notebook 07 / 08 needed).

Why it is trained (2026-12-26). The first starter was the public classifier as it is. Live it missed angry, surprise and disgust:
it knows single sentences only, so Aiden's polite reply decided ("My landlord kept my deposit." alone = angry 0.68, together with
"I'm sorry to hear that." = sad 0.94), and it splits "I won the lottery!" between happy and surprise. No threshold repairs that.

The face shows AIDEN's intended emotion (rules in emotion_text.py):
  1 Aiden's words are clearly emotional -> that emotion;           2 polite but vague -> the user's message says what it is about;
  3 the user is rude to Aiden, Aiden stays calm -> neutral;        4 calm, purely practical help -> neutral.
emotion_seed.jsonl holds hand-written user messages for rule 2, emotion_seed_replies.json the replies and messages for 1, 3 and 4.
The same user message appears with a vague reply (emotion) and with a practical one (neutral), so both texts have to be read.
Check (never trained on): emotion_challenge_live.jsonl (polite replies) and emotion_challenge_rules.jsonl (rules 1, 3, 4).

    python -m qwen_avatar.emotion_starter --out weights/emotion/emotion_predictor_starter_v3.pt [--base DIR] [--device cuda]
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
SEED_FILE, REPLY_FILE = HERE / "emotion_seed.jsonl", HERE / "emotion_seed_replies.json"
CHECK_FILE, RULES_FILE = HERE / "emotion_challenge_live.jsonl", HERE / "emotion_challenge_rules.jsonl"

SORRY = ("I'm sorry to hear that.", "I'm sorry to hear that. That must be difficult.", "I'm so sorry.", "That must be really frustrating.",
         "I'm sorry that happened. Would you like to talk about it?", "That sounds unpleasant.", "That's not right. You could report it.",
         "I'm sorry to hear that. You should contact them right away.", "I'm sorry. You can ask them for help with that.",
         "Oh no. Are you okay?", "That's awful. What happened next?", "I'm sorry about that. Try to take care of it soon.")
GLAD = ("Congratulations!", "Wow, well done!", "Wow, that's great. Congratulations!", "Congratulations! That's wonderful news.", "That's great. How did that happen?", "That's incredible news.",
        "That's nice. Tell me more.", "That sounds exciting.", "That's amazing. How do you feel?", "That's interesting. What did you do?",
        "Good for you.", "Well done. What are you going to do now?")
PLAIN = ("Sure. Give me a moment.", "It depends, but here is the short answer.", "Okay. Is there anything else you need?",
         "It usually takes about an hour.", "The answer is about twelve hundred.", "Here is what you need to do. Start with the basics.",
         "Good question. It works in three steps.", "Yes, that's right.", "No problem. I can help with that.",
         "I'm sorry, I can't check that right now.", "That's interesting. Many people ask about it.", "Sorry about that. Here it is again.",
         "Never do that without checking the label first.", "Most people get this wrong, but it's the second one.")
REPLIES = {"sad": SORRY, "angry": SORRY, "disgust": SORRY, "happy": GLAD, "surprise": GLAD + ("Oh no. Are you okay?",), "neutral": PLAIN}


def _read(f: Path) -> list[dict]:
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_dataset(out: Path, copies: int = 3, seed: int = 5) -> dict:
    """train / val jsonl. Every 9th user message (rule 2) and every 9th line of the other lists goes to val only."""
    rnd = random.Random(seed)
    rows, x = _read(SEED_FILE), json.loads(REPLY_FILE.read_text(encoding="utf-8"))
    before = [""] * 20 + list(SORRY + GLAD + PLAIN) + x["calm"]
    split, nth, held = {"train": [], "val": []}, {}, {"train": {e: [] for e in REPLIES}, "val": {e: [] for e in REPLIES}}

    def add(where, kind, emotion, user, response):
        split[where].append({"id": f"seed_{kind}_{where}_{len(split[where]):05d}", "emotion": emotion, "user": user,
                             "prev": rnd.choice(before), "response": response})

    def halves(items):
        return {"train": [v for i, v in enumerate(items) if i % 9], "val": [v for i, v in enumerate(items) if i % 9 == 0]}

    for r in rows:                                                      # rule 2 (and plain questions)
        k = nth[r["emotion"]] = nth.get(r["emotion"], -1) + 1
        where = "train" if k % 9 else "val"
        held[where][r["emotion"]].append(r["user"])
        for _ in range(copies if k % 9 else 1):
            add(where, "vague", r["emotion"], r["user"], rnd.choice(REPLIES[r["emotion"]]))
        extra = {"sad": x["gentle"], "surprise": x["amazed"]}.get(r["emotion"])
        for _ in range(0 if extra is None else 2 if k % 9 else 1):
            add(where, "vague", r["emotion"], r["user"], rnd.choice(extra))
    rude, calm = halves(x["rude_users"]), halves(x["calm"])
    cheer, cheer_users = halves(x["encourage"]), halves(x["encourage_users"])
    asks = halves(x["expressive_users"])
    for where in split:
        for e, users in held[where].items():                            # rule 4: the same messages, practical reply
            for i, u in enumerate(users if e != "neutral" else []):
                if e in ("happy", "surprise") and i % 2:
                    continue
                add(where, "practical", "neutral", u, rnd.choice(x["practical"][e] + x["practical_any"]))
        for u in rude[where]:                                           # rule 3
            for a in rnd.sample(calm[where], min(len(calm[where]), copies if where == "train" else 1)):
                add(where, "rude", "neutral", u, a)
        n = 3 if where == "train" else 1
        for u in cheer_users[where]:                                    # the same messages with sympathy or plain help: not happy
            for a in rnd.sample(SORRY[:3] + tuple(x["gentle"]), n + 1):
                add(where, "vague", "sad", u, a)
            add(where, "practical", "neutral", u, rnd.choice(x["practical"]["sad"] + x["practical_any"]))
        for u in asks[where]:                                           # the same plain questions with a plain answer
            for a in rnd.sample(PLAIN, n):
                add(where, "plain", "neutral", u, a)
        plain_users = held[where]["neutral"] + halves(x["small_talk"])[where]
        for a in halves(x["facts"])[where]:                             # plain answers are most of a real conversation
            for u in rnd.sample(plain_users, 6 if where == "train" else 2):
                add(where, "plain", "neutral", u, a)
        for u in halves(x["small_talk"])[where]:
            for a in rnd.sample(PLAIN + tuple(halves(x["facts"])[where]), n):
                add(where, "plain", "neutral", u, a)
        for u in halves(x["thanks_users"])[where]:
            for a in rnd.sample(x["thanks"], n):
                add(where, "vague", "happy", u, a)
        for a in cheer[where]:                                          # rule 1: cheerful although the user is not
            for u in rnd.sample(cheer_users[where], min(len(cheer_users[where]), 4)) + rnd.sample(held[where]["sad"], 2 if where == "train" else 1):
                add(where, "encourage", "happy", u, a)
        for e, replies in x["expressive"].items():                      # rule 1: Aiden's own emotion, plain user
            for a in halves(replies)[where]:
                n = 4 if where == "train" else 1
                for u in rnd.sample(asks[where], min(n, len(asks[where]))) + rnd.sample(plain_users, n):
                    add(where, "expressive", e, u, a)
    for name, part in split.items():
        rnd.shuffle(part)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(v) + "\n" for v in part), encoding="utf-8")
    return {k: len(v) for k, v in split.items()}


def check(pack: Path, device: str = "cpu") -> dict:
    """Share of right faces, decided like the live service (last clause): per emotion on the live-style set, per rule on the rules set."""
    from qwen_avatar.emotion_predictor import EmotionPredictor
    from qwen_avatar.emotion_text import EmotionDecider, clause_prefixes
    p, hits = EmotionPredictor(str(pack), device), {}
    for f, key in ((CHECK_FILE, "emotion"), (RULES_FILE, "note")):
        for r in _read(f):
            d = EmotionDecider(**p.decision)
            shown = [d.update(q)["emotion"] for q in p.predict_batch([(c, r["user"], r["prev"]) for c in clause_prefixes(r["response"])])]
            hits.setdefault(("rule_" if key == "note" else "") + r[key], []).append(shown[-1] == r["emotion"])
    return {k: round(sum(v) / len(v), 3) for k, v in hits.items()}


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
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        shutil.copyfile(work / "run" / "export" / "emotion_predictor.pt", tmp)
        os.replace(tmp, out)
        return check(out, device)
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
