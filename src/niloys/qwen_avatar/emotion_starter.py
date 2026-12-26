"""Starter emotion predictor: a small, quick training (notebook 04 does it by itself, no notebook 07 / 08 needed).

Why it is trained (2026-12-26). The first starter was the public classifier as it is. Live it missed angry, surprise and disgust:
it knows single sentences only, so Aiden's polite reply decided ("My landlord kept my deposit." alone = angry 0.68, together with
"I'm sorry to hear that." = sad 0.94), and it splits "I won the lottery!" between happy and surprise. No threshold repairs that.

The face shows AIDEN's intended emotion (rules in emotion_text.py):
  1 Aiden's words are clearly emotional -> that emotion;           2 polite but vague -> the user's message says what it is about;
  3 the user is rude to Aiden, Aiden stays calm -> neutral;        4 calm, purely practical help -> neutral.
emotion_seed.jsonl holds hand-written user messages for rule 2, emotion_seed_replies.json the replies and messages for 1, 3 and 4.
The same user message appears with a vague reply (emotion) and with a practical one (neutral), so both texts have to be read.
Replies that change their mood halfway get the label of the newest sentence (rows with "whole").
Aiden's previous reply is not an input (emotion_text.model_inputs): an old mood cannot leak into the next reply.
Check (never trained on): emotion_challenge_live.jsonl (polite replies), emotion_challenge_rules.jsonl (rules 1, 3, 4) and
emotion_conversations.jsonl (three real live conversations and 17 multi-turn ones, judged clause by clause) and
emotion_challenge_cutoff.jsonl (unfinished speech: no false emotion, but a clear event still counts).

    python -m qwen_avatar.emotion_starter --out weights/emotion/emotion_predictor_starter_v6.pt [--base DIR] [--device cuda]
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
TALKS_FILE = HERE / "emotion_conversations.jsonl"
CUTOFF_FILE = HERE / "emotion_challenge_cutoff.jsonl"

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
    split, nth, held = {"train": [], "val": []}, {}, {"train": {e: [] for e in REPLIES}, "val": {e: [] for e in REPLIES}}

    def add(where, kind, emotion, user, response, whole=False, own=False):
        """own: only Aiden's words carry the feeling, so a bare opening word ("Oh,", "Yes!") must not get the label."""
        split[where].append({"id": f"seed_{kind}_{where}_{len(split[where]):05d}", "emotion": emotion, "user": user,
                             "prev": "", "response": response, **({"whole": True} if whole else {}), **({"own": True} if own else {})})

    def halves(items):
        return {"train": [v for i, v in enumerate(items) if i % 9], "val": [v for i, v in enumerate(items) if i % 9 == 0]}

    for r in rows:                                                      # rule 2 (and plain questions)
        k = nth[r["emotion"]] = nth.get(r["emotion"], -1) + 1
        where = "train" if k % 9 else "val"
        held[where][r["emotion"]].append(r["user"])
        for _ in range(copies if k % 9 else 1):
            add(where, "vague", r["emotion"], r["user"], rnd.choice(REPLIES[r["emotion"]]))
        if r["emotion"] in x["long"] and k % 9:                         # Aiden's real replies are two or three sentences long
            add(where, "vague", r["emotion"], r["user"], rnd.choice(x["long"][r["emotion"]]))
        extra = {"sad": x["gentle"], "surprise": x["amazed"]}.get(r["emotion"])
        for _ in range(0 if extra is None else 2 if k % 9 else 1):
            add(where, "vague", r["emotion"], r["user"], rnd.choice(extra))
    rude, calm, calm_long = halves(x["rude_users"]), halves(x["calm"]), halves(x["calm_long"])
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
            for a in rnd.sample(calm_long[where], min(len(calm_long[where]), 4 if where == "train" else 1)):
                add(where, "rude", "neutral", u, a)
        for u in halves(x["bye_users"])[where]:
            for a in rnd.sample(x["bye"], 4 if where == "train" else 1):
                add(where, "bye", "neutral", u, a)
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
                add(where, "encourage", "happy", u, a, own=True)
        for e, replies in x["expressive"].items():                      # rule 1: Aiden's own emotion, plain user
            for a in halves(replies)[where]:
                n = 4 if where == "train" else 1
                for u in rnd.sample(asks[where], min(n, len(asks[where]))) + rnd.sample(plain_users, n):
                    add(where, "expressive", e, u, a, own=True)
        # ---- the mood changes inside the reply: the newest sentence decides
        train = where == "train"
        part = {k: halves(v)[where] for k, v in x.items() if isinstance(v, list)}
        opens = part["openings"] + part["calm"] + part["calm_long"] + part["facts"]
        users = part["rude_users"] + plain_users + part["cutoff_users"]
        for e, pieces in x["turns"].items():
            new = halves(pieces)[where] + (halves(x["expressive"][e])[where] if e != "sad" else [])
            for a in new:
                for _ in range((14 if e == "sad" else 5) if train else 1):
                    add(where, "turn", e, rnd.choice(users), f"{rnd.choice(opens)} {a}", whole=True)
        for _ in range(260 if train else 12):                           # the same openings, and it stays calm
            add(where, "turn", "neutral", rnd.choice(users), f"{rnd.choice(opens)} {rnd.choice(part['calm'] + part['calm_long'])}", whole=True)
        for setup, punch in part["jokes"]:
            for _ in range(6 if train else 1):
                start = rnd.choice(["", rnd.choice(opens) + " "]) + rnd.choice(part["joke_intros"])
                for text in (start, f"{start} {setup}", f"{start} {setup} {punch}", f"{start} {setup} {punch} {rnd.choice(part['thanks'][-3:] + ['I hope you liked it!'])}"):
                    add(where, "joke", "happy", rnd.choice(part["joke_users"]), text, whole=True)
        for a in part["openings"]:                                      # a calm opening alone is calm, also before a joke
            for u in rnd.sample(plain_users, 3 if train else 1) + rnd.sample(part["rude_users"], 2 if train else 1) + rnd.sample(part["joke_users"], 3 if train else 1):
                add(where, "plain", "neutral", u, a)
        for u, a in part["loaded"]:                                     # feeling words in a plain answer, mild compliments: calm
            for _ in range(3 if train else 1):
                add(where, "plain", "neutral", u, a)
            if train:
                add(where, "plain", "neutral", u, f"{rnd.choice(part['openings'][:4] + ['Sure.', 'Okay.', 'Good question.'])} {a}", whole=True)
        for u in part["request_users"]:
            for a in rnd.sample(part["request_replies"], 5 if train else 1):
                add(where, "plain", "neutral", u, a)
        for e in ("sad", "angry", "disgust"):                           # a tip or question after sympathy: the feeling stays
            for u in held[where][e]:
                for _ in range(2 if train else 1):
                    tips = rnd.sample(part["tips_after"] + part["practical_any"], 2) if train else part["tips_after"][:1]
                    start = rnd.choice(list(SORRY) + x["long"][e] + (part["gentle"] if e == "sad" else []))
                    add(where, "tip", e, u, " ".join([start] + tips[:rnd.choice([1, 2])]), whole=True)
        for a in part["encourage"]:                                     # sympathy first, then real encouragement
            for _ in range(4 if train else 1):
                add(where, "turn", "happy", rnd.choice(part["encourage_users"]), f"{rnd.choice(SORRY[:3])} But {a[0].lower() + a[1:] if not a.startswith('I') else a}", whole=True)
        # ---- unfinished speech: words without an event say nothing yet, whatever they are -> only Aiden's own words count
        open_users = part["cutoff_users"] + [" ".join(u.split()[:rnd.randint(2, max(2, len(u.split()) // 2))]).rstrip(",.?!")
                                             for u in plain_users + part["request_users"] if len(u.split()) > 4]
        waiting = part["listening"] + part["cutoff_replies"]
        tail = lambda u: u if u[-1] in ".!?" else u.rstrip(",") + rnd.choice(["", "", "...", "...", ",", " -", "."])                                  # noqa: E731
        lead = lambda a: a if a.startswith("I'") or a.startswith("I ") else a[0].lower() + a[1:]                                         # noqa: E731
        for u in open_users:
            for a in rnd.sample(waiting, 2 if train else 1):
                add(where, "cutoff", "neutral", tail(u), a)
            for a in rnd.sample(waiting, 1):
                add(where, "cutoff", "neutral", tail(u), f"{rnd.choice(part['openers'][:4] if train else part['openers'])} {lead(a)}")
            if train or rnd.random() < 0.2:                             # Aiden guesses the topic, right or wrong: still calm
                a = rnd.choice(part["guess_replies"]).format(rnd.choice(part["guess_topics"]))
                add(where, "cutoff", "neutral", tail(u), a if rnd.random() < 0.4 else f"{rnd.choice(['Oh,', 'Ah,'])} {lead(a)}")
        for u in part["blame_users"]:                                   # rule 3 again: blamed for a mistake, Aiden says sorry
            for a in rnd.sample(part["blame_replies"], min(len(part["blame_replies"]), 4 if train else 1)):
                add(where, "rude", "neutral", u, a)
        for e in ("sad", "angry", "disgust"):                           # an offer to listen does not end the sympathy
            for u in held[where][e] if e == "sad" else held[where][e][::3]:
                for _ in range(2 if train else 1):
                    add(where, "vague", e, u, f"{rnd.choice(SORRY[:3] + tuple(part['gentle'] if e == 'sad' else ()))} {rnd.choice(part['talk_to_me'])}", whole=rnd.random() < 0.5)
        for u in held[where]["disgust"]:
            add(where, "practical", "neutral", u, rnd.choice(x["practical"]["disgust"]))
        for e, users_ in x["cutoff_events"].items():                    # cut off too, but the event is already clear: the feeling stays
            for u in halves(users_)[where]:
                for _ in range(5 if train else 1):
                    a = rnd.choice((GLAD if e in ("happy", "surprise") else SORRY) + tuple(x["long"].get(e, ())))
                    add(where, "event", e, tail(u), a if rnd.random() < 0.6 else f"{rnd.choice(['Oh,', 'Oh,', 'Hey,', 'Ah,'])} {lead(a)}")
        # ---- a bare opening word: only the user's message can say something
        for w in part["openers"]:
            for pool in (part["rude_users"], plain_users, open_users, part["request_users"]):
                for u in rnd.sample(pool, min(len(pool), 8 if train else 1)):
                    add(where, "opener", "neutral", u, w, whole=True)
            for e in ("sad", "angry", "happy", "surprise", "disgust") if w in ("Oh,", "Ah,", "Hey,", "Oh, hey,", "Oh, well,") else ():
                for u in rnd.sample(held[where][e], min(len(held[where][e]), 6 if train else 1)):
                    add(where, "opener", e, u, "Oh no," if e in ("sad", "angry", "disgust") and rnd.random() < 0.3 else w, whole=True)
        for w in part["bright_openers"]:                                # "Sure!", "Yes!": the exclamation mark alone is no feeling
            for pool in (plain_users, plain_users, part["request_users"], open_users, part["rude_users"]):
                for u in rnd.sample(pool, min(len(pool), 5 if train else 1)):
                    add(where, "opener", "neutral", u, w, whole=True)
            for u in rnd.sample(plain_users, min(len(plain_users), 4 if train else 1)):
                add(where, "opener", "neutral", u, f"{w} {rnd.choice(part['facts'] + part['request_replies'])}")
            for u in rnd.sample(open_users, 4 if train else 1):
                add(where, "opener", "neutral", tail(u), f"{w} {rnd.choice(waiting)}")
            for e in ("happy", "surprise", "sad", "angry", "disgust") if w in ("Oh!", "Ah!", "Yes!") else ():
                for u in rnd.sample(held[where][e], min(len(held[where][e]), 5 if train else 1)):
                    add(where, "opener", e, u, "Oh no!" if e in ("sad", "angry", "disgust") else w, whole=True)
        for u in part["rude_users"] + plain_users:                      # and calm answers that start with one
            for a in rnd.sample((part["calm"] + part["calm_long"]) if u in part["rude_users"] else part["facts"] + list(PLAIN), 1):
                add(where, "opener", "neutral", u, f"{rnd.choice(['Oh,', 'Oh,', 'Ah,', 'Hey,', 'Well,'])} {lead(a)}")
    for name, part in split.items():
        rnd.shuffle(part)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(v) + "\n" for v in part), encoding="utf-8")
    return {k: len(v) for k, v in split.items()}


def check(pack: Path, device: str = "cpu", verbose: bool = False) -> dict:
    """Share of right faces, decided like the live service: per emotion on the live-style set and per rule on the rules set (last
    clause), and the share of conversation replies in which EVERY clause showed a fitting face (chat_live = the user's own test)."""
    from qwen_avatar.emotion_predictor import EmotionPredictor
    from qwen_avatar.emotion_text import EmotionDecider, clause_prefixes, is_code_phrase
    p, hits = EmotionPredictor(str(pack), device), {}
    for f, key in ((CHECK_FILE, "emotion"), (RULES_FILE, "note")):
        for r in _read(f):
            d = EmotionDecider(**p.decision)
            shown = [d.update(q)["emotion"] for q in p.predict_batch([(c, r["user"], r["prev"]) for c in clause_prefixes(r["response"])])]
            hits.setdefault(("rule_" if key == "note" else "") + r[key], []).append(shown[-1] == r["emotion"])
    for r in _read(CUTOFF_FILE):                                        # unfinished speech: EVERY clause counts
        d, pre = EmotionDecider(**p.decision), clause_prefixes(r["response"])
        shown = [d.update(q)["emotion"] for q in p.predict_batch([(c, r["user"], "") for c in pre])]
        good = shown[-1] in r["ok"] and all(s in r["ok"] or s == "neutral" for s in shown)
        hits.setdefault("unfinished", []).append(good)
        if verbose and not good:
            print(f"   unfinished ({r['kind']}): shown {shown}, fits {r['ok']} | {r['user']} | {r['response']}")
    for r in _read(TALKS_FILE):
        d, reply, shown = EmotionDecider(**p.decision), "", []
        for c in r["clauses"]:
            if not is_code_phrase(c["text"]):
                reply = (reply + " " + c["text"]).strip()
                shown.append((d.update(p.predict(reply, r["user"]))["emotion"], c["ok"]))
        good = all(s in ok for s, ok in shown)
        hits.setdefault("chat_live" if r["set"] == "live" else "chat_multi_turn", []).append(good)
        if verbose and not good:
            print(f"   {r['conv']} {r['turn']}: shown {[s for s, _ in shown]}, fits {[ok for _, ok in shown]} | {r['user']} | {reply}")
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
        result = check(out, device)
        out.with_suffix(".check.json").write_text(json.dumps(result))
        return result
    finally:
        sys.argv = argv
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    ap.add_argument("--check", default="", metavar="PACK", help="only test an existing predictor pack and list its wrong replies")
    ap.add_argument("--base", default="", help="local copy of the base model (default: download it)")
    ap.add_argument("--device", default="cuda", help="cuda (falls back to the CPU, ~4 min) | cpu")
    a = ap.parse_args()
    if a.check:
        print("CHECK " + json.dumps(check(Path(a.check), a.device, verbose=True)), flush=True)
        return
    if not a.out:
        ap.error("--out is required (or --check PACK)")
    base = a.base
    if not base:
        from huggingface_hub import snapshot_download
        base = snapshot_download(BASE, allow_patterns=list(FILES))
    print("STARTER " + json.dumps({"file": a.out, "check": build(Path(base), Path(a.out), a.device)}), flush=True)


if __name__ == "__main__":
    main()
