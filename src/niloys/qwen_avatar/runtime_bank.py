"""Motions the LIVE engine really shows between the words: closed lips, the resting pose, emotion changes (for the renderer's bank).

Why (2026-12-26). The renderer was distilled on clips that are speech from start to end and on neutral <-> emotion crossfades. The live
engine shows more: lips closed by lip_rest, the held resting pose, and fades between any two emotions. On those the small renderer
guessed: soft, pale lips after a sentence (the full renderer draws the same poses sharply) and faces that snapped to the new emotion
(up to 45 % of the whole change in one frame). So this module plays dataset clips with pauses and emotion changes through the
unchanged AudioMotionEngine and keeps the windows the bank never had.
"""
from __future__ import annotations

import contextlib
import io
import random
import time
from pathlib import Path

import numpy as np
import torch

EMOS = ("neutral", "happy", "sad", "angry", "surprise", "disgust")
WHERE = ("pause", "onset", "speech")          # the emotion changes in the silence, with the next first word, inside a sentence


def plan(n: int, seed: int = 0):
    """n sessions (from, to, where): every ordered pair of emotions with every kind of change, evenly."""
    combos = [(a, b, w) for a in range(6) for b in range(6) if a != b for w in WHERE]
    rng, out = random.Random(seed), []
    while len(out) < n:
        rng.shuffle(combos)
        out += combos
    return out[:n]


def windows(shown_speech, switch_frame, n_frames, fade: int = 18):
    """shown_speech [n_steps] bool (80 ms steps, aligned to the shown motion) -> [(kind, a, b)] frame windows.
    rest: from 6 frames before the end of a sentence to 1.8 s after it, and the lips opening again before the next one."""
    s = np.repeat(np.asarray(shown_speech, bool), 2)
    out = []
    for i in range(1, len(s)):
        if s[i - 1] and not s[i]:
            j = i
            while j < len(s) and not s[j]:
                j += 1
            out.append(("rest", i - 6, min(i + 45, j)))
            if j < len(s):
                out.append(("rest", max(j - 10, i), j + 8))
    if switch_frame is not None:
        out.append(("switch", switch_frame - 4, switch_frame + fade + 10))
    out = [(k, max(0, a), min(n_frames, b)) for k, a, b in out]
    return [(k, a, b) for k, a, b in out if b - a >= 12]


@torch.no_grad()
def runtime_sequences(base, pack, renderer, mimi, data, clips, device, n_sessions: int, seed: int = 0, log=print, engine=None):
    """-> [(kind "rest" | "switch", motion [n,32] raw, emotion id, held-out?, name)]"""
    from qwen_avatar.timeline import STEP
    if engine is None:
        from qwen_avatar.engine import AudioMotionEngine
        engine = AudioMotionEngine(str(base), str(renderer), str(mimi), device=str(device), emotion_pack=str(pack), emotion="neutral",
                                   idle_hold_s=1.0, close_lips=True, warm_emotions=True, warmup=torch.device(device).type == "cuda")
    if engine.lips is None:
        raise SystemExit("[runtime_bank] the engine closes no lips (lip_rest.json missing or fitted on another avatar)")
    rng, data, t0, out = random.Random(seed), Path(data), time.time(), []
    pools = {v: [c["name"] for c in clips if bool(c["val"]) == v] for v in (False, True)}
    pools[True] = pools[True] or pools[False]

    def speech(val, steps):
        for _ in range(20):
            x = np.load(data / f"{rng.choice(pools[val])}.audio.npy", mmap_mode="r")
            if len(x) >= 20 * STEP:
                break
        k = min(steps, len(x) // STEP)
        a = rng.randrange(0, len(x) // STEP - k + 1) * STEP
        return (np.asarray(x[a:a + k * STEP], np.float32) / 32768.0).reshape(k, STEP)

    for i, (ea, eb, where) in enumerate(plan(n_sessions, seed)):
        val = i % 8 == 7
        pause = rng.randint(16, 40)                                       # 1.3 .. 3.2 s
        A, B = speech(val, rng.randint(30, 55)), speech(val, rng.randint(30, 45))
        pcm = np.concatenate([A, np.zeros((pause, STEP), np.float32), B, np.zeros((28 + engine.L, STEP), np.float32)])
        n_sil = len(A) + pause
        at = {"pause": len(A) + rng.randint(4, pause - 1), "onset": n_sil, "speech": n_sil + rng.randint(5, len(B) - 5)}[where]
        engine.reset()
        engine.set_emotion(EMOS[ea], blend=False)
        M = []
        with contextlib.redirect_stdout(io.StringIO()):                   # the engine reports every emotion change
            for t, x in enumerate(pcm):
                if t == at:
                    engine.set_emotion(EMOS[eb], blend=True)
                M.append(engine.step(x).float().cpu().reshape(2, 32).clone())
        M = torch.cat(M)
        loud = np.sqrt((pcm.astype(np.float64) ** 2).mean(1)) >= engine.IDLE_RMS
        spoken = np.zeros(len(pcm), bool)                                 # silence inside a sentence is not a pause
        spoken[:len(A)] = True
        spoken[n_sil:n_sil + len(B)] = True
        spoken &= np.convolve(loud, np.ones(9), "same") > 0
        shown = np.concatenate([np.zeros(engine.L, bool), spoken])[:len(pcm)]        # the motion is `L` steps behind the audio
        for kind, a, b in windows(shown, 2 * at, len(M), engine.FADE_FRAMES):
            out.append((kind, M[a:b].clone(), eb if a >= 2 * at - 4 else ea, val, f"live_{i}_{EMOS[ea]}_{EMOS[eb]}_{where}"))
    n = {k: sum(len(m) for kk, m, *_ in out if kk == k) for k in ("rest", "switch")}
    log(f"live motions: {n_sessions} sessions (all 30 emotion changes x {', '.join(WHERE)}) through the real engine in "
        f"{time.time() - t0:.0f} s: rest / closed lips {n['rest']} frames, emotion changes {n['switch']} frames")
    return out
