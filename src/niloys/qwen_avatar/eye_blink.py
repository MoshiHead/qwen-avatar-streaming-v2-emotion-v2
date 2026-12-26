"""Blinks that close the eyes of EVERY emotion, and a lower limit for squinting (renderer distillation + live engine).

Why (2026-12-26, live recordings of all six emotions). The renderer was taught its blinks with the "delta" composite: the eyelid
movement of the NEUTRAL face added to the current eyes. Surprise eyes are wider, so the lids stopped half way: in 0 of 12 blinks the
eyes closed and a see-through lid lay over the iris. Disgust squints so far (55 % of the neutral eye, no light reflection left) that
its eyes look blurred, although they are drawn like the full renderer draws them.

The avatar's motion latent says how open the eyes are; a linear read-out explains 95 % of the visible eye on all six emotions:

    openness(m) = w.m + b            neutral ~3.6, surprise ~5.6, angry / disgust ~2.2, closed <= 0.3
    d                                the way the face itself moves when the eyes close; the lip gap read-out (lip_rest) stays the same
    shut(m, s)  = m - s * (openness(m) - target) * d            s = 0 .. 1: always reaches closed eyes, however wide they were

Only the EYE AREA of shut(m) is used (Teacher: eye ellipses on the renderer's deformation maps), so mouth and cheeks do not move.
The student renderer learns this through its blink phase: its motion input stays bit-identical, i.e. lip sync cannot change.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

FILE = Path(__file__).with_name("eye_blink.json")
CLOSED_AT = 0.6           # a phase of the blink loop below this share of its open level is the inside of a real blink
OPEN_AT = 0.95            # the blink reaches out to the first phase above this share
SOFT = 0.35               # squinting below the floor keeps 35 % of its depth, so disgust still squints more than sad


class EyeBlink:
    def __init__(self, spec: dict, device="cpu"):
        t = lambda k: torch.tensor(spec[k], dtype=torch.float32, device=device)          # noqa: E731
        self.w, self.d, self.b = t("w"), t("d"), float(spec["b"])
        self.target, self.floor = float(spec["target"]), float(spec["floor"])

    @classmethod
    def load(cls, path=FILE, device="cpu"):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), device)

    def openness(self, m: torch.Tensor) -> torch.Tensor:
        return m.float() @ self.w + self.b

    def lift(self, o: torch.Tensor) -> torch.Tensor:
        """How much a squint is opened. Eyes that are really closing (openness towards 0) are left alone."""
        k = ((o - 0.3) / 0.9).clamp(0, 1)
        return (1.0 - SOFT) * (self.floor - o).clamp_min(0.0) * k * k * (3.0 - 2.0 * k)

    def eyes(self, m: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """m [B,32] raw, s [B] = how far the blink is (0 open .. 1 shut) -> the motion whose EYE AREA is to be shown."""
        o = self.openness(m)
        o1 = o + self.lift(o)
        o2 = o1 - s.to(o1) * (o1 - self.target).clamp_min(0.0)
        return m.float() + (o2 - o)[:, None] * self.d


def loop_blinks(blink_motion: torch.Tensor, eye: EyeBlink) -> dict:
    """The blinks inside the avatar's blink loop (blink_motion.pt, 367 frames: three blinks + small gaze shifts).
    -> amount [n] (0 open .. 1 shut, with the loop's own fast closing / slow opening), gaze [n] (the phase whose gaze is shown: during
    a blink the one before it, after the shut frame the one behind it), closed (the shut frame of every blink)."""
    o = eye.openness(blink_motion.cpu().float().to(eye.w.device)).cpu().numpy()
    n, top = len(o), float(np.median(o))
    amount, gaze, closed = np.zeros(n, np.float32), np.arange(n), []
    inside, i = o < CLOSED_AT * top, 0
    while i < n:
        if not inside[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and inside[j + 1]:
            j += 1
        c, a, b = i + int(o[i:j + 1].argmin()), i, j
        while a - 1 >= 0 and o[a - 1] < OPEN_AT * top:
            a -= 1
        while b + 1 < n and o[b + 1] < OPEN_AT * top:
            b += 1
        amount[a:b + 1] = np.clip((top - o[a:b + 1]) / (top - o[c]), 0.0, 1.0)
        gaze[a:c + 1], gaze[c + 1:b + 1] = max(a - 1, 0), min(b + 1, n - 1)
        closed.append(c)
        i = b + 1
    return {"amount": torch.from_numpy(amount), "gaze": torch.from_numpy(gaze), "closed": closed}


class BlinkOrder:
    """Phases for the live stream. The loop alone repeats the same three pauses (3, 4 and 7 s) every 14.7 s. All shut frames look the
    same, so while the eyes are shut the stream may go on behind ANY blink of the loop: the pauses come in random order and no jump
    can be seen."""

    def __init__(self, length: int, closed, seed: int = 0):
        self.n, self.closed, self.rng, self.pos = int(length), [int(c) for c in closed], random.Random(seed), 0

    def reset(self) -> None:
        self.pos = 0

    def next(self, k: int) -> list:
        out = []
        for _ in range(k):
            out.append(self.pos)
            if len(self.closed) > 1 and self.pos in self.closed:
                self.pos = self.rng.choice(self.closed)
            self.pos = (self.pos + 1) % self.n
        return out


def fit(m, visible, emo, lip_w, target: float = 0.0, floor: float = 2.5, ridge: float = 0.1) -> dict:
    """m [N,32] raw motion of full-renderer frames, visible [N] visible eye (% of the eye box, eye_open.visible_eye), emo [N] ids,
    lip_w [32] the lip gap read-out: d is the smallest natural movement that changes the openness by 1 and the lip gap by 0."""
    m, y, emo, lw = np.asarray(m, np.float64), np.asarray(visible, np.float64), np.asarray(emo), np.asarray(lip_w, np.float64)
    mu, var = m.mean(0), np.diag(np.cov(m.T))
    B = m - mu
    w = np.linalg.solve(B.T @ B / len(B) + ridge * np.diag(var), B.T @ (y - y.mean()) / len(B))
    C = np.cov((m - np.stack([m[emo == e].mean(0) for e in emo])).T)
    W = np.stack([w, lw], 1)
    d = C @ W @ np.linalg.inv(W.T @ C @ W) @ np.array([1.0, 0.0])
    return {"w": w.tolist(), "b": float(y.mean() - w @ mu), "d": d.tolist(), "target": target, "floor": floor, "frames": len(m)}
