"""Face regions of the renderer distillation: a balanced loss map and a fine-detail check (numpy + cv2, no GPU).

Why (05c V8, 2026-12-26). The masked loss was 99.9 % of the training signal, and its map was made of the NEUTRAL eye outline,
the forehead and the area around the mouth: the eyes held 2.8 % of it, the cheeks, under-eyes, sides of the face and jaw edge
none. The final renderer drew exactly those badly (broken irises, noisy blinks, ragged face edge on happy), and the gate could
not see it: it compared 256-px frames, eyes open only, inside the same map.

    balanced_map   every region has a FIXED share of the loss, whatever its size
    detail_match   correlation of the fine texture (difference to a blurred copy) of two frames inside a region. 1 = the same
                   lashes, iris and skin; the same AMOUNT of wrong texture (old eyes showing through) scores low
"""
from __future__ import annotations

import numpy as np

SHARES = {"eyes": 0.25, "upper": 0.20, "lower": 0.25, "sides": 0.25, "background": 0.05}
# The lips are ~1/5 of "lower" (nose to chin), and lower had the weakest texture match in every emotion (V8 05c run 2: disgust 0.60,
# happy 0.67, surprise 0.72): the lips get their own share.
SHARES_LIPS = {"eyes": 0.27, "upper": 0.17, "lips": 0.18, "lower": 0.13, "sides": 0.20, "background": 0.05}


def silhouette(ref_u8, lm_px, grow: int = 10) -> np.ndarray:
    """bool [H,W]: the head in ref.jpeg (everything that is not the flat background), grown so that its moving edge is inside."""
    import cv2
    h, w = ref_u8.shape[:2]
    f = ref_u8.astype(np.float32)
    band = np.concatenate([f[: h // 32].reshape(-1, 3), f[:, : w // 20].reshape(-1, 3), f[:, -(w // 20):].reshape(-1, 3)])
    fg = (np.abs(f - np.median(band, 0)).max(-1) > 12).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    hull = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.asarray(lm_px, np.int32)), 1)
    n, lab = cv2.connectedComponents(fg)
    out = hull.copy()
    if n > 1:
        ids = np.bincount(lab[(hull > 0) & (lab > 0)], minlength=n)
        if ids.sum():
            comp = (lab == ids.argmax()).astype(np.uint8)
            if comp.mean() < 0.85:                          # a photo with a real background: keep the landmark hull
                cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(out, cs, -1, 1, -1)
    return cv2.dilate(out, np.ones((2 * grow + 1,) * 2, np.uint8)) > 0


def loss_regions(ref_u8, lm) -> dict:
    """ref_u8 [H,W,3], lm [68,2] normalized -> disjoint bool maps [H,W] eyes / upper / lower / sides / background.
    eyes: ellipses that hold the widest eye (surprise), the lids of a blink and the skin below, not only the neutral outline."""
    import cv2
    h, w = ref_u8.shape[:2]
    p = np.asarray(lm, np.float32)[:, :2] * np.array([w, h], np.float32)
    eyes = np.zeros((h, w), np.uint8)
    for a in (slice(36, 42), slice(42, 48)):
        q = p[a]
        c, ew = q.mean(0), float(np.ptp(q[:, 0]))
        cv2.ellipse(eyes, (int(c[0]), int(c[1])), (int(0.80 * ew), int(0.55 * ew)), 0, 0, 360, 1, -1)
    brow = p[17:27]
    eh = max(float(p[36:48, 1].mean() - brow[:, 1].mean()), 8.0)
    up = brow.copy()
    up[:, 1] -= 2.2 * eh
    upper = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(upper, cv2.convexHull(np.concatenate([brow, up, p[27:29]]).astype(np.int32)), 1)
    upper = cv2.dilate(upper, np.ones((13, 13), np.uint8))
    lower = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(lower, cv2.convexHull(np.concatenate([p[4:13], p[31:36], p[48:68]]).astype(np.int32)), 1)
    lower = cv2.dilate(lower, np.ones((7, 7), np.uint8))
    e, u, lo, f = eyes > 0, upper > 0, lower > 0, silhouette(ref_u8, p)
    f = f | e | u | lo
    return {"eyes": e, "upper": u & ~e, "lower": lo & ~e & ~u, "sides": f & ~e & ~u & ~lo, "background": ~f}


def lips_region(shape, lm) -> np.ndarray:
    """bool [H,W]: ellipse around the lips, wide enough for a smile and an open mouth."""
    import cv2
    h, w = shape
    q = np.asarray(lm, np.float32)[48:60, :2] * np.array([w, h], np.float32)
    c, mw = (q.min(0) + q.max(0)) / 2, float(np.ptp(q[:, 0]))
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (int(c[0]), int(c[1] + 0.06 * mw)), (int(0.72 * mw), int(0.42 * mw)), 0, 0, 360, 1, -1)
    return m > 0


def with_lips(regions: dict, lm) -> dict:
    """The disjoint regions of loss_regions with the lips taken out of "lower"."""
    lips = lips_region(regions["lower"].shape, lm) & regions["lower"]
    return {**regions, "lips": lips, "lower": regions["lower"] & ~lips}


def balanced_map(regions: dict, shares: dict = SHARES) -> np.ndarray:
    """float32 [H,W], mean 1: region r holds shares[r] of the sum."""
    m = np.zeros(next(iter(regions.values())).shape, np.float32)
    tot = sum(shares[k] for k, v in regions.items() if v.any())
    for k, v in regions.items():
        if v.any():
            m[v] = shares[k] / tot * m.size / float(v.sum())
    return m


def _fine(f_chw, sigma: float) -> np.ndarray:
    import cv2
    f = np.asarray(f_chw, np.float32)
    g = 0.299 * f[0] + 0.587 * f[1] + 0.114 * f[2]
    return g - cv2.GaussianBlur(g, (0, 0), sigma)


def detail_match(S, T, mask, sigma: float = 2.0) -> float:
    """S, T [N,3,H,W] (512 px), mask bool [H,W] -> mean over frames of the correlation of their fine texture inside the mask."""
    r = []
    for s, t in zip(S, T):
        a, b = _fine(s, sigma)[mask], _fine(t, sigma)[mask]
        a, b = a - a.mean(), b - b.mean()
        d = float(np.sqrt((a * a).sum() * (b * b).sum()))
        r.append(float((a * b).sum()) / d if d > 0 else 0.0)
    return float(np.mean(r)) if r else float("nan")
