"""Distilled single-identity renderer: 32-D motion -> 512x512 frame.

Design is driven by measurement, not guesswork:
  * 90% of temporal variance lives in 3.8% of pixels -- the frame is nearly
    static, so synthesising 262144 pixels per frame is wasted work.
  * A constant base frame alone already scores 37.2 dB.
  * A PERFECT residual at 256x256 scores 50.7 dB; at 128x128, 45.4 dB.
  * Identity is fixed, so the reference features and the renderer's 6-scale
    cross-attention (27% of its cost) collapse into constants and disappear.

So this predicts a RESIDUAL on a constant base frame instead of running a
full-resolution synthesis network (67% of renderer cost). The class default is a
256-px residual; the SHIPPED renderer_narrow.pt uses res 512, widths ..., 16, 8.

Detail branch (cfg.detail_widths, 2026-12-26). The numbers above hold for the
NEUTRAL face, which hardly moves. Emotions move the eyelids, irises, cheeks and
the jaw line away from the base photo, so its fine texture has to be removed
there and drawn again elsewhere. The shipped network has 8.4 M of its 10.4 M
weights at 8x8 and only ~24 k convolution weights from 128 px up (8 channels at
512). The branch adds wide blocks from the 32-px features up to 512 and its own
zero-initialised RGB output: at the start the frames are bit-identical.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RendererConfig:
    motion_dim: int = 32
    res: int = 256          # residual synthesis resolution
    out_res: int = 512
    base_ch: int = 256
    start: int = 8
    widths: tuple = (256, 256, 128, 64, 32, 16)   # 8,16,32,64,128,256
    blink_len: int = 0      # >0 conditions the decoder on blink phase
    detail_widths: tuple = ()   # e.g. (128, 96, 64, 24) = 64, 128, 256, 512 px; () = no detail branch
    detail_from: int = 32       # resolution of the main-branch features the detail branch starts from


class UpBlock(nn.Module):
    def __init__(self, cin, cout, style_dim):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm = nn.GroupNorm(min(8, cout), cout)
        self.act = nn.SiLU()
        # FiLM modulation from the motion code: cheap conditioning at every scale
        self.mod = nn.Linear(style_dim, cout * 2)

    def forward(self, x, s, up=True):
        if up:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.norm(self.conv(x))
        g, b = self.mod(s).chunk(2, dim=-1)
        x = x * (1 + g[:, :, None, None]) + b[:, :, None, None]
        return self.act(x)


class DistilledRenderer(nn.Module):
    def __init__(self, cfg: RendererConfig):
        super().__init__()
        self.cfg = cfg
        C = cfg.widths[0]
        self.style = nn.Sequential(
            nn.Linear(cfg.motion_dim, 512), nn.SiLU(),
            nn.Linear(512, 512), nn.SiLU(),
        )
        # Blink is a fixed 367-frame loop, so a lookup table is the natural
        # parameterisation: exact per-phase capacity, no frequency-encoding
        # approximation, and only blink_len x 512 parameters.
        self.blink_emb = nn.Embedding(cfg.blink_len, 512) if cfg.blink_len > 0 else None
        if self.blink_emb is not None:
            nn.init.zeros_(self.blink_emb.weight)
        self.const = nn.Parameter(torch.randn(1, C, cfg.start, cfg.start) * 0.02)
        self.inject = nn.Linear(512, C * cfg.start * cfg.start)
        blocks, cin = [], C
        for i, cout in enumerate(cfg.widths[1:]):
            blocks.append(UpBlock(cin, cout, 512))
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.to_rgb = nn.Conv2d(cin, 3, 3, padding=1)
        nn.init.zeros_(self.to_rgb.weight); nn.init.zeros_(self.to_rgb.bias)

        self.detail = self.detail_rgb = None
        if cfg.detail_widths:
            k = int(round(math.log2(cfg.detail_from / cfg.start)))          # main blocks up to detail_from
            if cfg.start * 2 ** k != cfg.detail_from or not 1 <= k <= len(self.blocks) or \
                    cfg.detail_from * 2 ** len(cfg.detail_widths) != cfg.out_res:
                raise ValueError(f"detail_widths {cfg.detail_widths} from {cfg.detail_from} px do not end at {cfg.out_res} px")
            self.detail_at, cin, det = k, cfg.widths[k], []
            for cout in cfg.detail_widths:
                det.append(UpBlock(cin, cout, 512))
                cin = cout
            self.detail = nn.ModuleList(det)
            self.detail_rgb = nn.Conv2d(cin, 3, 3, padding=1)
            nn.init.zeros_(self.detail_rgb.weight); nn.init.zeros_(self.detail_rgb.bias)

        self.register_buffer("base_frame", torch.zeros(3, cfg.out_res, cfg.out_res))
        self.register_buffer("motion_mean", torch.zeros(cfg.motion_dim))
        self.register_buffer("motion_std", torch.ones(cfg.motion_dim))

    def set_base(self, base, mean, std):
        self.base_frame.copy_(base)
        self.motion_mean.copy_(mean)
        self.motion_std.copy_(std.clamp_min(1e-5))

    def forward(self, motion, phase=None, return_residual=False):
        """motion [B,32] raw (+ blink phase [B]) -> frame [B,3,512,512] in [0,1]."""
        B = motion.shape[0]
        s = self.style((motion - self.motion_mean) / self.motion_std)
        if self.blink_emb is not None and phase is not None:
            s = s + self.blink_emb(phase)
        x = self.const.expand(B, -1, -1, -1) + \
            self.inject(s).view(B, -1, self.cfg.start, self.cfg.start)
        h = None
        for i, blk in enumerate(self.blocks):
            x = blk(x, s, up=True)
            if self.detail is not None and i + 1 == self.detail_at:
                h = x
        res = self.to_rgb(x)                                     # [B,3,res,res]
        if res.shape[-1] != self.cfg.out_res:
            res = F.interpolate(res, size=(self.cfg.out_res, self.cfg.out_res),
                                mode="bilinear", align_corners=False)
        if h is not None:
            for blk in self.detail:
                h = blk(h, s, up=True)
            res = res + self.detail_rgb(h)
        out = (self.base_frame.unsqueeze(0) + res).clamp(0, 1)
        return (out, res) if return_residual else out

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def build(**kw):
    return DistilledRenderer(RendererConfig(**kw))


def add_detail(D, detail_widths, detail_from: int = 32):
    """A renderer with a new zero-initialised detail branch and all weights of D: draws exactly D's frames until trained."""
    from dataclasses import asdict
    cfg = {**asdict(D.cfg), "detail_widths": tuple(detail_widths), "detail_from": int(detail_from)}
    N = build(**cfg)
    miss, extra = N.load_state_dict(D.state_dict(), strict=False)
    if extra or any(not k.startswith("detail") for k in miss):
        raise ValueError(f"add_detail: weights do not match (missing {miss}, unexpected {extra})")
    return N.to(D.base_frame.device)
