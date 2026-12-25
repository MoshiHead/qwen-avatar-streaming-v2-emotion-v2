"""CPU checks of the sharper final renderer (05c B2, 2026-12-26): detail branch, balanced loss map, 512-px detail check, gate.

    python tools/dev/test_renderer_detail_cpu.py
"""
import sys
import types
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
from qwen_avatar import renderer_gate as RG, renderer_regions as RR   # noqa: E402
from qwen_avatar.renderer_videos import detail_on_clip                # noqa: E402
from student.renderer import RendererConfig, add_detail, build        # noqa: E402

n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


def face68():
    """68 landmarks of a plain front view, normalized."""
    t = np.linspace(0, np.pi, 17)
    jaw = np.stack([0.5 - 0.24 * np.cos(t), 0.45 + 0.36 * np.sin(t)], 1)
    brow = lambda x0, x1: np.stack([np.linspace(x0, x1, 5), 0.34 - 0.015 * np.sin(np.linspace(0, np.pi, 5))], 1)     # noqa: E731
    nose = np.concatenate([np.stack([np.full(4, .5), np.linspace(.40, .52, 4)], 1), np.stack([np.linspace(.45, .55, 5), np.full(5, .55)], 1)])
    eye = lambda c: np.array([[c - .045, .41], [c - .015, .395], [c + .015, .395], [c + .045, .41], [c + .015, .42], [c - .015, .42]])  # noqa: E731
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    mouth = np.stack([.5 - .09 * np.cos(a), .67 - .03 * np.sin(a)], 1)
    return np.concatenate([jaw, brow(.30, .45), brow(.55, .70), nose, eye(.375), eye(.625), mouth]).astype(np.float32)


# ---- 1. detail branch
torch.manual_seed(0)
cfg = dict(res=128, out_res=128, base_ch=16, widths=(16, 16, 16, 8, 8), blink_len=10)
D = build(**cfg)
D.set_base(torch.rand(3, 128, 128), torch.randn(32), torch.rand(32) + 0.5)
torch.nn.init.normal_(D.to_rgb.weight, std=0.05)
D.eval()
N = add_detail(D, (16, 8), 32).eval()
m, ph = torch.randn(3, 32), torch.tensor([0, 4, 9])
with torch.no_grad():
    check("add_detail draws bit-identical frames (B2 starts exactly where B1 ended)", torch.equal(D(m, ph), N(m, ph)))
opt = torch.optim.Adam(N.parameters(), 1e-2)
for _ in range(2):
    (N(m, ph) - 0.5).abs().mean().backward()
    opt.step()
check("... and the whole branch learns (gradients reach its first block)", float(N.detail[0].conv.weight.grad.abs().sum()) > 0)
R2 = build(**asdict(N.cfg))
R2.load_state_dict(N.state_dict())
with torch.no_grad():
    check("the pack config rebuilds the renderer with its branch", torch.equal(R2.eval()(m, ph), N.eval()(m, ph)))
check("an old pack config has no branch and the same parameters as before",
      D.detail is None and not any("detail" in k for k in D.state_dict()) and RendererConfig().detail_widths == ())
for bad in ((16,), (16, 8, 8)):
    try:
        add_detail(D, bad, 32)
        check("wrong branch depth refused", False)
    except ValueError:
        check(f"a branch that does not end at the output size is refused ({len(bad)} blocks)", True)

# ---- 2. loss map
H, lm = 512, face68()
ref = np.full((H, H, 3), 200, np.uint8)
yy, xx = np.mgrid[0:H, 0:H] / H
head = ((xx - .5) / .27) ** 2 + ((yy - .47) / .38) ** 2 < 1
ref[head] = (150, 110, 90)
reg = RR.loss_regions(ref, lm)
tot = sum(v.astype(int) for v in reg.values())
check("the regions are disjoint and cover the frame", tot.min() == tot.max() == 1)
mp = RR.balanced_map(reg)
sh = {k: float(mp[v].sum() / mp.sum()) for k, v in reg.items()}
check("every region has its fixed share of the loss, mean weight 1", all(abs(sh[k] - RR.SHARES[k]) < 1e-3 for k in sh) and abs(mp.mean() - 1) < 1e-3, str({k: round(v, 3) for k, v in sh.items()}))
check("no face pixel has zero weight (48 % had before)", bool((mp[head] > 0).all()))
check("the cheeks and the edge of the face are in 'sides'", bool(reg["sides"][int(.52 * H), int(.27 * H)] and reg["sides"][int(.5 * H), int(.735 * H)]))
wide = [(0.375, 0.375), (0.375, 0.435)]                              # above / below a wide surprise eye
check("the eye region also holds a wide eye and the skin the lids cross", all(reg["eyes"][int(y * H), int(x * H)] for x, y in wide))

# ---- 3. detail_match
rng = np.random.default_rng(0)
T = rng.random((2, 3, H, H), np.float32)
import cv2                                                            # noqa: E402
soft = np.stack([cv2.GaussianBlur(f.transpose(1, 2, 0), (0, 0), 3).transpose(2, 0, 1) for f in T])
other = rng.random((2, 3, H, H), np.float32)
e = reg["eyes"]
same, blur, wrong = RR.detail_match(T, T, e), RR.detail_match(soft, T, e), RR.detail_match(other, T, e)
check("detail_match: the same texture = 1, a brightness / contrast change does not matter",
      abs(same - 1) < 1e-4 and abs(RR.detail_match(T * .8 + .1, T, e) - 1) < 1e-3)
check("detail_match: the same amount of WRONG texture scores ~0, blur scores low", abs(wrong) < .1 and blur < .5, f"wrong {wrong:.2f} blur {blur:.2f}")

# ---- 4. gate
lim = RG.DEFAULT_THRESHOLDS["detail_min"]
base = {"transfer": {}, "temporal": {}, "psnr": {}}


def names(det, stage):
    seen = []
    m0 = {"detail": det}
    try:
        g = RG.check_gate({**base, **m0}, base, transfer_sets=(), vis_sets=(), energy_sets=(), stage=stage)
        seen = [(c["name"], c["ok"]) for c in g["checks"] if c["name"].startswith("detail/")]
    except KeyError as ex:
        raise SystemExit(f"FAIL gate needs {ex}")
    return seen


v8 = {"1": {"open": {"eyes": .45, "sides": .55}, "blink": {"eyes": .30, "sides": .55}}, "4": {"blink": {"eyes": .02, "sides": .5}}}
good = {"1": {k: {r: v + .05 for r, v in lim.items()} for k in ("open", "blink")}}
s = names(v8, "final")
check("the gate FAILS on the eye numbers of the first V8 05c run (it passed 113/113 before)", s and not any(ok for n, ok in s if n.endswith("/eyes")), str(s))
check("... passes a renderer above the limits", all(ok for _, ok in names(good, "final")) and names(good, "final"))
check("... judges the video gate too, never B1 or the comparison run of the original", names(good, "videos") and not names(v8, "early")
      and not names(v8, "videos(original, for comparison)"))


# ---- 5. video gate helper: blink phases are drawn on purpose
class Tch:
    blink_active, open_idx = [4, 5], 0

    def render(self, m, ph):
        return N(m, ph)


reg128 = {k: cv2.resize(v.astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST) > 0 for k, v in reg.items()}
d = detail_on_clip(N, Tch(), torch.randn(2, 9, 32), reg128, torch.device("cpu"), n=4)
check("video gate: the same renderer matches itself, open eyes and blink, every emotion",
      set(d) == {"0", "1"} and all(set(v) == {"open", "blink"} for v in d.values())
      and min(x for v in d.values() for k in v.values() for x in k.values()) > .999)
print(f"\nALL {n_ok} DETAIL CPU CHECKS PASSED")
