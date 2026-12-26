"""CPU checks of the live look (2026-12-26): blinks that close every emotion's eyes, live motions in the renderer's bank, their gates.

    python tools/dev/test_live_look_cpu.py            (no weights needed; the pictures are judged on the pod by the 05c gates)
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "niloys"), str(ROOT / "tools" / "dev")]
with contextlib.redirect_stdout(io.StringIO()):
    import test_auto_emotion_cpu as AE                                  # the synthetic engine with all emotions warm
from qwen_avatar import renderer_gate as RG, renderer_regions as RR, runtime_bank as RB, train_emotion_renderer as TR   # noqa: E402
from qwen_avatar.engine import AudioMotionEngine                        # noqa: E402
from qwen_avatar.eye_blink import BlinkOrder, EyeBlink, loop_blinks     # noqa: E402
from qwen_avatar.lip_rest import LipRest                                # noqa: E402
from qwen_avatar.timeline import STEP                                   # noqa: E402

n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


# ---- 1. the eye movement
eye, lips = EyeBlink.load(), LipRest.load()
torch.manual_seed(0)
base = lips.mean + 0.5 * lips.std * torch.randn(200, 32)
o = eye.openness(base)
wide = base + (torch.linspace(1.0, 6.5, 200) - o)[:, None] * eye.d                      # from nearly closed to wider than surprise
shut = eye.eyes(wide, torch.ones(200))
check("a full blink shuts eyes of any width", float((eye.openness(shut) - eye.target).abs().max()) < 1e-3)
check("... and leaves the lip gap read-out alone", float((lips.gap(shut) - lips.gap(wide)).abs().max()) < 1e-3)
op = eye.openness(eye.eyes(wide, torch.zeros(200)))
check("open eyes above the squint limit are not touched at all",
      torch.equal(eye.eyes(wide, torch.zeros(200))[eye.openness(wide) > eye.floor], wide[eye.openness(wide) > eye.floor]))
check("a squint is limited, the order stays (disgust still squints more than sad)", bool((op[1:] >= op[:-1] - 1e-4).all()) and float(op[30]) > float(eye.openness(wide)[30]) + 0.3)
z = torch.linspace(-1, 0.3, 20)
check("really closing eyes are never forced open", float(eye.lift(z).abs().max()) == 0.0)

# ---- 2. the blinks of the loop and their order in the stream
o_loop = np.full(367, 4.3)
for c in (95, 173, 283):
    o_loop[c - 1:c + 7] = [3.0, 0.9, 1.0, 1.8, 2.9, 3.3, 3.7, 3.9]
bm = (lips.mean[None] + (torch.tensor(o_loop, dtype=torch.float32) - eye.openness(lips.mean[None]))[:, None] * eye.d)
lb = loop_blinks(bm, eye)
a = lb["amount"].numpy()
check("the loop's three blinks are found, each reaches shut", lb["closed"] == [95, 173, 283] and all(a[c] == 1.0 for c in lb["closed"]))
check("fast closing, slow opening; nothing outside", a[94] > 0 and a[93] == 0 and (np.diff(a[95:103]) <= 0).all() and a[110:160].max() == 0)
g = lb["gaze"].numpy()
check("the gaze stands still while the lids move and changes only behind shut eyes", len(set(g[94:96])) == 1 and len(set(g[96:102])) == 1
      and (g[110:160] == np.arange(110, 160)).all())
B = BlinkOrder(367, lb["closed"], seed=0)
ph = np.array(sum((B.next(2) for _ in range(6000)), []))
shut_at = np.flatnonzero(np.isin(ph, lb["closed"]))
jump = np.flatnonzero((np.diff(ph) % 367) != 1)
check("live order: jumps happen only while the eyes are shut", len(jump) > 40 and set(jump) <= set(shut_at))
gaps = np.diff(shut_at) / 25
check("pauses between blinks vary (no fixed 14.7 s pattern), 3 .. 8 s", gaps.min() > 2 and gaps.max() < 9 and len(set(gaps)) == 3, str(sorted(set(np.round(gaps, 1)))))
check("... in random order", len({tuple(np.round(gaps[i:i + 3], 1)) for i in range(0, 150, 3)}) > 10)

# ---- 3. the engine uses the new order only for a renderer that was made for it
tmp = Path(tempfile.mkdtemp(prefix="live_look_"))
for name, er in (("old", {}), ("new", {"blink": {"closed": [95, 173, 283]}})):
    torch.save({"emotion_renderer": er}, tmp / f"{name}.pt")
seen = {}
for name in ("old", "new"):
    e = AudioMotionEngine.__new__(AudioMotionEngine)
    e.device, e.r_dtype, e.blink_len, e.render_cursor, e.timing = torch.device("cpu"), torch.float32, 367, 0, {}
    e.guard = e._load_guard(tmp / f"{name}.pt")
    got = []
    e.D = lambda m, p, got=got: got.append(p.clone()) or torch.zeros(len(m), 3, 4, 4)
    for _ in range(600):
        e.render(torch.zeros(2, 32))
    seen[name] = torch.cat(got)
check("the renderer in use today keeps its plain loop, bit by bit", torch.equal(seen["old"], torch.arange(1200) % 367))
check("a renderer of the new recipe gets the varied blinks", not torch.equal(seen["new"], seen["old"]) and torch.equal(seen["new"][:95], seen["old"][:95]))

# ---- 4. live motions for the bank
plan = RB.plan(360)
check("every change between two emotions, in every place, equally often", len(set(plan)) == 90 and {plan.count(p) for p in set(plan)} == {4})
w = RB.windows([True] * 20 + [False] * 30 + [True] * 10, 60, 120)
check("windows: end of the sentence + rest, lips opening again, the emotion change", [k for k, *_ in w] == ["rest", "rest", "switch"]
      and w[0][1:] == (34, 85) and w[1][1:] == (90, 108) and w[2][1:] == (56, 88), str(w))
eng = AE.engine("neutral", cfg_scale=1.0)
eng.L, eng.lips = 2, LipRest.load()
rng = np.random.default_rng(0)
clips = []
for i in range(4):
    np.save(tmp / f"c{i}.audio.npy", (rng.standard_normal(STEP * 70) * 3000).astype(np.int16))
    clips.append({"name": f"c{i}", "val": i == 3})
seqs = RB.runtime_sequences("", "", "", "", tmp, clips, "cpu", 16, engine=eng, log=lambda *a: None)
rest = [s for s in seqs if s[0] == "rest" and len(s[1]) >= 40]
check("rest windows come from the engine with the lips closed", len(rest) >= 16 and all(float(lips.gap(s[1][16:-5]).max()) <= lips.target + 0.02 for s in rest),
      f"{len(seqs)} windows")
check("every session has its emotion change; some sessions are held out", sum(s[0] == "switch" for s in seqs) == 16 and {s[3] for s in seqs} == {True, False})
AE_loud = AE.engine("neutral", cfg_scale=1.0)
AE_loud.L, AE_loud.lips = 2, None
try:
    RB.runtime_sequences("", "", "", "", tmp, clips, "cpu", 1, engine=AE_loud, log=lambda *a: None)
    stopped = False
except SystemExit:
    stopped = True
check("without working lip closing the bank refuses to build", stopped)

# ---- 5. sampler / detail set with the new categories; an old bank without them still works
S = {c: {"m": [torch.randn(60, 32) for _ in range(12)], "emo": [i % 6 for i in range(12)], "val": [i >= 6 for i in range(12)], "name": ["x"] * 12} for c in range(7)}
bank = {"seqs": S, "mu_n": torch.zeros(32)}
cw = [float(x) for x in TR.STAGE_WEIGHTS["final"].split(",")]
check("the bank weights add up to 1 and give closed lips / emotion changes a quarter", abs(sum(cw) - 1) < 1e-9 and abs(cw[5] + cw[6] - 0.25) < 1e-9 and len(cw) == len(TR.CAT_NAMES))
_, _, C = TR.Sampler(bank, cw, 367, [95], 0.3, 0.4, "cpu").batch(4000)
check("they are really drawn", abs(np.mean([c in (5, 6) for c in C]) - 0.25) < 0.03)
old = {"seqs": {c: S[c] for c in range(5)}, "mu_n": torch.zeros(32)}
_, _, C = TR.Sampler(old, [0.4, 0, 0.3, 0.15, 0.15], 367, [95], 0.3, 0.4, "cpu").batch(50)
check("a finished 05a bank (5 categories) still loads", max(C) <= 4)
M, PH, tag = TR.make_detail_set(bank, [94, 95, 96], 350, closed=[95, 173, 283])
check("detail check: open, blink, shut and rest for all six emotions", len(M) == len(tag) == 6 * 4 * 6 and {k for _, k in tag} == {"open", "blink", "shut", "rest"})
i0, i1 = tag.index((2, "open")), tag.index((2, "shut"))
check("shut eyes are compared on the same motions as open eyes", torch.equal(M[i0:i0 + 6], M[i1:i1 + 6]) and set(PH[i1:i1 + 6].tolist()) == {95, 173, 283})

# ---- 6. gates, loss map, clean teacher frames
D0 = {k: {r: 0.9 for r in ("eyes", "upper", "lower", "sides", "lips")} for k in ("open", "blink", "shut", "rest")}
mk = lambda vis, lip: {"transfer": {}, "temporal": {}, "psnr": {}, "detail": {"4": {**D0, "shut": {**D0["shut"], "visible": vis}, "rest": {**D0["rest"], "lips": lip}}},   # noqa: E731
                       "detail_init": {"4": {"rest": {**D0["rest"], "lips": 0.70}}}}
fails = lambda m, st="final": [c["name"] for c in RG.check_gate(m, m, transfer_sets=(), stage=st)["failures"]]      # noqa: E731
check("gate: surprise eyes that stay open in a blink (today's 0.22-0.37) fail", fails(mk(0.30, 0.8)) == ["blink_closed/surprise"])
check("gate: closed lips softer than before fail", fails(mk(0.0, 0.6)) == ["rest_lips/surprise"])
check("gate: shut eyes and sharper lips pass", fails(mk(0.02, 0.8)) == [])
t = np.linspace(0, 2 * np.pi, 20, endpoint=False)
lm = np.random.default_rng(1).uniform(0.3, 0.7, (68, 2)).astype(np.float32)
lm[48:68] = np.stack([.5 - .09 * np.cos(t), .67 - .03 * np.sin(t)], 1)
lm[4:13] = np.stack([np.linspace(.3, .7, 9), .75 + .06 * np.sin(np.linspace(0, np.pi, 9))], 1)
reg = RR.with_lips(RR.loss_regions(np.random.default_rng(0).integers(0, 255, (512, 512, 3)).astype(np.uint8), lm), lm)
mp = RR.balanced_map(reg, RR.SHARES_LIPS)
check("loss map: the lips get 18 %, all shares add up to 1", abs(sum(RR.SHARES_LIPS.values()) - 1) < 1e-9 and abs(mp[reg["lips"]].sum() / mp.sum() - 0.18) < 0.01
      and not (reg["lips"] & reg["lower"]).any())
x = torch.full((1, 3, 32, 32), 0.5)
yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
dots = x + 0.05 * ((yy + xx) % 2 * 2 - 1)
edge = x.clone()
edge[..., 16:, :] = 0.9
check("the 1-pixel dot pattern is removed", float((TR.undot(dots) - 0.5).abs().max()) < 1e-6)
check("... a straight edge (lashes, lip line) is not changed", float((TR.undot(edge) - edge).abs().max()) < 1e-6)

a, b = np.random.default_rng(2).uniform(0, 1, (2, 3, 32, 32))
mk_ = np.zeros((32, 32), bool)
mk_[8:20, 4:28] = True
check("still_open: shut 0, open 1, a see-through lid counts with its strength", [round(TR.still_open(x_, a, b, mk_), 3) for x_ in (a, b, 0.7 * a + 0.3 * b)] == [0.0, 1.0, 0.3])

# ---- 7. a changed recipe is noticed; finished 05a results stay valid
(tmp / "index.json").write_text(json.dumps({}))
(tmp / "b.pt").write_bytes(b"x")
args = lambda **k: SimpleNamespace(emotion_data=str(tmp), base=str(tmp / "b.pt"), emotion_pack="", **k)               # noqa: E731
h = {k: TR.bank_hash(args(blink_mode=k, runtime_sessions=n), "final") for k, n in (("delta", 0), ("motion", 360))}
check("the V8 renderer is recognised as made by an older recipe", h["delta"] != h["motion"])
check("the hash of stage B1 (05a) does not depend on the new options",
      TR.bank_hash(args(blink_mode="delta", runtime_sessions=0), "early") == TR.bank_hash(args(blink_mode="delta"), "early"))
print(f"\nALL {n_ok} LIVE-LOOK CHECKS PASSED")
