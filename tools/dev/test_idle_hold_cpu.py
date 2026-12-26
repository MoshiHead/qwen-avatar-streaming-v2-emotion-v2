"""CPU check of the live engine in silence (no weights needed): long silence cannot make the lips move (idle hold), the lips close
after a sentence (lip_rest), speech is untouched.

    python tools/dev/test_idle_hold_cpu.py
"""
import re
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
from qwen_avatar import engine as E                              # noqa: E402
from qwen_avatar import lip_rest as LR                           # noqa: E402
from student.model import CausalMotionStudent, StudentConfig     # noqa: E402

E.t19.STUDENT_GRAPH = False
n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


class Fx:                                                        # audio "features": level + a slow drift, as Mimi has in silence
    def __init__(self):
        self.n = 0

    def reset(self):
        self.n = 0

    def step(self, x):
        self.n += 1
        return torch.cat([x[:15], torch.tensor([0.05 * np.sin(self.n / 9.0)], dtype=torch.float32)])[None] * 5


class Emo:
    calls = 0

    def set_runtime(self, **k):
        Emo.calls += 1


def engine(hold):
    torch.manual_seed(1)
    cfg = StudentConfig(helium_dim=16, d_model=32, n_layers=2, n_heads=4, ffn_dim=64, attn_window=16)
    net = CausalMotionStudent(cfg).eval()
    for p in net.parameters():
        p.data.mul_(6.0)                                         # large weights: the untrained loop really moves by itself
    e = E.AudioMotionEngine.__new__(E.AudioMotionEngine)
    e.device, e.gain, e.blend_frames = torch.device("cpu"), 1.05, 6
    e.idle_steps, e._quiet, e._idle = int(np.ceil(hold / 0.08)) if hold else 0, 0, None
    e.sampler = E.t19.make_student_sampler(net, cfg, blend_frames=6, jump_thresh=float("inf"), motion_gain=1.05)
    e.holder = SimpleNamespace(device=e.device, stream_state=None, abs_frame=0)
    e.fx, e.ctx = Fx(), SimpleNamespace(push=lambda f: f, reset=lambda: None)
    e.emotion_pack, e._emo_lock, e._emo_pending, e.timing = None, threading.Lock(), None, {}
    return e


rng = np.random.default_rng(0)
talk = lambda n: [rng.normal(0, 0.1, 1920).astype(np.float32) for _ in range(n)]         # noqa: E731
quiet = lambda n: [np.zeros(1920, np.float32)] * n                                       # noqa: E731
sp1, sp2 = talk(30), talk(20)
clip = sp1 + quiet(200) + sp2
run = lambda e, a: torch.cat([e.step(x).clone() for x in a]).numpy()                     # noqa: E731
move = lambda m: float(np.abs(np.diff(m, axis=0)).max())                                 # noqa: E731
off, on = run(engine(0), clip), run(engine(1.0), clip)
s0, h = 60, 60 + 2 * 13                                          # frame of the silence start; hold start (13 steps)
check("the test model does move by itself in silence without the hold", move(off[h + 20:460]) > 1e-3, f"{move(off[h + 20:460]):.4f}")
check("with the hold the face is perfectly still (also inside a frame pair: no 12.5 Hz flicker)", move(on[h + 8:460]) == 0.0)
check("speech and the first second of silence are bit-identical to before", np.array_equal(on[:h - 2], off[:h - 2]))
check("gliding into the rest pose makes no step larger than normal talking", move(on[h - 3:h + 9]) <= move(on[:s0]))
short = sp1 + quiet(8) + sp2
check("pauses between clauses (< 1 s) are untouched", np.array_equal(run(engine(1.0), short), run(engine(0), short)))
ref = run(engine(0), sp1 + quiet(12) + sp2)
e = engine(1.0)
e.fx.step = lambda x: x[:16][None] * 5                           # without the drift the two histories are exactly comparable
r = engine(0)
r.fx.step = e.fx.step
a, b = run(e, clip)[460:], run(r, sp1 + quiet(12) + sp2)[84:]
check("after 16 s of silence speech goes on as if the pause had been 1 s", np.abs(a - b)[2:].max() < 0.05 * np.abs(b).max(), f"{np.abs(a - b)[2:].max():.4f}")
e = engine(1.0)
run(e, sp1 + quiet(40))
held = e._idle is not None
e.emotion_pack, e.model, e.emo = "p", Emo(), {"emotion": "neutral", "cfg": 1.0, "strength": 1.0, "offset": 0.0, "clamp": 0.0}
e.emotion_info = lambda: ""
e._emo_pending = {"emotion": "sad", "blend": True}
e._apply_emotion()
check("an emotion change in silence releases the hold (the new face forms) ...", held and e._idle is None and Emo.calls == 1)
e.emotion_pack = None
m = run(e, quiet(60))
check("... and it settles again", e._idle is not None and move(m[-40:]) == 0.0)
e.reset()
check("reset clears the hold", e._idle is None and e._quiet == 0)
svc, sh = (ROOT / "src/niloys/qwen_avatar/service.py").read_text(encoding="utf-8"), (ROOT / "scripts/serve.sh").read_text(encoding="utf-8")
check("the live service switches it on by default (1 s)", bool(re.search(r'"--idle_hold_s", type=float, default=1.0', svc))
      and 'idle_hold_s=getattr(args, "idle_hold_s", 1.0)' in svc and "AVATAR_IDLE_HOLD_S:-1.0" in sh)

# ---- closed lips (lip_rest): the same engine, its resting pose read as "lips apart"
L = LR.LipRest.load()
rest_gap = float(L.gap(torch.tensor(on[300:301]))[0])


def lips_engine(hold=1.0, closed=False):
    x = engine(hold)
    x.lips = LR.LipRest.load()
    x.lips.b += (-0.5 if closed else 0.08) - rest_gap            # the model is untrained: only the zero of the read-out is moved
    return x


e = lips_engine()
gap = lambda m: e.lips.gap(torch.tensor(m)).numpy()              # noqa: E731
got = run(e, clip)
check("the resting pose has open lips without the fix, closed lips with it", gap(on[300:460]).min() > 0.05
      and abs(gap(got[300:460]) - LR.TARGET).max() < 1e-3, f"{gap(on[300:460]).max():.3f} -> {gap(got[300:460]).max():.3f}")
check("closed 0.4 s after the last spoken frame is shown", gap(got[2 * 32 + 10:460]).max() < LR.TARGET + 1e-3)
check("and perfectly still: closing brings no lip movement back (only float rounding)", move(got[h + 8:460]) < 1e-5)
check("every frame whose own audio is speech is bit-identical", np.array_equal(got[:2 * 33], on[:2 * 33]) and np.array_equal(got[2 * 232:], on[2 * 232:]))
check("a gap inside a sentence (0.24 s) never triggers it", np.array_equal(run(lips_engine(), sp1 + quiet(3) + sp2), run(engine(1.0), sp1 + quiet(3) + sp2)))
check("lips that are already closed are left alone", np.array_equal(run(lips_engine(closed=True), clip)[80:460], on[80:460]))
e = lips_engine()
run(e, sp1 + quiet(40))
e._quiet, e._idle = 0, None                                      # what _apply_emotion does in silence
check("an emotion change in silence keeps the lips shut", gap(run(e, quiet(40))).max() < LR.TARGET + 1e-3)
e.reset()
check("reset opens them again (a new talk starts free)", e.lips.c == 0.0 and e._silent == 0)
check("another avatar's motion is refused, this one accepted", L.fits(L.mean) and not L.fits(L.mean + 3 * L.std))
rng2 = np.random.default_rng(3)
M = rng2.normal(size=(600, 32)) * np.linspace(0.5, 2, 32)
wt = rng2.normal(size=32) * 0.01
F = LR.LipRest(LR.fit(M, M @ wt + 0.05, np.arange(600) // 100))
check("the re-fit recovers a known read-out and its direction moves the gap one to one", abs(float(F.w @ F.d) - 1) < 1e-4
      and np.corrcoef(F.gap(torch.tensor(M)).numpy(), M @ wt)[0, 1] > 0.99)
eng = (ROOT / "src/niloys/qwen_avatar/engine.py").read_text(encoding="utf-8")
check("the live service closes the lips by default, offline tools do not", "close_lips: bool = False" in eng and LR.FILE.is_file()
      and bool(re.search(r'"--close_lips", type=int, default=1', svc)) and 'close_lips=bool(getattr(args, "close_lips", 1))' in svc
      and "AVATAR_CLOSE_LIPS:-1" in sh)
print(f"\nALL {n_ok} SILENCE CPU CHECKS PASSED")
