"""CPU check of the live engine's idle hold (no weights needed): long silence cannot make the lips move, speech is untouched.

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
print(f"\nALL {n_ok} IDLE-HOLD CPU CHECKS PASSED")
