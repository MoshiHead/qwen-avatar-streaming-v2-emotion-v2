"""CPU check of automatic emotion in the live engine (no weights needed): all emotions run side by side, a switch fades live.

    python tools/dev/test_auto_emotion_cpu.py          (the text side: python -m unittest qwen_avatar.test_emotion_text)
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
from qwen_avatar import emotion as EMO                           # noqa: E402
from qwen_avatar import engine as E                              # noqa: E402
from qwen_avatar import timeline as TL                           # noqa: E402
from qwen_avatar.emotion_auto import AutoEmotion                 # noqa: E402
from qwen_avatar.emotion_text import LABELS                      # noqa: E402
from student.model import StudentConfig                          # noqa: E402

E.t19.STUDENT_GRAPH = False
n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


def engine(emotion, warm=True, hold=1.0, cfg_scale=1.5):
    torch.manual_seed(1)
    cfg = StudentConfig(helium_dim=16, d_model=32, n_layers=2, n_heads=4, ffn_dim=64, attn_window=16)
    net = EMO.EmotionMotionStudent(cfg).eval()
    for p in net.parameters():
        p.data.mul_(3.0)
    g = torch.Generator().manual_seed(2)
    net.emotion.inp.weight.data = torch.randn(net.emotion.inp.weight.shape, generator=g)
    net.emotion.layers.data = torch.randn(net.emotion.layers.shape, generator=g) * 0.5
    if warm:
        net.enable_warm()
    e = E.AudioMotionEngine.__new__(E.AudioMotionEngine)
    e.device, e.gain, e.blend_frames, e.model, e._EMO = torch.device("cpu"), 1.0, 6, net, EMO
    e.idle_steps, e._quiet, e._idle = int(np.ceil(hold / 0.08)), 0, None
    e.sampler = E.t19.make_student_sampler(net, cfg, blend_frames=6, jump_thresh=float("inf"), motion_gain=1.0)
    e.holder = SimpleNamespace(device=e.device, stream_state=None, abs_frame=0)
    e.fx, e.ctx = SimpleNamespace(step=lambda x: x[:16][None] * 5, reset=lambda: None), SimpleNamespace(push=lambda f: f, reset=lambda: None)
    e.emotion_pack, e.emo_step, e._emo_lock, e._emo_pending, e.timing = "p", 1, threading.Lock(), None, {}
    e.emo = {"emotion": emotion, "cfg": cfg_scale, "strength": 1.0, "offset": 0.0, "clamp": 0.0}
    e.emo_offsets, e._off_cur = torch.zeros(7, 32), torch.zeros(32)
    net.set_runtime(emotion=emotion, cfg_scale=cfg_scale, strength=1.0)
    return e


def run(e, audio, at=None):
    out = []
    for t, x in enumerate(audio):
        for req in (at or {}).get(t, ()):
            e.set_emotion(**req)
        out.append(e.step(x).clone())
    return torch.cat(out).numpy()


rng = np.random.default_rng(0)
talk = [rng.normal(0, 0.1, 1920).astype(np.float32) for _ in range(60)]
quiet = [np.zeros(1920, np.float32)] * 60
names = LABELS + ("none",)
const = {n: run(engine(n), talk) for n in names}
err = max(np.abs(const[n] - run(engine(n, warm=False), talk)).max() for n in names)
size = np.abs(const["happy"]).max()
check("one emotion shown: the same motion as before (all 6 + the original adapter)", err < 1e-4 * size, f"{err:.1e} of {size:.1f}")
sw = run(engine("neutral"), talk, {20: [{"emotion": "happy"}]})
check("before the switch nothing changes", np.array_equal(sw[:40], const["neutral"][:40]))
FD = E.AudioMotionEngine.FADE_FRAMES
check(f"{FD * 0.04:.2f} s after it the new emotion is complete (as if it had always been on)", np.abs(sw[40 + FD:] - const["happy"][40 + FD:]).max() < 1e-4 * size)
old = run(engine("neutral", warm=False), talk, {20: [{"emotion": "happy"}]})
check("(the old one-row switch still differed then)", np.abs(old[52:56] - const["happy"][52:56]).max() > 1e-2 * size)
k = (np.arange(FD) + 1) / FD
k = (k * k * (3 - 2 * k))[:, None]
check("during the fade both faces follow the speech (no frozen pose)", np.abs(sw[40:40 + FD] - (const["neutral"][40:40 + FD] * (1 - k) + const["happy"][40:40 + FD] * k)).max() < 1e-4 * size)
two = run(engine("neutral"), talk, {20: [{"emotion": "happy"}], 22: [{"emotion": "sad"}], 23: [{"emotion": "sad"}, {"cfg": 1.5}]})
mid = const["neutral"][43] * (1 - k[3]) + const["happy"][43] * k[3]
check("a new emotion during a fade starts from the mix shown now", np.abs(two[44] - ((const["neutral"][44] * (1 - k[3]) + const["happy"][44] * k[3]) * (1 - k[0]) + const["sad"][44] * k[0])).max() < 1e-4 * size)
check("asking for the same emotion again does not disturb the fade", np.abs(two[44 + FD:] - const["sad"][44 + FD:]).max() < 1e-4 * size)
cut = run(engine("neutral"), talk, {20: [{"emotion": "happy", "blend": False}]})
check("blend=False is still a hard cut", np.abs(cut[40:] - const["happy"][40:]).max() < 1e-4 * size)

# ---- silence: the idle hold stays, the face changes calmly inside it
clip = talk[:30] + quiet + talk[30:50]
a, b = run(engine("sad"), clip), run(engine("neutral"), clip)
m = run(engine("sad"), clip, {30 + 32: [{"emotion": "neutral"}]})                      # 2.5 s of silence: back to neutral
check("rest in silence: the held face fades to the held neutral face", np.abs(m[150:178] - b[150:178]).max() < 1e-4 * size)
check("and is perfectly still before and after the fade", np.abs(np.diff(m[100:124], axis=0)).max() == 0 and np.abs(np.diff(m[146:178], axis=0)).max() < 1e-6 * size)
s = np.abs(np.diff(m[122:146], axis=0)).max(1)
total = np.abs(a[120] - b[120]).max()
check("no staircase: no step above a quarter of the change", s.max() < 0.25 * total, f"{s.max() / total:.2f}")
e = engine("neutral")
run(e, talk[:5], {4: [{"emotion": "happy"}]})
e.reset()
check("a new session starts with the emotion complete", e._fade is None and np.abs(run(e, talk)[:] - const["happy"]).max() < 1e-4 * size)

# ---- the whole decision path on the service's clock: clause text -> decision -> its first audio step -> fade -> rest
PROB = {"glad": "happy", "sorry": "sad", "awful": "angry", "wow": "surprise", "yuck": "disgust"}


class Pred:
    decision = {"min_conf": 0.5, "switch_conf": 0.6, "margin": 0.2}

    def predict(self, reply, user, prev):
        e = next((v for w, v in PROB.items() if w in reply.split()[-1]), "neutral")
        return [0.9 if n == e else 0.02 for n in LABELS]


eng = engine("neutral")
shown = []
auto = AutoEmotion(Pred(), set_emotion=lambda n: (shown.append(n), eng.set_emotion(n, blend=True)), initial="neutral", start=False)
fifo, now, first = TL.SegmentFifo(), 0.0, {}
words = ["glad", "sorry", "awful", "wow", "yuck"]
for i, w in enumerate(words):
    auto.handle_text({"epoch": i + 1, "seq": 1, "text": w})
    fifo.push(i + 1, 1, (np.concatenate(talk[i * 10:i * 10 + 10]) * 32767).astype(np.int16))
for t in range(110):
    pcm, tags = fifo.take_step()
    for tag in tags:
        if tag.flags & TL.FLAG_FIRST:
            first[tag.epoch] = t
    auto.on_step(tags, now=t * 0.08)
    eng.step(TL.i16_to_f32(pcm))
    if t in first.values():
        check(f"reply {len(first)}: the face switches on the step its audio starts", eng.emo["emotion"] == PROB[words[len(first) - 1]])
check("all emotions were shown in turn, then neutral after the silence", shown == [PROB[w] for w in words] + ["neutral"] and eng.emo["emotion"] == "neutral")
check("the decisions are listed for the notebook", [h["shown"] for h in auto.history] == [PROB[w] for w in words])

svc, sh = (ROOT / "src/niloys/qwen_avatar/service.py").read_text(encoding="utf-8"), (ROOT / "scripts/serve.sh").read_text(encoding="utf-8")
check("the live service switches it on by default, offline tools do not", 'warm_emotions=bool(getattr(args, "warm_emotions", 1))' in svc
      and bool(re.search(r'"--warm_emotions", type=int, default=1', svc)) and "AVATAR_WARM_EMOTIONS:-1" in sh
      and "warm_emotions: bool = False" in (ROOT / "src/niloys/qwen_avatar/engine.py").read_text(encoding="utf-8"))
nb = (ROOT / "notebooks/04_stream_fast.ipynb").read_text(encoding="utf-8")
check("notebook 04 looks for the trained predictor, then falls back to the starter", "qwen_emotion_predictor_train/export" in nb and "qwen_avatar.emotion_starter" in nb)
print(f"\nALL {n_ok} AUTO-EMOTION CPU CHECKS PASSED")
