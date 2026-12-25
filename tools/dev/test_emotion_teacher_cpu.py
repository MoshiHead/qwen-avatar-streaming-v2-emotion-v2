"""CPU tests of QWEN_EMOTION_V7 / V8 (05b teacher target): the vendored PersonaPlex emotion generator, the batching of its motion,
the trainer path, the SyncNet gate and the eyes (blink mask, eye gate).   python tools/dev/test_emotion_teacher_cpu.py

The generator tests need torchdiffeq + timm + transformers (all in the pod's requirements.txt); without them they are
reported as SKIPPED, never as passed. Names of test groups as arguments run only those (e.g. eye_tests training_run).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
from qwen_avatar import emotion_teacher as ET  # noqa: E402
from qwen_avatar import eye_open as EO  # noqa: E402
from qwen_avatar import sync_gate as SG  # noqa: E402
from qwen_avatar import train_emotion as TE  # noqa: E402

RES, SKIP = [], []


def check(name, cond, detail=""):
    RES.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


def generator_tests(tmp: Path):
    try:
        FM, TL = ET.import_generator()
    except ModuleNotFoundError as e:
        SKIP.append(f"generator tests ({e})")
        print(f"  [SKIPPED] generator tests: {e}")
        return
    from argparse import ArgumentParser
    from generator.options.base_options import BaseOptions

    def opt():
        o = BaseOptions().initialize(ArgumentParser()).parse_args([])
        o.dim_h, o.fmt_depth, o.num_heads, o.skip_fm_audio_encoder, o.rank = 64, 2, 4, True, "cpu"
        return o
    torch.manual_seed(0)
    base = FM.FMGenerator(opt())
    torch.save({"state_dict": {f"model.{k}": v for k, v in base.state_dict().items() if not k.startswith("emotion_")}}, tmp / "b.pt")
    t = "fmt.blocks.0.attn.proj"
    w = TL._get_child(base, t).weight
    A, B = torch.randn(4, w.shape[1]), torch.randn(w.shape[0], 4)
    torch.save({"state_dict": {f"model.{t}.lora_A.weight": A, f"model.{t}.lora_B.weight": B}}, tmp / "s.pt")
    m = ET.load_generator(tmp / "b.pt", tmp / "s.pt", "", "cpu", rank=4, alpha=8.0, style_rank=4, style_alpha=8.0, opt=opt())
    check("1a style LoRA merged into the base weight", torch.allclose(TL._get_child(m, t).base.weight, w + 2.0 * (B @ A), atol=1e-5))
    es = {k: (torch.randn_like(v) * 0.2 if v.is_floating_point() else v) for k, v in m.state_dict().items()
          if k.startswith("emotion_conditioner.") or ".lora_" in k}
    torch.save({"adapter_state_dict": es, "meta": {}}, tmp / "e.pt")
    kw = dict(rank=4, alpha=8.0, style_rank=4, style_alpha=8.0)
    m = ET.load_generator(tmp / "b.pt", tmp / "s.pt", tmp / "e.pt", "cpu", opt=opt(), **kw)
    check("1b exported emotion adapter loaded exactly", all(torch.equal(m.state_dict()[k], v) for k, v in es.items()))
    torch.save({"adapter_state_dict": dict(list(es.items())[:3])}, tmp / "bad.pt")
    try:
        ET.load_generator(tmp / "b.pt", tmp / "s.pt", tmp / "bad.pt", "cpu", opt=opt(), **kw)
        check("1c a wrong checkpoint is refused", False)
    except SystemExit:
        check("1c a wrong checkpoint is refused", True)
    f = [torch.randn(60, 768), torch.randn(74, 768)]
    ref = torch.randn(1, 32)
    out = ET.speak(m, f, ref, nfe=3)
    check("2a shapes [6,T,32] per clip, finite, labels differ", out[0].shape == (6, 60, 32) and out[1].shape == (6, 74, 32)
          and all(bool(torch.isfinite(o).all()) for o in out) and float((out[0][1] - out[0][2]).abs().max()) > 1e-3)
    # parity with test_emotions.py: one clip, one emotion, same call as the approved videos
    d = {"ref_x": ref, "a_feat": f[0][None], "gaze": None, "pose": None, "cam": None, "emotion_id": 3, "emotion_cfg_scale": 4.0,
         "emotion_prime_scale": 0.0, "emotion_offset_scale": 0.0}
    one = m.sample(d, a_cfg_scale=3.0, nfe=3, seed=42)[0]
    check("2b speak() of one clip + one label = the old test_emotions.py call",
          torch.allclose(ET.speak(m, [f[0]], ref, emotions=[3], nfe=3)[0][0], one, atol=1e-4))


def write_eyes(folder: Path, masks: dict, ok: bool = True):
    """masks: name -> bool [6, n] steps -> eyes.npz (per frame) + eyes.json as `eye_open mask` writes them."""
    np.savez(folder / "eyes.npz", **{k: np.repeat(v, 2, axis=1) for k, v in masks.items()})
    (folder / "eyes.json").write_text(json.dumps({"pass": ok}))


def make_clips(n=6, L=2):
    out, rng = [], np.random.default_rng(0)
    for i in range(n):
        c = TE.Clip()
        c.name, c.n, c.emotion, c.speaker = f"c{i}", 40, i % 6, None
        c.feats = np.zeros((1, 40, TE.FEAT_DIM), np.float32) + i
        c.speech = np.ones(40, bool)
        c.motion = rng.standard_normal((40, 2, 32)).astype(np.float32)
        c.teacher = None
        out.append(c)
    return out


def trainer_tests(tmp: Path):
    clips = make_clips()
    for c in clips:                                      # value = 10*label + step/100 + clip/1000
        i = int(c.name[1:])
        t = np.zeros((6, 40, 2, 32), np.float32) + 10 * np.arange(6)[:, None, None, None]
        np.save(tmp / f"{c.name}.npy", t + np.arange(40)[None, :, None, None] / 100 + i / 1000)
    write_eyes(tmp, {c.name: np.ones((6, 40), bool) for c in clips})
    TE.attach_teacher(clips, tmp)
    check("3a evaluation motion = the clip's own label row", all(abs(float(c.motion[0, 0, 0]) - 10 * c.emotion) < .1 for c in clips))
    pad = np.zeros(TE.FEAT_DIM, np.float32)
    b = TE.EmotionBatcher(clips, 16, 2, 2, pad, np.random.default_rng(0), 1)
    X, Y, _P, _PV, M, E = b.sample(256)
    lab = np.round(Y[M][:, 0, 0] / 10).astype(int)
    check("3b target row = drawn label", np.array_equal(lab, np.repeat(E[:, None], 16, 1)[M]))
    ci = np.repeat(X[:, -1, 0:1], 16, 1)[M]               # the audio of clip i is the constant i
    st = np.round((Y[M][:, 0, 0] - 10 * lab - ci / 1000) * 100)
    check("3c target comes from the SAME clip's audio", bool(np.all(np.abs(Y[M][:, 0, 0] - 10 * lab - ci / 1000 - st / 100) < 1e-3)))
    pairs = {(int(x), int(e)) for x, e in zip(X[:, -1, 0], E)}
    check("3d every label occurs with every voice", len(pairs) == 36, f"{len(pairs)}/36")
    check("3e offsets = label row - neutral row", np.allclose(np.array(TE.teacher_offsets(clips))[:6, 0], 10 * np.arange(6), atol=1e-3))
    TE.shift_teacher(clips, np.ones((2, 32), np.float32))
    check("3f the level offset moves every row equally", abs(float(clips[2].teacher[4].mean() - clips[2].teacher[0].mean()) - 40) < 1e-2
          and abs(float(clips[2].motion.mean() - clips[2].teacher[2].mean())) < 1e-6)
    try:
        TE.attach_teacher(make_clips(), tmp / "none")
        check("3g missing teacher motion stops the run", False)
    except SystemExit:
        check("3g missing teacher motion stops the run", True)
    check("3h teacher_fit: lower held-out error wins, unstable or missing never wins",
          TE.select_score({"free_nmse": .2, "ood_stable": True}, "teacher_fit") > TE.select_score({"free_nmse": .4, "ood_stable": True}, "teacher_fit")
          > TE.select_score({"free_nmse": .1, "ood_stable": False}, "teacher_fit") == TE.select_score({}, "teacher_fit"))


def blink_tests(tmp: Path):
    """V8: teacher blink frames never reach the loss, the level offset or the evaluation."""
    clips, masks, rng = make_clips(), {}, np.random.default_rng(1)
    for c in clips:                                      # value = 10*label, blink frames = 1000
        k = np.ones((6, 40), bool)
        for e in range(6):
            s = int(rng.integers(0, 20))
            k[e, s: s + 14] = False
        t = np.zeros((6, 40, 2, 32), np.float32) + 10 * np.arange(6)[:, None, None, None]
        t[~k] = 1000
        np.save(tmp / f"{c.name}.npy", t)
        masks[c.name] = k
    for ok in (None, False):
        if ok is False:
            write_eyes(tmp, masks, ok=False)
        try:
            TE.attach_teacher(make_clips(), tmp)
            check(f"9a {'failed' if ok is False else 'missing'} eye analysis stops the training", False)
        except SystemExit as e:
            check(f"9a {'failed' if ok is False else 'missing'} eye analysis stops the training", "eye_open mask" in str(e))
    write_eyes(tmp, masks)
    TE.attach_teacher(clips, tmp)
    b = TE.EmotionBatcher(clips, 16, 2, 2, np.zeros(TE.FEAT_DIM, np.float32), np.random.default_rng(0), 1)
    _X, Y, _P, _PV, M, E = b.sample(512)
    check("9b no blink frame carries loss, the target is untouched elsewhere",
          bool((Y[~M] == 1000).any()) and np.array_equal(Y[M][:, 0, 0], np.repeat(10.0 * E[:, None], 16, 1)[M]))
    n = np.bincount(E, minlength=6)
    check("9c labels stay uniform; every crop keeps open-eye frames", n.min() > 55 and int(M.sum(1).min()) >= 1, f"{n.tolist()}")
    check("9d expression size without the blinks", np.allclose(np.array(TE.teacher_offsets(clips))[:6, 0], 10 * np.arange(6), atol=1e-3))
    out = torch.zeros(512, 16, 2, 32) + 10 * torch.from_numpy(E)[:, None, None, None]
    L = TE.per_sample_losses(out, torch.from_numpy(Y), torch.from_numpy(M))
    check("9e an adapter with open eyes has zero loss (V7: pulled to the blink average)", all(float(v.max()) < 1e-5 for v in L.values()),
          str({k: round(float(v.max()), 6) for k, v in L.items()}))

    class Base:
        motion_mean, motion_std = torch.zeros(32), torch.ones(32)

        def init_state(self, *_a):
            return None

        def step(self, _x, _st):
            return torch.zeros(1, 2, 32)
    from types import SimpleNamespace
    bias = TE.compute_voice_bias(Base(), TE.neutral_views(clips), SimpleNamespace(context=2, lookahead=2), np.zeros(TE.FEAT_DIM, np.float32),
                                 "cpu", 12, max_clips=48)
    check("9f the neutral level offset ignores blinks", float(bias.abs().max()) < 1e-4, f"{float(bias.abs().max()):.4f}")


def eye_tests(tmp: Path):
    """eye_open: detector, mask file, refusals, gate, on an avatar whose eyes are drawn by one motion number."""
    from qwen_avatar import emotion_data as ED
    rng = np.random.default_rng(0)
    skin, eye = np.array([200, 150, 120], np.uint8), np.array([90, 110, 130], np.uint8)
    lid = rng.standard_normal(32)
    lid /= np.linalg.norm(lid)
    open_h = [16, 10, 9, 9, 24, 8]                       # eye height per emotion: squinting emotions are NOT blinks

    def face(h):
        f = np.tile(skin, (128, 128, 1))
        f[44: 44 + int(round(h)), 50:70] = eye
        return f
    names, truth = [f"k{i}" for i in range(40)], {}
    for c in names:
        t, k = np.zeros((6, 60, 2, 32), np.float32), np.zeros((6, 120), bool)
        for e in range(6):
            m = 0.3 * rng.standard_normal((120, 32))
            shut = np.zeros(120, bool)
            for s in rng.integers(0, 110, (1, 1, 4, 4, 1, 1)[e]):
                shut[s: s + 10] = True
            m += (e - m @ lid + 0.02 * rng.standard_normal(120))[:, None] * lid - (12.0 * shut)[:, None] * lid
            t[e], k[e] = m.reshape(60, 2, 32), shut
        np.save(tmp / f"{c}.npy", t)
        truth[c] = k

    def draw(m):
        a = np.asarray(m) @ lid
        e = np.clip(np.round(a), 0, 5).astype(int)
        return np.stack([face(0 if v < -3 else open_h[i]) for v, i in zip(a, e)])
    thr = EO.eye_threshold(face(16))
    check("10a visible eye: open > squint > shut = 0", EO.visible_eye(face(16)[None], thr)[0] > EO.visible_eye(face(8)[None], thr)[0] > 0
          and EO.visible_eye(face(0)[None], thr)[0] == 0)
    keep = EO._renderer, ED.load_index
    EO._renderer, ED.load_index = (lambda a, dev: (draw, thr)), (lambda d: {"clips": [{"name": c, "n": 60} for c in names]})
    argv = ["mask", "--data", str(tmp), "--teacher", str(tmp), "--renderer", "x", "--ref", "x", "--device", "cpu", "--sample_clips", "40"]
    try:
        rc = EO.main(argv + ["--per_clip", "12"])
        rep = json.loads((tmp / "eyes.json").read_text())
        got = EO.load_eyes(tmp) if rc == 0 else {}
        g, t = (np.stack([x[c].reshape(6, -1) for c in names]) for x in (got, truth)) if got else (np.zeros(1, bool), np.ones(1, bool))
        check("10b mask: passes, no shut frame is kept, open frames survive", rc == 0 and float(g[t].mean()) < 0.02 and float(g[~t].mean()) > 0.6 if rc == 0 else False,
              f"shut kept {g[t].mean():.3f}, open kept {g[~t].mean():.2f}, balanced accuracy {rep['balanced_accuracy']:.3f}")
        check("10c squinting emotions are not taken for blinks", rep.get("usable_share", {}).get("disgust", 0) > 0.75, str(rep.get("usable_share")))
        real, open_h[2] = open_h[2], 3                    # a teacher that never opens its sad eyes
        rc = EO.main(argv + ["--per_clip", "12"])
        open_h[2] = real
        check("10d a teacher whose own sad eyes stay shut is refused", rc == 4 and not json.loads((tmp / "eyes.json").read_text())["pass"])
        shuffled = np.random.default_rng(5)
        EO._renderer = lambda a, dev: ((lambda m: np.stack([face(h) for h in shuffled.choice([0, 16], len(m))])), thr)
        rc = EO.main(argv + ["--per_clip", "12"])
        try:
            EO.load_eyes(tmp)
            refused = False
        except SystemExit:
            refused = True
        check("10e eyes that do not follow the motion: exit 4 and no training on it", rc == 4 and refused)
    finally:
        EO._renderer, ED.load_index = keep
    lv = dict(neutral=3.66, happy=2.28, sad=2.28, angry=2.19, surprise=5.28, disgust=1.87)      # approved video, open level
    v7 = {n: lv[n] * q for n, q in dict(neutral=1.03, happy=1.04, sad=0.08, angry=0.61, surprise=1.07, disgust=1.02).items()}
    v = EO.verdict(v7, lv)
    check("10f the real V7 videos: exactly sad and angry fail the eye gate", v["failed"] == ["sad", "angry"] and not v["pass"])
    check("10g the approved level passes, NaN / missing never does", EO.verdict(lv, lv)["pass"] and not EO.verdict({**lv, "sad": float("nan")}, lv)["pass"]
          and not EO.verdict({"neutral": 3.0}, lv)["pass"])


def eye_gate_run(tmp: Path):
    """`eye_open gate` through its real code path (models stubbed): labels, exit codes, json."""
    from qwen_avatar import emotion as EM, features as FE, stage_test_videos as SV
    lv = {n: 2.0 for n in EO.NAMES}
    (tmp / "eyes.json").write_text(json.dumps({"open_level": lv}))
    keep = EM.load_emotion_student, FE.load_mimi_encoder, FE.load_audio, SV.motions_for_clip, EO._renderer, EO.visible_eye
    order = [TE.NULL_IDX, 0, 1, 2, 3, 4, 5]
    level = {i: 2.0 for i in order}
    EM.load_emotion_student = lambda *a, **k: (None, None, {}, {})
    FE.load_mimi_encoder, FE.load_audio = (lambda *a: None), (lambda w: np.zeros(48_000, np.float32))
    SV.motions_for_clip = lambda *a, **k: (torch.stack([torch.full((20, 32), level[i]) for i in order]), order, 1.0, 0.0)
    EO._renderer, EO.visible_eye = (lambda a, dev: ((lambda m: m), 0.0)), (lambda f, thr: f[:, 0])
    argv = ["gate"] + sum([[f"--{k}", "x"] for k in ("base", "pack", "mimi", "renderer", "ref")], []) + \
        ["--teacher", str(tmp), "--out", str(tmp / "g.json"), "--wav", "a.wav", "b.wav", "--device", "cpu"]
    try:
        ok = EO.main(argv)
        level[2], level[TE.NULL_IDX] = 0.2, 0.0           # half-shut sad; the original adapter's row must not count as an emotion
        bad = EO.main(argv)
        check("10h gate: exit 0 with open eyes, exit 3 naming sad", ok == 0 and bad == 3 and json.loads((tmp / "g.json").read_text())["failed"] == ["sad"])
    finally:
        EM.load_emotion_student, FE.load_mimi_encoder, FE.load_audio, SV.motions_for_clip, EO._renderer, EO.visible_eye = keep


def gate_tests():
    def rows(**k):
        return [{n: {"conf": v, "offset": 1, "min_dist": 7.0} for n, v in k.items()}]
    # real LSE-C of the uploaded videos (SyncNet, 2026-12-25); the grids have no 'original' panel: neutral stands in for it
    ok = SG.verdict(rows(neutral=9.53, happy=9.57, sad=10.07, angry=10.10, surprise=9.39, disgust=9.49), "neutral")
    v5 = SG.verdict(rows(neutral=7.89, happy=5.93, sad=6.73, angry=7.51, surprise=7.97, disgust=6.61), "neutral")
    v4 = SG.verdict(rows(neutral=7.89, happy=5.53, sad=6.85, angry=7.51, surprise=7.61, disgust=4.82), "neutral")
    check("4a the approved PersonaPlex videos pass", ok["pass"], str(ok["failed"]))
    check("4b the rejected v5 / v4 videos fail on happy, sad, disgust",
          sorted(v5["failed"]) == sorted(v4["failed"]) == ["disgust", "happy", "sad"], f"{v5['failed']} {v4['failed']}")
    check("4c a NaN score never passes", not SG.verdict(rows(neutral=8.0, happy=float("nan")), "neutral")["pass"])
    check("4d no clips = no pass", not SG.verdict([], "original")["pass"])


def training_run(tmp: Path):
    """train_emotion --target teacher end to end on a tiny synthetic base adapter."""
    from qwen_avatar.test_emotion import synthetic_base
    pack = synthetic_base(tmp / "final.pt")
    data, tea = tmp / "data", tmp / "teacher"
    data.mkdir(), tea.mkdir()
    rng, clips = np.random.default_rng(0), []
    mm, ms = pack["model"]["motion_mean"].numpy(), pack["model"]["motion_std"].numpy()
    for i in range(12):
        n, name = 30, f"clip{i}"
        np.save(data / f"{name}.feats.npy", rng.standard_normal((1, n, TE.FEAT_DIM)).astype(np.float16))
        np.save(data / f"{name}.motion.npy", rng.standard_normal((n, 2, 32)).astype(np.float32))
        t = mm + ms * (0.2 * rng.standard_normal((6, n, 2, 32)) + np.arange(6)[:, None, None, None] * 0.3)
        np.save(tea / f"{name}.npy", t.astype(np.float32))
        clips.append({"name": name, "stem": name, "emotion": i % 6, "speaker": None, "val": i >= 9, "n": n})
    (data / "index.json").write_text(json.dumps({"clips": clips, "spec": {"variants": ["clean"]}, "counts": {}, "retarget": {"mode": "mean"},
                                                 "offsets": {"peak": np.zeros((7, 32)).tolist(), "mean": np.zeros((7, 32)).tolist()}}))
    cmd = [sys.executable, "-m", "qwen_avatar.train_emotion", "--data", str(data), "--base", str(tmp / "final.pt"), "--out", str(tmp / "run"),
           "--target", "teacher", "--teacher", str(tea), "--select_by", "teacher_fit", "--steps", "60", "--batch", "8", "--crop", "16",
           "--rank", "4", "--alpha", "8", "--warmup", "5", "--lr", "3e-3", "--lr_emotion", "3e-3", "--eval_every", "30",
           "--ckpt_every", "30", "--log_every", "10", "--device", "cpu", "--amp", "none"]
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src" / "niloys")}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    check("5a refuses to train without a finished teacher.json", r.returncode != 0 and "teacher.json" in r.stderr + r.stdout)
    (tea / "teacher.json").write_text("{}")
    write_eyes(tea, {c["name"]: np.random.default_rng(3).random((6, 30)) > 0.3 for c in clips})
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    log = r.stdout + r.stderr
    check("5b trains end to end and writes the pack", r.returncode == 0 and (tmp / "run" / "emotion_adapter.pt").exists(), log[-1500:] if r.returncode else "")
    if r.returncode:
        return
    ms_ = [json.loads(x) for x in (tmp / "run" / "metrics.jsonl").read_text().splitlines()]
    fr = [x["frame"] for x in ms_ if x["kind"] == "train"]
    check("5c the loss against the teacher falls", fr[-1] < 0.8 * fr[0], f"{fr[0]:.3f} -> {fr[-1]:.3f}")
    ep = torch.load(tmp / "run" / "emotion_adapter.pt", map_location="cpu", weights_only=False)
    check("5d the pack records the target and the teacher's expression size",
          ep["args"]["target"] == "teacher" and float(torch.as_tensor(ep["offsets"]["peak"])[5].norm()) > 0
          and "target=teacher (QWEN_EMOTION_V8)" in (tmp / "run" / "train.log").read_text(encoding="utf-8", errors="replace"))


def selection_tests():
    """05b V7 run 1 (2026-12-25): trained with teacher_fit, re-selected with stable_score -> step 1000 exported instead of 12000."""
    from qwen_avatar.reselect_emotion import resolve_select_by
    ev = {1000: dict(free_nmse=0.3304, ood_probe_cos=0.9019, ood_probe_strength=1.2660, ood_lipsync=0.6263, ood_stable=True),
          1500: dict(free_nmse=0.1336, ood_probe_cos=0.9980, ood_probe_strength=1.5078, ood_lipsync=0.5964, ood_stable=True),
          12000: dict(free_nmse=0.0985, ood_probe_cos=0.9967, ood_probe_strength=1.4958, ood_lipsync=0.5481, ood_stable=True)}

    def best(rule):
        return max(ev, key=lambda s: TE.select_score(ev[s], rule))
    pack = {"args": {"target": "teacher", "select_by": "teacher_fit"}}
    check("7a the real V7 metrics: the old rule picks step 1000, the training rule step 12000",
          best("stable_score") == 1000 and best(resolve_select_by("auto", pack)) == 12000)
    try:
        resolve_select_by("stable_score", pack)
        refused = False
    except SystemExit:
        refused = True
    check("7b stable_score is refused for a teacher-target run; other runs keep their own rule", refused
          and resolve_select_by("auto", {"args": {"target": "joint", "select_by": "stable_score"}}) == "stable_score"
          and resolve_select_by("auto", {}) == "stable_score")
    ev[12000]["ood_stable"] = False
    check("7c an unstable pack still never wins", best("teacher_fit") == 1500)


def full_renderer_tests(tmp: Path):
    """load_renderer on a FULL checkpoint: same interface as the narrow one, chunked, blink phase forwarded, delta composite."""
    from qwen_avatar import emotion_preview as EP
    from qwen_avatar import train_emotion_renderer as TR
    calls = []

    class FakeTeacher:
        def __init__(self, ckpt, ref, blink, device, blink_mode="delta", tone_fix=False):
            self.blink_len, self.kw = 7, dict(blink=blink, mode=blink_mode, tone=tone_fix)
            self.gen = torch.nn.Linear(1, 1)

        def render(self, m, ph=None):
            calls.append((m.shape[0], None if ph is None else ph.tolist()))
            return m[:, :1, None, None].expand(-1, 3, 4, 4)
    for f in ("ref.jpeg", "blink.pt"):
        (tmp / f).write_bytes(b"x")
    torch.save({"state_dict": {"gen.a": torch.zeros(1)}}, tmp / "full.ckpt")
    keep, TR.Teacher = TR.Teacher, FakeTeacher
    try:
        D, _ = EP.load_renderer(tmp / "full.ckpt", "cpu", ref=tmp / "ref.jpeg", blink=tmp / "blink.pt")
        m = torch.arange(20.0)[:, None].expand(-1, 32)
        out = EP.render_motion(D, m, start=3)
        check("8a a full renderer runs through render_motion, frames in order", torch.equal(out[:, 0, 0, 0], m[:, 0]))
        check("8b chunks of <= 8 frames with the running blink phase", max(c[0] for c in calls) <= 8
              and sum((c[1] for c in calls), []) == [(3 + i) % 7 for i in range(20)])
        check("8c delta blink composite + colour fix, as the B2 teacher", D.T.kw["mode"] == "delta" and D.T.kw["tone"] is True)
        try:
            EP.load_renderer(tmp / "full.ckpt", "cpu", ref=tmp / "nope.jpeg", blink=tmp / "blink.pt")
            check("8d a missing avatar image is refused", False)
        except SystemExit:
            check("8d a missing avatar image is refused", True)
    finally:
        TR.Teacher = keep


def group_tests():
    check("6 clips are grouped by window count", ET.groups_by_length([60, 200, 74, 51], 2) == [[3, 0], [2], [1]])


def main() -> int:
    torch.set_num_threads(2)
    plain = (selection_tests, gate_tests, group_tests)
    groups = {f.__name__: f for f in (*plain, generator_tests, trainer_tests, blink_tests, eye_tests, eye_gate_run, training_run,
                                      full_renderer_tests)}
    for name in sys.argv[1:] or groups:
        print(name)
        with tempfile.TemporaryDirectory() as td:
            groups[name](*(() if groups[name] in plain else (Path(td),)))
    bad = [n for n, ok in RES if not ok]
    print(f"\n{len(RES) - len(bad)}/{len(RES)} PASS" + (f"  FAILED: {bad}" if bad else "") + (f"  SKIPPED: {SKIP}" if SKIP else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
