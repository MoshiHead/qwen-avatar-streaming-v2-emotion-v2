"""Notebook 05b assembly: the proven LoRA cells of the old notebook 05 with the gated B1 renderer."""
from .legacy05 import NB05 as L5
from .nb05a import GATE_CELL
from .nb05b_cfg import CFG_B, INTRO_B, LOCATE
from .shared import COMMON_HELPERS, ENV_CELL, GPU_CELL, PROJECT_CELL, WEIGHTS_CELL
from .stage_tests import build_cell

NEED_B = ["src/niloys/qwen_avatar/stage_test_videos.py", "src/niloys/qwen_avatar/stage_analysis.py",
          "src/niloys/qwen_avatar/stage_common.py", "src/niloys/qwen_avatar/stage_issues.py",
          "src/niloys/qwen_avatar/stage_kb.py", "src/niloys/qwen_avatar/stage_report.py",
          "src/niloys/qwen_avatar/preview.py", "src/niloys/qwen_avatar/teacher_videos.py",
          "src/niloys/qwen_avatar/diagnose_renderers.py", "src/niloys/qwen_avatar/face_metrics.py",
          "src/niloys/qwen_avatar/lipsync_metrics.py", "src/niloys/qwen_avatar/renderer_gate.py",
          "src/niloys/qwen_avatar/emotion_data.py", "src/niloys/qwen_avatar/train_emotion_renderer.py",
          "src/niloys/qwen_avatar/dataset.py", "src/niloys/qwen_avatar/features.py"]
NEED_B += ["scripts/env.sh", "scripts/setup_env.sh", "scripts/prepare_student.sh", "scripts/prepare_emotion.sh",
          "src/niloys/qwen_avatar/emotion.py", "src/niloys/qwen_avatar/train_emotion.py",
          "src/niloys/qwen_avatar/emotion_preview.py", "src/niloys/qwen_avatar/test_emotion.py",
          "src/niloys/qwen_avatar/diagnose_emotion.py", "src/niloys/qwen_avatar/reselect_emotion.py",
          "src/niloys/qwen_avatar/inspect_emotion_dims.py", "src/niloys/qwen_avatar/engine.py",
          "src/niloys/student/model.py", "tools/test_question.wav",
          "src/niloys/qwen_avatar/emotion_teacher.py", "src/niloys/qwen_avatar/eye_open.py", "src/niloys/qwen_avatar/sync_gate.py",
          "src/niloys/qwen_avatar/syncnet_eval.py", "scripts/prepare_emotion_teacher.sh",
          "src/imtalker_emotion/generator/FM.py", "src/imtalker_emotion/generator/FMT.py",
          "src/imtalker_emotion/generator/train_lora.py", "src/imtalker/generator/wav2vec2.py",
          "src/imtalker/generator/options/base_options.py", "src/imtalker/renderer/models.py"]


GATE_DEFER_OLD = '        fail("Stability gate FAILED (runtime test and/or diagnose above): this pack must not be exported.")'
GATE_DEFER_NEW = ('        _GATE_FAIL = ("Stability gate FAILED (runtime test and/or diagnose above): this pack must not be exported.")\n'
                  '        warn(_GATE_FAIL + " The notebook stops after the test videos below (they are made anyway: they show what is wrong).")')

TEST_MD_B = r'''
### Section 9b · test videos + quality analysis: ORIGINAL adapter vs the TRAINED emotion adapter (automatic)
Runs by itself right after the evaluation, on the pack that was selected and gated above. The **same test audio** (`TEST_WAV`, plus
one held-out clip of the dataset) goes through the exact runtime path (Mimi → adapter → guidance → clamp → gain → eased display
offset) once with the **original adapter** and once per **emotion** (neutral, happy, sad, angry, surprise, disgust) of the trained
pack, all drawn by the **same full stage A renderer** (as in the old pipeline; B1 is only the starting point of 05c's final renderer). Output per audio clip and emotion: a side-by-side MP4 (**left = original adapter,
right = trained adapter**, audio included), a contact sheet, metrics (emotion visibility in brows / eyes / mouth, lip-sync, facial
movement, smoothness / flicker, frozen / blank frames, sharpness) and a structured **`test_analysis.md`** with the detected issues,
severity, possible causes and recommended fixes (give it to Claude Code). Saved to `WORK_DIR/test_reports/05b_emotion_lora/`.
Read-only; if it cannot run it only warns (a SKIPPED / FAILED report says why). If the stability gate above failed, the videos are
still made and the notebook stops right after them.
'''

TEACHER_MD = r'''
## 7b · Teacher motion: the PersonaPlex emotion generator speaks the training audio
Downloads the generator's public parts, then writes the motion of **every clip under all six emotions** to `WORK_DIR/teacher_*`
(resumable). At the end SyncNet scores the teacher itself on held-out clips against the dataset's own motion: a wrong checkpoint
or setting stops here, before any training. Then the generator's **blink frames** are found (`eyes.json` / `eyes.npz`: a sample of
frames is rendered, the visible eye measured, the detector checked on held-out frames), so that the training can skip them.
'''

TEACHER_CELL = r'''
header("Section 7b · Teacher motion (PersonaPlex emotion generator)")
TEACHER = None
if TARGET == "teacher":
    _ck = Path(TEACHER_CKPT) if TEACHER_CKPT else next((Path(p) for p in EMOTION_CKPT_NAMES if Path(p).is_file()), None)
    if _ck is None or not _ck.is_file():
        fail("The old emotion LoRA was not found (" + str(TEACHER_CKPT or ", ".join(EMOTION_CKPT_NAMES)) + "). Upload "
             "emotion_adapter_final.pt (or checkpoints/best.ckpt) of the run that made grid_p0_o0_ecfg4.mp4 to "
             "/workspace/emotion_teacher/, or set TEACHER_CKPT.")
    ok(f"Emotion teacher: {_ck}")
    psh("bash scripts/prepare_emotion_teacher.sh", quiet=True)
    TEACHER = WORK / f"teacher_{sha256(_ck)[:12]}"
    _report = TEACHER / "teacher.json"
    if not (_report.exists() and json.loads(_report.read_text()).get("sync", {}).get("pass")):
        rc, _ = psh(f'"$PY" -u -m qwen_avatar.emotion_teacher --data {shlex.quote(str(DATA))} --ckpt {shlex.quote(str(_ck))} '
                    f'--generator "$W/teacher/generator.ckpt" --style "$W/teacher/style_lora.ckpt" '
                    f'--wav2vec "$W/teacher/wav2vec2-base-960h" --renderer "$W/renderer.ckpt" --ref "$W/ref.jpeg" '
                    f'--syncnet "$W/teacher/syncnet_v2.model" --out {shlex.quote(str(TEACHER))} --a_cfg {TEACHER_A_CFG} '
                    f'--e_cfg {TEACHER_E_CFG} --nfe {TEACHER_NFE} --min_ratio {SYNC_MIN_RATIO} --device cuda', check=False)
        if rc == 3:
            (warn if SMOKE_TEST else fail)("TEACHER GATE FAILED: the old generator does not keep its lip-sync on this data (table "
                                           "above). Check TEACHER_CKPT; do not train on it.")
        elif rc != 0:
            fail("qwen_avatar.emotion_teacher failed (output above).")
    ok(f"Teacher motion ready: {TEACHER}")
    # the generator's own blinks must not be learned (their average = half-shut eyes, V7 sad / angry)
    _eyes = TEACHER / "eyes.json"
    if not (_eyes.exists() and json.loads(_eyes.read_text()).get("pass") and (TEACHER / "eyes.npz").exists()):
        rc, _ = psh(f'"$PY" -u -m qwen_avatar.eye_open mask --data {shlex.quote(str(DATA))} --teacher {shlex.quote(str(TEACHER))} '
                    f'--renderer {shlex.quote(str(FULL))} --ref "$W/ref.jpeg" --device cuda', check=False)
        if rc != 0:
            fail("EYE ANALYSIS FAILED (table above): the generator's blinks cannot be separated from its open eyes. Do not train; send me "
                 f"this output and {_eyes}.")
    ok(f"Blink frames of the teacher found and excluded from the training: {_eyes}")
'''

SYNC_CELL = r'''
header("Section 9b2 · SyncNet lip-sync gate: every emotion vs the original adapter (same audio, same renderer)")
_SYNC_FAIL = None
import wave
import numpy as np
_wavs = [TEST] if TEST.exists() else []
_val = [c for c in json.loads((DATA / "index.json").read_text())["clips"] if c["val"] and c["n"] >= 50]
for _c in _val[:: max(1, len(_val) // 8)][:8]:                      # held-out clips of the dataset (never trained on)
    _w = WORK / "sync_gate" / f"{_c['name']}.wav"
    _w.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(_w), "wb") as _f:
        _f.setnchannels(1); _f.setsampwidth(2); _f.setframerate(24000)
        _f.writeframes(np.load(DATA / f"{_c['name']}.audio.npy").astype("<i2").tobytes())
    _wavs.append(_w)
psh("bash scripts/prepare_emotion_teacher.sh --syncnet_only", quiet=True)
rc, _ = psh(f'"$PY" -m qwen_avatar.sync_gate --base {shlex.quote(str(ADAPTER))} --pack {shlex.quote(str(PACK))} '
            f'--renderer {shlex.quote(str(FULL))} --mimi "$W/mimi.safetensors" --ref "$W/ref.jpeg" '
            f'--syncnet "$W/teacher/syncnet_v2.model" --min_ratio {SYNC_MIN_RATIO} '
            f'--out {shlex.quote(str(RUN / "sync_gate.json"))} --device cuda --wav ' + " ".join(shlex.quote(str(w)) for w in _wavs),
            check=False)
if rc == 0:
    ok("SyncNet gate passed: every emotion keeps the original adapter's lip-sync.")
else:
    _SYNC_FAIL = ("SyncNet gate FAILED (an emotion loses lip-sync, table above)" if rc == 3 else
                  "SyncNet gate could not run (output above)") + ": this pack must not go to 05c."
    warn(_SYNC_FAIL)
'''

EYE_CELL = r'''
header("Section 9b3 · Eye gate: every emotion opens its eyes like the teacher does between blinks")
_EYE_FAIL = None
if TEACHER is not None:
    rc, _ = psh(f'"$PY" -m qwen_avatar.eye_open gate --base {shlex.quote(str(ADAPTER))} --pack {shlex.quote(str(PACK))} '
                f'--teacher {shlex.quote(str(TEACHER))} --renderer {shlex.quote(str(FULL))} --mimi "$W/mimi.safetensors" --ref "$W/ref.jpeg" '
                f'--min_ratio {EYE_MIN_RATIO} --out {shlex.quote(str(RUN / "eye_gate.json"))} --device cuda --wav '
                + " ".join(shlex.quote(str(w)) for w in _wavs[:5]), check=False)
    if rc == 0:
        ok("Eye gate passed: open eyes in every emotion (the runtime adds the blinks).")
    else:
        _EYE_FAIL = ("Eye gate FAILED (half-shut eyes, table above)" if rc == 3 else
                     "Eye gate could not run (output above)") + ": this pack must not go to 05c."
        warn(_EYE_FAIL)
'''

GATE_VERDICT = r'''
header("Section 9c · Stability gate verdict")
if globals().get("_GATE_FAIL"):
    fail(_GATE_FAIL)
if _SYNC_FAIL:
    (warn if SMOKE_TEST else fail)(_SYNC_FAIL + " Send me train.log, sync_gate.json and the test videos.")
if _EYE_FAIL:
    (warn if SMOKE_TEST else fail)(_EYE_FAIL + " Send me train.log, eye_gate.json, eyes.json and the test videos.")
# optional loudness-based mouth gate (off by default, see MOUTH_GATE)
_tr = WORK / "test_reports" / "05b_emotion_lora" / "metrics" / "metrics.json"
if MOUTH_GATE and _tr.exists():
    _bad = [i for i in json.loads(_tr.read_text()).get("issues", [])
            if (i["code"] == "MOUTH_HELD" and i["severity"] in ("critical", "high", "medium"))
            or (i["code"] == "LIP_REG" and i["severity"] in ("critical", "high"))]
    for _i in _bad:
        warn(f"{_i['id']} [{_i['severity']}] {_i['title']} ({_i.get('emotion')}, {_i.get('clip')}): {_i['detail'][:160]}")
    if _bad and not SMOKE_TEST:
        fail(f"Mouth gate FAILED: {len(_bad)} mouth-held / lip-sync issue(s) in the stage test (above): this pack must not "
             f"go to 05c. Give test_analysis.md + train.log to Claude Code. (MOUTH_GATE = False only to inspect anyway.)")
    if not _bad:
        ok("Mouth gate passed: no 'mouth held' (>= medium) / high 'lip-sync worse' issue in the stage test.")
ok("The stability gate passed (see Section 9); the test report is in " + str(WORK / "test_reports" / "05b_emotion_lora" / "test_analysis.md"))
'''


def repl(cell):
    """Legacy cell -> evaluate with the full stage A renderer (FULL) instead of renderer_narrow.pt; renamed pointers."""
    kind, src = cell
    if GATE_DEFER_OLD in src:                                # Section 9: defer the stability-gate failure until the test videos exist
        src = src.replace(GATE_DEFER_OLD, GATE_DEFER_NEW)
        assert "_gate_ok = True\n" in src
        src = src.replace("_gate_ok = True\n", "_gate_ok = True\n_GATE_FAIL = None\n", 1)
    src = src.replace('"$W/renderer_narrow.pt"', "{shlex.quote(str(FULL))}")
    src = src.replace("notebooks/06_train_emotion_renderer.ipynb", "notebooks/05c_final_emotion_renderer.ipynb")
    src = src.replace('info("Renderer: weights/renderer_narrow.pt (the ORIGINAL runtime renderer). Brows / forehead can look weak with it:")',
                      'info("Renderer: the full stage A renderer (renderer_avatar_ft.ckpt), as in the old pipeline. The live one is distilled in 05c.")')
    src = src.replace('info("notebook 06 re-distils the renderer over emotional motion.")',
                      'info("05c distils the FINAL renderer on this LoRA\'s real output and renders the six-emotion comparison videos.")')
    src = src.replace("notebook 06", "05c")
    return kind, src


# The 05b stage test (test videos) needs weights/ref.jpeg (face box for the 68-point lip-sync landmarks) and blink_motion.pt.
# 05b v2 ran on a fresh pod (project re-cloned, weights/ is not in git): only prepare_student.sh ran, so ref.jpeg was
# missing and the whole stage test was SKIPPED (no videos, no face-energy / lip-sync numbers). Same block as 05c.
ASSETS_B = r'''for f in ("ref.jpeg", "blink_motion.pt", "renderer.ckpt"):
    if not (PROJECT / "weights" / f).exists():
        psh("bash scripts/prepare_emotion.sh --landmarks", quiet=True)
        break
for f in ("ref.jpeg", "blink_motion.pt", "renderer.ckpt"):
    if not (PROJECT / "weights" / f).exists():
        fail(f"weights/{f} missing after scripts/prepare_emotion.sh (the automatic test videos need it)")
ok("weights/ref.jpeg (THE avatar) + blink_motion.pt present (automatic test videos / lip-sync landmarks)")
'''


def build():
    cells = [("markdown", INTRO_B), ("markdown", "## 0 · Configuration"), ("code", CFG_B),
             ("code", COMMON_HELPERS), ("code", GATE_CELL), ("code", GPU_CELL),
             ("code", PROJECT_CELL.replace("NEED_FILES", repr(NEED_B))), ("code", ENV_CELL),
             ("code", WEIGHTS_CELL.replace("EXTRA_ASSETS\n", ASSETS_B)), ("code", LOCATE)]
    cells += [("markdown", TEACHER_MD), ("code", TEACHER_CELL)]
    cells += [L5[13], repl(L5[14]), L5[15], L5[16]]                      # train / monitor / wait
    cells += [L5[17], repl(L5[18]),                                           # evaluate (stability gate verdict is deferred)
              ("markdown", TEST_MD_B), ("code", build_cell("05b")), ("code", SYNC_CELL), ("code", EYE_CELL), ("code", GATE_VERDICT),   # automatic test videos + analysis
              L5[19], repl(L5[20])]                                       # export
    return cells


NB05B = build()
