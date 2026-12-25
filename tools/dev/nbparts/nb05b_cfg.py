"""Configuration + text of notebook 05b (the 12,000-step emotion LoRA)."""
from .cfg import COMMON_CFG
from .stage_tests import config_block

CFG_B = COMMON_CFG + r'''
# ---- training (PersonaPlex EMOTION_V5 defaults + QWEN_EMOTION_V3 open-loop stability / voice fixes)
STEPS         = 12000         # the FULL schedule: every evaluation saves a pack, the best is picked afterwards
EARLY_STOP    = 0             # MUST stay 0: no early stopping (the real run refuses anything else)
WARMUP        = 300           # learning-rate warmup steps
BATCH         = 48            # crops per GPU per step
CROP          = 48            # steps per crop (x 80 ms = 3.8 s)
LORA_RANK     = 32
LORA_ALPHA    = 64
FREEZE_RES_HEAD = False       # the emotion row is never fed back (open loop), so the residual head cannot accumulate
LR            = 1e-4          # LoRA
LR_EMOTION    = 2e-4          # emotion conditioner (x2, as PersonaPlex)
CFG_DROP      = 0.2           # null-emotion dropout (classifier-free guidance)
TARGET        = "teacher"     # QWEN_EMOTION_V8: the emotion rows learn the PersonaPlex emotion generator's motion on the same audio
                              # (Section 7b writes it), from the base adapter's free-run context (open loop).
                              # "joint" (V6) learns the dataset's own motion instead. "residual" (V3-V5) composed the base's neutral articulation with an expression displacement:
                              # mouth open in the pauses (happy / surprise / disgust) or pressed (sad), lips looking fixed.
SLOW_WIN      = 12            # voice-bias window in steps (~1 s); the expression window of the residual target
ARTIC_VAR     = 0.0           # residual target only (QWEN_EMOTION_V4 articulation projection); ignored by "joint"
ARTIC_MAX_RANK = 3
ARTIC_KEEP    = 0.0
ARTIC_HP      = 5
APERTURE      = False         # residual target only (QWEN_EMOTION_V5 rendered lip-gap projection); ignored by "joint"
MOUTH_GATE    = False         # True: also block the export on the stage test's loudness rules (MOUTH_HELD / LIP_REG). Off, because
                              # the approved PersonaPlex videos fail them as well (mouth open in the pauses, d' -0.8..0.0, loudness
                              # corr 0.16-0.24) while SyncNet and the eye call them good. The SyncNet gate decides; these are reported.
P_SWAP        = 0.5           # audio-swap decorrelation (joint / residual; the teacher target has every label on every clip)
W_SWAP        = 2.0
W_EXPR        = 1.0           # clip-level expression loss (label rows; audio-swapped rows use W_SWAP)
P_NEUTRAL_CTX = 0.5           # emotional samples start from a neutral motion context
W_PRESERVE    = 1.0           # null row == original adapter
BALANCE_POWER = 0.5           # 1/sqrt(freq) class re-weighting
PREVIEW_CLAMP = 0.0           # clamp for the preview grids (0 = off: show the expression the model really produces)
PREVIEW_OFFSET = 0.0          # diagnostic only: one extra grid with this additive peak offset ON TOP of the LoRA (0 = skip).
                              # Any value > 0 stacks on a LoRA that already reaches 1.1-1.2x the data's expression.
AMP_SWEEP_CFGS = ""           # e.g. "1.5,3": amplitude sweep (clamp OFF) in Section 9; "" = skip
AMP_SWEEP_OFFSETS = ""
SELECT_BY     = "teacher_fit"  # best checkpoint: held-out free-running error against the teacher, gated by raw-motion stability
                              # ("stable_score" for the joint / residual targets)
# ---- the teacher = the emotion LoRA of train_emotion_lora.ipynb whose videos you approved (grid_p0_o0_ecfg4)
TEACHER_CKPT  = None          # None = look for EMOTION_CKPT_NAMES below; or the full path of emotion_adapter_final.pt / best.ckpt
EMOTION_CKPT_NAMES = ("/workspace/emotion_teacher/emotion_adapter_final.pt", "/workspace/emotion_teacher/best.ckpt",
                      "/workspace/emotion_exps/emotion_lora_v3/checkpoints/best.ckpt",
                      "/workspace/emotion_exps/emotion_lora_v3/emotion_adapter_final.pt")
TEACHER_A_CFG, TEACHER_E_CFG, TEACHER_NFE = 3.0, 4.0, 10      # exactly the approved videos: audio cfg 3, emotion cfg 4, no offset
SYNC_MIN_RATIO = 0.90         # SyncNet gate: every emotion keeps >= 90 % of the reference LSE-C (approved videos: >= 0.99 of
                              # their neutral; rejected v5: happy 0.75, disgust 0.84, sad 0.85)
EYE_MIN_RATIO = 0.75          # eye gate: median visible eye >= 75 % of the generator's open eye (V7: sad 0.08, angry 0.61 rejected;
                              # the emotions that looked right: 1.02-1.07; expected without the blinks: sad 0.91, angry 0.87)
RESELECT_PACKS = True         # after training: re-score every packs/stepNNNNNN.pt with the CURRENT metrics, apply the best
EVAL_EVERY    = 500
GRID_EVERY    = 2000          # render a 2x3 emotion grid every N steps (0 = only at the end)
NUM_GPUS      = 1             # >1: torchrun DDP on the visible GPUs
TRACE_OVERRIDE = False        # joint / residual targets only: True = train even though the 05a data trace (Stage A6) is
                              # missing or found the training motion broken (latent / retarget link)
RESTART       = False         # True: delete the run folder and start from scratch (default: resume)

@@LORA_TEST_BLOCK@@
# ============================================================================
if SMOKE_TEST:
    WORK_DIR = WORK_DIR.rstrip("/") + "_smoke"
    MAX_CLIPS, STEPS, WARMUP, BATCH = 240, 1500, 100, 16
    EVAL_EVERY, GRID_EVERY = 250, 0
    UPLOAD_REPO = ""
    print(f"SMOKE TEST: {STEPS} steps, batch {BATCH}, outputs in {WORK_DIR} (no upload).")
elif EARLY_STOP != 0:
    raise SystemExit("EARLY_STOP must be 0 for the full 12,000-step LoRA training (requirement: no early stopping).")
elif STEPS != 12000:
    print(f"WARNING: STEPS = {STEPS}; the requested schedule is the full 12,000 steps.")
print("Configuration loaded. Next: run the helper cell.")
'''
CFG_B = CFG_B.replace("@@LORA_TEST_BLOCK@@\n", config_block("05b"))
assert "@@" not in CFG_B

INTRO_B = r'''
# 05b · Emotion LoRA (12 000 steps, early stopping OFF)

Second of three notebooks (05a → **05b** → 05c). Trains the emotion adapter for the Qwen audio adapter on the single
avatar's data and evaluates it **through the full stage A renderer** from 05a (so an expression the old narrow renderer
would have flattened is judged fairly). `RETARGET = "mean"`, `EARLY_STOP = 0`, all 12 000 steps; every evaluation
keeps a pack, and `reselect_emotion` afterwards picks the best by the stability-gated test-voice score.

**Training target (QWEN_EMOTION_V8, `TARGET = "teacher"`).** The emotion rows are distilled from the PersonaPlex emotion
generator (`train_emotion_lora.ipynb`, audio guidance 3, emotion guidance 4, no offset), the model whose videos lip-sync well
in every emotion. Section 7b lets it speak every training clip under all six emotions; the LoRA learns that motion frame by
frame. The null row stays the original adapter and the context is the base adapter's own free run (open loop, stable). Runs
V3-V5 added an expression displacement to the neutral mouth instead, and that addition is what broke the lip-sync. The
**SyncNet gate** (Section 9c) blocks the export when any emotion loses lip-sync against the original adapter.

**Eyes (V8).** The generator blinks at moments its noise decides (about a third of the sad and angry frames of the approved
video). V7 learned the average of open and shut eyes: half-shut sad and angry eyes. Section 7b therefore finds the generator's
blink frames and the training skips them; its motion is not edited, and the runtime adds the blinks as before. The **eye gate**
(Section 9b3) blocks the export when an emotion does not open its eyes like the generator does between blinks.

**Requires the old emotion checkpoint** (`emotion_adapter_final.pt` or `checkpoints/best.ckpt` of `emotion_lora_v3`): set
`TEACHER_CKPT` or put it in `/workspace/emotion_teacher/`.

**Requires** (from 05a): `data/` and the stage A teacher gate and the stage B1 gate **passed**
(`renderer_ft/teacher_gate.json`, `renderer_early/gate.json`, `renderer_early/renderer_early.pt`). This notebook stops
at once if they are missing or failed. **Output:** `export/emotion_adapter_<RUN_NAME>.pt` → 05c.

Run all cells top to bottom; training runs in the background and resumes from its checkpoint if the pod is interrupted.
'''

LOCATE = r'''
header("Section 5 · Inputs from 05a (data + gated renderers)")
DATA = WORK / "data"
EARLY = WORK / "renderer_early" / "renderer_early.pt"
FT_EXP = WORK / "renderer_ft"
TEST = Path(TEST_WAV) if TEST_WAV else PROJECT / "tools" / "test_question.wav"
if not (DATA / "index.json").exists():
    fail(f"No prepared emotion data at {DATA}: run notebook 05a (Section 7) first.")
_idx = json.loads((DATA / "index.json").read_text())
if _idx["retarget"]["mode"] != RETARGET:
    fail(f"The data was prepared with retarget '{_idx['retarget']['mode']}' but RETARGET = '{RETARGET}': keep 05a and 05b identical.")
ok(f"Emotion data {DATA}: {len(_idx['clips'])} clips, retarget {_idx['retarget']['mode']}, shift {_idx['retarget'].get('shift')}")
for _gate, _what in ((FT_EXP / "teacher_gate.json", "stage A (teacher)"), (WORK / "renderer_early" / "gate.json", "stage B1")):
    if not _gate.exists():
        fail(f"{_what} gate missing ({_gate}): run 05a to the end first.")
    if not json.loads(_gate.read_text()).get("pass"):
        if SMOKE_TEST:
            warn(f"SMOKE: {_what} gate did not pass; continuing (smoke only).")
        else:
            fail(f"{_what} gate FAILED: do not train the LoRA before it passes (05a prints the cause).")
    else:
        ok(f"{_what} gate passed")
if not EARLY.exists():
    fail(f"{EARLY} missing: stage B1 wrote no renderer.")
# The LoRA is judged with the FULL stage A renderer, like the old pipeline. B1 cannot do that job: it never saw this LoRA's motion
# and was distilled with the "replace" blink composite (second pair of brows, neutral eyes, ragged cheeks and lips: V7 run 1).
FULL = FT_EXP / "renderer_avatar_ft.ckpt"
if not FULL.exists():
    fail(f"{FULL} missing: stage A of 05a wrote no renderer.")
ok(f"Evaluation renderer (full, stage A): {FULL}")
(ok if TEST.exists() else warn)(f"Test audio: {TEST}")
'''
