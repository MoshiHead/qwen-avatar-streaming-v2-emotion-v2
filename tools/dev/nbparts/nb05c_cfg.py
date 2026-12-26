"""Configuration + text of notebook 05c (stage B2, comparison videos, export)."""
from .cfg import COMMON_CFG
from .stage_tests import config_block

CFG_C = COMMON_CFG + r'''
# ---- stage B2: final narrow renderer, distilled on the REAL output of the trained LoRA
EMOTION_PACK  = None          # None = export/emotion_adapter_<RUN_NAME>.pt from 05b
B2_STEPS      = 20000
B2_WARMUP     = 300
B2_BATCH      = 6             # consecutive FRAME PAIRS per step (+ 1 identity anchor)
B2_LR         = 5e-5          # lower than B1: B2 refines the B1 renderer (neutral quality / identity must not drift)
B2_EVAL_EVERY = 1000
B2_GEN_CLIPS  = 600           # clips run through the trained LoRA (all 5 emotions, guidance 1-3) + the original adapter
B2_GEN_CFGS   = "1.0,1.25"     # guidance values of the LoRA output in the bank. The teacher-target LoRA already gives the full
                              # expression at guidance 1 (05b probe strength 1.04); 2.0 would be ~2x, i.e. distorted teacher frames
                              # that B2 would learn. (The residual LoRAs gave ~0.75x at 1, hence 1.0,1.5,2.0 before.)
B2_TRANS      = 600           # neutral <-> emotion crossfade sequences
# Sharp eyes / blinks / sides of the face (first V8 run of 05c, 2026-12-26). That renderer drew the RIGHT AMOUNT of fine texture in
# the wrong shape (match with the full renderer: eyes 0.42-0.48, surprise blink 0.02, sides 0.39-0.71). Causes: (1) its loss map gave
# the eyes 3 % and the cheeks / under-eyes / sides / jaw edge 0 %; (2) its network has only 8-32 channels from 128 px up.
B2_LOSS_MAP      = "balanced_lips"  # fixed loss share per region: eyes 27, upper face 17, lips 18, chin / cheeks 13, sides 20, background 5 %
B2_DETAIL_WIDTHS = "128,96,64,24"  # extra blocks at 64 / 128 / 256 / 512 px; start = exactly the frames of the renderer it is added to
B2_DETAIL_LR     = 2e-4            # the blocks are already trained when B2 starts from the V8 renderer (5e-4 is used when they are new)
B2_VGG_FACE      = 1.0             # face texture loss. The old weights (100 texture : 5 pixel) made the pixel and the motion loss
B2_VGG_ALL       = 0.1             # 0.0002 % of the total, i.e. switched off. Now ~5 % pixel and ~2 % motion.
B2_LOSS_L1_FACE  = 1500.0
B2_LOSS_TEMPORAL = 1500.0
# Live look (2026-12-26, recordings of all six emotions). The renderer had only ever seen speech, blinks of the neutral face and
# neutral <-> emotion crossfades. Live it must also draw closed lips, the resting face and changes between any two emotions, and
# there it was soft or snapped. These sessions run through the real streaming engine and are added to the bank.
B2_RUNTIME_SESSIONS = 360          # 4 x each of the 30 emotion changes in a pause / 4 x with the first word / 4 x inside a sentence
B2_P_BLINK          = 0.30         # share of training frames inside a blink
B2_RESUME_FROM_PREVIOUS = True     # start from the newest finished 05c renderer (this pod or its export/ folder), else from B1
B2_START_RENDERER = None           # or the path of a renderer_emotion_final.pt to start from (e.g. the V8 one that notebook 04 streams)
BLINK_MODE    = "motion"      # teacher blink. "motion": the eyelids of EVERY emotion really close and disgust squints less far
                              # (qwen_avatar/eye_blink.py). The other modes, for reference:
                              # "replace" (what B1 / the earlier B2 used) overwrites the eye ellipses
                              # with the NEUTRAL blink latent: that draws a SECOND eyebrow on happy / surprise (the ellipse
                              # reaches the neutral brow height) and neutral eyes on every emotion. "delta" (V8) only adds the
                              # eyelid motion of the NEUTRAL blink: the wide surprise eyes never closed. "auto" = inherit B1's mode (= replace).
VIDEO_SECONDS = 10.0          # length of the comparison videos
VIDEO_CFG     = None          # None = the pack's default guidance (what the service uses); or e.g. 2.0
PACK_OFFSET   = 0.0           # display offset written into a TUNED COPY of the pack (None = use the 05b pack as it is).
                              # MUST be 0: the residual LoRA already outputs the data's whole expression; any offset stacks a
                              # second copy (1.0 -> ~2.2x, 0.5 -> ~1.65x): mouth held open, lip movement ~0.4-0.7x on
                              # happy / surprise / disgust (05b v1 / 05c v1 test reports). B2's bank, the comparison videos
                              # and notebook 04 all read this one value from the pack: the LoRA weights are not changed.
PACK_CLAMP    = 35.0          # motion clamp of the tuned copy (None = keep 16). 05b's diagnose: raw motion is far inside
                              # the renderer-safe range (22.8 vs 31.8) while the clamp of 16 flattens happy / surprise /
                              # disgust peaks, i.e. holds the mouth pose instead of letting it move with the speech.

@@FINAL_TEST_BLOCK@@
# ============================================================================
if SMOKE_TEST:
    WORK_DIR = WORK_DIR.rstrip("/") + "_smoke"
    B2_STEPS, B2_WARMUP, B2_EVAL_EVERY, B2_GEN_CLIPS, B2_TRANS, B2_RUNTIME_SESSIONS = 200, 20, 100, 40, 40, 30
    VIDEO_SECONDS = 6.0
    FINAL_TEST_SECONDS = 6
    UPLOAD_REPO = ""
    print("SMOKE TEST: B2 200 steps; gates print but do not stop the run. The smoke renderer is not for streaming.")
print("Configuration loaded. Next: run the helper cell.")
'''
CFG_C = CFG_C.replace("@@FINAL_TEST_BLOCK@@\n", config_block("05c"))
assert "@@" not in CFG_C

INTRO_C = r'''
# 05c · Final narrow renderer (stage B2) + six-emotion comparison videos

Third of three notebooks (05a → 05b → **05c**). Distils the **final** narrow renderer from the stage A teacher on the
*real output of the trained LoRA*, then proves it on videos.

**B2 motion bank.** Real retargeted emotion clips (natural onsets / offsets, strength 0.6-1.3) · the **real LoRA
output** for all five emotions at guidance 1-2, built through the exact runtime path (guidance → clamp → motion gain →
denorm; the display offset is 0) · the original adapter's talking motion (keeps neutral quality and identity) · smoothstep
crossfades neutral ↔ emotion (0.3-1.5 s) · ≤ ~10 % synthetic offsets · **live sessions** through the real streaming engine:
closed lips after a sentence, the resting face, all 30 emotion changes. Start = the newest finished 05c renderer (else B1); `motion_mean / motion_std /
base_frame` stay frozen at `renderer_narrow.pt`'s values (the script refuses to continue otherwise). A **range guard**
(raw motion range of the bank, stored in the renderer and applied by the engine) keeps the renderer from ever seeing a
motion it was not trained on, the suspected cause of the happy / surprise flicker.

**Sharp eyes, blinks and face edge.** Every face region has a fixed share of the loss (`renderer_regions.py`) and the renderer has
an extra high-resolution branch (`student/renderer.py`). Every evaluation prints `detail match with the teacher` at 512 px, open
eyes, blinks, shut eyes and closed lips (`rest`). The line `INIT detail match …` shows the renderer it starts from: **the `rest` lips
must climb above it and `eye still visible in a blink` for surprise must fall below 15 % within the first 4000 steps; if they do
not, interrupt the run and send the log.**

**Gates.** B2 gate (every evaluation; no renderer is written unless one passes) → **video gate** on the rendered
comparison videos (same audio, same motion): expression transfer / shape per region vs the teacher, teacher visibility,
spikes / flicker / energy, neutral quality. A failed gate stops the notebook and names the actual cause.

**Deliverables.** `export/renderer_emotion_final.pt` (+ `.json`), `videos/*_<emotion>_teacher_original_final.mp4`
(three panels: full teacher renderer | original narrow | **final narrow**, same audio), contact sheets, gate reports.
'''

LOCATE_C = r'''
header("Section 5 · Inputs (everything from 05a and 05b)")
DATA = WORK / "data"
FT_EXP = WORK / "renderer_ft"
FT_CKPT = FT_EXP / "renderer_avatar_ft.ckpt"
B1 = WORK / "renderer_early"
EARLY = B1 / "renderer_early.pt"
TEST = Path(TEST_WAV) if TEST_WAV else PROJECT / "tools" / "test_question.wav"
if EMOTION_PACK:
    PACK = Path(EMOTION_PACK)
else:
    _c = sorted((WORK / "export").glob(f"emotion_adapter_{RUN_NAME}.pt")) if (WORK / "export").is_dir() else []
    PACK = _c[-1] if _c else None
for _p, _what in ((DATA / "index.json", "prepared emotion data (05a)"), (FT_CKPT, "stage A teacher (05a)"),
                  (EARLY, "stage B1 renderer (05a)"), (PACK, "emotion LoRA pack (05b export)")):
    if _p is None or not Path(_p).exists():
        fail(f"{_what} missing ({_p}): run the earlier notebook to the end first.")
for _gate, _what in ((FT_EXP / "teacher_gate.json", "stage A teacher"), (B1 / "gate.json", "stage B1")):
    if not json.loads(_gate.read_text()).get("pass"):
        if SMOKE_TEST:
            warn(f"SMOKE: {_what} gate did not pass; continuing (smoke only).")
        else:
            fail(f"{_what} gate FAILED: finish it in 05a before stage B2.")
rc, out = psh(f'"$PY" -c "import torch,sys,json; p=torch.load(sys.argv[1],map_location=\'cpu\',weights_only=False); '
              f'print(\'PACK \'+json.dumps({{\'type\':p.get(\'type\'),\'step\':p.get(\'step\'),\'target\':(p.get(\'args\') or {{}}).get(\'target\'),\'select_by\':(p.get(\'eval\') or {{}}).get(\'select_by\'),\'base\':p[\'base\'].get(\'sha256\')}}))" '
              f'{shlex.quote(str(PACK))}', quiet=True)
_meta = json.loads(next(l for l in out.splitlines() if l.startswith("PACK "))[5:])
if _meta["type"] != "qwen_avatar_emotion_adapter":
    fail(f"{PACK} is not an emotion adapter pack")
if _meta["target"] == "teacher" and _meta["select_by"] != "teacher_fit":
    fail(f"This pack (step {_meta['step']}) was picked by '{_meta['select_by']}', not by its fit to the teacher: it is the half-trained "
         "checkpoint of the first V7 run. Re-run 05b (Sections 9 and 10; nothing is re-trained) and come back.")
if _meta["base"] and _meta["base"] != ADAPTER_SHA:
    fail("This emotion adapter was trained on a different base adapter than the one configured here.")
if PACK_OFFSET is not None or PACK_CLAMP is not None:
    # a TUNED COPY (the 05b export stays untouched): only the runtime defaults change, the LoRA weights are identical
    _tuned = WORK / "export" / f"emotion_adapter_{RUN_NAME}_tuned.pt"
    _tuned.parent.mkdir(parents=True, exist_ok=True)
    psh(f'"$PY" -m qwen_avatar.pack_defaults --pack {shlex.quote(str(PACK))} --out {shlex.quote(str(_tuned))}'
        + (f" --offset {PACK_OFFSET}" if PACK_OFFSET is not None else "")
        + (f" --clamp {PACK_CLAMP}" if PACK_CLAMP is not None else ""), quiet=False)
    PACK = _tuned
ok(f"emotion pack {PACK.name} (step {_meta['step']}) | teacher {FT_CKPT.name} | B1 {EARLY.name} | data {DATA}")
(ok if TEST.exists() else warn)(f"Test audio: {TEST}")
'''
