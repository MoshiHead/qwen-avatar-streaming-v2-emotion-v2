"""Stage B2 cells of notebook 05c."""

B2_MD = r'''
## Stage B2 · final narrow renderer on the real LoRA output
`qwen_avatar.train_emotion_renderer --stage final` (resumable: `latest_state.pt` + one pack per evaluation). The first
evaluation block in the log is the **B1 renderer on the new motion** (its failing checks are what B2 fixes); every later one
is gated, and only a passing checkpoint becomes `renderer_emotion_final.pt` (otherwise exit code 3 and no file).
'''

B2_START = r'''
header("Stage B2 · Start the final narrow-renderer distillation")
B2 = WORK / "renderer_final"
B2.mkdir(parents=True, exist_ok=True)
B2_INIT = EARLY
if B2_START_RENDERER and not Path(B2_START_RENDERER).exists():
    fail(f"B2_START_RENDERER does not exist: {B2_START_RENDERER}")
if B2_START_RENDERER or B2_RESUME_FROM_PREVIOUS:
    # The finished renderer of the previous recipe already draws all emotions sharply: refining it is a shorter way than starting at B1
    # again. It is copied once, because renderer_final/ and export/ are overwritten by this run.
    _keep = B1 / "renderer_v8_start.pt"
    _cand = [Path(B2_START_RENDERER)] if B2_START_RENDERER else [B2 / "renderer_emotion_final.pt", WORK / "export" / "renderer_emotion_final.pt"]
    for _c in _cand:
        if _keep.exists() or not _c.exists():
            continue
        _rc_old, _o = psh('"$PY" -c "import torch,sys; e=torch.load(sys.argv[1],map_location=\'cpu\',weights_only=False).get(\'emotion_renderer\') or {}; '
                          'print(\'START\' if e.get(\'gate_pass\') and e.get(\'stage\')==\'final\' and e.get(\'blink_mode\')!=\'motion\' else \'OTHER\')" '
                          + shlex.quote(str(_c)), quiet=True, check=False)
        if _rc_old == 0 and "START" in _o:
            shutil.copyfile(_c, _keep)
        elif B2_START_RENDERER:
            fail(f"{_c} is not a finished 05c renderer of the previous recipe: {_o[-300:]}")
    if _keep.exists():
        B2_INIT = _keep
(ok if B2_INIT != EARLY else warn)(f"stage B2 starts from {B2_INIT.name}" + ("" if B2_INIT != EARLY else
    ": no finished 05c renderer was found on this pod. That works too but the sharp V8 details are learned again: set "
    "B2_START_RENDERER to the renderer notebook 04 streams, or raise B2_STEPS to 30000."))
B2_ARGS = (f'--stage final --emotion_data {shlex.quote(str(DATA))} '
           f'--base {shlex.quote(str(ADAPTER))} --emotion_pack {shlex.quote(str(PACK))} '
           f'--orig "$W/renderer_narrow.pt" --init {shlex.quote(str(B2_INIT))} --teacher {shlex.quote(str(FT_CKPT))} '
           f'--ref "$W/ref.jpeg" --blink "$W/blink_motion.pt" --blink_mode {BLINK_MODE} '
           f'--require_gate {shlex.quote(str(FT_EXP / "teacher_gate.json"))},{shlex.quote(str(B1 / "gate.json"))} '
           f'--out {shlex.quote(str(B2))} --steps {B2_STEPS} --warmup {B2_WARMUP} --batch {B2_BATCH} --lr {B2_LR} '
           f'--eval_every {B2_EVAL_EVERY} --gen_clips {B2_GEN_CLIPS} --gen_cfgs {B2_GEN_CFGS} --n_trans {B2_TRANS} '
           f'--runtime_sessions {B2_RUNTIME_SESSIONS} --mimi "$W/mimi.safetensors" --p_blink {B2_P_BLINK} '
           f'--loss_map {B2_LOSS_MAP} --detail_widths {B2_DETAIL_WIDTHS} --detail_lr {B2_DETAIL_LR if B2_INIT != EARLY else 5e-4} '
           f'--loss_vgg_face {B2_VGG_FACE} --loss_vgg_all {B2_VGG_ALL} --loss_l1_face {B2_LOSS_L1_FACE} '
           f'--loss_temporal {B2_LOSS_TEMPORAL} --default_offset {DEFAULT_OFFSET} --device cuda')
if (B2 / "renderer_emotion_final.pt").exists() and not job_running("renderer_final"):
    # The file existing is NOT enough: it must have been distilled on THIS LoRA pack (weights + runtime defaults), these
    # bank options and this recipe (blink composite, loss mask). 05c v1 reused a B2 renderer from 2026-12-20 for a pack
    # re-trained on 2026-12-23. The renderer stores the hash of its inputs; --check_current compares it.
    _rc_cur, _ = psh(f'"$PY" -u -m qwen_avatar.train_emotion_renderer {B2_ARGS} --check_current', check=False)
    if _rc_cur == 0:
        ok(f"Stage B2 already finished and gated on exactly the current inputs: {B2 / 'renderer_emotion_final.pt'}")
    else:
        _stale = B2.with_name(f"renderer_final_stale_{time.strftime('%Y%m%d_%H%M%S')}")
        shutil.move(str(B2), str(_stale))
        B2.mkdir(parents=True, exist_ok=True)
        warn(f"The existing B2 renderer was distilled from DIFFERENT inputs (pack / bank options / recipe): moved to "
             f"{_stale} (kept for comparison). Re-distilling B2 on the current pack now.")
if not (B2 / "renderer_emotion_final.pt").exists() or job_running("renderer_final"):
    job_start("renderer_final", f'"$PY" -u -m qwen_avatar.train_emotion_renderer {B2_ARGS}'
              + (" --no_gate_exit" if SMOKE_TEST else ""))
'''

B2_WAIT = r'''
header("Stage B2 · Monitor / wait (interrupt = keep it running)")
B2 = WORK / "renderer_final"
rc = job_wait("renderer_final", progress=lambda: (last_match(B2 / "train.log", r"step \d+/\d+") or "")
              .split("] ", 1)[-1][:150], every=120)
print(log_tail(B2 / "train.log", 30))
evs = sorted((B2 / "eval").glob("step_*.png")) if (B2 / "eval").exists() else []
if evs:
    print(f"{evs[-1].name}: rows happy..disgust; columns teacher | student | original narrow")
    show_image(evs[-1], width=700)
rc = job_exit_code("renderer_final")
g = show_gate(B2 / "gate.json", "Stage B2 gate")
FINAL = B2 / "renderer_emotion_final.pt"
if SMOKE_TEST:
    if not FINAL.exists():
        fail("SMOKE: B2 wrote no renderer (see the log): the smoke run cannot continue.")
elif rc == 3 or not (g and g.get("pass")) or not FINAL.exists():
    fail("STAGE B2 GATE FAILED -> no final renderer was written. The failing checks and their causes are printed above "
         "(and in renderer_final/gate.json). Do NOT use renderer_early.pt as a substitute for the real run. Typical causes: "
         "transfer / corr -> more B2_STEPS or capacity; spike / jerk -> bank coverage of the LoRA's peaks (raise "
         "B2_GEN_CLIPS / B2_GEN_CFGS) or B2_LOSS_TEMPORAL; neutral_quality / identity -> lower B2_LR; detail -> eyes / sides are not "
         "as sharp as the full renderer; rest_lips -> closed lips not sharper than before; blink_closed -> eyes stay open in a blink. renderer_final/best_any.pt keeps the best attempt for diagnosis.")
else:
    ok(f"Stage B2 gate passed: {FINAL}")
'''
