#!/usr/bin/env bash
# scripts/prepare_emotion_teacher.sh -- public parts of the PersonaPlex emotion generator (05b teacher, QWEN_EMOTION_V7):
#   weights/teacher/generator.ckpt, wav2vec2-base-960h/   cbsjtu01/IMTalker
#   weights/teacher/style_lora.ckpt                        niloy629/hdtf_preprocess (sha256-checked live-winner style LoRA)
#   weights/teacher/syncnet_v2.model                       VGG SyncNet (sha256-checked), the lip-sync judge
# The trained emotion LoRA itself is yours: see TEACHER_CKPT in notebook 05b.   --syncnet_only: just the last file.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -x "$PY" ] || { echo "ERROR: no Python env: run scripts/setup_env.sh first" >&2; exit 1; }
"$PY" - "$W/teacher" "${1:-}" <<'PYEOF'
import os, shutil, sys
from pathlib import Path
from qwen_avatar.syncnet_eval import SYNCNET_SHA256, SYNCNET_URL, download_checked, sha256_file
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
download_checked(SYNCNET_URL, out / "syncnet_v2.model", SYNCNET_SHA256)
if sys.argv[2] != "--syncnet_only":
    from huggingface_hub import hf_hub_download
    for f in ("generator.ckpt", "wav2vec2-base-960h/config.json", "wav2vec2-base-960h/pytorch_model.bin",
              "wav2vec2-base-960h/preprocessor_config.json"):
        if not (out / f).exists():
            hf_hub_download("cbsjtu01/IMTalker", f, local_dir=str(out), token=False)
    st, want = out / "style_lora.ckpt", "f34de1bd748857bc802102da578046bb10bd5f664460607d9c785ff35922e52f"
    if not (st.exists() and sha256_file(st) == want):
        p = hf_hub_download("niloy629/hdtf_preprocess", "live_winner/lora/ditto_blink_lora_withaudio_r64_096_continue_2h_last.ckpt",
                            repo_type="dataset", token=os.environ.get("HF_TOKEN") or False)
        if sha256_file(p) != want:
            raise SystemExit("style LoRA sha256 mismatch")
        shutil.copyfile(p, st)
print("EMOTION TEACHER ASSETS READY in", out)
PYEOF
