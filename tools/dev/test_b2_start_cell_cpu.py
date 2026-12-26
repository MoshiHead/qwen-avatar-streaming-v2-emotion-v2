"""CPU check of 05c's 'Start the final narrow-renderer distillation' cell: which renderer B2 starts from, and that the command it
builds is accepted by the real trainer's argument parser.

    python tools/dev/test_b2_start_cell_cpu.py
"""
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "dev"), str(ROOT / "src" / "niloys")]
from nbparts.nb05c_b2 import B2_START      # noqa: E402
from nbparts.nb05c_cfg import CFG_C        # noqa: E402

n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


cfg = {}
for ln in CFG_C.splitlines():                       # only the plain B2 settings; the rest of the cell needs the pod
    if re.match(r"^(B2_\w+|BLINK_MODE)\s*=", ln):
        exec(ln, cfg)


def run_cell(work, stale=False):
    """Runs the cell with the pod helpers replaced; -> (the job command, the B2 folder, printed messages)."""
    jobs, said = [], []

    def psh(cmd, quiet=False, check=False, **k):
        if "--check_current" in cmd:
            return (5 if stale else 0), ""
        a = shlex.split(cmd.replace('"$PY"', shlex.quote(sys.executable)))
        r = subprocess.run(a, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr
    g = {**cfg, "WORK": work, "B1": work / "renderer_early", "EARLY": work / "renderer_early" / "renderer_early.pt", "DATA": work / "data",
         "ADAPTER": work / "a.pt", "PACK": work / "p.pt", "FT_CKPT": work / "t.ckpt", "FT_EXP": work / "ft", "DEFAULT_OFFSET": 0.0, "Path": Path, "fail": lambda m: (_ for _ in ()).throw(RuntimeError(m)),
         "SMOKE_TEST": False, "header": lambda *a: None, "ok": said.append, "warn": said.append, "psh": psh, "shlex": shlex,
         "shutil": shutil, "time": time, "job_running": lambda n: False, "job_start": lambda n, c: jobs.append(c)}
    exec(B2_START, g)
    return jobs, g["B2"], said


def pack(path, **er):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"emotion_renderer": {"gate_pass": True, **er}}, path)


tmp = Path(tempfile.mkdtemp(prefix="b2cell_"))
try:
    w = tmp / "a b"                                  # a path with a space
    (w / "renderer_early").mkdir(parents=True)
    jobs, _, _ = run_cell(w)
    check("fresh pod: B2 starts from the B1 renderer", len(jobs) == 1 and "renderer_early.pt" in jobs[0] and "v8_start" not in jobs[0])
    pack(w / "renderer_final" / "renderer_emotion_final.pt", stage="final", blink_mode="delta")
    jobs, b2, said = run_cell(w, stale=True)
    check("a finished renderer of the OLD recipe: kept, moved aside, and B2 starts from its copy",
          len(jobs) == 1 and "renderer_v8_start.pt" in jobs[0] and (w / "renderer_early" / "renderer_v8_start.pt").exists()
          and not (b2 / "renderer_emotion_final.pt").exists() and any(w.glob("renderer_final_stale_*/renderer_emotion_final.pt")), str(said))
    pack(w / "renderer_final" / "renderer_emotion_final.pt", stage="final", blink_mode="motion")
    before = (w / "renderer_early" / "renderer_v8_start.pt").read_bytes()
    jobs, _, _ = run_cell(w)
    check("a finished renderer of the NEW recipe is reused: no job, the start file is unchanged",
          not jobs and (w / "renderer_early" / "renderer_v8_start.pt").read_bytes() == before)
    v = tmp / "v"
    (v / "renderer_early").mkdir(parents=True)
    pack(v / "renderer_final" / "renderer_emotion_final.pt", stage="final", blink_mode="motion")
    jobs, _, _ = run_cell(v, stale=True)
    check("a renderer of the new recipe is never mistaken for the old one", "renderer_early.pt" in jobs[0])
    x = tmp / "x"
    (x / "renderer_early").mkdir(parents=True)
    pack(x / "export" / "renderer_emotion_final.pt", stage="final", blink_mode="delta")
    jobs, _, _ = run_cell(x)
    check("only export/ holds the V8 renderer: it is found there", "renderer_v8_start.pt" in jobs[0] and "--detail_lr 0.0002" in jobs[0])
    y = tmp / "y"
    (y / "renderer_early").mkdir(parents=True)
    cfg["B2_START_RENDERER"] = str(x / "export" / "renderer_emotion_final.pt")
    jobs, _, _ = run_cell(y)
    check("B2_START_RENDERER points anywhere", "renderer_v8_start.pt" in jobs[0] and (y / "renderer_early" / "renderer_v8_start.pt").exists())
    cfg["B2_START_RENDERER"] = str(tmp / "missing.pt")
    try:
        run_cell(y)
        bad = False
    except RuntimeError:
        bad = True
    cfg["B2_START_RENDERER"] = None
    check("... and a wrong path stops at once instead of silently starting elsewhere", bad)
    import qwen_avatar.train_emotion_renderer as TR  # noqa: E402
    known = set(re.findall(r'add_argument\("(--\w+)"', Path(TR.__file__).read_text(encoding="utf-8")))
    used = set(re.findall(r"(--\w+)", jobs[0]))
    check("every option of the command exists in the trainer", used <= known, str(sorted(used - known)))
    check("no empty or unformatted value in the command", "{" not in jobs[0] and "None" not in jobs[0])
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print(f"\nALL {n_ok} B2 START-CELL CHECKS PASSED")
