"""Runtime avatar engine: 80 ms of TTS audio -> motion -> frames. PersonaPlex is not loaded.

    audio step t (1920 samples)
      -> streaming Mimi encoder latent + sub-frame energies      (features.MimiFeatureStream)
      -> stack of the last context+1 feature vectors             (features.ContextStack)
      -> CausalMotionStudent via the try19 sampler                (CUDA graph, gain, crossfade)
      -> motion [2,32] of step t-L
      -> DistilledRenderer (fp16, learned blink phase)           -> 2 frames 512x512

The student, its CUDA-graphed sampler and the renderer loader are the shipped try19 code,
imported unchanged; only the input features differ.

Emotion (optional, QWEN_EMOTION_V1, notebooks/05 + 06): with `emotion_pack` the student is the
EmotionMotionStudent (base adapter + merged emotion LoRA, qwen_avatar/emotion.py). It runs the SAME
try19 sampler and CUDA graph; every step computes [original, emotion] rows and returns
original + cfg * (emotion - original). The label / guidance / strength live in model buffers, so
set_emotion() switches live without re-capturing the graph (applied by the producer thread between
steps, with the barge-in crossfade). Without `emotion_pack` nothing changes.

Idle hold (2026-12-26). The student remembers 128 steps (10.24 s). When a silence lasts longer, no speech is left in that
memory. The original adapter stays calm then; with an emotion pack (trained on clips that are all speech) the lips start to move
by themselves, up to the motion of real speech, and the next words are articulated too weakly. So after `idle_hold_s` of silence the student's
state is frozen at that calm moment: the face rests (the renderer keeps blinking) and the next words start from a state that
still holds the last speech.

Closed lips (`lip_rest`, 2026-12-26). The pose the student rests in after a sentence often has the lips a little apart, and the
hold would keep it. qwen_avatar/lip_rest.py reads the lip gap from the motion and closes it while the avatar is silent.

Warm emotions (`warm_emotions`, 2026-12-26). All six emotions run side by side (EmotionMotionStudent.enable_warm); set_emotion()
fades from the shown one to the new one in FADE_FRAMES. Both follow the speech, so the lips keep articulating during a switch and
the new face is complete after ~0.7 s (before: 1-2 s, the old label was still in the student's memory).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import threading

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NILOYS = HERE.parent
os.environ.setdefault("DESIGN_A_DIR", str(NILOYS))
for _p in (str(NILOYS), str(NILOYS / "live")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import imtalker_try19_student_live as t19                       # noqa: E402
from qwen_avatar.features import (ContextStack, MimiFeatureStream,  # noqa: E402
                                  load_mimi_encoder)
from qwen_avatar.timeline import STEP                          # noqa: E402


class AudioMotionEngine:
    def __init__(self, student_ckpt: str, renderer_path: str, mimi_path: str, device: str = "cuda",
                 motion_gain: float | None = None, blend_frames: int = 6, warmup: bool = True,
                 emotion_pack: str | None = None, emotion: str | None = None,
                 emotion_cfg: float | None = None, emotion_strength: float | None = None,
                 emotion_offset: float | None = None, emotion_clamp: float | None = None,
                 idle_hold_s: float = 0.0, close_lips: bool = False, warm_emotions: bool = False):
        self.idle_steps = int(np.ceil(float(idle_hold_s) / 0.08)) if idle_hold_s and idle_hold_s > 0 else 0     # 0 = off (offline tools); the service: 1 s
        self._quiet, self._idle = 0, None
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            # "cuda" -> "cuda:N": torch.cuda.set_device() (used by the service's producer
            # thread) refuses a device without an index.
            self.device = torch.device("cuda", torch.cuda.current_device())
        if self.device.type != "cuda":
            # The CUDA-graph student path and the fp16 renderer are CUDA-only.
            t19.STUDENT_GRAPH = False
            t19.RENDER_FP16 = False
        pack = torch.load(student_ckpt, map_location="cpu", weights_only=False)
        af = pack.get("audio_features")
        if not af:
            raise SystemExit(f"{student_ckpt} is not an audio student (no 'audio_features'); "
                             "the Helium student cannot be driven by audio")
        self.k = int(af["context"])
        self.L = int(af["lookahead"])
        self.emotion_pack = None
        self._emo_lock = threading.Lock()
        self._emo_pending: dict | None = None
        if emotion_pack:
            from qwen_avatar import emotion as EMO
            self._EMO = EMO
            model, cfg, _bp, epack = EMO.load_emotion_student(student_ckpt, emotion_pack, self.device,
                                                             motion_clamp=emotion_clamp)
            self.emotion_pack = str(emotion_pack)
            d = epack.get("defaults") or {}
            stored_clamp = float(epack.get("motion_clamp") or 0.0)
            self.emo = {"emotion": EMO.emotion_name(EMO.emotion_index(d.get("emotion", "none"))),
                        "cfg": float(d.get("cfg_scale", 1.5)), "strength": float(d.get("strength", 1.0)),
                        "offset": float(d.get("offset", 0.0)),
                        "clamp": stored_clamp if emotion_clamp is None else max(0.0, float(emotion_clamp))}
            self.emo_offsets = EMO.offset_table(model).to(self.device)            # [7,32] raw avatar units
            _eff_off = float(emotion_offset) if emotion_offset is not None else self.emo["offset"]
            if _eff_off > 0 and (epack.get("args") or {}).get("target", "residual") in ("residual", "joint", "teacher"):
                # the residual LoRA already produces the data's whole expression; the display offset adds a second
                # copy on top (pack default 1.0 -> ~2x: distorted happy / surprise / disgust, mouth held open)
                print(f"[qwen_avatar] WARNING: display offset {_eff_off:g} on a residual-target emotion pack "
                      f"stacks a second copy of the expression on the LoRA's own (~{1 + _eff_off:.1f}x). Use offset 0 "
                      f"(AVATAR_EMOTION_OFFSET=0, or re-export the pack with qwen_avatar.pack_defaults --offset 0).",
                      flush=True)
            self.emo_eval ={k: v for k, v in (epack.get("eval") or {}).items() if not isinstance(v, dict)}
            self.emo_step = epack.get("step")
            self._off_cur = torch.zeros(32, device=self.device)
            self.set_emotion(emotion if emotion not in (None, "") else self.emo["emotion"],
                             cfg=emotion_cfg if emotion_cfg is not None else self.emo["cfg"],
                             strength=emotion_strength if emotion_strength is not None else self.emo["strength"],
                             offset=emotion_offset if emotion_offset is not None else self.emo["offset"],
                             blend=False)
        else:
            model, cfg = t19.load_student(student_ckpt, self.device)
        if cfg.helium_dim != int(af["feat_dim"]) * (self.k + 1):
            raise SystemExit(f"feature size mismatch: student {cfg.helium_dim} vs "
                             f"{af['feat_dim']}x{self.k + 1}")
        self.model, self.cfg = model, cfg
        if self.emotion_pack and warm_emotions:
            model.enable_warm()
        if self.emotion_pack:
            self._apply_emotion()                       # start label / guidance into the buffers
        self.gain = float(motion_gain) if motion_gain is not None else float(pack.get("suggested_gain", 1.0))
        self.blend_frames = int(blend_frames)
        # jump_thresh=inf: no automatic crossfades; force_blend() is used on barge-in.
        self.sampler = t19.make_student_sampler(model, cfg, blend_frames=self.blend_frames,
                                                jump_thresh=float("inf"), mouth_close=0.0,
                                                ref_x=None, motion_gain=self.gain)
        self.holder = SimpleNamespace(device=self.device, stream_state=None, abs_frame=0)
        want = af.get("mimi_sha256")
        if want:
            from qwen_avatar.extract_features import file_sha256
            have = file_sha256(mimi_path)
            if have != want:
                print(f"[qwen_avatar] WARNING: {mimi_path} (sha256 {have[:12]}) is not the Mimi the "
                      f"adapter was trained with ({want[:12]}); lip sync will be degraded", flush=True)
        self.fx = MimiFeatureStream(load_mimi_encoder(mimi_path, self.device), self.device)
        self.ctx = ContextStack(self.k, torch.tensor(af["pad"], dtype=torch.float32, device=self.device))
        if close_lips:
            from qwen_avatar.lip_rest import FILE, LipRest
            if FILE.is_file():
                self.lips = LipRest.load(device=self.device, lookahead=self.L)
            else:
                print(f"[qwen_avatar] WARNING: {FILE} is missing: the lips are not closed in silence", flush=True)
            if self.lips is not None and not self.lips.fits(model.motion_mean):
                print("[qwen_avatar] WARNING: lip_rest.json was fitted on another avatar's motion: the lips are not closed in "
                      "silence (re-fit with python -m qwen_avatar.lip_rest)", flush=True)
                self.lips = None
        self.D = t19.load_distilled_renderer(renderer_path, self.device)
        self.r_dtype = next(self.D.parameters()).dtype
        self.blink_len = int(getattr(self.D.cfg, "blink_len", 0) or 0)
        self.guard = self._load_guard(renderer_path)
        self.render_cursor = 0
        self.timing = {"feat_student_ms": 0.0, "render_ms": 0.0}
        print(f"[qwen_avatar] engine ready: context={self.k} lookahead={self.L} "
              f"({self.L * 80} ms) gain={self.gain:.2f} blend={self.blend_frames}f "
              f"blink_len={self.blink_len} device={self.device} renderer={Path(renderer_path).name} "
              f"emotion={self.emotion_info() if self.emotion_pack else 'off'}", flush=True)
        if warmup:
            self.warmup()

    def _load_guard(self, renderer_path):
        """QWEN_EMOTION_V4 renderers carry the RAW motion range they were distilled on. The same clamp is
        applied before the renderer, so it never sees a motion outside its training range (a peak it
        was not trained on is what makes frames flicker or vanish). Older renderers: no guard."""
        rp = torch.load(renderer_path, map_location="cpu", weights_only=False)
        er = rp.get("emotion_renderer") or {}
        if (er.get("blink") or {}).get("closed") and self.blink_len > 0:
            from qwen_avatar.eye_blink import BlinkOrder                # a renderer whose blinks close every emotion's eyes
            self.blinks = BlinkOrder(self.blink_len, er["blink"]["closed"])
        g = er.get("range_guard")
        if not g:
            return None
        lo, hi = (torch.tensor(x, dtype=self.r_dtype, device=self.device) for x in g)
        print(f"[qwen_avatar] renderer range guard active (raw motion within [{float(lo.min()):.1f}, "
              f"{float(hi.max()):.1f}])", flush=True)
        return lo, hi

    def reset(self) -> None:
        self._quiet, self._idle = 0, None
        self._silent = 0
        if self.lips is not None:
            self.lips.reset()
        if self._fade is not None:                              # a new session starts with the emotion fully there
            self.model.set_runtime(emotion=self.emo["emotion"])
            self._fade = None
        self.fx.reset()
        self.ctx.reset()
        self.holder.stream_state = None
        self.holder.abs_frame = 0

    @torch.no_grad()
    def step(self, pcm: np.ndarray) -> torch.Tensor:
        """float32 [1920] (audio step t) -> motion [2,32] of step t-L (device tensor)."""
        t0 = time.perf_counter()
        if self.emotion_pack and self._emo_pending is not None:
            self._apply_emotion()
        x = torch.from_numpy(np.ascontiguousarray(pcm, dtype=np.float32)).to(self.device)
        z = self.ctx.push(self.fx.step(x))                  # always: the encoder stays in sync with the audio
        quiet = float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64)))) < self.IDLE_RMS
        if self._fade is not None:
            self._fade_step()
        motion = self._student_step(z, quiet=quiet)
        if self.emotion_pack:
            motion = self._display_offset(motion)
        self._silent = self._silent + 1 if quiet else 0     # unlike _quiet not restarted by an emotion change: the lips stay shut
        if self.lips is not None:
            motion = self.lips.apply(motion, self._silent)
        self.timing["feat_student_ms"] = (time.perf_counter() - t0) * 1000.0
        return motion

    IDLE_RMS = 0.003                                         # ~ -50 dBFS: digital silence and the TTS noise floor
    FADE_FRAMES = 18                                         # 720 ms between two emotions (warm emotions); 12 looked like a snap
    _fade, _fading = None, False                             # (weights at the start, target label, frames done)
    blinks = None                                            # eye_blink.BlinkOrder; None = the renderer's plain blink loop
    lips, _silent = None, 0                                  # closed lips in silence (lip_rest.LipRest); off by default
    idle_steps, _quiet, _idle = 0, 0, None                   # hold off unless the constructor sets it
    _IDLE_KEYS = (t19.K_KEY, t19.V_KEY, t19.F_KEY, t19.PM_KEY, t19.N_KEY, "_student_gain_mu")

    def _fade_step(self) -> None:
        """Emotion weights of the next two frames (smoothstep from the weights shown now to the new emotion)."""
        start, label, n = self._fade
        k = ((torch.arange(2, device=start.device) + n + 1) / self.FADE_FRAMES).clamp(max=1.0)[:, None]
        k = k * k * (3.0 - 2.0 * k)
        target = torch.zeros_like(start)
        target[label] = 1.0
        self.model.set_weights(start[None] * (1.0 - k) + target[None] * k)
        self._fading = True
        self._fade = (start, label, n + 2) if n < self.FADE_FRAMES else None       # the last call sets both frames to 1

    def _student_step(self, z: torch.Tensor, quiet: bool) -> torch.Tensor:
        """One student step, with the idle hold (module docstring): from the idle_steps-th silent step on, every step is computed
        from the same state and the same input, so nothing can build up."""
        self._quiet = self._quiet + 1 if quiet else 0
        if not quiet:
            self._idle = None
        elif self.idle_steps and self._idle is None and self._quiet >= self.idle_steps and isinstance(self.holder.stream_state, dict):
            ss = self.holder.stream_state
            self._idle = ({k: ss[k] for k in self._IDLE_KEYS if k in ss}, z.clone())
            self.force_blend()                               # glide into the resting pose
        if self._idle is None:
            return self.sampler(self.holder, z, 2)[0]
        state, z0 = self._idle
        # both frames of the pair must be the same pose, or the pair would repeat as a 12.5 Hz flicker: the sampler runs without
        # its crossfade, the pose is averaged, then the running crossfade is applied to it
        ss = self.holder.stream_state
        left, start, last = int(ss.get(t19.BLEND_LEFT, 0) or 0), ss.get(t19.BLEND_FROM), ss.get(t19.LAST_KEY)
        self.holder.stream_state = {**ss, t19.BLEND_LEFT: 0, t19.BLEND_FROM: None}
        motion = self.sampler(self.holder, z0, 2)[0]
        motion = motion.mean(0, keepdim=True).expand_as(motion).clone()
        if self._fading and ss.get(t19.LAST_KEY) is not None:       # a fade inside the hold: no 12.5 Hz staircase
            motion[0] = 0.5 * (motion[0] + ss[t19.LAST_KEY].view(-1).to(motion.dtype))
            self._fading = self._fade is not None
        if left > 0 and start is not None:
            w = ((torch.arange(2, device=motion.device) + self.blend_frames - left + 1) / self.blend_frames).clamp(0, 1)[:, None]
            w = (w * w * (3.0 - 2.0 * w)).to(motion.dtype)
            motion = start.view(1, -1).to(motion.dtype) * (1.0 - w) + motion * w
            left = max(0, left - 2)
        self.holder.stream_state = {**self.holder.stream_state, **state, t19.LAST_KEY: motion[-1].detach().clone(),
                                    t19.BLEND_LEFT: left, t19.BLEND_FROM: start if left > 0 else None}
        return motion

    # ------------------------------------------------------------ emotion (optional)
    def set_emotion(self, emotion=None, cfg: float | None = None, strength: float | None = None,
                    offset: float | None = None, clamp: float | None = None,
                    blend: bool = True) -> dict:
        """Thread-safe request; applied by the thread that runs step() before its next step.
        emotion: neutral|happy|sad|angry|surprise|disgust|none (none = the original adapter).
        clamp: normalized motion clamp override (0 = off) -- raise it when the pack's clamp is
        cutting the expression although the raw motion is inside the renderer-safe range."""
        if not self.emotion_pack:
            raise RuntimeError("no emotion adapter loaded (start the service with --emotion_pack)")
        req = {}
        if emotion is not None:
            req["emotion"] = self._EMO.emotion_name(self._EMO.emotion_index(emotion))   # validates
        if cfg is not None:
            req["cfg"] = float(min(max(float(cfg), 0.0), 6.0))
        if strength is not None:
            req["strength"] = float(min(max(float(strength), 0.0), 3.0))
        if offset is not None:
            req["offset"] = float(min(max(float(offset), -1.0), 2.0))
        if clamp is not None:
            req["clamp"] = float(min(max(float(clamp), 0.0), 64.0))
        req["blend"] = bool(blend)
        with self._emo_lock:
            cur = dict(self._emo_pending or {})
            cur.update(req)
            cur["blend"] = cur.get("blend", False) or req["blend"]
            self._emo_pending = cur
        return {**self.emo, **{k: v for k, v in req.items() if k != "blend"}}

    def _apply_emotion(self) -> None:
        with self._emo_lock:
            req, self._emo_pending = self._emo_pending, None
        if not req:
            return
        warm = getattr(self.model, "warm", False)
        new = req.get("emotion", self.emo["emotion"]) != self.emo["emotion"]
        fade = warm and new and bool(req.get("blend"))
        changed = any(k in req and req[k] != self.emo.get(k) for k in ("emotion", "cfg", "strength")[1 if warm else 0:])
        for k in ("emotion", "cfg", "strength", "offset", "clamp"):
            if k in req:
                self.emo[k] = req[k]
        start = self.model.rt_weights[-1].clone() if warm else None
        self.model.set_runtime(emotion=self.emo["emotion"], cfg_scale=self.emo["cfg"],
                               strength=self.emo["strength"], clamp=self.emo.get("clamp"))
        if fade:
            self.model.set_weights(start[None])
            self._fade = (start, self._EMO.emotion_index(self.emo["emotion"]), 0)
        elif new:
            self._fade = None                                   # a hard cut was asked for
        elif self._fade is not None:
            self.model.set_weights(start[None])                 # same emotion again: the running fade goes on
        if changed:
            self._quiet, self._idle = 0, None               # let the new face settle, then hold it
        if changed and req.get("blend"):
            self.force_blend()
        print(f"[qwen_avatar] emotion -> {self.emotion_info()}", flush=True)

    def _display_offset(self, motion: torch.Tensor) -> torch.Tensor:
        """PersonaPlex's emotion_offset lever: + offset * data-driven expression offset of the
        current label (raw avatar units), eased in/out (~0.5 s) so a change never jumps."""
        e = self._EMO.emotion_index(self.emo["emotion"])
        target = self.emo_offsets[e] * float(self.emo["offset"])
        a_ = self._EMO.OFFSET_EASE
        self._off_cur.mul_(1.0 - a_).add_(target, alpha=a_)
        if float(self._off_cur.abs().max()) < 1e-6:
            return motion
        return motion + self._off_cur.to(motion.dtype)

    def emotion_info(self) -> dict | None:
        if not self.emotion_pack:
            return None
        return {"emotion": self.emo["emotion"], "cfg": self.emo["cfg"], "strength": self.emo["strength"],
                "offset": self.emo["offset"], "clamp": self.emo.get("clamp"),
                "pack": Path(self.emotion_pack).name, "step": self.emo_step,
                "pending": self._emo_pending is not None,
                "emotions": ["none", "neutral", "happy", "sad", "angry", "surprise", "disgust"]}

    def force_blend(self) -> None:
        """Crossfade the next frames from the last shown pose (barge-in, discontinuity, emotion change)."""
        ss = self.holder.stream_state
        if not isinstance(ss, dict) or ss.get(t19.LAST_KEY) is None or self.blend_frames <= 0:
            return
        ss = dict(ss)
        ss[t19.BLEND_FROM] = ss[t19.LAST_KEY].clone()
        ss[t19.BLEND_LEFT] = self.blend_frames
        self.holder.stream_state = ss

    @torch.no_grad()
    def render(self, motion: torch.Tensor) -> np.ndarray:
        """[n,32] motion -> uint8 RGB [n,H,W,3] (the try19 _render_motion, no server object)."""
        t0 = time.perf_counter()
        mo = motion.reshape(-1, 32).to(self.device, dtype=self.r_dtype)
        if self.guard is not None:
            mo = torch.max(torch.min(mo, self.guard[1]), self.guard[0])
        n = int(mo.shape[0])
        if self.blink_len > 0:
            if self.blinks is not None:
                ph = torch.tensor(self.blinks.next(n), device=self.device)
            else:
                ph = (torch.arange(n, device=self.device) + self.render_cursor) % self.blink_len
            img = self.D(mo, ph)
        else:
            img = self.D(mo)
        self.render_cursor += n
        out = img.float().clamp(0, 1).mul(255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
        self.timing["render_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    def warmup(self, steps: int = 40) -> None:
        """Capture the CUDA graphs (student, Mimi encoder transformer) and tune the renderer."""
        t0 = time.perf_counter()
        z = np.zeros(STEP, np.float32)
        for _ in range(steps):
            self.render(self.step(z))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.reset()
        self.render_cursor = 0
        if self.blinks is not None:
            self.blinks.reset()
        print(f"[qwen_avatar] warmup {steps} steps in {(time.perf_counter() - t0) * 1000:.0f} ms; "
              f"last step feat+student={self.timing['feat_student_ms']:.2f} ms "
              f"render(2 frames)={self.timing['render_ms']:.2f} ms", flush=True)

    @torch.no_grad()
    def run_clip(self, pcm: np.ndarray) -> np.ndarray:
        """Offline helper: whole clip -> motion [n_steps, 2, 32] aligned to its audio steps.

        Feeds the clip plus L steps of silence (the lookahead flush) through the exact
        streaming path, discarding the first L outputs.
        """
        n = pcm.size // STEP
        x = np.concatenate([pcm[: n * STEP].astype(np.float32), np.zeros(self.L * STEP, np.float32)])
        out = []
        for i in range(n + self.L):
            m = self.step(x[i * STEP:(i + 1) * STEP])
            if i >= self.L:
                out.append(m.float().cpu().numpy().reshape(2, 32))
        return np.stack(out) if out else np.zeros((0, 2, 32), np.float32)
