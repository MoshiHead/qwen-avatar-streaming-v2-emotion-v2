# Vendored: src/imtalker/generator/FM.py + EMOTION_PATCH_V4 of train_emotion_lora.ipynb (Step 6a), applied verbatim.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint

from generator.FMT import FlowMatchingTransformer
from generator.wav2vec2 import Wav2VecModel


# EMOTION_PATCH_V4
EMOTION_MAP = {
    "neutral": 0, "neutrality": 0,
    "happy": 1, "happiness": 1,
    "sad": 2, "sadness": 2,
    "angry": 3, "anger": 3,
    "surprise": 4, "surprised": 4,
    "disgust": 5, "disgusted": 5,
}
EMOTION_NAMES = {0: "neutral", 1: "happy", 2: "sad", 3: "angry", 4: "surprise", 5: "disgust"}
NUM_EMOTIONS = 6  # real emotion classes (0-5); index 6 = null CFG token


class EmotionConditioner(nn.Module):
    """
    Discrete emotion id -> two conditioning signals (EMOTION_PATCH_V4):

    1. ``bias(ids, T)``  [B, T, dim_c] - added to the 32-d conditioning sum
       ``a + pose + cam + gaze + emotion`` before ``fmt.c_embedder`` (V2 path).
    2. ``hidden(ids)``   [B, 1, dim_h] - added DIRECTLY to the transformer
       conditioning vector ``c`` that drives the adaLN shift/scale/gate of EVERY
       block and the decoder. In V2 the emotion only existed inside the 32-d sum,
       where it is a LayerNorm-bounded vector competing with four per-frame
       signals (audio dominates), so the model could only learn a weak,
       mouth-centred global offset. The hidden path gives the emotion its own
       high-capacity channel into every layer (brows / forehead / eyes / mouth).

    Index ``dim_e - 1`` (6) is the null token used for classifier-free guidance.
    ONE dropout mask per sample must be shared by the prev and current window,
    so use ``sample_ids()`` once and then ``bias()`` / ``hidden()``.
    """

    def __init__(self, num_emotions: int = NUM_EMOTIONS, dim_e: int = 7,
                 dim_c: int = 32, dim_h: int | None = None, dropout_prob: float = 0.2,
                 dim_w: int = 32):
        super().__init__()
        # Data-driven expression offsets in motion-latent space (EMOTION_PATCH_V4):
        # row e = mean motion latent of emotion-e clips minus the SAME speaker's
        # neutral mean (computed from the training set by the trainer). Used at
        # inference for (a) context priming of the first chunk and (b) an optional
        # additive expression offset. Rows 0 (neutral) and 6 (null) are zero.
        self.register_buffer("latent_offsets", torch.zeros(int(dim_e), int(dim_w)))
        self.num_emotions = int(num_emotions)
        self.null_idx = int(dim_e) - 1  # index 6 = null token
        self.dropout_prob = float(dropout_prob)

        # Legacy 32-d additive path (same pattern as audio/pose/gaze projections)
        self.emotion_projection = nn.Sequential(
            nn.Linear(int(dim_e), int(dim_c)),
            nn.LayerNorm(int(dim_c)),
            nn.SiLU(),
        )
        nn.init.normal_(self.emotion_projection[0].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.emotion_projection[0].bias)

        # Direct hidden-space path into every adaLN block (new in V3)
        self.hidden_embedding = None
        if dim_h:
            self.hidden_embedding = nn.Embedding(int(dim_e), int(dim_h))
            nn.init.normal_(self.hidden_embedding.weight, mean=0.0, std=0.02)

    def sample_ids(self, emotion_id: torch.Tensor, train: bool = False) -> torch.Tensor:
        """[B] ids with CFG null-token dropout applied once per sample (training)."""
        emotion_id = torch.as_tensor(emotion_id).long().reshape(-1)
        if train and self.dropout_prob > 0.0:
            null_mask = torch.rand(emotion_id.shape[0], device=emotion_id.device) < self.dropout_prob
            emotion_id = torch.where(null_mask, torch.full_like(emotion_id, self.null_idx), emotion_id)
        return emotion_id

    def offset_vectors(self, ids: torch.Tensor, table=None) -> torch.Tensor:
        """[B, 1, dim_w] expression offsets for ids (optionally from an external [7, dim_w] table)."""
        tab = self.latent_offsets if table is None else torch.as_tensor(table)
        tab = tab.to(device=ids.device, dtype=torch.float32)
        return tab[ids.long().clamp(0, tab.shape[0] - 1)].unsqueeze(1)

    def null_ids(self, B: int, device) -> torch.Tensor:
        return torch.full((int(B),), self.null_idx, dtype=torch.long, device=device)

    def bias(self, ids: torch.Tensor, T: int) -> torch.Tensor:
        one_hot = F.one_hot(ids.long(), num_classes=self.null_idx + 1).float()  # [B, 7]
        emb = self.emotion_projection(one_hot)                                   # [B, dim_c]
        return emb.unsqueeze(1).expand(-1, int(T), -1).contiguous()              # [B, T, dim_c]

    def hidden(self, ids: torch.Tensor):
        if self.hidden_embedding is None:
            return None
        return self.hidden_embedding(ids.long()).unsqueeze(1)                    # [B, 1, dim_h]

    # ---- backward-compatible V2 API ------------------------------------------
    def null_bias(self, B: int, T: int, device) -> torch.Tensor:
        return self.bias(self.null_ids(B, device), T)

    def forward(self, emotion_id: torch.Tensor, T: int, train: bool = False) -> torch.Tensor:
        return self.bias(self.sample_ids(emotion_id, train=train), T)



class AudioBridge768(nn.Module):
    """Mimi in_dim -> 768 via a shallow MLP.

    Intentionally no output LayerNorm: the downstream audio_projection was
    trained on raw wav2vec last_hidden_state, which is not unit-normalised
    per frame. An output LN here would force the bridge into an OOD
    distribution for the frozen audio_projection.
    """

    def __init__(self, in_dim: int = 512, out_dim: int = 768, hidden_dim: int = 1024):
        super().__init__()
        self.in_ln = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_ln(x)
        return self.fc2(self.act(self.fc1(x)))


class AudioTemporalConv32(nn.Module):
    """Mimi in_dim -> 32 with local temporal context."""

    def __init__(
        self,
        in_dim: int = 512,
        out_dim: int = 32,
        channels: int = 256,
        kernel: int = 5,
    ):
        super().__init__()
        pad = kernel // 2
        self.in_ln = nn.LayerNorm(in_dim)
        self.fc_in = nn.Linear(in_dim, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel, padding=pad, groups=8)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel, padding=pad, groups=8)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(channels, out_dim)
        self.out_ln = nn.LayerNorm(out_dim)
        self.out_act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_ln(x)
        x = self.fc_in(x)
        x = x.transpose(1, 2)
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = x.transpose(1, 2)
        x = self.fc_out(x)
        return self.out_act(self.out_ln(x))


class FMGenerator(nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.fps = opt.fps
        self.rank = opt.rank

        self.num_frames_for_clip = int(opt.wav2vec_sec * opt.fps)
        self.num_prev_frames = int(opt.num_prev_frames)
        self.num_total_frames = self.num_frames_for_clip + self.num_prev_frames

        self.audio_input_dim = getattr(
            opt, "audio_feat_dim", 768 if opt.only_last_features else 12 * 768
        )

        self.skip_audio_encoder = bool(getattr(opt, "skip_fm_audio_encoder", False))
        self.audio_encoder = None if self.skip_audio_encoder else AudioEncoder(opt)
        self.fmt = FlowMatchingTransformer(opt)

        # Emotion conditioning (EMOTION_PATCH_V4): 32-d additive bias + direct hidden path
        self.emotion_conditioner = EmotionConditioner(
            num_emotions=NUM_EMOTIONS,
            dim_e=getattr(opt, "dim_e", 7),
            dim_c=opt.dim_c,
            dim_h=opt.dim_h if getattr(opt, "emotion_hidden_cond", True) else None,
            dropout_prob=getattr(opt, "emotion_dropout_prob", 0.1),
            dim_w=getattr(opt, "dim_motion", 32),
        )

        mode = getattr(opt, "audio_adapter_mode", "none")
        if mode == "none":
            self.audio_adapter = nn.Identity()
            self.audio_projection = self._make_projection(self.audio_input_dim, opt.dim_c)
        elif mode == "bridge_to_768":
            self.audio_adapter = AudioBridge768(
                self.audio_input_dim, 768, hidden_dim=opt.adapter_hidden_dim
            )
            self.audio_projection = self._make_projection(768, opt.dim_c)
        elif mode == "temporal_conv_to_32":
            self.audio_adapter = AudioTemporalConv32(
                self.audio_input_dim,
                opt.dim_c,
                channels=opt.adapter_conv_channels,
                kernel=opt.adapter_conv_kernel,
            )
            self.audio_projection = nn.Identity()
        else:
            raise ValueError(f"Unknown audio_adapter_mode: {mode}")

        self._no_pose_cam = getattr(opt, "no_pose_cam", False)
        if self._no_pose_cam:
            self.gaze_projection = None
            self.pose_projection = None
            self.cam_projection = None
        else:
            self.gaze_projection = self._make_projection(2, opt.dim_c)
            self.pose_projection = self._make_projection(3, opt.dim_c)
            self.cam_projection = self._make_projection(3, opt.dim_c)

        self.odeint_kwargs = {
            "atol": opt.ode_atol,
            "rtol": opt.ode_rtol,
            "method": opt.torchdiffeq_ode_method,
        }

        self._print_model_stats()

    def _device(self) -> torch.device:
        if isinstance(self.rank, torch.device):
            return self.rank
        if isinstance(self.rank, int):
            return torch.device(f"cuda:{self.rank}")
        return torch.device(self.rank)

    def _make_projection(self, in_dim: int, out_dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def _print_model_stats(self) -> None:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"\n[Model Stats] Parameters: {total:,} | Trainable: {trainable:,}")

    def _project_audio(self, audio: torch.Tensor) -> torch.Tensor:
        return self.audio_projection(self.audio_adapter(audio))

    def _project_audio_condition(self, audio: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Project raw waveform or precomputed audio features into FMT conditioning.

        Live Helium motion-field paths temporarily replace this method with a
        passthrough so they can feed already-projected 32-d audio conditioning
        without running the Wav2Vec/audio projection branch again.
        """
        device = self._device()
        audio = audio.to(device)
        if audio.ndim == 3:
            if audio.shape[-1] != self.audio_input_dim:
                raise RuntimeError(
                    f"Expected audio feature dim {self.audio_input_dim}, got {audio.shape[-1]}"
                )
            return self._project_audio(audio), int(audio.shape[1])
        if audio.ndim != 2:
            raise RuntimeError(
                f"Expected raw waveform [B, samples] or features [B, T, D], got {tuple(audio.shape)}"
            )
        if self.audio_encoder is None:
            raise RuntimeError(
                "FMGenerator was created with skip_fm_audio_encoder=True, so raw waveform "
                "audio is not supported. Pass precomputed [B, T, D] audio features instead."
            )
        target_len = math.ceil(audio.shape[-1] * self.fps / self.opt.sampling_rate)
        features = self.audio_encoder.inference(audio, seq_len=target_len)
        return self._project_audio(features), target_len

    def _align_sequence(self, tensor, target_len: int, device: torch.device) -> torch.Tensor | None:
        if tensor is None:
            return None
        if not torch.is_tensor(tensor):
            tensor = torch.as_tensor(tensor, dtype=torch.float32)
        tensor = tensor.to(device)
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        curr_len = tensor.shape[1]

        if curr_len > target_len:
            return tensor[:, :target_len]
        if curr_len < target_len:
            pad_len = target_len - curr_len
            if curr_len == 0:
                padding = torch.zeros(
                    tensor.shape[0], pad_len, tensor.shape[-1], device=device, dtype=tensor.dtype
                )
            else:
                padding = tensor[:, -1:, :].expand(-1, pad_len, -1)
            return torch.cat([tensor, padding], dim=1)
        return tensor

    def _project_condition_or_zero(
        self, tensor: torch.Tensor | None, projection: nn.Module, batch_size: int, target_len: int
    ) -> torch.Tensor:
        if tensor is None or projection is None:
            out_dim = self.opt.dim_c
            return torch.zeros(batch_size, target_len, out_dim, device=self._device())
        projected = projection(tensor)
        if projected.shape[0] == 1 and batch_size > 1:
            projected = projected.expand(batch_size, -1, -1)
        return projected

    def forward(self, batch, t):
        x, prev_x = batch["m_now"], batch["m_prev"]
        a, prev_a = batch["a_now"], batch["a_prev"]
        m_ref = batch["m_ref"]

        gaze, prev_gaze = batch["gaze_now"], batch["gaze_prev"]
        pose, prev_pose = batch["pose_now"], batch["pose_prev"]
        cam, prev_cam = batch["cam_now"], batch["cam_prev"]

        emotion_id = batch.get("emotion_id", None)

        bs = x.size(0)

        if not self.opt.only_last_features:
            a = a.view(bs, self.num_frames_for_clip, -1)
            prev_a = prev_a.view(bs, self.num_prev_frames, -1)

        a = self._project_audio(a)
        prev_a = self._project_audio(prev_a)

        if self._no_pose_cam:
            device = a.device
            T_clip = self.num_frames_for_clip
            T_prev = self.num_prev_frames
            dim_c = self.opt.dim_c
            gaze = torch.zeros(bs, T_clip, dim_c, device=device)
            prev_gaze = torch.zeros(bs, T_prev, dim_c, device=device)
            pose = torch.zeros(bs, T_clip, dim_c, device=device)
            prev_pose = torch.zeros(bs, T_prev, dim_c, device=device)
            cam = torch.zeros(bs, T_clip, dim_c, device=device)
            prev_cam = torch.zeros(bs, T_prev, dim_c, device=device)
        else:
            gaze = self.gaze_projection(gaze)
            prev_gaze = self.gaze_projection(prev_gaze)
            pose = self.pose_projection(pose)
            prev_pose = self.pose_projection(prev_pose)
            cam = self.cam_projection(cam)
            prev_cam = self.cam_projection(prev_cam)

        emotion_bias_now = emotion_bias_prev = emotion_hidden = None
        if emotion_id is not None:
            _eids = self.emotion_conditioner.sample_ids(
                torch.as_tensor(emotion_id, device=x.device), train=self.training
            )
            # samples flagged by the trainer (e.g. audio-swapped) keep their real label
            _keep = batch.get("emotion_keep", None)
            if _keep is not None:
                _eids = torch.where(torch.as_tensor(_keep, device=x.device).bool().reshape(-1),
                                    torch.as_tensor(emotion_id, device=x.device).long().reshape(-1), _eids)
            emotion_bias_now = self.emotion_conditioner.bias(_eids, x.shape[1])
            emotion_bias_prev = self.emotion_conditioner.bias(_eids, prev_x.shape[1])
            emotion_hidden = self.emotion_conditioner.hidden(_eids)

        pred = self.fmt(
            t,
            x,
            a,
            prev_x,
            prev_a,
            m_ref,
            gaze=gaze,
            prev_gaze=prev_gaze,
            pose=pose,
            prev_pose=prev_pose,
            cam=cam,
            prev_cam=prev_cam,
            train=self.training,
            emotion_bias_now=emotion_bias_now,
            emotion_bias_prev=emotion_bias_prev,
            emotion_hidden=emotion_hidden,
        )

        return pred[:, self.num_prev_frames :, ...]

    @torch.no_grad()
    def sample_from_wav2vec_features(
        self,
        data,
        audio_features: torch.Tensor,
        a_cfg_scale: float = 1.0,
        nfe: int = 10,
        seed=None,
        stream_state=None,
        return_state: bool = False,
    ):
        """Sample motion from precomputed final Wav2Vec-like features.

        This is a named, backward-compatible path for adapters that replace the
        Wav2Vec2 waveform/CNN/frontend path. The original `sample()` API already
        supports this through `data["a_feat"]`; this wrapper makes the contract
        explicit without changing old audio-driven inference.
        """
        data = dict(data)
        data["a_feat"] = audio_features
        return self.sample(
            data,
            a_cfg_scale=a_cfg_scale,
            nfe=nfe,
            seed=seed,
            stream_state=stream_state,
            return_state=return_state,
        )

    @torch.no_grad()
    def sample(
        self,
        data,
        a_cfg_scale: float = 1.0,
        nfe: int = 10,
        seed=None,
        stream_state=None,
        return_state: bool = False,
    ):
        ref_x = data["ref_x"].to(self._device())
        # Emotion conditioning for sample(): int / list / tensor emotion_id (EMOTION_PATCH_V4)
        _emotion_id_raw = data.get("emotion_id", None)
        if _emotion_id_raw is not None:
            emotion_id = torch.as_tensor(_emotion_id_raw, dtype=torch.long, device=self._device()).reshape(-1)
        else:
            emotion_id = None
        # Separate emotion guidance scale; None -> same as a_cfg_scale (= V2 joint CFG)
        _e_cfg_raw = data.get("emotion_cfg_scale", getattr(self.opt, "emotion_cfg_scale", None))
        e_cfg_scale = None if _e_cfg_raw is None else float(_e_cfg_raw)
        # EMOTION_PATCH_V4 expression levers (0 = off):
        #   emotion_prime_scale : first chunk's context = ref + s * offset_e (instead of a neutral ref)
        #   emotion_offset_scale: add s * offset_e to the generated motion latents
        emotion_prime_scale = float(data.get("emotion_prime_scale", getattr(self.opt, "emotion_prime_scale", 0.0)) or 0.0)
        emotion_offset_scale = float(data.get("emotion_offset_scale", getattr(self.opt, "emotion_offset_scale", 0.0)) or 0.0)
        _emotion_offset_table = data.get("emotion_latent_offsets", None)
        gaze_raw = data.get("gaze")
        
        static_pose_cam = getattr(self.opt, "static_pose_cam", False)
        if static_pose_cam:
            pose_val = getattr(self.opt, "static_pose_values", [0.13434423506259918, 0.005267604254186153, -0.008641771972179413])
            cam_val = getattr(self.opt, "static_cam_values", [9.410069465637207, -0.0014489132445305586, 0.02903645858168602])
            pose_raw = torch.tensor(pose_val, dtype=torch.float32, device=self._device()).view(1, 1, 3)
            cam_raw = torch.tensor(cam_val, dtype=torch.float32, device=self._device()).view(1, 1, 3)
        else:
            pose_raw = data.get("pose")
            cam_raw = data.get("cam")

        device = self._device()
        time_steps = torch.linspace(0, 1, nfe, device=device)

        if "a_feat" in data:
            a_feat = data["a_feat"].to(device)
            if a_feat.ndim == 2:
                a_feat = a_feat.unsqueeze(0)
            B = a_feat.shape[0]
            a, T = self._project_audio_condition(a_feat)
        else:
            a = data["a"].to(device)
            B = a.shape[0]
            a, T = self._project_audio_condition(a)

        gaze = self._align_sequence(gaze_raw, T, device)
        pose = self._align_sequence(pose_raw, T, device)
        cam = self._align_sequence(cam_raw, T, device)

        gaze = self._project_condition_or_zero(gaze, self.gaze_projection, B, T)
        pose = self._project_condition_or_zero(pose, self.pose_projection, B, T)
        cam = self._project_condition_or_zero(cam, self.cam_projection, B, T)

        emotion_bias_now = emotion_bias_prev = emotion_hidden = None
        null_emotion_bias_now = null_emotion_bias_prev = null_emotion_hidden = None
        emotion_offset_vec = None
        if emotion_id is not None:
            _ec = self.emotion_conditioner
            _eids = emotion_id.expand(B) if emotion_id.numel() == 1 else emotion_id
            _nids = _ec.null_ids(B, device)
            emotion_bias_now = _ec.bias(_eids, self.num_frames_for_clip)
            emotion_bias_prev = _ec.bias(_eids, self.num_prev_frames)
            emotion_hidden = _ec.hidden(_eids)
            null_emotion_bias_now = _ec.bias(_nids, self.num_frames_for_clip)
            null_emotion_bias_prev = _ec.bias(_nids, self.num_prev_frames)
            null_emotion_hidden = _ec.hidden(_nids)
            if emotion_prime_scale != 0.0 or emotion_offset_scale != 0.0:
                emotion_offset_vec = _ec.offset_vectors(_eids, _emotion_offset_table)  # [B, 1, dim_w]

        sample = []
        num_chunks = int(math.ceil(T / self.num_frames_for_clip))
        prev_sample_t = None if stream_state is None else stream_state.get("prev_sample")
        prev_a_ctx = None if stream_state is None else stream_state.get("prev_a")
        prev_gaze_ctx = None if stream_state is None else stream_state.get("prev_gaze")
        prev_pose_ctx = None if stream_state is None else stream_state.get("prev_pose")
        prev_cam_ctx = None if stream_state is None else stream_state.get("prev_cam")
        prev_x0_ctx = None if stream_state is None else stream_state.get("prev_x0")
        debug_chunk_index = data.get("debug_chunk_index")

        def repeat_first_step(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(1)
            return tensor[:, :1, :].expand(-1, self.num_prev_frames, -1).contiguous()

        for chunk_idx in range(num_chunks):
            if self.opt.fix_noise_seed:
                current_seed = self.opt.seed if seed is None else seed
                generator = torch.Generator(device=device)
                generator.manual_seed(current_seed + chunk_idx)
                x0 = torch.randn(
                    B,
                    self.num_frames_for_clip,
                    self.opt.dim_w,
                    device=device,
                    generator=generator,
                )
            else:
                x0 = torch.randn(B, self.num_frames_for_clip, self.opt.dim_w, device=device)

            carry_frames = 0
            if prev_x0_ctx is not None and prev_x0_ctx.numel() > 0:
                carry_frames = min(
                    prev_x0_ctx.shape[1],
                    x0.shape[1],
                    max(self.num_prev_frames, self.num_frames_for_clip // 2),
                )
                if carry_frames > 0:
                    x0[:, :carry_frames, :] = prev_x0_ctx[:, -carry_frames:, :].to(
                        device=x0.device, dtype=x0.dtype
                    )
            if getattr(self.opt, "debug_session", False) and debug_chunk_index is not None:
                print(
                    "[DBG/x0] "
                    f"idx={int(debug_chunk_index) + chunk_idx} "
                    f"carry_frames={carry_frames} "
                    f"head_norm={x0[:, :1, :].norm(dim=-1).mean().item():.4f}"
                )

            if prev_sample_t is None:
                # First live chunk should start from the reference motion latent,
                # not an all-zero latent that never appears during training.
                prev_x_t = repeat_first_step(ref_x.to(device))
                if emotion_offset_vec is not None and emotion_prime_scale != 0.0:
                    prev_x_t = prev_x_t + emotion_prime_scale * emotion_offset_vec.to(prev_x_t.dtype)
                prev_a_t = torch.zeros(B, self.num_prev_frames, self.opt.dim_c, device=device)
                prev_gaze_t = repeat_first_step(gaze)
                prev_pose_t = repeat_first_step(pose)
                prev_cam_t = repeat_first_step(cam)
            else:
                prev_x_t = prev_sample_t[:, -self.num_prev_frames :]
                prev_a_t = prev_a_ctx[:, -self.num_prev_frames :]
                prev_gaze_t = prev_gaze_ctx[:, -self.num_prev_frames :]
                prev_pose_t = prev_pose_ctx[:, -self.num_prev_frames :]
                prev_cam_t = prev_cam_ctx[:, -self.num_prev_frames :]

            start_idx = chunk_idx * self.num_frames_for_clip
            end_idx = (chunk_idx + 1) * self.num_frames_for_clip

            a_t = a[:, start_idx:end_idx]
            gaze_t = gaze[:, start_idx:end_idx]
            pose_t = pose[:, start_idx:end_idx]
            cam_t = cam[:, start_idx:end_idx]

            current_chunk_len = a_t.shape[1]
            if current_chunk_len < self.num_frames_for_clip:
                pad_len = self.num_frames_for_clip - current_chunk_len

                def pad_tensor(tensor: torch.Tensor) -> torch.Tensor:
                    last = tensor[:, -1:, :].expand(-1, pad_len, -1)
                    return torch.cat([tensor, last], dim=1)

                a_t = pad_tensor(a_t)
                gaze_t = pad_tensor(gaze_t)
                pose_t = pad_tensor(pose_t)
                cam_t = pad_tensor(cam_t)

            def sample_chunk(tt, zt):
                out = self.fmt.forward_with_cfg(
                    t=tt.unsqueeze(0),
                    x=zt,
                    a=a_t,
                    prev_x=prev_x_t,
                    prev_a=prev_a_t,
                    ref_x=ref_x,
                    gaze=gaze_t,
                    prev_gaze=prev_gaze_t,
                    pose=pose_t,
                    prev_pose=prev_pose_t,
                    cam=cam_t,
                    prev_cam=prev_cam_t,
                    a_cfg_scale=a_cfg_scale,
                    e_cfg_scale=e_cfg_scale,
                    emotion_bias_now=emotion_bias_now,
                    emotion_bias_prev=emotion_bias_prev,
                    null_emotion_bias_now=null_emotion_bias_now,
                    null_emotion_bias_prev=null_emotion_bias_prev,
                    emotion_hidden=emotion_hidden,
                    null_emotion_hidden=null_emotion_hidden,
                )
                return out[:, self.num_prev_frames :]

            trajectory_t = odeint(sample_chunk, x0, time_steps, **self.odeint_kwargs)
            sample_t = trajectory_t[-1]
            sample.append(sample_t)
            prev_sample_t = sample_t
            prev_a_ctx = a_t
            prev_gaze_ctx = gaze_t
            prev_pose_ctx = pose_t
            prev_cam_ctx = cam_t
            prev_x0_ctx = x0.detach()

        final_sample = torch.cat(sample, dim=1)[:, :T]
        if emotion_offset_vec is not None and emotion_offset_scale != 0.0:
            final_sample = final_sample + emotion_offset_scale * emotion_offset_vec.to(final_sample.dtype)
        if not return_state:
            return final_sample

        next_state = {
            "prev_sample": prev_sample_t[:, -self.num_prev_frames :].detach(),
            "prev_a": prev_a_ctx[:, -self.num_prev_frames :].detach(),
            "prev_gaze": prev_gaze_ctx[:, -self.num_prev_frames :].detach(),
            "prev_pose": prev_pose_ctx[:, -self.num_prev_frames :].detach(),
            "prev_cam": prev_cam_ctx[:, -self.num_prev_frames :].detach(),
            "prev_x0": prev_x0_ctx.detach(),
        }
        return final_sample, next_state


class AudioEncoder(nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.only_last_features = opt.only_last_features
        self.fps = opt.fps
        self.sampling_rate = opt.sampling_rate

        self.num_frames_for_clip = int(opt.wav2vec_sec * self.fps)
        self.num_prev_frames = int(opt.num_prev_frames)

        self.wav2vec2 = Wav2VecModel.from_pretrained(opt.wav2vec_model_path, local_files_only=True)
        self.wav2vec2.feature_extractor._freeze_parameters()

        for param in self.wav2vec2.parameters():
            param.requires_grad = False

    def _pad_audio(self, a: torch.Tensor, target_frames: int) -> torch.Tensor:
        target_samples = int(target_frames * self.sampling_rate / self.fps)
        if a.shape[1] % target_samples != 0:
            diff = target_samples - (a.shape[1] % target_samples)
            a = F.pad(a, (0, diff), mode="replicate")
        return a

    def get_wav2vec2_feature(self, a: torch.Tensor, seq_len: int) -> torch.Tensor:
        out = self.wav2vec2(a, seq_len=seq_len, output_hidden_states=not self.only_last_features)
        if self.only_last_features:
            return out.last_hidden_state
        feat = torch.stack(out.hidden_states[1:], dim=1)
        feat = feat.permute(0, 2, 1, 3)
        return feat.reshape(feat.shape[0], feat.shape[1], -1)

    def forward(self, a: torch.Tensor, prev_a: torch.Tensor | None = None) -> torch.Tensor:
        total_frames = self.num_frames_for_clip
        if prev_a is not None:
            a = torch.cat([prev_a, a], dim=1)
            total_frames += self.num_prev_frames
        a = self._pad_audio(a, total_frames)
        return self.get_wav2vec2_feature(a, seq_len=total_frames)

    @torch.no_grad()
    def inference(self, a: torch.Tensor, seq_len: int) -> torch.Tensor:
        a = self._pad_audio(a, seq_len)
        return self.get_wav2vec2_feature(a, seq_len=seq_len)
