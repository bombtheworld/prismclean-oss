"""
PyTorch architectures for PrismClean-FrameGuard v2.0 Pilot & Ablations (A-E).

Models included:
1. `PhysicsOnlyCNN` (Baseline B5, ~0.25M params): multi-scale dilated temporal
   Conv1D strictly over the 18-D stereo & full-band physics stream.
2. `FrameGuardTeacher` (Ablations A/B/C/D/E):
   - Stream 1: Frozen `microsoft/wavlm-base-plus` (optional top-k unfreezing in
     Step 4) with a **learned softmax layer-mix** across all hidden layers (so
     early acoustic layers contribute to clipping/hiss detection while deep
     layers contribute to vocal/interference separation).
   - Stream 2: Configurable ablation subset of the 18-D 50 Hz stereo & full-band
     physics stream projected through a lightweight Conv1D + LayerNorm stem.
   - Temporal Fusion Head: Dilated depthwise-separable Conv1D blocks -> 5
     independent factorized logits:
         [vocal_activity, clipping, additive_noise, low_frequency_rumble, interference]

PyTorch / Transformers are imported lazily inside functions/classes so pure-NumPy
unit tests can inspect constants and helpers without requiring torch locally.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple
import numpy as np

from prismclean.frameguard.contract import (
    TARGET_NAMES,
    WAVLM_CONV_RF,
    WAVLM_CONV_STRIDE,
    WAVLM_LEFT_PAD,
    WAVLM_SR,
    canonical_num_frames,
    select_robust_mono_channel,
    wavlm_padding_for_frames,
)
from prismclean.frameguard.features import (
    PHYSICS_ABLATION_GROUPS,
    PHYSICS_FEATURE_DIM,
    extract_physics_features,
    linear_resample_stereo,
)

MODEL_MODES = (
    "physics_only",          # B5: 18-D physics stream only (no WavLM)
    "wavlm_only",            # A / B7: Frozen WavLM Layer-Mix only (no physics)
    "wavlm_mono_physics",    # B: WavLM + 12-D mono physics
    "wavlm_stereo_physics",  # C: WavLM + 16-D mono + stereo physics
    "wavlm_highband_physics",# D: WavLM + 14-D mono + >8 kHz physics
    "dual_stream",           # E / B8: WavLM + full 18-D stereo & full-band physics
)

MODE_TO_PHYSICS_GROUP: Dict[str, Optional[str]] = {
    "physics_only": "full",
    "wavlm_only": None,
    "wavlm_mono_physics": "mono_physics",
    "wavlm_stereo_physics": "mono_plus_stereo",
    "wavlm_highband_physics": "mono_plus_highband",
    "dual_stream": "full",
}


def prepare_dual_stream_inputs(
    stereo_native: np.ndarray,
    sr: int,
    *,
    num_frames: Optional[int] = None,
) -> Dict[str, object]:
    """
    Pure-NumPy canonical dual-stream preprocessor shared by training & inference.
    Guarantees:
      1. Exact anti-phase protection (`select_robust_mono_channel`) for Stream 1.
      2. Exact WavLM 16 kHz left/right padding (`wavlm_padding_for_frames`) so
         WavLM CNN outputs EXACTLY T frames centered at 20i + 10 ms.
      3. Pre-resample native clipping/plateau extraction inside Stream 2
         (`extract_physics_features(..., normalized=True)`), output shape [T, 18].
    """
    T = canonical_num_frames(len(stereo_native), sr) if num_frames is None else int(num_frames)
    phys = extract_physics_features(stereo_native, sr, num_frames=T, normalized=True)

    mono_sel = select_robust_mono_channel(stereo_native)
    if T == 0:
        wav16 = np.zeros(0, dtype=np.float32)
    else:
        max_16k = (T - 1) * WAVLM_CONV_STRIDE + WAVLM_CONV_RF - WAVLM_LEFT_PAD
        target_16k = min(max_16k, max(1, int(round(len(mono_sel.mono) * WAVLM_SR / sr))))
        mono_16k = linear_resample_stereo(mono_sel.mono, sr, WAVLM_SR, target_len=target_16k)[:, 0]
        lpad, rpad = wavlm_padding_for_frames(len(mono_16k), T)
        wav16 = np.pad(mono_16k, (lpad, rpad), mode="constant").astype(np.float32)

    return {
        "wav16_padded": wav16,
        "physics": phys,
        "num_frames": T,
        "mono_policy": mono_sel.policy,
        "mid_cancellation_detected": mono_sel.mid_cancellation_detected,
    }


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        return torch, nn, F
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for training/running neural FrameGuard models. "
            "Install torch>=2.2 (or run on Google Colab GPU)."
        ) from exc


def masked_multilabel_bce_loss(logits, targets, validity_mask, pos_weight=None):
    """
    Exact masked multi-label BCE loss:
        L = sum(m_{t,c} * BCE(logits_{t,c}, y_{t,c})) / max(1, sum(m_{t,c}))
    Missing or uncertain supervision (validity_mask == 0) never contributes loss.
    """
    torch, _, F = _require_torch()
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )
    masked = bce * validity_mask
    denom = torch.clamp(validity_mask.sum(), min=1.0)
    return masked.sum() / denom


def build_frameguard_model(
    mode: str = "dual_stream",
    *,
    wavlm_model_id: str = "microsoft/wavlm-base-plus",
    hidden_dim: int = 192,
    num_blocks: int = 4,
    dropout: float = 0.15,
    unfreeze_top_k: int = 0,
    use_dummy_wavlm: bool = False,
):
    """
    Factory constructing `PhysicsOnlyCNN` or `FrameGuardTeacher` for the requested
    ablation mode (`MODEL_MODES`). `use_dummy_wavlm=True` swaps the HuggingFace
    backbone for a lightweight 16 kHz strided CNN with identical RF=400/S=320
    geometry for fast offline smoke tests.
    """
    if mode not in MODEL_MODES:
        raise ValueError(f"Unknown mode={mode!r}; expected one of {MODEL_MODES}")

    torch, nn, F = _require_torch()

    class DilatedDSConvBlock(nn.Module):
        def __init__(self, channels: int, dilation: int, drop: float):
            super().__init__()
            self.dw = nn.Conv1d(
                channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation, groups=channels
            )
            self.norm = nn.GroupNorm(8, channels)
            self.pw1 = nn.Conv1d(channels, channels * 2, kernel_size=1)
            self.pw2 = nn.Conv1d(channels * 2, channels, kernel_size=1)
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            # x: [B, C, T]
            h = self.dw(x)
            h = self.norm(h)
            h = F.gelu(self.pw1(h))
            h = self.drop(self.pw2(h))
            return x + h

    class DummyWavLMFrontend(nn.Module):
        """Exact RF=400, stride=320 mock backbone for zero-download unit/smoke tests."""

        def __init__(self, out_dim: int = 64):
            super().__init__()
            self.config = type("Cfg", (), {"hidden_size": out_dim, "num_hidden_layers": 2})()
            self.conv = nn.Conv1d(1, out_dim, kernel_size=WAVLM_CONV_RF, stride=WAVLM_CONV_STRIDE, padding=0)
            self.proj1 = nn.Linear(out_dim, out_dim)
            self.proj2 = nn.Linear(out_dim, out_dim)

        def forward(self, input_values, output_hidden_states: bool = True):
            # input_values: [B, N_padded]
            h0 = F.gelu(self.conv(input_values.unsqueeze(1)).transpose(1, 2))  # [B, T, D]
            h1 = F.gelu(self.proj1(h0)) + h0
            h2 = F.gelu(self.proj2(h1)) + h1
            return type("Out", (), {"hidden_states": (h0, h1, h2), "last_hidden_state": h2})()

    class FrameGuardNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.mode = mode
            self.num_targets = len(TARGET_NAMES)
            phys_group = MODE_TO_PHYSICS_GROUP[mode]
            self.phys_indices = (
                list(PHYSICS_ABLATION_GROUPS[phys_group]) if phys_group is not None else []
            )
            self.use_wavlm = mode != "physics_only"
            self.use_physics = len(self.phys_indices) > 0

            fusion_in = 0
            if self.use_wavlm:
                if use_dummy_wavlm:
                    self.wavlm = DummyWavLMFrontend(out_dim=64)
                else:
                    from transformers import WavLMModel
                    self.wavlm = WavLMModel.from_pretrained(wavlm_model_id)
                self._configure_wavlm_grad(unfreeze_top_k)
                n_layers = int(self.wavlm.config.num_hidden_layers) + 1
                ssl_dim = int(self.wavlm.config.hidden_size)
                # Learned layer mixture across all hidden states (initializes near uniform)
                self.layer_weights = nn.Parameter(torch.zeros(n_layers))
                self.ssl_proj = nn.Sequential(
                    nn.LayerNorm(ssl_dim),
                    nn.Linear(ssl_dim, hidden_dim),
                    nn.GELU(),
                )
                fusion_in += hidden_dim

            if self.use_physics:
                p_dim = len(self.phys_indices)
                p_out = hidden_dim if not self.use_wavlm else hidden_dim // 2
                self.phys_stem = nn.Sequential(
                    nn.Conv1d(p_dim, p_out, kernel_size=3, padding=1),
                    nn.GroupNorm(8, p_out),
                    nn.GELU(),
                    nn.Conv1d(p_out, p_out, kernel_size=3, padding=1),
                    nn.GroupNorm(8, p_out),
                    nn.GELU(),
                )
                fusion_in += p_out

            self.fuse_proj = nn.Sequential(
                nn.Conv1d(fusion_in, hidden_dim, kernel_size=1),
                nn.GroupNorm(8, hidden_dim),
                nn.GELU(),
            )
            dilations = [1, 2, 4, 8][:num_blocks]
            if len(dilations) < num_blocks:
                dilations += [8] * (num_blocks - len(dilations))
            self.blocks = nn.ModuleList(
                [DilatedDSConvBlock(hidden_dim, d, dropout) for d in dilations]
            )
            self.head = nn.Conv1d(hidden_dim, self.num_targets, kernel_size=1)

        def _configure_wavlm_grad(self, top_k: int) -> None:
            for p in self.wavlm.parameters():
                p.requires_grad = False
            if top_k > 0 and hasattr(self.wavlm, "encoder") and hasattr(self.wavlm.encoder, "layers"):
                layers = self.wavlm.encoder.layers
                for layer in layers[-top_k:]:
                    for p in layer.parameters():
                        p.requires_grad = True

        def train(self, mode_flag: bool = True):
            super().train(mode_flag)
            # Keep frozen WavLM feature extractor / dropout strictly in eval mode
            if self.use_wavlm and not any(p.requires_grad for p in self.wavlm.parameters()):
                self.wavlm.eval()
            return self

        def forward(self, wav16_padded, physics):
            """
            Args:
                wav16_padded: [B, N_16k_padded] float32 (ignored when mode=='physics_only')
                physics: [B, T, 18] normalized float32 physics features
            Returns:
                logits: [B, T, 5] float32
            """
            T = physics.shape[1]
            streams = []

            if self.use_wavlm:
                wavlm_trainable = any(p.requires_grad for p in self.wavlm.parameters())
                if wavlm_trainable:
                    out = self.wavlm(wav16_padded, output_hidden_states=True)
                else:
                    with torch.no_grad():
                        out = self.wavlm(wav16_padded, output_hidden_states=True)
                hs = torch.stack(out.hidden_states, dim=0)  # [L, B, T_ssl, D]
                if hs.shape[2] != T:
                    raise RuntimeError(
                        f"WavLM alignment mismatch: got T_ssl={hs.shape[2]} frames, expected canonical T={T}. "
                        "Check wavlm_padding_for_frames()!"
                    )
                w = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
                mixed = (hs * w).sum(dim=0)  # [B, T, D]
                ssl_feat = self.ssl_proj(mixed).transpose(1, 2)  # [B, H, T]
                streams.append(ssl_feat)

            if self.use_physics:
                p_sel = physics[:, :, self.phys_indices].transpose(1, 2)  # [B, P, T]
                streams.append(self.phys_stem(p_sel))

            h = torch.cat(streams, dim=1)  # [B, fusion_in, T]
            h = self.fuse_proj(h)
            for blk in self.blocks:
                h = blk(h)
            logits = self.head(h).transpose(1, 2)  # [B, T, 5]
            return logits

        def parameter_summary(self) -> Dict[str, int]:
            total = sum(p.numel() for p in self.parameters())
            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            return {"total_params": int(total), "trainable_params": int(trainable)}

    return FrameGuardNet()
