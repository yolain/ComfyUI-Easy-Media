"""Optional H3 sampling guidance from a shot's first frame and previous tail."""

from __future__ import annotations

import math
from typing import Any

import torch

from .core import REENCODED_ANCHOR_FRAMES, _steps_for_frames, _video_from_latent


H3_CONTEXT_TAIL_NOISE_MAX = 0.1


def first_h3_video_token(latent: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Keep one clean video token without retaining the sampled AV storage."""
    return {"samples": _video_from_latent(latent)[:, :, :1].detach().to(device="cpu", copy=True)}


def add_h3_shot_anchor(
    conditioning: Any, latent: dict[str, Any], anchor: dict[str, Any], frame_offset: int,
) -> Any:
    """Add a native conditioning row at the root frame relative to this prefix."""
    video = _video_from_latent(latent)
    token = _video_from_latent(anchor)
    if frame_offset > 0 or token.shape != video[:, :, :1].shape:
        raise ValueError("H3 first-segment anchor must match the video's latent shape and begin at or before the prefix.")
    keyframe = {"resolved_frame_index": frame_offset, "latent": token}
    return [
        [embedding, {**metadata, "minimax_keyframes": [*(metadata.get("minimax_keyframes") or ()), keyframe]}]
        for embedding, metadata in conditioning
    ]


def patch_h3_context_tail_noise(
    model: Any, latent: dict[str, Any], prefix_frames: int, *, masked_hold: bool, strength: float, seed: int,
) -> Any:
    """Taper flow noise on frozen video tokens for the diffusion forward only."""
    if not 0.0 <= strength <= H3_CONTEXT_TAIL_NOISE_MAX:
        raise ValueError(f"H3 context tail noise must be between 0 and {H3_CONTEXT_TAIL_NOISE_MAX}.")
    if strength == 0.0:
        return model

    from comfy.patcher_extension import WrappersMP

    video = _video_from_latent(latent)
    end = _steps_for_frames(prefix_frames)
    anchor_steps = _steps_for_frames(REENCODED_ANCHOR_FRAMES)
    if end is None or anchor_steps is None or not anchor_steps <= end < video.shape[2]:
        raise ValueError("H3 context tail noise requires a valid video prefix.")
    start = 0 if masked_hold else end - anchor_steps
    clean = video[:, :, start:end].detach().to(device="cpu", dtype=torch.float32, copy=True)
    generator = torch.Generator(device="cpu").manual_seed((seed + 1337) & 0xFFFFFFFFFFFFFFFF)
    noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32)
    progress = torch.linspace(0, math.pi, end - start)
    taper = ((1.0 + 0.8 * progress.cos()) * strength).view(1, 1, -1, 1, 1)

    def apply(executor, x, timestep, context, transformer_options, denoise_mask=None, **kwargs):
        video, audio = x
        if denoise_mask is not None:
            # The outer sampler and H3 forward still hold the original mask.
            # Only the denoiser sees the re-noised prefix and its timestep labels.
            sigma = (timestep.flatten()[0] / 1000.0).to(device=video.device, dtype=torch.float32)
            effective = taper.to(video.device).clamp(max=sigma)
            current = video[:, :, start:end]
            mask = denoise_mask[:, :, start:end]
            frozen = mask == 0
            augmented = clean.to(video.device).lerp(noise.to(video.device), effective)
            video = video.clone()
            video[:, :, start:end] = torch.where(frozen, augmented.to(video.dtype), current)
            denoise_mask = denoise_mask.clone()
            relative = (effective / sigma.clamp_min(1e-6)).to(denoise_mask.dtype)
            denoise_mask[:, :, start:end] = torch.where(frozen, relative, mask)
        return executor([video, audio], timestep, context, transformer_options, denoise_mask=denoise_mask, **kwargs)

    patched = model.clone()
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "easy_media_h3_context_tail_noise", apply)
    return patched
