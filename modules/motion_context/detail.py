"""Optional H3 sampling guidance from a shot's first frame and previous tail."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from .core import REENCODED_ANCHOR_FRAMES, _steps_for_frames, _video_from_latent


H3_CONTEXT_TAIL_NOISE_MAX = 0.1
H3_CONTEXT_HF_DAMPING_MAX = 1.0
H3_CONTEXT_HF_DAMPING_BLOCKS = (26, 29, 32, 35, 38, 41, 44, 47)


def _frozen_prefix_span(
    latent: dict[str, Any], prefix_frames: int, *, masked_hold: bool, label: str,
) -> tuple[torch.Tensor, int, int]:
    video = _video_from_latent(latent)
    end = _steps_for_frames(prefix_frames)
    anchor_steps = _steps_for_frames(REENCODED_ANCHOR_FRAMES)
    if end is None or anchor_steps is None or not anchor_steps <= end < video.shape[2]:
        raise ValueError(f"{label} requires a valid video prefix.")
    return video, (0 if masked_hold else end - anchor_steps), end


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

    video, start, end = _frozen_prefix_span(
        latent, prefix_frames, masked_hold=masked_hold, label="H3 context tail noise",
    )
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


def patch_h3_context_hf_damping(
    model: Any, latent: dict[str, Any], prefix_frames: int, *, masked_hold: bool, strength: float,
) -> Any:
    """Damp 3x3 spatial high-frequency residuals on frozen prefix tokens before mid-late H3 DiT blocks."""
    if not 0.0 <= strength <= H3_CONTEXT_HF_DAMPING_MAX:
        raise ValueError(f"H3 context HF damping must be between 0 and {H3_CONTEXT_HF_DAMPING_MAX}.")
    if strength == 0.0:
        return model

    _, start, end = _frozen_prefix_span(
        latent, prefix_frames, masked_hold=masked_hold, label="H3 context HF damping",
    )
    span = end - start
    taper = torch.tensor([0.5], dtype=torch.float32) if span == 1 else torch.linspace(1.0, 0.35, steps=span)
    retain = (1.0 - 0.045 * float(strength) * taper).clamp(0.85, 1.0).view(span, 1, 1, 1)

    def _damp_prefix(h: torch.Tensor, layout: Any, transformer_options: dict[str, Any]) -> None:
        win = transformer_options.get("context_window")
        if win is not None and getattr(win, "index_list", None) and int(win.index_list[0]) > 0:
            return
        sig, segs = getattr(layout, "signature", None), getattr(layout, "segments", None)
        if not sig or len(sig) < 4 or not segs or h.ndim != 2:
            return
        latent_t, hp, wp = int(sig[1]), int(sig[2]) // 2, int(sig[3]) // 2
        frame_tokens = hp * wp
        video_seg = next((seg for seg in segs if seg[2] == "video"), None)
        if video_seg is None or hp < 2 or wp < 2 or end > latent_t or (video_seg[1] - video_seg[0]) != latent_t * frame_tokens:
            return
        s0, s1 = video_seg[0] + start * frame_tokens, video_seg[0] + end * frame_tokens
        if s1 > h.shape[0]:
            return
        with torch.no_grad():
            ctx = h[s0:s1].float().reshape(span, hp, wp, h.shape[1]).permute(0, 3, 1, 2).contiguous()
            smooth = F.avg_pool2d(F.pad(ctx, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
            damped = (smooth + (ctx - smooth) * retain.to(h.device)).permute(0, 2, 3, 1).reshape(span * frame_tokens, h.shape[1])
            h[s0:s1].copy_(damped.to(h.dtype))

    patched = model.clone()
    patches_replace = ((getattr(patched, "model_options", None) or {}).get("transformer_options") or {}).get("patches_replace") or {}
    existing = patches_replace.get("dit") or {}
    for block_index in H3_CONTEXT_HF_DAMPING_BLOCKS:
        previous = existing.get(("double_block", block_index))
        while previous is not None and getattr(previous, "_easy_media_h3_hf_damping", False):
            previous = getattr(previous, "_previous", None)

        def _make_patch(prev: Any):
            def _patch(args: dict[str, Any], extra_args: dict[str, Any]) -> dict[str, Any]:
                img, layout = args.get("img"), args.get("layout")
                if layout is not None and torch.is_tensor(img):
                    _damp_prefix(img, layout, args.get("transformer_options") or {})
                return extra_args["original_block"](args) if prev is None else prev(args, extra_args)

            _patch._easy_media_h3_hf_damping = True
            _patch._previous = prev
            return _patch

        patched.set_model_patch_replace(_make_patch(previous), "dit", "double_block", block_index)
    return patched
