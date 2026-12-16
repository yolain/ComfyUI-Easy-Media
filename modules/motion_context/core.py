from __future__ import annotations

import logging
import math
from functools import cache
from typing import Any

import torch


LOGGER = logging.getLogger("easy_media.h3_motion_context")
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FPS = 24
FRAME_RESCALE = 5.0 / 3.0
AUDIO_HZ = 40.0
VIDEO_RUN_GRID = (124, 107, 90, 73, 56, 39, 22, 5, 1)
CONTEXT_SWAP_NOISE_ALPHA = 0.45
CONTEXT_SWAP_NOISE_ALPHA_END = 0.10
CONTEXT_SWAP_NOISE_RAMP_STEPS = 2
REENCODED_ANCHOR_FRAMES = 5
GEIRU_AUDIO_RELEASE_STEPS = 12
GEIRU_AUDIO_TAIL_STEPS = round(12 * FRAME_RESCALE)
LEGACY_GEIRU_AUDIO_TAIL_STEPS = round(17 * FRAME_RESCALE)


def _check_native_layout(packed_layout: Any) -> None:
    """Verify the video and audio coordinates Motion Context depends on."""
    video = torch.empty((1, 24, 1, 4, 6), device="cpu")
    audio_steps = 40
    audio_end = 8.0
    audio_start = audio_end - audio_steps
    audio = torch.empty((1, 32, 2, audio_steps), device="cpu")
    keyframes = [
        {"resolved_frame_index": 0, "latent": video},
        {"resolved_frame_index": 3, "latent": video},
        {"resolved_frame_index": audio_start / FRAME_RESCALE, "audio_latent": audio},
    ]
    for refs in (None, [{"kind": "audio", "ref_audio_t": 8}]):
        layout = packed_layout(7, 7, 4, 6, 16, keyframes=keyframes, refs=refs)
        positions = layout.position_ids[:, 0]
        origin = next(
            float(positions[start]) for start, _, kind in layout.segments if kind == "video"
        )
        video_offsets = [
            float(positions[start]) - origin
            for start, _, kind in layout.segments
            if kind == "cond"
        ]
        if len(video_offsets) != 2 or not all(
            math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8)
            for actual, expected in zip(video_offsets, (0, 3 * FRAME_RESCALE))
        ):
            raise RuntimeError(
                f"video keyframe offsets are {video_offsets} with refs={bool(refs)}"
            )
        audio_spans = [
            positions[start:end]
            for start, end, kind in layout.segments
            if kind == "cond_audio"
        ]
        if len(audio_spans) != 1 or audio_spans[0].numel() != 2 * audio_steps:
            raise RuntimeError("the audio keyframe no longer produces the expected stereo span")
        audio_offsets = audio_spans[0] - origin
        if not (
            math.isclose(float(audio_offsets.min()), audio_start, rel_tol=0, abs_tol=1e-8)
            and math.isclose(float(audio_offsets.max()) + 1, audio_end, rel_tol=0, abs_tol=1e-8)
        ):
            raise RuntimeError(
                f"fractional negative audio keyframe moved with refs={bool(refs)}"
            )


@cache
def _ensure_native_layout() -> None:
    # Import on use so H3 layout support is only required for Motion Context.
    try:
        from comfy.ldm.minimax.model import PackedLayout

        _check_native_layout(PackedLayout)
    except Exception as error:
        raise RuntimeError(
            "H3 Motion Context requires compatible native audio/video keyframes "
            f"(ComfyUI 0.34.0+). Layout check failed: {error}"
        ) from error


def _pixel_frames(latent_steps: int) -> int:
    return sum(FRAME_PER_TOKEN[index % 5] for index in range(latent_steps))


def _step_offsets(latent_steps: int) -> list[int]:
    offsets: list[int] = []
    frame = 0
    for index in range(latent_steps):
        offsets.append(frame)
        frame += FRAME_PER_TOKEN[index % 5]
    return offsets


def _streams_from_latent(latent: dict[str, Any]) -> list[torch.Tensor]:
    if not isinstance(latent, dict) or "samples" not in latent:
        raise ValueError("easy h3 motion context: expected an H3 AV latent")
    samples = latent["samples"]
    if isinstance(samples, (tuple, list)):
        parts = list(samples)
    elif isinstance(getattr(samples, "tensors", None), (tuple, list)):
        parts = list(samples.tensors)
    elif getattr(samples, "is_nested", False) and hasattr(samples, "unbind"):
        parts = list(samples.unbind())
    else:
        raise ValueError(
            "easy h3 motion context: expected a nested video/audio latent, "
            f"got {type(samples)!r}"
        )
    if not parts:
        raise ValueError("easy h3 motion context: AV latent contains no streams")
    return parts


def _official_nested_tensor(parts: tuple[torch.Tensor, ...]) -> Any:
    """Rebuild H3 AV data with ComfyUI's supported NestedTensor wrapper."""
    try:
        import comfy.nested_tensor
    except ImportError as error:
        raise RuntimeError(
            "easy h3 motion context: ComfyUI nested tensor support is unavailable"
        ) from error
    return comfy.nested_tensor.NestedTensor(parts)


def _noise_mask_streams(
    latent: dict[str, Any],
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return optional video/audio masks, including legacy video-only masks."""
    mask = latent.get("noise_mask")
    if mask is None:
        return None, None
    if isinstance(mask, torch.Tensor):
        return mask, None
    if isinstance(mask, (tuple, list)):
        parts = tuple(mask)
    elif isinstance(getattr(mask, "tensors", None), (tuple, list)):
        parts = tuple(mask.tensors)
    elif getattr(mask, "is_nested", False) and hasattr(mask, "unbind"):
        parts = tuple(mask.unbind())
    else:
        raise ValueError(
            "easy h3 context: noise_mask must be a tensor or nested streams"
        )
    if not parts or len(parts) > 2 or not all(
        isinstance(part, torch.Tensor) for part in parts
    ):
        raise ValueError("easy h3 context: noise_mask contains invalid streams")
    return parts[0], parts[1] if len(parts) > 1 else None


def _merge_noise_mask(
    generated: torch.Tensor,
    existing: torch.Tensor | None,
    stream_name: str,
) -> torch.Tensor:
    """Preserve existing locks while adding a context release mask."""
    if existing is None:
        return generated
    existing = existing.to(device=generated.device, dtype=generated.dtype)
    try:
        return torch.minimum(generated, existing).contiguous()
    except RuntimeError as error:
        raise ValueError(
            f"easy h3 context: existing {stream_name} noise_mask shape "
            f"{tuple(existing.shape)} is incompatible with {tuple(generated.shape)}"
        ) from error


def _video_from_latent(latent: dict[str, Any]) -> torch.Tensor:
    if not isinstance(latent, dict) or "samples" not in latent:
        raise ValueError("easy h3 motion context: expected a video latent")
    samples = latent["samples"]
    # A directly VAE-encoded anchor is a normal ComfyUI video LATENT, while
    # sampled H3 data stores video and audio in a nested tensor.
    if isinstance(samples, torch.Tensor) and not getattr(samples, "is_nested", False):
        video = samples
    else:
        video = _streams_from_latent(latent)[0]
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if video.ndim != 5:
        raise ValueError(
            "easy h3 motion context: expected video latent [B,C,T,H,W], "
            f"got shape {tuple(video.shape)}"
        )
    return video


def _steps_for_frames(frame_count: int) -> int | None:
    steps = 0
    covered = 0
    while covered < frame_count:
        covered += FRAME_PER_TOKEN[steps % 5]
        steps += 1
    return steps if covered == frame_count else None


def _snap_context_frames(requested: int, available: int) -> int:
    frames = min(requested, available)
    if frames < 1:
        raise ValueError("easy h3 motion context: no frames are available to hold")
    snapped = next(grid for grid in VIDEO_RUN_GRID if grid <= frames)
    if snapped != frames:
        LOGGER.warning("Context length %d is off the H3 VAE grid; using %d", frames, snapped)
    return snapped


def motion_context_frame_count(context_latent: dict[str, Any], requested: int) -> int:
    available = _pixel_frames(int(_video_from_latent(context_latent).shape[2]))
    return _snap_context_frames(requested, available)


def _video_tail_from_latent(
    latent: dict[str, Any], frame_count: int
) -> tuple[list[torch.Tensor], list[int], int]:
    video, start, steps, covered = _video_tail_bounds(latent, frame_count)
    blocks = [
        video[:1, :, start + index : start + index + 1].clone()
        for index in range(steps)
    ]
    return blocks, _step_offsets(steps), covered


def _video_tail_bounds(
    latent: dict[str, Any], frame_count: int
) -> tuple[torch.Tensor, int, int, int]:
    """Validate an H3 tail and return its source tensor and temporal bounds."""
    video = _video_from_latent(latent)
    total_steps = int(video.shape[2])
    steps = _steps_for_frames(frame_count)
    if steps is None:
        raise ValueError(
            "easy h3 motion context: context length cannot be represented by "
            "whole H3 latent steps"
        )
    if steps > total_steps:
        raise ValueError(
            f"easy h3 motion context: requested {steps} latent steps, but the "
            f"context latent contains {total_steps}"
        )
    start = total_steps - steps
    if start % 5 != 0:
        raise RuntimeError(
            "easy h3 motion context: the context tail starts at an invalid "
            "H3 temporal cycle position"
        )
    covered = _pixel_frames(steps)
    return video, start, steps, covered


def _audio_tail_from_latent(
    latent: dict[str, Any], audio_frames: int
) -> tuple[torch.Tensor, int, float]:
    parts = _streams_from_latent(latent)
    if len(parts) < 2:
        raise ValueError(
            "easy h3 motion context: context_latent has no audio stream"
        )
    video, audio = parts[0], parts[1]
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if audio.ndim == 3:
        audio = audio.unsqueeze(0)
    if audio.ndim != 4:
        raise ValueError(
            "easy h3 motion context: expected audio latent [B,C,2,T], "
            f"got shape {tuple(audio.shape)}"
        )
    total_steps = int(audio.shape[-1])
    video_frames = _pixel_frames(int(video.shape[2]))
    overhang = total_steps - FRAME_RESCALE * video_frames
    if not -0.5 < overhang < 0.5:
        LOGGER.warning(
            "Unexpected H3 audio grid (%d steps for %d frames); ignoring overhang",
            total_steps,
            video_frames,
        )
        overhang = 0.0
    requested_steps = int(round(audio_frames / FPS * AUDIO_HZ))
    if requested_steps > total_steps:
        LOGGER.warning(
            "Requested %d audio steps but only %d are available",
            requested_steps,
            total_steps,
        )
        requested_steps = total_steps
    if requested_steps < 1:
        raise ValueError("easy h3 motion context: audio context window is empty")
    return (
        audio[:1, ..., total_steps - requested_steps :].clone(),
        requested_steps,
        float(overhang),
    )


def trim_motion_context_latent(
    latent: dict[str, Any],
    context_length: int | str = "22",
) -> dict[str, Any]:
    """Copy only the H3 AV tail needed by the next context segment to CPU."""
    available_frames = _pixel_frames(int(_video_from_latent(latent).shape[2]))
    frame_count = min(int(context_length), available_frames)
    video, start, steps, covered = _video_tail_bounds(latent, frame_count)
    audio, _, _ = _audio_tail_from_latent(latent, covered)
    video = video[:1, :, start : start + steps].detach()
    streams = tuple(
        stream.detach().to(device="cpu", copy=True).contiguous()
        for stream in (video, audio)
    )
    output = {"samples": _official_nested_tensor(streams)}
    if (geiru_audio := latent.get("geiru_audio")) is not None:
        if not isinstance(geiru_audio, torch.Tensor) or geiru_audio.ndim != 4:
            raise ValueError("Geiru drop requires an H3 audio handoff latent")
        output["geiru_audio"] = geiru_audio.detach().to(device="cpu", copy=True).contiguous()
        if (tail_steps := latent.get("geiru_audio_tail_steps")) is not None:
            output["geiru_audio_tail_steps"] = tail_steps.detach().to(device="cpu", copy=True)
    anchor_samples = latent.get("anchor_samples")
    if anchor_samples is not None:
        if not isinstance(anchor_samples, torch.Tensor) or anchor_samples.ndim != 5:
            raise ValueError(
                "easy h3 motion context: anchor_samples must be a video latent"
            )
        output["anchor_samples"] = (
            anchor_samples.detach().to(device="cpu", copy=True).contiguous()
        )
    return output


def capture_geiru_audio(
    latent: dict[str, Any], join_frame: int
) -> dict[str, torch.Tensor]:
    """Keep the native audio immediately after the delivery cut."""
    streams = _streams_from_latent(latent)
    if len(streams) < 2 or streams[1].ndim != 4 or streams[1].shape[2] != 2:
        raise ValueError("Geiru drop requires an H3 stereo audio latent")
    audio = streams[1]
    join = round(int(join_frame) * FRAME_RESCALE)
    end = min(join + GEIRU_AUDIO_TAIL_STEPS, audio.shape[-1])
    if join <= 0 or end <= join:
        raise ValueError(
            f"Geiru drop needs audio after latent step {join}, "
            f"but the segment has {audio.shape[-1]} steps"
        )
    return {
        "geiru_audio": audio[:1, ..., join:end].detach().to(device="cpu", copy=True).contiguous(),
        "geiru_audio_tail_steps": torch.tensor(end - join, dtype=torch.int64, device="cpu"),
    }


def extract_direct_context_latent(
    full_latent: dict[str, Any],
    valid_end_frames: int,
    context_length: int | str = "22",
    *,
    geiru_drop: bool = False,
) -> dict[str, Any]:
    """Slice a phase-0 AV context tail directly from an uncropped H3 latent.

    Requires ``valid_end_frames`` to land on an H3 17k+5 grid boundary so the
    extracted prefix starts on a phase-0 cycle boundary without a VAE decode/
    re-encode round-trip.
    """
    streams = _streams_from_latent(full_latent)
    if len(streams) < 2:
        raise ValueError(
            "easy h3 motion context: direct extraction requires both video and audio streams"
        )
    video, audio = streams[0], streams[1]
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if audio.ndim == 3:
        audio = audio.unsqueeze(0)
    if video.ndim != 5 or audio.ndim != 4 or int(audio.shape[2]) != 2:
        raise ValueError(
            "easy h3 motion context: invalid H3 AV latent shape for direct extraction"
        )

    end_steps = _steps_for_frames(int(valid_end_frames))
    if end_steps is None or end_steps % 5 != 2:
        raise ValueError(
            f"valid_end_frames={valid_end_frames} does not land on an H3 17k+5 boundary; "
            "direct phase-0 latent tail extraction is unsupported"
        )
    if end_steps > int(video.shape[2]):
        raise ValueError(
            f"valid_end_frames={valid_end_frames} ({end_steps} steps) exceeds "
            f"latent length ({int(video.shape[2])} steps)"
        )

    available_valid_frames = int(valid_end_frames)
    requested_frames = _snap_context_frames(int(context_length), available_valid_frames)
    overlap_steps = _steps_for_frames(requested_frames)
    if overlap_steps is None:
        raise ValueError(
            f"Requested context length {requested_frames} does not align to whole H3 steps"
        )
    start_step = end_steps - overlap_steps
    if start_step < 0 or start_step % 5 != 0:
        raise RuntimeError(
            f"Direct context tail [{start_step}:{end_steps}] does not start on phase 0"
        )

    audio_end = min(int(audio.shape[-1]), round(int(valid_end_frames) * FRAME_RESCALE))
    audio_steps = min(audio_end, round(requested_frames * FRAME_RESCALE))
    if audio_steps < 1:
        raise ValueError("easy h3 motion context: direct audio context window is empty")
    audio_start = audio_end - audio_steps

    video_tail = video[:1, :, start_step:end_steps].detach().to(device="cpu", copy=True).contiguous()
    audio_tail = audio[:1, ..., audio_start:audio_end].detach().to(device="cpu", copy=True).contiguous()
    output: dict[str, Any] = {
        "samples": _official_nested_tensor((video_tail, audio_tail)),
    }
    # Preserve the final 5-frame video slice as anchor_samples when available.
    anchor_steps = _steps_for_frames(REENCODED_ANCHOR_FRAMES)
    if anchor_steps is not None and end_steps >= anchor_steps and (end_steps - anchor_steps) % 5 == 0:
        output["anchor_samples"] = (
            video[:1, :, end_steps - anchor_steps : end_steps]
            .detach()
            .to(device="cpu", copy=True)
            .contiguous()
        )
    if geiru_drop and int(audio.shape[-1]) > audio_end:
        output.update(capture_geiru_audio(full_latent, int(valid_end_frames)))
    return output


def apply_context_swap_noise(
    latent: dict[str, Any],
    context_length: int | str = "22",
    seed: int = 0,
    alpha: float = CONTEXT_SWAP_NOISE_ALPHA,
    alpha_end: float = CONTEXT_SWAP_NOISE_ALPHA_END,
    ramp_steps: int = CONTEXT_SWAP_NOISE_RAMP_STEPS,
) -> dict[str, Any]:
    """Return a disposable context copy with tapered video-latent noise."""
    alpha = float(alpha)
    alpha_end = float(alpha_end)
    if not 0.0 <= alpha_end <= alpha <= 1.0:
        raise ValueError(
            "easy h3 context swap: expected 0 <= alpha_end <= alpha <= 1"
        )

    parts = _streams_from_latent(latent)
    source_video, start, steps, covered = _video_tail_bounds(
        latent,
        int(context_length),
    )
    ramp = min(max(1, int(ramp_steps)), steps)
    output_video = source_video.clone()
    tail = output_video[:, :, start : start + steps]
    scale = float(tail.detach().float().std().item())
    if scale != scale or scale in {float("inf"), float("-inf")} or scale <= 0.0:
        LOGGER.warning(
            "Context swap latent has a degenerate standard deviation; using unit noise"
        )
        scale = 1.0

    generator = torch.Generator(device="cpu").manual_seed(
        int(seed) & 0xFFFFFFFFFFFFFFFF
    )
    schedule: list[float] = []
    for index in range(steps):
        from_end = steps - 1 - index
        amount = (
            alpha
            if from_end >= ramp
            else alpha + (alpha_end - alpha) * (ramp - from_end) / ramp
        )
        schedule.append(round(amount, 4))
        block = output_video[:, :, start + index]
        noise = torch.randn(
            tuple(block.shape),
            generator=generator,
            dtype=torch.float32,
        ).mul_(scale)
        noise = noise.to(device=block.device, dtype=block.dtype)
        output_video[:, :, start + index] = (
            block * (1.0 - amount) + noise * amount
        )

    if parts[0].ndim == 4:
        output_video = output_video[0]
    output_parts = list(parts)
    output_parts[0] = output_video
    output = latent.copy()
    output["samples"] = _official_nested_tensor(tuple(output_parts))
    LOGGER.info(
        "Context swap noise: video=%d steps/%d frames alpha=%s; audio untouched",
        steps,
        covered,
        schedule,
    )
    return output


def _resize_frames(
    images: torch.Tensor, width: int, height: int
) -> torch.Tensor:
    try:
        import comfy.utils
    except ImportError as error:
        raise RuntimeError("ComfyUI image resize utilities are unavailable") from error
    samples = images[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(
        samples,
        width,
        height,
        "lanczos",
        "disabled",
    )
    return samples.movedim(1, -1)


def _encode_tail_audio(
    audio_vae: Any,
    audio: dict[str, Any],
    seconds: float,
) -> tuple[torch.Tensor, int]:
    waveform = audio.get("waveform")
    sample_rate = int(audio.get("sample_rate", 0))
    if not isinstance(waveform, torch.Tensor) or sample_rate <= 0:
        raise ValueError("easy h3 motion context: invalid context_audio")
    target_rate = int(getattr(audio_vae, "audio_sample_rate", 32000))
    if sample_rate != target_rate:
        try:
            import torchaudio
        except ImportError as error:
            raise RuntimeError(
                "torchaudio is required to resample H3 context audio"
            ) from error
        waveform = torchaudio.functional.resample(
            waveform,
            sample_rate,
            target_rate,
        )
    wanted = int(round(seconds * target_rate))
    available = int(waveform.shape[-1])
    if available > wanted:
        waveform = waveform[..., available - wanted :]
    encoded = audio_vae.encode(waveform[:1].movedim(1, -1))
    return encoded, int(encoded.shape[-1])


def _release_mask_inside_prefix(
    mask: torch.Tensor,
    prefix_steps: int,
    transition_steps: int,
) -> tuple[int, list[float]]:
    """Lock a copied prefix, then release it before generated latent begins."""
    prefix_steps = int(prefix_steps)
    ramp_steps = max(0, min(int(transition_steps), prefix_steps))
    locked_steps = prefix_steps - ramp_steps
    if locked_steps > 0:
        mask[..., :locked_steps] = 0.0
    ramp_values: list[float] = []
    if ramp_steps > 0:
        values = torch.arange(
            1,
            ramp_steps + 1,
            device=mask.device,
            dtype=mask.dtype,
        ) / float(ramp_steps + 1)
        shape = [1] * mask.ndim
        shape[-1] = ramp_steps
        mask[..., locked_steps:prefix_steps] = values.view(*shape)
        ramp_values = [round(float(value), 4) for value in values.detach().cpu()]
    return locked_steps, ramp_values


def _native_keyframe_stats(conditioning: Any) -> tuple[int, int]:
    """Count 0.4-style video/audio keyframes for compatibility checks."""
    max_video = 0
    max_audio = 0
    for _embedding, metadata in conditioning:
        video = 0
        audio = 0
        for keyframe in metadata.get("minimax_keyframes") or []:
            if keyframe.get("latent") is not None:
                video += 1
            if keyframe.get("audio_latent") is not None:
                audio += 1
        max_video = max(max_video, video)
        max_audio = max(max_audio, audio)
    return max_video, max_audio


def _copy_context_prefix(
    target: torch.Tensor,
    source: torch.Tensor,
    time_dim: int,
    existing_mask: torch.Tensor | None,
) -> None:
    step_count = source.shape[time_dim]
    prefix = target.narrow(time_dim, 0, step_count)
    source = source.to(device=prefix.device, dtype=prefix.dtype)
    if existing_mask is not None:
        mask_prefix = existing_mask.expand_as(target).narrow(time_dim, 0, step_count)
        source = torch.where(mask_prefix.to(device=prefix.device) == 0, prefix, source)
    prefix.copy_(source)


def _hard_av_latent(
    latent: dict[str, Any],
    context_latent: dict[str, Any],
    video_frames: int,
    video_transition_steps: int,
    audio_transition_steps: int,
    *,
    masked_hold: bool = False,
    geiru_drop: bool = False,
) -> dict[str, Any]:
    """Copy previous video/audio tails into the current H3 sampling seed."""
    existing_video_mask, existing_audio_mask = _noise_mask_streams(latent)
    target_parts = _streams_from_latent(latent)
    if len(target_parts) < 2:
        raise ValueError("easy h3 hard context: target latent has no audio stream")
    target_video, target_audio = target_parts[:2]
    if target_video.ndim == 4:
        target_video = target_video.unsqueeze(0)
    if target_audio.ndim == 3:
        target_audio = target_audio.unsqueeze(0)
    if (
        target_video.ndim != 5
        or target_audio.ndim != 4
        or int(target_audio.shape[2]) != 2
    ):
        raise ValueError("easy h3 hard context: expected H3 video/audio latent streams")
    if int(target_video.shape[0]) != int(target_audio.shape[0]):
        raise ValueError(
            "easy h3 hard context: target video/audio batch sizes differ"
        )

    previous_video, video_start, video_steps, covered = _video_tail_bounds(
        context_latent,
        int(video_frames),
    )
    copied_video = previous_video[:1, :, video_start : video_start + video_steps]
    if covered != int(video_frames):
        raise RuntimeError("easy h3 hard context: video context span changed")
    if video_steps < 1 or video_steps >= int(target_video.shape[2]):
        raise ValueError(
            "easy h3 hard context: copied video prefix must be shorter than target"
        )
    if (
        copied_video.shape[0] != target_video.shape[0]
        or copied_video.shape[1] != target_video.shape[1]
        or copied_video.shape[3:] != target_video.shape[3:]
    ):
        raise ValueError(
            "easy h3 hard context: context and target video latent shapes differ"
        )
    output_video = target_video.clone()
    video_mask = torch.ones_like(output_video[:, :1], dtype=torch.float32)
    temporal_mask = video_mask.permute(0, 1, 3, 4, 2)
    video_locked, video_ramp = _release_mask_inside_prefix(
        temporal_mask,
        video_steps,
        video_transition_steps,
    )
    video_mask = temporal_mask.permute(0, 1, 4, 2, 3).contiguous()

    copied_audio, audio_steps, overhang = _audio_tail_from_latent(
        context_latent,
        int(video_frames),
    )
    if masked_hold and audio_steps != round(covered * FRAME_RESCALE):
        raise ValueError(
            "easy h3 masked hold: the previous audio cannot fill the context prefix"
        )
    if geiru_drop and (geiru_audio := context_latent.get("geiru_audio")) is not None:
        if not isinstance(geiru_audio, torch.Tensor) or geiru_audio.ndim != 4:
            raise ValueError("Geiru drop requires an H3 audio handoff latent")
        stored_tail_steps = context_latent.get("geiru_audio_tail_steps")
        tail_steps = (
            LEGACY_GEIRU_AUDIO_TAIL_STEPS if stored_tail_steps is None
            else int(stored_tail_steps.item())
        )
        if not 0 < tail_steps <= LEGACY_GEIRU_AUDIO_TAIL_STEPS:
            raise ValueError("Geiru audio tail length is invalid")
        join = geiru_audio.shape[-1] - tail_steps
        if join < 0 or geiru_audio.shape[:3] != copied_audio.shape[:3]:
            raise ValueError("Geiru audio handoff is incompatible with the context audio")
        extra_steps = max(
            0, min(tail_steps, GEIRU_AUDIO_TAIL_STEPS, target_audio.shape[-1] - audio_steps - 1)
        )
        if extra_steps:
            handoff = geiru_audio[..., join : join + extra_steps].to(copied_audio)
            copied_audio = torch.cat((copied_audio, handoff), dim=-1)
            audio_steps += extra_steps
            audio_transition_steps = min(GEIRU_AUDIO_RELEASE_STEPS, extra_steps)
    if audio_steps < 1 or audio_steps >= int(target_audio.shape[-1]):
        raise ValueError(
            "easy h3 hard context: copied audio prefix must be shorter than target"
        )
    if copied_audio.shape[:3] != target_audio.shape[:3]:
        raise ValueError(
            "easy h3 hard context: context and target audio latent shapes differ"
        )
    output_audio = target_audio.clone()
    audio_mask = torch.ones_like(output_audio[:, :1], dtype=torch.float32)
    audio_locked, audio_ramp = _release_mask_inside_prefix(
        audio_mask,
        audio_steps,
        audio_transition_steps,
    )
    video_mask = _merge_noise_mask(
        video_mask,
        existing_video_mask,
        "video",
    )
    audio_mask = _merge_noise_mask(
        audio_mask,
        existing_audio_mask,
        "audio",
    )
    _copy_context_prefix(
        output_video, copied_video, 2, existing_video_mask if masked_hold else None
    )
    _copy_context_prefix(
        output_audio, copied_audio, -1, existing_audio_mask if masked_hold else None
    )
    output = latent.copy()
    output["samples"] = _official_nested_tensor((output_video, output_audio))
    output["noise_mask"] = _official_nested_tensor((video_mask, audio_mask))
    LOGGER.info(
        "%s AV context: video=%d steps/%d frames (lock=%d ramp=%s), "
        "audio=%d steps/%d frames (overhang=%.3f lock=%d ramp=%s)",
        "Masked hold" if masked_hold else "Hard",
        video_steps,
        covered,
        video_locked,
        video_ramp or "off",
        audio_steps,
        video_frames,
        overhang,
        audio_locked,
        audio_ramp or "off",
    )
    return output


def _reencoded_anchor_av_latent(
    latent: dict[str, Any],
    anchor_latent: dict[str, Any],
    context_frames: int,
    anchor_frames: int = REENCODED_ANCHOR_FRAMES,
) -> dict[str, Any]:
    """Hard-pin video context while preserving the target audio and its mask."""
    context_steps = _steps_for_frames(int(context_frames))
    anchor_video_steps = _steps_for_frames(int(anchor_frames))
    if context_steps is None or anchor_video_steps is None:
        raise ValueError(
            "easy h3 anchor context: context and anchor lengths must align "
            "to whole H3 latent steps"
        )
    anchor_start = context_steps - anchor_video_steps
    if anchor_start < 0 or anchor_start % len(FRAME_PER_TOKEN) != 0:
        raise ValueError(
            "easy h3 anchor context: anchor must begin on an H3 temporal cycle"
        )

    existing_video_mask, existing_audio_mask = _noise_mask_streams(latent)
    target_parts = _streams_from_latent(latent)
    if len(target_parts) < 2:
        raise ValueError("easy h3 anchor context: target latent has no audio stream")
    target_video, target_audio = target_parts[:2]
    if target_video.ndim == 4:
        target_video = target_video.unsqueeze(0)
    if target_audio.ndim == 3:
        target_audio = target_audio.unsqueeze(0)
    if target_video.ndim != 5 or target_audio.ndim != 4:
        raise ValueError("easy h3 anchor context: invalid target AV latent dimensions")
    if context_steps >= int(target_video.shape[2]):
        raise ValueError(
            "easy h3 anchor context: context prefix must be shorter than target"
        )

    blocks, _, covered = _video_tail_from_latent(anchor_latent, int(anchor_frames))
    anchor_video = torch.cat(blocks, dim=2)
    if covered != int(anchor_frames):
        raise RuntimeError("easy h3 anchor context: video anchor span changed")
    if (
        anchor_video.shape[0] != target_video.shape[0]
        or anchor_video.shape[1] != target_video.shape[1]
        or anchor_video.shape[3:] != target_video.shape[3:]
    ):
        raise ValueError(
            "easy h3 anchor context: anchor and target video latent shapes differ"
        )
    output_video = target_video.clone()
    output_video[:, :, anchor_start:context_steps] = anchor_video.to(
        device=output_video.device,
        dtype=output_video.dtype,
    )
    video_mask = torch.ones_like(output_video[:, :1], dtype=torch.float32)
    video_mask[:, :, anchor_start:context_steps] = 0.0

    output_audio = target_audio
    audio_mask = torch.ones_like(output_audio[:, :1], dtype=torch.float32)

    output = latent.copy()
    output["samples"] = _official_nested_tensor((output_video, output_audio))
    output["noise_mask"] = _official_nested_tensor(
        (
            _merge_noise_mask(video_mask, existing_video_mask, "video"),
            _merge_noise_mask(audio_mask, existing_audio_mask, "audio"),
        )
    )
    LOGGER.info(
        "Video context: prefix=%d frames, hard hold=%d frames "
        "(video steps=%d:%d); audio and its mask are preserved",
        context_frames,
        anchor_frames,
        anchor_start,
        context_steps,
    )
    return output


def _video_anchor_from_context_latent(
    context_latent: dict[str, Any],
    anchor_frames: int = REENCODED_ANCHOR_FRAMES,
) -> dict[str, torch.Tensor]:
    """Use an embedded pixel anchor or the matching context-video tail."""
    anchor_samples = context_latent.get("anchor_samples")
    if anchor_samples is not None:
        if not isinstance(anchor_samples, torch.Tensor) or anchor_samples.ndim != 5:
            raise ValueError(
                "easy h3 anchor context: anchor_samples must be [B,C,T,H,W]"
            )
        return {"samples": anchor_samples}
    blocks, _, covered = _video_tail_from_latent(context_latent, int(anchor_frames))
    if covered != int(anchor_frames):
        raise RuntimeError("easy h3 anchor context: video anchor span changed")
    return {"samples": torch.cat(blocks, dim=2)}


def apply_reencoded_anchor_motion_context(
    conditioning: Any,
    vae: Any,
    latent: dict[str, Any],
    context_latent: dict[str, Any],
    context_length: int | str = "22",
    anchor_length: int | str = str(REENCODED_ANCHOR_FRAMES),
    *,
    hold_full_video_prefix: bool = False,
) -> tuple[Any, int, dict[str, Any]]:
    """Use native Motion Context with a short anchor or a fully held video prefix."""
    output, trim_frames = apply_motion_context(
        conditioning=conditioning,
        vae=vae,
        latent=latent,
        context_length=context_length,
        audio_context_length=0,
        context_latent=context_latent,
        include_video_context=not hold_full_video_prefix,
    )
    video_keyframes, audio_keyframes = _native_keyframe_stats(output)
    if audio_keyframes < 1 or (not hold_full_video_prefix and video_keyframes < 1):
        raise RuntimeError(
            "easy h3 anchor context requires Motion Context 0.4.0+ native "
            "video/audio keyframes and ComfyUI 0.34.0+; got "
            f"video_keyframes={video_keyframes}, audio_keyframes={audio_keyframes}"
        )
    if hold_full_video_prefix:
        anchored = _reencoded_anchor_av_latent(
            latent, context_latent, context_frames=trim_frames, anchor_frames=trim_frames,
        )
    else:
        anchored = _reencoded_anchor_av_latent(
            latent,
            _video_anchor_from_context_latent(context_latent, int(anchor_length)),
            context_frames=int(trim_frames),
            anchor_frames=int(anchor_length),
        )
    return output, trim_frames, anchored


def apply_hard_motion_context(
    conditioning: Any,
    vae: Any,
    latent: dict[str, Any],
    context_latent: dict[str, Any],
    context_length: int | str = "22",
    video_transition_steps: int = 4,
    audio_transition_steps: int = 4,
) -> tuple[Any, int, dict[str, Any]]:
    """Apply normal H3 layout conditioning plus hard AV latent continuity."""
    output, trim_frames = apply_motion_context(
        conditioning=conditioning,
        vae=vae,
        latent=latent,
        context_length=context_length,
        audio_context_length=0,
        context_latent=context_latent,
    )
    return build_hard_motion_context(
        conditioning=output,
        trim_frames=trim_frames,
        latent=latent,
        context_latent=context_latent,
        video_transition_steps=video_transition_steps,
        audio_transition_steps=audio_transition_steps,
    )


def apply_masked_motion_context(
    conditioning: Any,
    latent: dict[str, Any],
    context_latent: dict[str, Any],
    context_length: int | str = "22",
    *,
    geiru_drop: bool = False,
) -> tuple[Any, int, dict[str, Any]]:
    """Hold the preceding AV prefix in the target latent and keep later guides."""
    frames = motion_context_frame_count(context_latent, int(context_length))
    _ensure_native_layout()
    output = _hard_av_latent(
        latent, context_latent, frames, 0, 0, masked_hold=True, geiru_drop=geiru_drop
    )
    target_frames = _pixel_frames(int(_video_from_latent(latent).shape[2]))
    conditioning = _replace_head_keyframes(conditioning, frames, target_frames, [])
    return conditioning, frames, output


def build_hard_motion_context(
    conditioning: Any,
    trim_frames: int,
    latent: dict[str, Any],
    context_latent: dict[str, Any],
    video_transition_steps: int = 4,
    audio_transition_steps: int = 4,
) -> tuple[Any, int, dict[str, Any]]:
    """Validate native conditioning and add hard continuity to its target."""
    video_keyframes, audio_keyframes = _native_keyframe_stats(conditioning)
    if video_keyframes < 1 or audio_keyframes < 1:
        raise RuntimeError(
            "easy h3 hard context requires Motion Context 0.4.0+ native "
            "video/audio keyframes and ComfyUI 0.34.0+; got "
            f"video_keyframes={video_keyframes}, audio_keyframes={audio_keyframes}"
        )
    hard_latent = _hard_av_latent(
        latent,
        context_latent,
        int(trim_frames),
        video_transition_steps,
        audio_transition_steps,
    )
    LOGGER.info(
        "Hard AV kept native conditioning (%d video keyframes, %d audio "
        "keyframes); minimax_refs untouched",
        video_keyframes,
        audio_keyframes,
    )
    return conditioning, trim_frames, hard_latent


def apply_hires_continuity(
    current_hires_latent: dict[str, Any],
    previous_hires_latent: dict[str, Any],
    context_length: int | str = "22",
    video_transition_steps: int = 4,
) -> tuple[dict[str, Any], int]:
    """Build the masked high-resolution seed for an H3 second pass."""
    current_parts = _streams_from_latent(current_hires_latent)
    previous_parts = _streams_from_latent(previous_hires_latent)
    if len(current_parts) < 2 or not previous_parts:
        raise ValueError("easy h3 hires continuity: missing H3 AV latent streams")
    current_video, current_audio = current_parts[:2]
    previous_video = previous_parts[0]
    if current_video.ndim == 4:
        current_video = current_video.unsqueeze(0)
    if previous_video.ndim == 4:
        previous_video = previous_video.unsqueeze(0)
    if current_audio.ndim == 3:
        current_audio = current_audio.unsqueeze(0)
    if current_video.ndim != 5 or previous_video.ndim != 5 or current_audio.ndim != 4:
        raise ValueError("easy h3 hires continuity: invalid H3 latent dimensions")
    if (
        previous_video.shape[0] != current_video.shape[0]
        or previous_video.shape[1] != current_video.shape[1]
        or previous_video.shape[3:] != current_video.shape[3:]
    ):
        raise ValueError(
            "easy h3 hires continuity: previous and current video resolutions differ"
        )

    blocks, _, covered = _video_tail_from_latent(
        previous_hires_latent,
        int(context_length),
    )
    copied_video = torch.cat(blocks, dim=2)
    copied_steps = int(copied_video.shape[2])
    if copied_steps < 1 or copied_steps >= int(current_video.shape[2]):
        raise ValueError(
            "easy h3 hires continuity: copied prefix must be shorter than target"
        )
    output_video = current_video.clone()
    output_video[:, :, :copied_steps] = copied_video.to(
        device=output_video.device,
        dtype=output_video.dtype,
    )
    video_mask = torch.ones_like(output_video[:, :1], dtype=torch.float32)
    temporal_mask = video_mask.permute(0, 1, 3, 4, 2)
    locked_steps, ramp_values = _release_mask_inside_prefix(
        temporal_mask,
        copied_steps,
        video_transition_steps,
    )
    video_mask = temporal_mask.permute(0, 1, 4, 2, 3).contiguous()
    audio_mask = torch.zeros_like(current_audio[:, :1], dtype=torch.float32)
    output = current_hires_latent.copy()
    if "noise_mask" in output:
        LOGGER.info("HiRes continuity is replacing the incoming noise_mask")
    output["samples"] = _official_nested_tensor((output_video, current_audio))
    output["noise_mask"] = _official_nested_tensor((video_mask, audio_mask))
    LOGGER.info(
        "HiRes continuity: video=%d steps/%d frames (lock=%d ramp=%s); "
        "second-pass audio is frozen",
        copied_steps,
        covered,
        locked_steps,
        ramp_values or "off",
    )
    return output, int(covered)


def apply_hires_anchor_continuity(
    current_hires_latent: dict[str, Any],
    previous_hires_latent: dict[str, Any],
    context_length: int | str = "22",
    anchor_length: int | str = str(REENCODED_ANCHOR_FRAMES),
    vae: Any | None = None,
) -> tuple[dict[str, Any], int]:
    """Hard-pin a re-encoded boundary anchor during ordinary hi-res refine."""
    context_frames = motion_context_frame_count(previous_hires_latent, int(context_length))
    anchor = _video_anchor_from_context_latent(previous_hires_latent, int(anchor_length))
    anchor_samples = anchor["samples"]
    target_height, target_width = _video_from_latent(current_hires_latent).shape[-2:]
    anchor_height, anchor_width = anchor_samples.shape[-2:]
    if vae is not None and (anchor_height, anchor_width) != (target_height, target_width):
        images = vae.decode(anchor_samples)
        images = images.reshape(-1, *images.shape[-3:])
        height, width = images.shape[1:3]
        anchor = {"samples": vae.encode(_resize_frames(
            images, width * target_width // anchor_width, height * target_height // anchor_height,
        ))}
    output = _reencoded_anchor_av_latent(
        current_hires_latent,
        anchor,
        context_frames=context_frames,
        anchor_frames=int(anchor_length),
    )
    masks = _streams_from_latent({"samples": output["noise_mask"]})
    samples = _streams_from_latent(output)
    if len(masks) < 2 or len(samples) < 2:
        raise ValueError("easy h3 hires anchor: missing H3 AV streams")
    masks[1] = torch.zeros_like(samples[1][:, :1], dtype=torch.float32)
    output["noise_mask"] = _official_nested_tensor(tuple(masks))
    LOGGER.info("HiRes anchor continuity: second-pass audio is frozen")
    return output, context_frames


def apply_motion_context(
    conditioning: Any,
    vae: Any,
    latent: dict[str, Any],
    context_length: int | str,
    audio_context_length: int = 24,
    context_frames: torch.Tensor | None = None,
    context_latent: dict[str, Any] | None = None,
    audio_vae: Any | None = None,
    context_audio: dict[str, Any] | None = None,
    *,
    include_video_context: bool = True,
) -> tuple[Any, int]:
    """Attach previous-clip video/audio tails to MiniMax H3 conditioning."""
    target_video = _video_from_latent(latent)
    latent_steps = int(target_video.shape[2])
    width = int(target_video.shape[4]) * 16
    height = int(target_video.shape[3]) * 16
    target_frames = _pixel_frames(latent_steps)

    if context_latent is not None:
        source_video = _video_from_latent(context_latent)
        source_width = int(source_video.shape[4]) * 16
        source_height = int(source_video.shape[3]) * 16
        if (source_width, source_height) != (width, height):
            raise ValueError(
                "easy h3 motion context: context latent resolution "
                f"{source_width}x{source_height} does not match target "
                f"{width}x{height}"
            )
        if int(source_video.shape[1]) != int(target_video.shape[1]):
            raise ValueError(
                "easy h3 motion context: context and target latent channels differ"
            )
        available_frames = _pixel_frames(int(source_video.shape[2]))
        source_kind = "latent"
    else:
        if context_frames is None:
            raise ValueError(
                "easy h3 motion context: connect context_latent or context_frames"
            )
        available_frames = int(context_frames.shape[0])
        source_kind = "pixels"

    pinned_frames = _snap_context_frames(int(context_length), available_frames)
    if pinned_frames >= target_frames:
        raise ValueError(
            "easy h3 motion context: the pinned context must be shorter than "
            "the target clip"
        )

    _ensure_native_layout()
    if not include_video_context:
        # A fully held video prefix already supplies these frames to the denoiser.
        blocks, offsets, span = [], [], pinned_frames
    elif source_kind == "latent":
        blocks, offsets, span = _video_tail_from_latent(
            context_latent,
            pinned_frames,
        )
    else:
        assert context_frames is not None
        tail = _resize_frames(
            context_frames[available_frames - pinned_frames :],
            width,
            height,
        )
        encoded = vae.encode(tail)
        if getattr(encoded, "ndim", 0) != 5:
            raise ValueError(
                "easy h3 motion context: video VAE returned a non-H3 latent"
            )
        steps = int(encoded.shape[2])
        offsets = _step_offsets(steps)
        span = _pixel_frames(steps)
        if span != pinned_frames:
            raise RuntimeError(
                "easy h3 motion context: the video VAE temporal grid changed"
            )
        blocks = [encoded[:, :, index : index + 1] for index in range(steps)]

    keyframes = [
        {
            "resolved_frame_index": position,
            "latent": block,
        }
        for position, block in zip(offsets, blocks)
    ]

    audio_keyframe: dict[str, Any] | None = None
    audio_frames = 0
    audio_steps = 0
    if context_latent is not None or context_audio is not None:
        audio_frames = int(audio_context_length) or span
        if context_latent is not None:
            audio_latent, audio_steps, overhang = _audio_tail_from_latent(
                context_latent,
                audio_frames,
            )
        else:
            if audio_vae is None or context_audio is None:
                raise ValueError(
                    "easy h3 motion context: context_audio requires audio_vae"
                )
            audio_latent, audio_steps = _encode_tail_audio(
                audio_vae,
                context_audio,
                audio_frames / FPS,
            )
            overhang = 0.0
        end_frame = float(span) + overhang / FRAME_RESCALE
        end_frame = round(FRAME_RESCALE * end_frame) / FRAME_RESCALE
        audio_keyframe = {
            "resolved_frame_index": end_frame - audio_steps / FRAME_RESCALE,
            "audio_latent": audio_latent,
        }

    if audio_keyframe is not None:
        keyframes.append(audio_keyframe)
    output = _replace_head_keyframes(conditioning, span, target_frames, keyframes)
    LOGGER.info(
        "H3 native context: %d video guide blocks; prefix=%d frames; audio=%d frames/%d steps",
        len(blocks),
        span,
        audio_frames,
        audio_steps,
    )
    return output, span


def _replace_head_keyframes(
    conditioning: Any,
    span: int,
    target_frames: int,
    keyframes: list[dict[str, Any]],
) -> Any:
    """Remove conflicting head anchors while preserving later audio/video guides."""
    output = []
    dropped_positions: list[int | float] = []
    for embedding, metadata in conditioning:
        values = metadata.copy()
        previous_keyframes = values.get("minimax_keyframes") or []
        kept_keyframes = []
        for keyframe in previous_keyframes:
            position = keyframe.get("resolved_frame_index", 0)
            if position >= target_frames:
                raise ValueError(
                    "easy h3 motion context: conditioning keyframe at frame "
                    f"{position} exceeds the {target_frames}-frame target"
                )
            if position < span:
                dropped_positions.append(position)
                continue
            kept_keyframes.append(dict(keyframe))
        values["minimax_keyframes"] = kept_keyframes + keyframes
        output.append([embedding, values])

    if dropped_positions:
        LOGGER.warning(
            "Dropped existing keyframe anchors inside the context prefix: %s",
            sorted(set(dropped_positions)),
        )
    return output
