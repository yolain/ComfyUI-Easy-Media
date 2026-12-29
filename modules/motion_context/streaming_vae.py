"""Bounded-memory streaming decode for native MiniMaxH3VideoVAE (temporal & noncausal)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
import logging
from typing import Any, Literal

import torch

from .planner import h3_pixel_frames

logger = logging.getLogger(__name__)

StreamingMode = Literal[
    "minimax_h3_temporal",
    "minimax_h3_noncausal",
    "generic_vae_decode",
]

# Default 2 GiB safety guard for non-native VAEs that must materialize a full
# dense float32 output tensor in RAM/VRAM.
DEFAULT_GENERIC_DECODE_BUDGET_BYTES: int = 2 * 1024 * 1024 * 1024
DEFAULT_YIELD_CHUNK_FRAMES: int = 17

_TEMPORAL_REQUIRED_ATTRS: tuple[str, ...] = (
    "_decode_temporal_chunks",
    "_adaptive_decode",
    "blend",
    "_finalize_pixels",
    "latents_mean",
    "latents_std",
    "tokens_chunk_size",
    "token_overlap",
    "token_drop",
    "vae_ratio_t",
    "frame_pre_padding",
    "frame_overlap",
)


def _unwrap_first_stage(vae: Any) -> Any:
    return getattr(vae, "first_stage_model", vae)


def detect_video_vae_streaming_mode(vae: Any) -> StreamingMode:
    """Detect whether ``vae`` supports bounded-memory native H3 streaming."""
    first_stage = _unwrap_first_stage(vae)
    if first_stage is None:
        return "generic_vae_decode"

    is_noncausal = getattr(first_stage, "noncausal", False) is True
    if is_noncausal:
        decoder = getattr(first_stage, "decoder", None)
        if (
            decoder is not None
            and callable(getattr(decoder, "iter_decode", None))
            and callable(getattr(first_stage, "post_quant_conv", None))
            and callable(getattr(first_stage, "_finalize_pixels", None))
            and hasattr(first_stage, "latents_mean")
            and hasattr(first_stage, "latents_std")
        ):
            return "minimax_h3_noncausal"
        return "generic_vae_decode"

    if all(hasattr(first_stage, attr) for attr in _TEMPORAL_REQUIRED_ATTRS):
        return "minimax_h3_temporal"
    return "generic_vae_decode"


def _normalize_pixels_to_uint8_hwc(pixels: torch.Tensor) -> torch.Tensor:
    """Convert finalized pixels ``[1, 3, T, H, W]`` or ``[1, T, H, W, 3]`` to CPU uint8 ``[T, H, W, 3]``."""
    tensor = pixels.detach().cpu()
    if tensor.ndim == 5:
        if tensor.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 decoded video, got {tuple(tensor.shape)}")
        if tensor.shape[1] == 3 and tensor.shape[-1] != 3:
            tensor = tensor[0].permute(1, 2, 3, 0)
        elif tensor.shape[-1] == 3:
            tensor = tensor[0]
        else:
            raise ValueError(f"Unsupported 5D decoded video shape: {tuple(tensor.shape)}")
    elif tensor.ndim == 4:
        if tensor.shape[1] == 3 and tensor.shape[-1] != 3:
            tensor = tensor.permute(0, 2, 3, 1)
        elif tensor.shape[-1] != 3:
            raise ValueError(f"Unsupported 4D decoded video shape: {tuple(tensor.shape)}")
    else:
        raise ValueError(f"Expected 4D or 5D decoded video tensor, got {tuple(tensor.shape)}")

    if tensor.dtype == torch.uint8:
        return tensor.contiguous()
    tensor = tensor.to(torch.float32)
    if tensor.numel() > 0:
        min_val = float(tensor.min().item())
        max_val = float(tensor.max().item())
        if min_val < -0.05 and max_val <= 1.05:
            tensor = (tensor + 1.0) * 0.5
    return tensor.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).contiguous()


def _resolve_vae_runtime_context(
    vae: Any,
    first_stage: Any,
    latent_shape: tuple[int, ...],
    *,
    streaming_mode: StreamingMode,
) -> tuple[torch.device, torch.dtype, Any]:
    """Load ComfyUI VAE onto GPU when wrapped and return ``(device, dtype, ctx_manager)``."""
    device = getattr(vae, "device", None)
    dtype = getattr(vae, "vae_dtype", None)
    if device is None or dtype is None:
        if hasattr(first_stage, "parameters"):
            try:
                param = next(first_stage.parameters())
                device = device or param.device
                dtype = dtype or param.dtype
            except StopIteration:
                pass
        mean_buf = getattr(first_stage, "latents_mean", None)
        if isinstance(mean_buf, torch.Tensor):
            device = device or mean_buf.device
            dtype = dtype or mean_buf.dtype
    device = torch.device(device) if device is not None else torch.device("cpu")
    dtype = dtype if isinstance(dtype, torch.dtype) else torch.float32

    ctx: Any = nullcontext()
    patcher = getattr(vae, "patcher", None)
    if patcher is not None:
        try:
            import comfy.model_management as model_management

            if hasattr(vae, "throw_exception_if_invalid"):
                vae.throw_exception_if_invalid()
            # Reserve VRAM for one streaming chunk (temporal) or full clip (noncausal).
            if streaming_mode == "minimax_h3_temporal":
                chunk_t = min(
                    latent_shape[2],
                    int(getattr(first_stage, "tokens_chunk_size", 5))
                    + int(getattr(first_stage, "token_overlap", 2)),
                )
                est_shape = (
                    latent_shape[0],
                    latent_shape[1],
                    chunk_t,
                    latent_shape[3],
                    latent_shape[4],
                )
            else:
                est_shape = latent_shape
            memory_used = (
                vae.memory_used_decode(est_shape, dtype)
                if callable(getattr(vae, "memory_used_decode", None))
                else 0
            )
            model_management.load_models_gpu(
                [patcher],
                memory_required=memory_used,
                force_full_load=bool(getattr(vae, "disable_offload", False)),
            )
            if hasattr(model_management, "cuda_device_context"):
                ctx = model_management.cuda_device_context(device)
        except ImportError:
            pass
    return device, dtype, ctx


def _crop_and_convert_finalized_part(
    part: torch.Tensor,
    *,
    global_start: int,
    valid_frames: int,
    crop_start: int,
    crop_end: int,
    finalize_fn: Any,
    process_output_fn: Any | None,
) -> torch.Tensor | None:
    """Finalize and convert only the portion overlapping ``[crop_start, crop_end)``."""
    global_end = global_start + valid_frames
    if valid_frames <= 0 or global_end <= crop_start or global_start >= crop_end:
        return None
    local_start = max(0, crop_start - global_start)
    local_end = min(valid_frames, crop_end - global_start)
    if local_end <= local_start:
        return None
    finalized = finalize_fn(part[:, :, :valid_frames, :, :])
    if process_output_fn is not None:
        finalized = process_output_fn(finalized)
    cropped = finalized[:, :, local_start:local_end, :, :]
    return _normalize_pixels_to_uint8_hwc(cropped)


def _iter_decode_minimax_h3_temporal(
    vae: Any,
    video_latent: torch.Tensor,
    *,
    crop_start_frame: int,
    crop_end_frame: int | None,
) -> Iterator[torch.Tensor]:
    """Stream finalized ``uint8`` chunks mirroring ``MiniMaxH3VideoVAE.decode_temporal``.

    Holds at most one 7-token decoded chunk + 5-frame overlap buffer in memory
    instead of preallocating a full-video float32 output tensor.
    """
    first_stage = _unwrap_first_stage(vae)
    process_output = getattr(vae, "process_output", None)
    device, dtype, ctx = _resolve_vae_runtime_context(
        vae, first_stage, tuple(video_latent.shape), streaming_mode="minimax_h3_temporal"
    )

    z_len = int(video_latent.shape[2])
    if callable(getattr(first_stage, "decode_output_shape", None)):
        total_output_frames = int(first_stage.decode_output_shape(video_latent.shape)[2])
    else:
        total_output_frames = h3_pixel_frames(z_len)

    crop_start = max(0, int(crop_start_frame))
    crop_end = (
        total_output_frames
        if crop_end_frame is None
        else min(total_output_frames, int(crop_end_frame))
    )
    if crop_end <= crop_start:
        return

    with torch.no_grad(), ctx:
        latents_mean = first_stage.latents_mean.view(1, -1, 1, 1, 1).to(device=device, dtype=dtype)
        latents_std = first_stage.latents_std.view(1, -1, 1, 1, 1).to(device=device, dtype=dtype)

        if z_len == 1:
            z_single = video_latent.to(device=device, dtype=dtype) * latents_std + latents_mean
            still_frame = getattr(first_stage, "still_frame", None)
            if still_frame is not None:
                dec = first_stage._adaptive_decode(
                    z_single, slice(still_frame, still_frame + 1)
                )
            else:
                first_slice = slice(
                    first_stage.frame_pre_padding, first_stage.frame_pre_padding + 1
                )
                dec = first_stage._adaptive_decode(
                    z_single.repeat(1, 1, first_stage.tokens_chunk_size, 1, 1),
                    first_slice,
                )
            out = _crop_and_convert_finalized_part(
                dec,
                global_start=0,
                valid_frames=1,
                crop_start=crop_start,
                crop_end=crop_end,
                finalize_fn=first_stage._finalize_pixels,
                process_output_fn=process_output,
            )
            if out is not None and out.shape[0] > 0:
                yield out
            return

        chunk_dec = int(first_stage.tokens_chunk_size * first_stage.vae_ratio_t)
        split_count = int(first_stage.token_drop > 0) + 1
        pad_tokens, num_chunks = first_stage._decode_temporal_chunks(z_len)

        dec_overlap: torch.Tensor | None = None
        write_pos = 0

        for i in range(num_chunks):
            if write_pos >= crop_end:
                break
            t_start = i * int(first_stage.tokens_chunk_size)
            t_end = t_start + int(first_stage.tokens_chunk_size) + int(first_stage.token_overlap)

            # Slice on CPU and pad only the final chunk if needed, avoiding a full-length GPU copy.
            if t_end <= z_len:
                clip_z = video_latent[:, :, t_start:t_end, :, :].to(device=device, dtype=dtype)
            else:
                base_slice = video_latent[:, :, min(t_start, z_len) : z_len, :, :]
                missing = t_end - max(t_start, z_len)
                if base_slice.shape[2] == 0:
                    clip_z = (
                        video_latent[:, :, -1:, :, :]
                        .repeat(1, 1, t_end - t_start, 1, 1)
                        .to(device=device, dtype=dtype)
                    )
                else:
                    pad_tail = video_latent[:, :, -1:, :, :].repeat(1, 1, missing, 1, 1)
                    clip_z = torch.cat([base_slice, pad_tail], dim=2).to(device=device, dtype=dtype)
            clip_z = clip_z * latents_std + latents_mean

            clip_dec = first_stage._adaptive_decode(clip_z)

            for j in range(split_count):
                f_start = j * chunk_dec
                f_end = min(f_start + chunk_dec, int(clip_dec.shape[2]))
                clip_dec_chunk = clip_dec[:, :, f_start:f_end, :, :]
                clip_dec_chunk = clip_dec_chunk[:, :, first_stage.frame_pre_padding :, :, :]

                if j == 0:
                    if dec_overlap is not None:
                        clip_dec_chunk = first_stage.blend(
                            dec_overlap, clip_dec_chunk, first_stage.frame_overlap, dim=-3
                        )
                        dec_overlap = None
                    copy_frames = min(
                        int(clip_dec_chunk.shape[2]),
                        max(0, total_output_frames - write_pos),
                    )
                    out = _crop_and_convert_finalized_part(
                        clip_dec_chunk,
                        global_start=write_pos,
                        valid_frames=copy_frames,
                        crop_start=crop_start,
                        crop_end=crop_end,
                        finalize_fn=first_stage._finalize_pixels,
                        process_output_fn=process_output,
                    )
                    write_pos += copy_frames
                    if out is not None and out.shape[0] > 0:
                        yield out
                else:
                    dec_overlap = clip_dec_chunk.contiguous()

            if i == num_chunks - 1 and dec_overlap is not None and write_pos < crop_end:
                copy_frames = min(
                    int(dec_overlap.shape[2]),
                    max(0, total_output_frames - write_pos),
                )
                out = _crop_and_convert_finalized_part(
                    dec_overlap,
                    global_start=write_pos,
                    valid_frames=copy_frames,
                    crop_start=crop_start,
                    crop_end=crop_end,
                    finalize_fn=first_stage._finalize_pixels,
                    process_output_fn=process_output,
                )
                write_pos += copy_frames
                dec_overlap = None
                if out is not None and out.shape[0] > 0:
                    yield out

            del clip_dec, clip_z


def _iter_decode_minimax_h3_noncausal(
    vae: Any,
    video_latent: torch.Tensor,
    *,
    crop_start_frame: int,
    crop_end_frame: int | None,
) -> Iterator[torch.Tensor]:
    """Stream finalized ``uint8`` blocks from ``MiniMaxH3VideoVAE.decoder.iter_decode``."""
    first_stage = _unwrap_first_stage(vae)
    process_output = getattr(vae, "process_output", None)
    device, dtype, ctx = _resolve_vae_runtime_context(
        vae, first_stage, tuple(video_latent.shape), streaming_mode="minimax_h3_noncausal"
    )

    z_len = int(video_latent.shape[2])
    if callable(getattr(first_stage, "decode_output_shape", None)):
        total_output_frames = int(first_stage.decode_output_shape(video_latent.shape)[2])
    else:
        total_output_frames = h3_pixel_frames(z_len)

    crop_start = max(0, int(crop_start_frame))
    crop_end = (
        total_output_frames
        if crop_end_frame is None
        else min(total_output_frames, int(crop_end_frame))
    )
    if crop_end <= crop_start:
        return

    with torch.no_grad(), ctx:
        latents_mean = first_stage.latents_mean.view(1, -1, 1, 1, 1).to(device=device, dtype=dtype)
        latents_std = first_stage.latents_std.view(1, -1, 1, 1, 1).to(device=device, dtype=dtype)
        z = video_latent.to(device=device, dtype=dtype) * latents_std + latents_mean

        still = z.shape[2] == 1
        if still:
            block = int(getattr(first_stage.decoder, "block", 5))
            z = z.repeat(1, 1, block, 1, 1)

        projected = first_stage.post_quant_conv(z)
        del z
        for f0, part in first_stage.decoder.iter_decode(projected):
            if still:
                out = _crop_and_convert_finalized_part(
                    part[:, :, :1, :, :],
                    global_start=0,
                    valid_frames=1,
                    crop_start=crop_start,
                    crop_end=crop_end,
                    finalize_fn=first_stage._finalize_pixels,
                    process_output_fn=process_output,
                )
                if out is not None and out.shape[0] > 0:
                    yield out
                break
            valid_frames = min(int(part.shape[2]), max(0, total_output_frames - int(f0)))
            out = _crop_and_convert_finalized_part(
                part,
                global_start=int(f0),
                valid_frames=valid_frames,
                crop_start=crop_start,
                crop_end=crop_end,
                finalize_fn=first_stage._finalize_pixels,
                process_output_fn=process_output,
            )
            if out is not None and out.shape[0] > 0:
                yield out
            if int(f0) + valid_frames >= crop_end:
                break


def _estimate_generic_decode_bytes(video_latent: torch.Tensor) -> int:
    # H3 spatial scale = 16x, RGB = 3 channels, float32 = 4 bytes.
    total_frames = h3_pixel_frames(int(video_latent.shape[2]))
    height = int(video_latent.shape[3]) * 16
    width = int(video_latent.shape[4]) * 16
    return total_frames * height * width * 3 * 4


def iter_decode_video_streaming(
    vae: Any,
    video_latent: torch.Tensor,
    *,
    crop_start_frame: int = 0,
    crop_end_frame: int | None = None,
    max_generic_buffer_bytes: int = DEFAULT_GENERIC_DECODE_BUDGET_BYTES,
    yield_chunk_frames: int = DEFAULT_YIELD_CHUNK_FRAMES,
) -> Iterator[torch.Tensor]:
    """Decode ``video_latent`` into bounded CPU ``uint8`` ``[chunk_t, H, W, 3]`` chunks.

    Dispatches native ``MiniMaxH3VideoVAE`` temporal or noncausal streaming when
    available so multi-minute clips decode with O(1) bounded memory. For generic
    or custom VAEs without native chunk hooks, enforces ``max_generic_buffer_bytes``
    before falling back to ``vae.decode`` so host RAM cannot silently OOM.
    """
    if video_latent.ndim != 5 or video_latent.shape[0] != 1:
        raise ValueError(
            f"Expected video latent [1, 24, T, H, W], got {tuple(video_latent.shape)}"
        )

    mode = detect_video_vae_streaming_mode(vae)
    if mode == "minimax_h3_temporal":
        yield from _iter_decode_minimax_h3_temporal(
            vae,
            video_latent,
            crop_start_frame=crop_start_frame,
            crop_end_frame=crop_end_frame,
        )
        return
    if mode == "minimax_h3_noncausal":
        yield from _iter_decode_minimax_h3_noncausal(
            vae,
            video_latent,
            crop_start_frame=crop_start_frame,
            crop_end_frame=crop_end_frame,
        )
        return

    estimated_bytes = _estimate_generic_decode_bytes(video_latent)
    if max_generic_buffer_bytes > 0 and estimated_bytes > max_generic_buffer_bytes:
        est_gib = estimated_bytes / (1024**3)
        budget_gib = max_generic_buffer_bytes / (1024**3)
        logger.warning(
            "[EasyMedia] Non-native Video VAE (%s) lacks streaming decode hooks and "
            "requires ~%.2f GiB (> %.2f GiB budget).",
            type(_unwrap_first_stage(vae)).__name__,
            est_gib,
            budget_gib,
        )
        raise MemoryError(
            f"当前 Video VAE ({type(_unwrap_first_stage(vae)).__name__}) 不支持原生流式解码，"
            f"整段解码预计需要 {est_gib:.2f} GiB 内存（超过安全预算 {budget_gib:.2f} GiB）。"
            "请切换为官方原生 MiniMaxH3VideoVAE 或缩短连续后(联合)解码链长度。"
        )

    with torch.no_grad():
        decoded = vae.decode(video_latent)
    frames = _normalize_pixels_to_uint8_hwc(decoded)
    del decoded
    start = max(0, int(crop_start_frame))
    end = frames.shape[0] if crop_end_frame is None else min(frames.shape[0], int(crop_end_frame))
    step = max(1, int(yield_chunk_frames))
    for pos in range(start, end, step):
        yield frames[pos : min(end, pos + step)].contiguous()
