"""Dynamic H3 Motion Context span planner and exact rational AV timing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .core import (
    AUDIO_HZ,
    FPS,
    FRAME_PER_TOKEN,
    FRAME_RESCALE,
    GEIRU_AUDIO_TAIL_STEPS,
    VIDEO_RUN_GRID,
)


SUPPORTED_OVERLAP_FRAMES: tuple[int, ...] = (5, 22, 39, 56, 73, 90)
DEFAULT_OVERLAP_FRAMES: int = 22
H3_FRAME_STEP: int = 17
H3_FRAME_REMAINDER: int = 5
H3_TOKENS_PER_CHUNK: int = 5
H3_SINGLE_WINDOW_MAX_FRAMES: int = 362
H3_DEFAULT_TAIL_FRAMES: int = 12
H3_BASE_CONTEXT_EXTRA_FRAMES: int = 34


def h3_pixel_frames(latent_steps: int) -> int:
    """Return pixel frame count covered by ``latent_steps`` starting at phase 0."""
    steps = int(latent_steps)
    if steps < 0:
        raise ValueError("latent_steps must be non-negative")
    full_cycles, remainder = divmod(steps, H3_TOKENS_PER_CHUNK)
    return full_cycles * H3_FRAME_STEP + sum(FRAME_PER_TOKEN[:remainder])


def h3_steps_for_frames(frame_count: int) -> int | None:
    """Return exact phase-0 video latent step count for ``frame_count``, or None."""
    frames = int(frame_count)
    if frames < 0:
        return None
    if frames == 0:
        return 0
    steps = 0
    covered = 0
    while covered < frames:
        covered += FRAME_PER_TOKEN[steps % H3_TOKENS_PER_CHUNK]
        steps += 1
    return steps if covered == frames else None


def h3_is_grid_aligned_frames(frame_count: int) -> bool:
    """Return True iff ``frame_count`` lies on the phase-0 H3 17k+5 grid."""
    frames = int(frame_count)
    return frames >= H3_FRAME_REMAINDER and (frames - H3_FRAME_REMAINDER) % H3_FRAME_STEP == 0


def h3_snap_up_frames(frame_count: int) -> int:
    """Return the smallest H3 17k+5 grid frame count >= max(5, frame_count)."""
    frames = max(H3_FRAME_REMAINDER, int(frame_count))
    remainder = (frames - H3_FRAME_REMAINDER) % H3_FRAME_STEP
    return frames if remainder == 0 else frames + (H3_FRAME_STEP - remainder)


def align_h3_context_chain(
    boundaries: list[int], overlaps: list[int], *, geiru_drop: bool, terminal_end_limit: int | None = None,
    continuity_modes: list[str] | None = None,
) -> list[int] | None:
    """Snap cuts relative to the root shot, optionally adjusting a free ending."""
    start = boundaries[0]
    def grid_floor(boundary: int) -> int:
        return start + H3_FRAME_REMAINDER + (
            (boundary - start - H3_FRAME_REMAINDER) // H3_FRAME_STEP
        ) * H3_FRAME_STEP

    def fits(index: int, left: int, right: int) -> bool:
        if right <= left or (index == 0 and right - left < DEFAULT_OVERLAP_FRAMES):
            return False
        overlap = overlaps[index]
        plan = plan_context_span(
            right - left,
            # A drift-controlled prefix needs no extra Geiru audio tail.
            continuity_mode=(continuity_modes[index] if continuity_modes else "context") if overlap else "shot",
            requested_overlap_frames=overlap or None,
            geiru_drop=geiru_drop,
        )
        return not plan.exceeds_single_window_limit

    cuts = [start]
    for index, boundary in enumerate(boundaries[1:-1]):
        lower = grid_floor(boundary)
        cut = lower if boundary - lower <= H3_FRAME_STEP // 2 else lower + H3_FRAME_STEP
        if not fits(index, cuts[-1], cut):
            return None
        cuts.append(cut)

    end = boundaries[-1]
    last_index = len(overlaps) - 1
    if terminal_end_limit is not None:
        lower = grid_floor(end)
        candidates = sorted((lower, lower + H3_FRAME_STEP), key=lambda cut: abs(cut - end))
        for cut in candidates:
            if cut <= terminal_end_limit and fits(last_index, cuts[-1], cut):
                return [*cuts, cut]
    return [*cuts, end] if fits(last_index, cuts[-1], end) else None


def h3_video_step_bounds(frame_index: int) -> tuple[int, int, int]:
    """Return (step_index, step_start_frame, step_end_frame) containing ``frame_index``."""
    target = int(frame_index)
    if target < 0:
        raise ValueError("frame_index must be non-negative")
    step = 0
    cursor = 0
    while True:
        width = FRAME_PER_TOKEN[step % H3_TOKENS_PER_CHUNK]
        if cursor + width > target:
            return step, cursor, cursor + width
        cursor += width
        step += 1


def h3_context_extra_generation_frames(overlap_frames: int) -> int:
    """Return the extra sampled frames for standard H3 context continuation.

    Preserves the legacy 22 -> 34 behavior (22 overlap + 12 tail) and scales by
    multiples of 17 frames across valid 17k+5 overlap values.
    """
    overlap = int(overlap_frames)
    if overlap <= 0:
        return 0
    if not h3_is_grid_aligned_frames(overlap):
        raise ValueError(
            f"overlap_frames must lie on the H3 17k+5 grid, got {overlap}"
        )
    return H3_BASE_CONTEXT_EXTRA_FRAMES + (overlap - DEFAULT_OVERLAP_FRAMES)


def h3_audio_tick_range(
    start_frame: int,
    end_frame: int,
    *,
    fps_num: int = FPS,
    fps_den: int = 1,
    ticks_per_second: int = int(AUDIO_HZ),
) -> tuple[int, int]:
    """Compute exact global audio latent tick boundaries via rational arithmetic."""
    if start_frame < 0 or end_frame < start_frame:
        raise ValueError(
            f"Invalid frame range [{start_frame}, {end_frame}) for audio tick mapping"
        )
    if fps_num <= 0 or fps_den <= 0 or ticks_per_second <= 0:
        raise ValueError("fps and ticks_per_second must be positive")
    fps = Fraction(fps_num, fps_den)
    start_tick = round(Fraction(start_frame) * ticks_per_second / fps)
    end_tick = round(Fraction(end_frame) * ticks_per_second / fps)
    return int(start_tick), int(end_tick)


def h3_audio_sample_range(
    start_frame: int,
    end_frame: int,
    sample_rate: int,
    *,
    fps_num: int = FPS,
    fps_den: int = 1,
) -> tuple[int, int]:
    """Compute exact global PCM sample boundaries via cumulative rational time."""
    if start_frame < 0 or end_frame < start_frame:
        raise ValueError(
            f"Invalid frame range [{start_frame}, {end_frame}) for audio sample mapping"
        )
    if fps_num <= 0 or fps_den <= 0 or sample_rate <= 0:
        raise ValueError("fps and sample_rate must be positive")
    fps = Fraction(fps_num, fps_den)
    start_sample = round(Fraction(start_frame) * sample_rate / fps)
    end_sample = round(Fraction(end_frame) * sample_rate / fps)
    return int(start_sample), int(end_sample)


def validate_overlap_frames(overlap_frames: int | None) -> int:
    """Validate an explicit user overlap setting against supported H3 grid options."""
    if overlap_frames is None:
        return DEFAULT_OVERLAP_FRAMES
    if isinstance(overlap_frames, bool) or not isinstance(overlap_frames, int):
        raise ValueError(
            f"context_overlap_frames must be one of {list(SUPPORTED_OVERLAP_FRAMES)}, "
            f"got {overlap_frames!r}"
        )
    if overlap_frames not in SUPPORTED_OVERLAP_FRAMES:
        raise ValueError(
            f"context_overlap_frames must be one of {list(SUPPORTED_OVERLAP_FRAMES)}, "
            f"got {overlap_frames}"
        )
    return overlap_frames


def snap_overlap_to_available_history(requested_overlap: int, available_frames: int) -> int:
    """Snap a requested overlap down to the largest valid H3 grid <= available history."""
    if available_frames < 1:
        raise ValueError("No predecessor frames are available for Motion Context")
    limit = min(int(requested_overlap), int(available_frames))
    for grid in VIDEO_RUN_GRID:
        if grid <= limit:
            return int(grid)
    raise ValueError(
        f"Available predecessor history ({available_frames} frames) cannot satisfy "
        f"any valid H3 Motion Context grid"
    )


@dataclass(frozen=True)
class ContextSpanPlan:
    """Resolved sampling, trimming, phase, and handoff plan for one H3 segment."""

    uses_context: bool
    continuity_mode: str
    requested_overlap_frames: int
    actual_overlap_frames: int
    snapped_from_history: bool
    target_valid_frames: int
    sampled_frames: int
    sampled_video_steps: int
    valid_frame_start: int
    valid_frame_end_exclusive: int
    tail_discard_frames: int
    video_start_phase: int
    overlap_video_steps: int
    valid_end_video_step: int | None
    video_cut_aligned: bool
    direct_latent_context_extractable: bool
    sampled_audio_ticks: int
    audio_tick_start: int
    audio_tick_end_exclusive: int
    geiru_drop: bool
    geiru_join_frame: int | None
    geiru_available_tail_frames: int
    geiru_available_tail_ticks: int
    reference_time_offset_frames: int
    exceeds_single_window_limit: bool
    stitch_eligible: bool
    stitch_block_reason: str | None

    def to_metadata(
        self,
        *,
        timeline_start_frame: int = 0,
        fps_num: int = FPS,
        fps_den: int = 1,
    ) -> dict[str, Any]:
        """Serialize planner metadata for generation manifest snapshots."""
        return {
            "continuity_mode": self.continuity_mode,
            "requested_overlap_frames": self.requested_overlap_frames,
            "actual_overlap_frames": self.actual_overlap_frames,
            "snapped_from_history": self.snapped_from_history,
            "target_valid_frames": self.target_valid_frames,
            "sampled_frames": self.sampled_frames,
            "sampled_video_steps": self.sampled_video_steps,
            "valid_frame_start": self.valid_frame_start,
            "valid_frame_end_exclusive": self.valid_frame_end_exclusive,
            "tail_discard_frames": self.tail_discard_frames,
            "video_start_phase": self.video_start_phase,
            "overlap_video_steps": self.overlap_video_steps,
            "valid_start_video_step": self.overlap_video_steps,
            "valid_end_video_step": self.valid_end_video_step,
            "video_cut_aligned": self.video_cut_aligned,
            "direct_latent_context_extractable": self.direct_latent_context_extractable,
            "sampled_audio_ticks": self.sampled_audio_ticks,
            "audio_tick_start": self.audio_tick_start,
            "audio_tick_end_exclusive": self.audio_tick_end_exclusive,
            "audio_timebase": {"ticks_per_second": int(AUDIO_HZ)},
            "fps": {"numerator": int(fps_num), "denominator": int(fps_den)},
            "timeline_start_frame": int(timeline_start_frame),
            "timeline_end_frame_exclusive": int(timeline_start_frame + self.target_valid_frames),
            "geiru_drop": self.geiru_drop,
            "geiru_join_frame": self.geiru_join_frame,
            "geiru_available_tail_frames": self.geiru_available_tail_frames,
            "geiru_available_tail_ticks": self.geiru_available_tail_ticks,
            "reference_time_offset_frames": self.reference_time_offset_frames,
            "stitch_eligible": self.stitch_eligible,
            "stitch_block_reason": self.stitch_block_reason,
        }


def realized_context_span_metadata(
    planned: dict[str, Any],
    *,
    trim_frames: int,
    valid_frames: int,
    sampled_video_steps: int,
    sampled_audio_ticks: int,
) -> dict[str, Any]:
    """Record the sampled tensors and the exact frame interval used for delivery."""
    sampled_frames = h3_pixel_frames(sampled_video_steps)
    valid_end = trim_frames + valid_frames
    if trim_frames < 0 or valid_frames < 1 or valid_end > sampled_frames:
        raise ValueError(f"H3 delivery range [{trim_frames}, {valid_end}) exceeds {sampled_frames} sampled frames")
    start_step = h3_steps_for_frames(trim_frames)
    end_step = h3_steps_for_frames(valid_end)
    aligned = end_step is not None and end_step % H3_TOKENS_PER_CHUNK == 2
    tick_start, tick_end = h3_audio_tick_range(trim_frames, valid_end)
    timeline_start = int(planned.get("timeline_start_frame", 0))
    geiru = planned.get("geiru_drop") is True
    tail_frames = sampled_frames - valid_end
    return {
        **planned,
        "actual_overlap_frames": trim_frames,
        "snapped_from_history": trim_frames < int(planned.get("requested_overlap_frames", trim_frames)),
        "target_valid_frames": valid_frames,
        "sampled_frames": sampled_frames,
        "sampled_video_steps": sampled_video_steps,
        "sampled_audio_ticks": sampled_audio_ticks,
        "valid_frame_start": trim_frames,
        "valid_frame_end_exclusive": valid_end,
        "tail_discard_frames": tail_frames,
        "valid_start_video_step": start_step,
        "overlap_video_steps": start_step,
        "valid_end_video_step": end_step,
        "video_cut_aligned": aligned,
        "timeline_end_frame_exclusive": timeline_start + valid_frames,
        "audio_tick_start": tick_start,
        "audio_tick_end_exclusive": tick_end,
        "geiru_join_frame": valid_end if geiru else None,
        "geiru_available_tail_frames": tail_frames if geiru else 0,
        "geiru_available_tail_ticks": max(0, min(GEIRU_AUDIO_TAIL_STEPS, sampled_audio_ticks - tick_end)) if geiru else 0,
        "reference_time_offset_frames": trim_frames,
    }


def plan_context_span(
    target_valid_frames: int,
    *,
    continuity_mode: str = "shot",
    requested_overlap_frames: int | None = None,
    available_history_frames: int | None = None,
    geiru_drop: bool = False,
    preserve_source_timing: bool = False,
    locked_audio_only: bool = False,
    hold_full_video_prefix: bool = False,
    has_windows: bool = False,
    audio_only: bool = False,
    fps_num: int = FPS,
    fps_den: int = 1,
    max_window_frames: int | None = H3_SINGLE_WINDOW_MAX_FRAMES,
) -> ContextSpanPlan:
    """Plan sampling length, crop boundaries, and phase alignment for one segment."""
    target_frames = int(target_valid_frames)
    if target_frames < 1:
        raise ValueError("target_valid_frames must be at least 1")

    mode = str(continuity_mode or "shot").lower()
    if mode == "context_test":
        mode = "context"
    elif mode == "context_swap":
        mode = "context_drift"

    uses_context = mode in {"context", "context_drift"}
    if not uses_context:
        requested = 0
        actual_overlap = 0
        snapped = False
        sampled_frames = h3_snap_up_frames(target_frames)
        effective_geiru = False
    else:
        requested = validate_overlap_frames(requested_overlap_frames)
        if available_history_frames is not None:
            actual_overlap = snap_overlap_to_available_history(
                requested, int(available_history_frames)
            )
            snapped = actual_overlap != requested
        else:
            actual_overlap = requested
            snapped = False

        effective_geiru = bool(geiru_drop) and mode == "context" and not audio_only and not preserve_source_timing

        if h3_is_grid_aligned_frames(target_frames) or preserve_source_timing:
            # Preserve exact legacy 124 + 34 = 158 (and generalized +34+(O-22)) behavior.
            aligned_base = h3_snap_up_frames(target_frames)
            sampled_frames = aligned_base + h3_context_extra_generation_frames(actual_overlap)
        elif h3_is_grid_aligned_frames(actual_overlap + target_frames):
            # target_frames is a multiple of 17 (e.g. 119, 136, 238): valid_end lands on 17k+5!
            # Add one 17-frame chunk only when Geiru needs post-join audio handoff.
            sampled_frames = (
                actual_overlap + target_frames + H3_FRAME_STEP
                if effective_geiru
                else actual_overlap + target_frames
            )
        else:
            min_needed = actual_overlap + target_frames + (
                H3_DEFAULT_TAIL_FRAMES if effective_geiru else 0
            )
            sampled_frames = h3_snap_up_frames(min_needed)

        if actual_overlap >= sampled_frames:
            raise ValueError(
                f"Context overlap ({actual_overlap} frames) must be shorter than "
                f"sampled length ({sampled_frames} frames)"
            )

    sampled_steps = h3_steps_for_frames(sampled_frames)
    if sampled_steps is None:
        raise RuntimeError(f"Sampled frame count {sampled_frames} is off the H3 temporal grid")

    valid_start = actual_overlap
    valid_end = actual_overlap + target_frames
    tail_discard = sampled_frames - valid_end
    if tail_discard < 0:
        raise RuntimeError(
            f"Sampled length {sampled_frames} cannot cover valid range [{valid_start}, {valid_end})"
        )

    overlap_steps = 0 if actual_overlap == 0 else (h3_steps_for_frames(actual_overlap) or 0)
    valid_end_step = h3_steps_for_frames(valid_end)
    video_cut_aligned = valid_end_step is not None and valid_end_step % H3_TOKENS_PER_CHUNK == 2
    # Locking just the audio fixes the delivery length without retiming video frames.
    native_locked_audio = locked_audio_only and fps_num == FPS * fps_den
    direct_extractable = (
        not audio_only
        and not has_windows
        and (not preserve_source_timing or native_locked_audio)
        and video_cut_aligned
        and valid_end >= DEFAULT_OVERLAP_FRAMES
    )

    sampled_audio_ticks = round(sampled_frames * FRAME_RESCALE)
    audio_tick_start, audio_tick_end = h3_audio_tick_range(
        valid_start,
        valid_end,
        fps_num=fps_num,
        fps_den=fps_den,
    )

    geiru_join_frame = valid_end if effective_geiru else None
    geiru_available_tail_frames = tail_discard if effective_geiru else 0
    geiru_available_tail_ticks = (
        max(0, min(GEIRU_AUDIO_TAIL_STEPS, sampled_audio_ticks - round(valid_end * FRAME_RESCALE)))
        if effective_geiru
        else 0
    )

    exceeds_limit = (
        not has_windows
        and max_window_frames is not None
        and sampled_frames > int(max_window_frames)
    )

    stitch_block_reason: str | None = None
    if audio_only:
        stitch_block_reason = "audio_only_project"
    elif mode == "context_drift":
        stitch_block_reason = "drift_control_modified_prefix"
    elif preserve_source_timing and not has_windows and not native_locked_audio:
        stitch_block_reason = "locked_source_timing_fit"
    elif not video_cut_aligned and uses_context:
        # Note: a segment with non-grid valid_end CAN still be the *final* member of a
        # stitched chain (its tail is pixel-cropped), but cannot hand off a strict
        # phase-0 latent cut to a subsequent segment.
        stitch_block_reason = f"non_grid_valid_end:{valid_end}"
    elif native_locked_audio and uses_context and not has_windows and not hold_full_video_prefix:
        stitch_block_reason = "locked_audio_anchor_prefix"

    return ContextSpanPlan(
        uses_context=uses_context,
        continuity_mode=mode,
        requested_overlap_frames=requested,
        actual_overlap_frames=actual_overlap,
        snapped_from_history=snapped,
        target_valid_frames=target_frames,
        sampled_frames=sampled_frames,
        sampled_video_steps=sampled_steps,
        valid_frame_start=valid_start,
        valid_frame_end_exclusive=valid_end,
        tail_discard_frames=tail_discard,
        video_start_phase=0,
        overlap_video_steps=overlap_steps,
        valid_end_video_step=valid_end_step,
        video_cut_aligned=video_cut_aligned,
        direct_latent_context_extractable=direct_extractable,
        sampled_audio_ticks=sampled_audio_ticks,
        audio_tick_start=audio_tick_start,
        audio_tick_end_exclusive=audio_tick_end,
        geiru_drop=effective_geiru,
        geiru_join_frame=geiru_join_frame,
        geiru_available_tail_frames=geiru_available_tail_frames,
        geiru_available_tail_ticks=geiru_available_tail_ticks,
        reference_time_offset_frames=actual_overlap,
        exceeds_single_window_limit=exceeds_limit,
        stitch_eligible=stitch_block_reason is None,
        stitch_block_reason=stitch_block_reason,
    )
