from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

import folder_paths
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)
from .audio_gain import (
    audio_db_to_gain,
    audio_is_muted,
    audio_volume_db,
)
from .panorama import equirectangular_to_perspective
from .multitrack import (
    _embedded_multitrack_media,
    _media_output_for_index,
    _merge_audio_track,
    _multitrack_timeline_end,
    _parse_track_data,
    _resolve_multitrack_audio,
    _resolve_multitrack_video,
    _resolve_timeline_image_item,
    _resize_multitrack_video,
    _trim_track_audio,
    multitrack_audio_lock_is_effective,
    multitrack_is_shared_reference,
    multitrack_is_muted_image,
    multitrack_media_identity,
    multitrack_primary_video_track,
    multitrack_reference_sampling,
    multitrack_video_target,
    multitrack_segments_in_window,
    sample_multitrack_shared_reference,
    trim_sampled_multitrack_reference,
)
from .video import extract_video_audio


H3_FRAME_STEP = 17
H3_FRAME_REMAINDER = 5
H3_CONTEXT_WINDOW_MODE = "context_window"
H3_CONTEXT_WINDOW_DEFAULT_OVERLAP = 39
H3_CONTEXT_WINDOW_DEFAULT_CONTINUATION = 70
H3_CONTEXT_OVERLAP_OPTIONS = (5, 22, 39, 56, 73, 90)
H3_DEFAULT_CONTEXT_OVERLAP_FRAMES = 22
H3_PROJECT_VERSION_LIMIT = 10
_project_artifact_write_lock = Lock()
_PROJECT_NAME_PATTERN = re.compile(r"[^\w\-. ()\u3400-\u9fff]+", re.UNICODE)
_WINDOWS_RESERVED_PROJECT_NAMES = {
    "AUX",
    "CON",
    "NUL",
    "PRN",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}
_PROJECT_NAME_MAX_UTF8_BYTES = 180
H3_AUDIO_ONLY_COMBINE_ERROR = (
    "32x32 audio-only projects do not support MultiTrack Project Video Combine. "
    "Project audio merging is not implemented yet. Disconnect the Video Combine "
    "node to generate and save individual WAV segments."
)


def validate_h3_project_outputs(
    info: dict[str, Any], prompt: Any, node_id: Any
) -> None:
    """Reject connected video-combine nodes before an audio project is changed."""
    if (info["width"], info["height"]) != (32, 32):
        return
    prompt = unwrap_list_value(prompt)
    node_id = unwrap_list_value(node_id)
    if not isinstance(prompt, dict) or node_id is None:
        return
    for node in prompt.values():
        if not isinstance(node, dict) or node.get("class_type") != "easy multitrackProjectVideoCombine":
            continue
        inputs = node.get("inputs", {})
        source = inputs.get("project_name") if isinstance(inputs, dict) else None
        if (
            isinstance(source, (list, tuple))
            and len(source) == 2
            and str(source[0]) == str(node_id)
            and source[1] == 0
        ):
            raise ValueError(H3_AUDIO_ONLY_COMBINE_ERROR)


def save_h3_audio(audio: dict[str, Any] | None, path: Path) -> None:
    """Atomically save a single H3 segment as a lossless PCM WAV."""
    import soundfile as sf

    waveform = audio.get("waveform") if isinstance(audio, dict) else None
    sample_rate = audio.get("sample_rate") if isinstance(audio, dict) else None
    if (
        not isinstance(waveform, torch.Tensor)
        or waveform.ndim != 3
        or waveform.shape[0] != 1
        or waveform.shape[1] == 0
        or waveform.shape[-1] == 0
        or not isinstance(sample_rate, int)
        or sample_rate <= 0
    ):
        raise ValueError(
            "H3 audio must contain one nonempty [1, C, T] waveform "
            "and positive sample_rate"
        )
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        sf.write(
            str(temporary), waveform[0].detach().cpu().float().numpy().T,
            sample_rate, format="WAV", subtype="PCM_24",
        )
        temporary.replace(path)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to save H3 audio: {error}") from error


def h3_artifact_file_sha256(path: Path) -> str:
    """Hash an on-disk asset, reusing digests only for an unchanged file revision."""
    path = path.resolve()
    stat = path.stat()
    return _h3_file_digest(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


@lru_cache(maxsize=256)
def _h3_file_digest(path: Path, revision: tuple[int, ...]) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def publish_h3_project_artifacts(
    manifest_path: Path,
    original_manifest: str | None,
    manifest: dict[str, Any],
    staging: Path,
    artifacts: dict[Path, Path],
    *,
    overwrite: bool,
    obsolete: Iterable[Path] = (),
) -> None:
    """Publish staged files together with their manifest, rolling back a failed write."""
    staged_manifest = staging / "project.json"
    staged_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with _project_artifact_write_lock, ExitStack() as rollback:
        current = manifest_path.read_text(encoding="utf-8") if manifest_path.exists() else None
        if current != original_manifest:
            raise RuntimeError("The H3 project changed while artifacts were being prepared")
        for destination in (*artifacts, *obsolete):
            staged = artifacts.get(destination)
            if destination.is_symlink():
                raise ValueError(f"Project artifact must not be a symbolic link: {destination.name}")
            if staged is not None and not overwrite:
                os.link(staged, destination)
                rollback.callback(destination.unlink, missing_ok=True)
                continue
            if destination.exists():
                backup = staging / f"{destination.name}.backup"
                os.link(destination, backup)
                rollback.callback(backup.replace, destination)
            elif staged is not None:
                rollback.callback(destination.unlink, missing_ok=True)
            if staged is not None:
                staged.replace(destination)
            else:
                destination.unlink(missing_ok=True)
        staged_manifest.replace(manifest_path)
        rollback.pop_all()


def h3_latent_stream_summary(latent: dict[str, Any]) -> dict[str, Any]:
    """Return JSON-serializable shape and dtype metadata for an H3 AV latent."""
    samples = latent.get("samples") if isinstance(latent, dict) else None
    if getattr(samples, "is_nested", False) and hasattr(samples, "unbind"):
        streams = list(samples.unbind())
    elif isinstance(samples, (list, tuple)):
        streams = list(samples)
    elif isinstance(samples, torch.Tensor):
        streams = [samples]
    else:
        return {"streams": []}
    return {
        "streams": [
            {
                "shape": [int(dim) for dim in stream.shape],
                "dtype": str(stream.dtype).removeprefix("torch."),
            }
            for stream in streams
            if isinstance(stream, torch.Tensor)
        ]
    }


def h3_vae_fingerprint(vae: Any, *, name_hint: str | None = None) -> str:
    """Identify decoder weights, isolating runs when a backend hides its weights."""
    if vae is None:
        return ""
    model = getattr(vae, "first_stage_model", vae)
    payload: dict[str, Any] = {
        "wrapper": type(vae).__name__,
        "model": type(model).__name__,
    }
    if name_hint:
        payload["name_hint"] = str(name_hint)
    for attr in (
        "noncausal",
        "clip_length",
        "token_drop",
        "tokens_chunk_size",
        "vae_ratio",
        "vae_ratio_t",
        "sample_rate",
        "audio_sample_rate",
        "output_sample_rate",
        "hop_length",
        "samples_per_latent",
        "latents_per_second",
    ):
        value = getattr(model, attr, getattr(vae, attr, None))
        if isinstance(value, (bool, int, float, str)):
            payload[attr] = value
    state_dict = getattr(model, "state_dict", None)
    state = dict(state_dict()) if callable(state_dict) else {}
    for name in ("latents_mean", "latents_std"):
        buffer = getattr(model, name, None)
        if isinstance(buffer, torch.Tensor):
            state.setdefault(name, buffer)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8"))
    if not state or any(not isinstance(value, torch.Tensor) or value.is_meta for value in state.values()):
        return f"opaque-{uuid4().hex}"
    try:
        for name, value in sorted(state.items()):
            digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode("utf-8"))
            flat = value.detach().reshape(-1)
            for chunk in flat.split(1_048_576):
                raw = chunk.to(device="cpu").contiguous().view(torch.uint8).numpy()
                digest.update(raw)
    except (RuntimeError, TypeError, NotImplementedError) as error:
        logger.warning("Could not hash VAE weights for cache reuse: %s", error)
        return f"opaque-{uuid4().hex}"
    return digest.hexdigest()


def h3_vae_file_identity(name: str) -> str:
    """Resolve a standard ComfyUI VAE loader selection without loading the model."""
    try:
        resolved = folder_paths.get_full_path("vae", name)
        return h3_artifact_file_sha256(Path(resolved)) if resolved else ""
    except OSError as error:
        logger.warning("Could not verify VAE file %s: %s", name, error)
        return ""


def h3_render_latent_path(project_dir: Path, generation: dict[str, Any]) -> Path | None:
    """Return the validated path to a generation's full render_latent, if present."""
    filename = generation.get("render_latent")
    if not isinstance(filename, str) or not filename:
        return None
    candidate = (project_dir / filename).resolve()
    try:
        candidate.relative_to(project_dir.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def matching_h3_parent_render_hash(
    project_dir: Path, parent: dict[str, Any], current: dict[str, Any],
    latent: dict[str, Any],
) -> str | None:
    """Prove that dropping the current prefix preserves the inherited AV samples."""
    from safetensors import SafetensorError, safe_open

    if parent.get("joint_decode") is not True or parent.get("video_cut_aligned") is not True:
        return None
    path = h3_render_latent_path(project_dir, parent)
    overlap_steps = _frame_value(current.get("valid_start_video_step", current.get("overlap_video_steps")))
    parent_end_step = _frame_value(parent.get("valid_end_video_step"))
    if path is None or overlap_steps <= 0 or parent_end_step < overlap_steps:
        return None
    parent_hash = parent.get("render_latent_hash")
    if not parent_hash or h3_artifact_file_sha256(path) != parent_hash:
        return None
    parts = latent["samples"]
    if getattr(parts, "is_nested", False):
        parts = parts.unbind()
    elif isinstance(parts, torch.Tensor):
        parts = (parts,)
    try:
        with safe_open(path, framework="pt", device="cpu") as source:
            video = source.get_slice("samples.0")[:, :, parent_end_step - overlap_steps : parent_end_step]
            current_video = parts[0][:, :, :overlap_steps].detach().cpu()
            if video.dtype != current_video.dtype or not torch.equal(video, current_video):
                return None
            if current.get("audio_source", "generated") == "generated":
                audio_end = _frame_value(parent.get("audio_tick_end_exclusive"))
                audio_overlap = _frame_value(current.get("audio_tick_start"))
                if audio_overlap <= 0 or audio_end < audio_overlap or len(parts) < 2:
                    return None
                audio = source.get_slice("samples.1")[..., audio_end - audio_overlap : audio_end]
                current_audio = parts[1][..., :audio_overlap].detach().cpu()
                if audio.dtype != current_audio.dtype or not torch.equal(audio, current_audio):
                    return None
    except (OSError, SafetensorError, IndexError) as error:
        logger.warning("Could not verify H3 render prefix against %s: %s", path.name, error)
        return None
    return parent_hash


def h3_context_latent_frame_count(
    project_name: Any,
    segment_index: int,
    *,
    resolution: str = "high",
    output_directory: str | Path | None = None,
    allow_low_fallback: bool = True,
) -> int | None:
    """Return pixel frames stored in the active saved context latent, or None."""
    from ..modules.motion_context.core import _pixel_frames, _video_from_latent

    safe_name = safe_h3_project_name(project_name)
    project_dir = (
        Path(output_directory).resolve() / "easy_media" / "projects" / safe_name
        if output_directory is not None
        else h3_project_directory(safe_name)
    )
    manifest_path = project_dir / "project.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        segment = manifest["segments"][str(int(segment_index))]
        generation = str(int(segment["active_generation"]))
        generation_data = segment["generations"][generation]
        filename = h3_context_latent_filename(
            generation_data, resolution, allow_low_fallback=allow_low_fallback,
        )
        if resolution == "high" and not filename:
            return generation_data.get("render_context_frames")
        if not filename:
            return None
        latent_path = _project_child_path(project_dir, filename)
        loaded = load_h3_latent(latent_path)
        video = _video_from_latent(loaded)
        return _pixel_frames(int(video.shape[2]))
    except (
        FileNotFoundError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ):
        return None


def h3_render_context_source(
    project_name: Any,
    segment_index: int,
    context_frames: int,
    *,
    output_directory: str | Path | None = None,
    context_timeline_range: list[int] | None = None,
) -> tuple[Path, int, str, bool] | None:
    """Locate an aligned, full single-pass latent that can supply more context."""
    safe_name = safe_h3_project_name(project_name)
    project_dir = (
        Path(output_directory).resolve() / "easy_media" / "projects" / safe_name
        if output_directory is not None
        else h3_project_directory(safe_name)
    )
    try:
        manifest = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
        segment = manifest["segments"][str(int(segment_index))]
        generation = segment["generations"][str(segment["active_generation"])]
        valid_end = generation["valid_frame_end_exclusive"]
        render_hash = generation["render_latent_hash"]
        if not (
            generation.get("joint_decode") is True
            and generation.get("sampling_mode", "single") == "single"
            and generation.get("sampling_pass") == "single"
            and generation.get("latent_stage") == "final"
            and generation.get("direct_latent_context_extractable") is True
            and generation.get("video_cut_aligned") is True
            and type(valid_end) is int
            and valid_end >= context_frames >= H3_FRAME_REMAINDER
            and (valid_end - H3_FRAME_REMAINDER) % H3_FRAME_STEP == 0
            and (context_frames - H3_FRAME_REMAINDER) % H3_FRAME_STEP == 0
            and isinstance(render_hash, str) and render_hash
            and (context_timeline_range is None or generation.get("context_timeline_range") == context_timeline_range)
        ):
            return None
        path = h3_render_latent_path(project_dir, generation)
        return (path, valid_end, render_hash, generation.get("geiru_drop") is True) if path is not None else None
    except (KeyError, OSError, TypeError, ValueError):
        return None


def save_h3_latent(latent: dict[str, Any], path: Path) -> None:
    """Atomically save the tensor required to resume an H3 context chain."""
    if path.suffix.lower() != ".safetensors":
        raise ValueError("H3 context latent path must use .safetensors")
    samples = latent.get("samples") if isinstance(latent, dict) else None
    if isinstance(samples, torch.Tensor):
        tensors = {"samples": samples}
    elif getattr(samples, "is_nested", False) and hasattr(samples, "unbind"):
        streams = tuple(samples.unbind())
        if not streams or not all(isinstance(stream, torch.Tensor) for stream in streams):
            raise TypeError("H3 context latent contains invalid nested streams")
        tensors = {
            f"samples.{index}": stream
            for index, stream in enumerate(streams)
        }
    else:
        raise TypeError(
            "H3 context latent must contain a tensor or NestedTensor samples value"
        )
    for name, dimensions in (("anchor_samples", 5), ("geiru_audio", 4), ("geiru_audio_tail_steps", 0)):
        if (tensor := latent.get(name)) is not None:
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != dimensions:
                raise TypeError(f"H3 context {name} must be a {dimensions}D tensor")
            tensors[name] = tensor
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        from comfy.utils import save_torch_file

        save_torch_file(
            {
                key: tensor.detach().to(device="cpu").contiguous()
                for key, tensor in tensors.items()
            },
            str(temporary),
        )
        temporary.replace(path)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        if temporary.exists():
            temporary.unlink()
        raise RuntimeError(f"Failed to save H3 context latent: {error}") from error


def load_h3_latent(path: Path) -> dict[str, torch.Tensor]:
    """Load an H3 context latent from its safetensors artifact."""
    if path.suffix.lower() != ".safetensors":
        raise ValueError("H3 context latent path must use .safetensors")
    try:
        from comfy.utils import load_torch_file

        latent = load_torch_file(
            str(path),
            safe_load=True,
            device=torch.device("cpu"),
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise RuntimeError(f"Failed to load H3 context latent: {error}") from error
    if not isinstance(latent, dict):
        raise ValueError(f"Invalid H3 context latent: {path}")
    samples = latent.get("samples")
    extras = {}
    for name, dimensions in (("anchor_samples", 5), ("geiru_audio", 4), ("geiru_audio_tail_steps", 0)):
        if (tensor := latent.get(name)) is not None:
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != dimensions:
                raise ValueError(f"Invalid H3 context {name} latent: {path}")
            extras[name] = tensor
    if isinstance(samples, torch.Tensor):
        return {"samples": samples, **extras}
    stream_keys = sorted(
        (
            key
            for key in latent
            if key.startswith("samples.") and key.removeprefix("samples.").isdigit()
        ),
        key=lambda key: int(key.removeprefix("samples.")),
    )
    if not stream_keys or stream_keys != [
        f"samples.{index}" for index in range(len(stream_keys))
    ]:
        raise ValueError(f"Invalid H3 context latent: {path}")
    streams = tuple(latent[key] for key in stream_keys)
    if not all(isinstance(stream, torch.Tensor) for stream in streams):
        raise ValueError(f"Invalid H3 context latent: {path}")
    try:
        import comfy.nested_tensor
    except ImportError as error:
        raise RuntimeError("ComfyUI NestedTensor support is unavailable") from error
    return {"samples": comfy.nested_tensor.NestedTensor(streams), **extras}


def unwrap_list_value(value: Any, default: Any = None) -> Any:
    while isinstance(value, list):
        if not value:
            return default
        value = value[0]
    return default if value is None else value


def parse_tracks_info(value: Any) -> dict[str, Any]:
    value = unwrap_list_value(value, {})
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"tracks_info is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise TypeError("tracks_info must contain a dictionary or JSON object")

    info = dict(value)
    try:
        width = int(info.get("width", 0))
        height = int(info.get("height", 0))
        fps = float(info.get("target_frame_rate", info.get("frame_rate", 24)))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("tracks_info width, height, and frame_rate must be numeric") from error
    if width <= 0 or height <= 0:
        raise ValueError("tracks_info width and height must be greater than zero")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("tracks_info frame_rate must be a positive finite number")
    tracks = info.get("tracks", [])
    if not isinstance(tracks, list):
        raise ValueError("tracks_info.tracks must be a list")
    info["width"] = width
    info["height"] = height
    info["frame_rate"] = fps
    info["target_frame_rate"] = fps
    return info


def _frame_value(value: Any, default: int = 0) -> int:
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError, OverflowError):
        return default


def _h3_continuity_mode(value: Any) -> str:
    normalized = str(value or "shot").lower()
    if normalized == "context_test":
        return "context"
    if normalized == "context_swap":
        return "context_drift"
    return normalized if normalized in {"context", "context_drift", H3_CONTEXT_WINDOW_MODE} else "shot"


def h3_task_segments(info: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(
        [
            segment
            for track in info.get("tracks", [])
            if isinstance(track, dict) and track.get("type") == "task"
            for segment in track.get("segments", [])
            if isinstance(segment, dict)
        ],
        key=lambda segment: _frame_value(segment.get("start_frame")),
    )


def _task_for_range(
    tasks: list[dict[str, Any]], start_frame: int, end_frame: int
) -> dict[str, Any]:
    if not tasks:
        return {}
    return max(
        tasks,
        key=lambda task: max(
            0,
            min(end_frame, _frame_value(task.get("end_frame")))
            - max(start_frame, _frame_value(task.get("start_frame"))),
        ),
    )


def h3_task_entries(info: dict[str, Any]) -> list[dict[str, Any]]:
    tasks = h3_task_segments(info)
    markers = info.get("task_markers", [])
    if not isinstance(markers, list) or not markers:
        return [
            {
                "task": task,
                "start_frame": max(0, _frame_value(task.get("start_frame"))),
                "end_frame": max(
                    max(0, _frame_value(task.get("start_frame"))),
                    _frame_value(task.get("end_frame")),
                ),
            }
            for task in tasks
        ]

    range_start = 0
    has_timeline_end = info.get("timeline_total_length") is not None
    total_length = max(
        0,
        _frame_value(info.get("timeline_total_length", info.get("total_length"))),
    )
    marker_end = max(
        (
            _frame_value(marker.get("frame"))
            for marker in markers
            if isinstance(marker, dict)
            and 0 < _frame_value(marker.get("frame")) <= total_length
        ),
        default=0,
    )
    range_end = max(
        0,
        total_length if has_timeline_end else total_length - 1,
        marker_end,
    )
    if range_end <= range_start and tasks:
        range_end = max(
            _frame_value(task.get("end_frame"), range_start) for task in tasks
        )
    if range_end <= range_start:
        return []

    marker_frames = sorted(
        {
            _frame_value(marker.get("frame"))
            for marker in markers
            if isinstance(marker, dict)
            and range_start < _frame_value(marker.get("frame")) <= range_end
        }
    )
    if not marker_frames:
        return [
            {
                "task": task,
                "start_frame": max(0, _frame_value(task.get("start_frame"))),
                "end_frame": max(0, _frame_value(task.get("end_frame"))),
            }
            for task in tasks
        ]

    boundaries = [range_start, *marker_frames]
    if boundaries[-1] < range_end:
        boundaries.append(range_end)
    return [
        {
            "task": _task_for_range(tasks, start_frame, end_frame),
            "start_frame": start_frame,
            "end_frame": end_frame,
            "marker_mode": True,
        }
        for start_frame, end_frame in zip(boundaries, boundaries[1:])
        if end_frame > start_frame
    ]


def select_h3_task_entries(
    entries: list[dict[str, Any]], start_index: int, count: int
) -> list[tuple[int, dict[str, Any]]]:
    safe_start = max(0, int(start_index))
    if safe_start >= len(entries):
        return []
    safe_end = len(entries) if count < 0 else min(len(entries), safe_start + count)
    return list(enumerate(entries[safe_start:safe_end], start=safe_start))


def h3_context_window_groups(info: dict[str, Any]) -> list[list[tuple[int, dict[str, Any]]]]:
    """Map zero-based project segments to their ordered Task Output indices."""
    groups: list[list[tuple[int, dict[str, Any]]]] = []
    entries = h3_task_entries(info)
    for index, entry in enumerate(entries):
        content = entry.get("task", {}).get("content", {})
        mode = content.get("continuity_mode") if isinstance(content, dict) else None
        if not groups or str(mode).lower() != H3_CONTEXT_WINDOW_MODE or info.get("_h3_ignore_context_windows"):
            groups.append([(index, entry)])
        else:
            groups[-1].append((index, entry))
    # Derive the predecessor before slicing a render batch. Keep the workflow's
    # explicit flags intact so disabling a request also releases its predecessor.
    for index in range(1, len(groups)):
        entry = groups[index][0][1]
        previous_index, previous = groups[index - 1][0]
        content = entry.get("task", {}).get("content", {})
        if (
            _h3_continuity_mode(content.get("continuity_mode")) in {"context", "context_drift"}
            and h3_joint_decode_enabled(content)
            and not h3_task_is_passthrough(entry)
            and not h3_task_is_passthrough(previous)
        ):
            task = previous["task"]
            groups[index - 1][0] = (previous_index, {
                **previous, "task": {**task, "content": {**task.get("content", {}), "joint_decode": True}},
            })
    return groups


def h3_context_window_length(group: list[tuple[int, dict[str, Any]]], index: int) -> int:
    """Validate matching predecessor lengths and return the H3 window size."""
    _, root = group[0]
    content = root.get("task", {}).get("content", {})
    mode = _h3_continuity_mode(content.get("continuity_mode")) if isinstance(content, dict) else "shot"
    if mode == H3_CONTEXT_WINDOW_MODE or any(h3_task_is_passthrough(member) for _, member in group):
        raise ValueError(f"Context Window in segment {index + 1} requires a previous generated task segment.")
    durations = [member["end_frame"] - member["start_frame"] for _, member in group]
    if any(left != right for left, right in zip(durations[:-2], durations[1:-1])):
        raise ValueError(
            f"Cannot add a Context Window to segment {index + 1}: the two preceding tasks "
            "must have the same duration and frame count."
        )
    length = minimax_frame_count(durations[0])
    group_frames = minimax_frame_count(group[-1][1]["end_frame"] - root["start_frame"], round_up=True)
    if length < 22 or group_frames <= length:
        raise ValueError(f"Context Window segment {index + 1} needs a window of at least 22 frames and a longer total span.")
    return length


def minimax_frame_count(
    duration_frames: int | float, *, round_up: bool = False
) -> int:
    """Snap to H3's grid, optionally ensuring the entire source span fits."""
    duration = max(float(H3_FRAME_REMAINDER), float(duration_frames))
    grid_position = (duration - H3_FRAME_REMAINDER) / H3_FRAME_STEP
    grid_index = math.ceil(grid_position) if round_up else math.floor(grid_position + 0.5)
    return H3_FRAME_REMAINDER + max(0, grid_index) * H3_FRAME_STEP


def h3_context_overlap_frames(content: dict[str, Any] | None) -> int:
    """Validate and return the configured Motion Context overlap frame count."""
    if not isinstance(content, dict):
        return H3_DEFAULT_CONTEXT_OVERLAP_FRAMES
    raw = content.get("context_overlap_frames")
    if raw is None:
        return H3_DEFAULT_CONTEXT_OVERLAP_FRAMES
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(
            "context_overlap_frames must be one of "
            f"{list(H3_CONTEXT_OVERLAP_OPTIONS)}, got {raw!r}"
        )
    if raw not in H3_CONTEXT_OVERLAP_OPTIONS:
        raise ValueError(
            "context_overlap_frames must be one of "
            f"{list(H3_CONTEXT_OVERLAP_OPTIONS)}, got {raw}"
        )
    return raw


def h3_joint_decode_enabled(content: dict[str, Any] | None) -> bool:
    """Validate and return whether joint AV latent decoding is enabled for a task."""
    if not isinstance(content, dict):
        return False
    raw = content.get("joint_decode")
    if raw is None:
        return False
    if not isinstance(raw, bool):
        raise ValueError(f"joint_decode must be a boolean, got {raw!r}")
    return raw


def h3_context_window_settings(content: dict[str, Any]) -> dict[str, int]:
    """Read group-wide sampling options from the starting task."""
    return {
        "continuation_percent": min(100, max(0, _frame_value(
            content.get("context_window_continuation"), H3_CONTEXT_WINDOW_DEFAULT_CONTINUATION,
        ))),
        "context_overlap": minimax_frame_count(_frame_value(
            content.get("context_window_overlap"), H3_CONTEXT_WINDOW_DEFAULT_OVERLAP,
        )),
    }


def h3_second_pass_dimensions(
    width: int, height: int, has_second_pass: bool, upscale_by: float
) -> tuple[int, int]:
    """Scale then round to the nearest 32px grid, matching the H3 upscaler."""
    if not has_second_pass or upscale_by <= 1 or (width, height) == (32, 32):
        return width, height
    return (
        max(32, round(width * upscale_by / 32) * 32),
        max(32, round(height * upscale_by / 32) * 32),
    )


def h3_task_type(entry: dict[str, Any], info: dict[str, Any]) -> str:
    task = entry.get("task", {})
    content = task.get("content", {}) if isinstance(task, dict) else {}
    if not isinstance(content, dict):
        content = {}
    explicit_type = content.get("task_type")
    if isinstance(explicit_type, str) and explicit_type.strip():
        return explicit_type.strip().lower()

    start_frame = _frame_value(entry.get("start_frame"))
    end_frame = _frame_value(entry.get("end_frame"))
    images = content.get("images", [])
    image_count = (
        sum(
            1
            for image in images
            if isinstance(image, dict) and not multitrack_is_muted_image(image)
        )
        if isinstance(images, list)
        else 0
    )
    has_video = any(
        isinstance(track, dict)
        and track.get("type") == "video"
        and any(
            isinstance(segment, dict)
            and _frame_value(segment.get("start_frame")) < end_frame
            and _frame_value(segment.get("end_frame")) > start_frame
            for segment in track.get("segments", [])
        )
        for track in info.get("tracks", [])
    )
    mode = str(content.get("task_mode", "default")).lower()
    if mode == "l2v":
        return "l2v"
    if mode == "ref":
        return "rv2v" if has_video else "r2v"
    if mode == "edit":
        return "vi2v" if image_count > 0 else "v2v"
    return "i2v" if image_count > 0 else "t2v"


def h3_task_is_passthrough(entry: dict[str, Any]) -> bool:
    """Return whether this task segment requests direct media output."""
    task = entry.get("task", {})
    content = task.get("content", {}) if isinstance(task, dict) else {}
    return (
        isinstance(content, dict)
        and str(content.get("task_mode", "default")).lower() == "passthrough"
    )


def _h3_locked_track(
    entry: dict[str, Any],
    info: dict[str, Any],
    track_type: str,
    *,
    require_audible_audio: bool = True,
) -> dict[str, Any] | None:
    start_frame = _frame_value(entry.get("start_frame"))
    end_frame = _frame_value(entry.get("end_frame"))
    for track in info.get("tracks", []):
        if (
            not isinstance(track, dict)
            or track.get("type") != track_type
            or track.get("audio_locked") is not True
        ):
            continue
        if require_audible_audio and not multitrack_audio_lock_is_effective(
            info, track, start_frame, end_frame,
        ):
            continue
        if any(
            isinstance(segment, dict)
            and isinstance(segment.get("content"), dict)
            and segment["content"].get("media_type") == track.get("type")
            and _frame_value(segment.get("start_frame")) < end_frame
            and _frame_value(segment.get("end_frame")) > start_frame
            for segment in track.get("segments", [])
        ):
            return track
    return None


def h3_locked_audio_track(
    entry: dict[str, Any], info: dict[str, Any]
) -> dict[str, Any] | None:
    """Return the locked audio source, preferring an audio track over video audio."""
    return _h3_locked_track(entry, info, "audio") or _h3_locked_track(
        entry, info, "video"
    )


def h3_locked_video_track(
    entry: dict[str, Any], info: dict[str, Any]
) -> dict[str, Any] | None:
    """Return the locked video track that controls the task's visual timeline."""
    return _h3_locked_track(
        entry,
        info,
        "video",
        require_audible_audio=False,
    )


def h3_generation_mode(task_type: str) -> str:
    normalized = task_type.strip().lower()
    if normalized in {"r2v", "rv2v", "vi2v", "v2v"}:
        return "reference"
    if normalized == "l2v":
        return "last_frame"
    if normalized in {"t2v", "i2v"}:
        return "multi_frames"
    raise ValueError(f"Unsupported H3 task type: {task_type}")


def compact_h3_task_segments(info: dict[str, Any]) -> list[dict[str, Any]]:
    """Return only task modes required to describe an H3 project."""
    compact: list[dict[str, Any]] = []
    for index, group in enumerate(h3_context_window_groups(info)):
        source_index, entry = group[0]
        task = entry.get("task", {})
        content = task.get("content", {}) if isinstance(task, dict) else {}
        if not isinstance(content, dict):
            content = {}
        continuity_mode = (
            H3_CONTEXT_WINDOW_MODE
            if len(group) > 1
            else _h3_continuity_mode(content.get("continuity_mode", "shot"))
        )
        task_mode = str(content.get("task_mode", "default"))
        # Validate explicit fields on every member even when unused by the current mode.
        overlap_frames = h3_context_overlap_frames(content)
        joint_decode = any(
            h3_joint_decode_enabled(
                member.get("task", {}).get("content", {})
                if isinstance(member.get("task"), dict)
                else None
            )
            for _, member in group
        )
        for _, member in group[1:]:
            member_content = (
                member.get("task", {}).get("content", {})
                if isinstance(member.get("task"), dict)
                else None
            )
            h3_context_overlap_frames(member_content)
        item: dict[str, Any] = {
            "index": index,
            "continuity_mode": continuity_mode,
            "task_mode": task_mode,
            "audio_locked": any(h3_locked_audio_track(member, info) is not None for _, member in group),
        }
        if (
            index > 0
            and task_mode.lower() != "passthrough"
            and continuity_mode in {"context", "context_drift"}
            and content.get("context_overlap_frames") is not None
        ):
            item["context_overlap_frames"] = overlap_frames
        if joint_decode and task_mode.lower() != "passthrough":
            item["joint_decode"] = True
        compact.append(item)
        if source_index != index:
            compact[-1]["source_task_index"] = source_index
        if len(group) > 1:
            compact[-1]["window_settings"] = h3_context_window_settings(content)
            compact[-1]["window_members"] = [
                [member["task"].get("id"), member["start_frame"], member["end_frame"]]
                for _, member in group
            ]
    return compact


def h3_window_layout_matches(task: dict[str, Any], generation: dict[str, Any], index: int) -> bool:
    return (
        task.get("window_members") == generation.get("window_members")
        and task.get("source_task_index", index) == generation.get("source_task_index", index)
    )


def h3_project_task_layout(manifest: dict[str, Any]) -> tuple[dict[int, dict[str, Any]], bool]:
    tasks = manifest.get("task_segments", [])
    by_index = {
        _frame_value(task.get("index"), position): task
        for position, task in enumerate(tasks if isinstance(tasks, list) else [])
        if isinstance(task, dict)
    }
    return by_index, any("window_members" in task for task in by_index.values())


def validate_h3_window_restart(
    project_name: str, task_segments: list[dict[str, Any]], start_index: int,
    output_directory: str | Path,
) -> bool:
    """Require regenerating a changed earlier window and validate checkpoint layout."""
    project_dir = Path(output_directory) / "easy_media" / "projects" / project_name
    try:
        manifest = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return True
    saved_segments = manifest.get("segments", {})
    for index, task in enumerate(task_segments[:start_index + 1]):
        saved = saved_segments.get(str(index), {})
        generation = saved.get("generations", {}).get(str(saved.get("active_generation")))
        if not isinstance(generation, dict) or h3_window_layout_matches(task, generation, index):
            continue
        if index == start_index:
            return False
        raise ValueError(f"The Context Window layout changed. Generate from segment {index + 1} again.")
    return True


def safe_h3_project_name(value: Any) -> str:
    name = str(unwrap_list_value(value, "") or "").strip()
    if not name:
        return "default"
    name = _PROJECT_NAME_PATTERN.sub("_", name).strip(" .")
    if not name or name in {".", ".."}:
        return "default"
    if name.partition(".")[0].upper() in _WINDOWS_RESERVED_PROJECT_NAMES:
        name = f"_{name}"
    encoded_name = name.encode("utf-8")
    if len(encoded_name) > _PROJECT_NAME_MAX_UTF8_BYTES:
        digest = hashlib.sha256(encoded_name).hexdigest()[:8]
        suffix = f"-{digest}"
        prefix_bytes = encoded_name[
            : _PROJECT_NAME_MAX_UTF8_BYTES - len(suffix.encode("ascii"))
        ]
        prefix = prefix_bytes.decode("utf-8", errors="ignore").rstrip(" .")
        name = f"{prefix or 'project'}{suffix}"
    return name


def choose_h3_generation(
    project_dir: Path,
    segment_index: int,
    override: bool,
    *,
    preserve_generations: Iterable[int] | None = None,
) -> int:
    """An explicit set of recorded generations opts into saving without recycling a slot."""
    versions: dict[int, float] = {}
    pattern = re.compile(
        rf"^(?:video|audio|locked_audio|render_latent|render_conditioning|context_conditioning|context_latent(?:_low)?|anchor_latent(?:_low)?)_{int(segment_index)}_"
        r"(\d+)(?:\.[^.]+)?$"
    )
    if project_dir.is_dir():
        for path in project_dir.iterdir():
            match = pattern.match(path.name)
            if match is None:
                continue
            generation = int(match.group(1))
            if generation >= 1 and (
                override or preserve_generations is not None or generation <= H3_PROJECT_VERSION_LIMIT
            ):
                try:
                    modified = path.stat().st_mtime
                except OSError:
                    modified = 0.0
                versions[generation] = min(
                    modified,
                    versions.get(generation, modified),
                )
    if override:
        return (
            max(versions, key=lambda generation: (versions[generation], generation))
            if versions
            else 1
        )
    if preserve_generations is not None:
        return max(max(versions, default=0), max(preserve_generations, default=0)) + 1
    for generation in range(1, H3_PROJECT_VERSION_LIMIT + 1):
        if generation not in versions:
            return generation
    return min(versions, key=versions.get)


def h3_project_directory(project_name: Any) -> Path:
    """Return the canonical output directory for a generated project."""
    safe_name = safe_h3_project_name(project_name)
    output_dir = Path(folder_paths.get_output_directory()).resolve()
    return output_dir / "easy_media" / "projects" / safe_name


def delete_h3_project(
    project_name: Any,
    output_directory: str | Path | None = None,
) -> bool:
    """Delete a project directory, retaining the directory for ``default``."""
    safe_name = safe_h3_project_name(project_name)
    projects_root = (
        Path(output_directory).resolve() / "easy_media" / "projects"
        if output_directory is not None
        else Path(folder_paths.get_output_directory()).resolve()
        / "easy_media"
        / "projects"
    )
    project_dir = projects_root / safe_name
    if not project_dir.exists():
        return False
    if project_dir.is_symlink():
        raise ValueError(f"Project path must not be a symbolic link: {project_dir}")
    if not project_dir.is_dir():
        raise ValueError(f"Project path is not a directory: {project_dir}")

    try:
        if safe_name != "default":
            shutil.rmtree(project_dir)
            return True
        for path in project_dir.iterdir():
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
        return True
    except OSError as error:
        raise RuntimeError(f"Failed to delete project {safe_name}: {error}") from error


def initialize_h3_project(
    project_name: Any,
    tracks_info: Any,
    output_directory: str | Path | None = None,
) -> Path:
    """Create or refresh project.json before the expandable project graph runs."""
    safe_name = safe_h3_project_name(project_name)
    info = parse_tracks_info(tracks_info)
    project_dir = (
        Path(output_directory).resolve() / "easy_media" / "projects" / safe_name
        if output_directory is not None
        else h3_project_directory(safe_name)
    )
    project_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = project_dir / "project.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Unable to update invalid project manifest {manifest_path}: {error}"
            ) from error
        if not isinstance(loaded, dict):
            raise ValueError(f"Project manifest must be an object: {manifest_path}")
        manifest = loaded
    manifest.update(
        {
            "version": 2,
            "project_name": safe_name,
            "width": info["width"],
            "height": info["height"],
            "fps": info["frame_rate"],
            "task_segments": compact_h3_task_segments(info),
        }
    )
    manifest.pop("tracks_info", None)
    manifest.pop("last_render", None)
    if not isinstance(manifest.get("segments"), dict):
        manifest["segments"] = {}
    temporary = project_dir / ".project.json.tmp"
    try:
        temporary.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(manifest_path)
    except (OSError, TypeError, ValueError) as error:
        if temporary.exists():
            temporary.unlink()
        raise RuntimeError(f"Failed to initialize project manifest: {error}") from error
    return project_dir


def has_h3_first_pass_checkpoint(
    project_name: Any,
    segment_index: int,
    output_directory: str | Path | None = None,
    *,
    geiru_drop: bool = False,
    geiru_context_frames: int = 0,
    require_full_span: bool = False,
    window_settings: dict[str, int] | None = None,
    context_timeline_range: list[int] | None = None,
) -> bool:
    """Return whether the active segment generation can resume at pass two."""
    safe_name = safe_h3_project_name(project_name)
    project_dir = (
        Path(output_directory).resolve() / "easy_media" / "projects" / safe_name
        if output_directory is not None
        else h3_project_directory(safe_name)
    )
    manifest_path = project_dir / "project.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        segment = manifest["segments"][str(int(segment_index))]
        generation = str(int(segment["active_generation"]))
        checkpoint = segment["generations"][generation]
        filename = checkpoint["context_latent"]
    except (
        KeyError,
        OSError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ):
        return False
    if (
        checkpoint.get("sampling_pass") != "first"
        or checkpoint.get("geiru_drop", False) != geiru_drop
        or checkpoint.get("geiru_context_frames", 0) != geiru_context_frames
        or (require_full_span and not (checkpoint.get("first_pass_full_span") or geiru_drop))
        or (window_settings is not None and checkpoint.get("window_settings") != window_settings)
        or checkpoint.get("context_timeline_range") != context_timeline_range
    ):
        return False
    checkpoint_path = (project_dir / str(filename)).resolve()
    try:
        checkpoint_path.relative_to(project_dir.resolve())
    except ValueError:
        return False
    return checkpoint_path.is_file()


def h3_context_latent_filename(
    generation: dict[str, Any], resolution: str, *, allow_low_fallback: bool = True
) -> str | None:
    if resolution == "render_anchor":
        return (
            generation.get("render_latent")
            if generation.get("joint_decode") is True
            and generation.get("valid_frame_start") == 0
            and generation.get("latent_stage") == "final"
            else None
        )
    high = generation.get("context_latent")
    low = generation.get("context_latent_low")
    first_pass = generation.get("sampling_pass") == "first"
    if resolution == "checkpoint":
        return high if first_pass else None
    if first_pass and generation.get("geiru_drop"):
        return low
    if resolution == "low":
        return low or (high if allow_low_fallback else None)
    # First-pass runs have a low-resolution delivery context and a full checkpoint.
    if first_pass and generation.get("first_pass_full_span") and low:
        return low
    return high


def has_h3_context_latent(
    project_name: Any,
    segment_index: int,
    *,
    resolution: str = "high",
    output_directory: str | Path | None = None,
    allow_low_fallback: bool = True,
    context_timeline_range: list[int] | None = None,
    joint_prefix_audio_source: str | None = None,
) -> bool:
    """Return whether the active generation has the requested saved context."""
    if resolution not in {"high", "low", "render_anchor"}:
        raise ValueError("resolution must be 'high', 'low', or 'render_anchor'")
    safe_name = safe_h3_project_name(project_name)
    project_dir = (
        Path(output_directory).resolve() / "easy_media" / "projects" / safe_name
        if output_directory is not None
        else h3_project_directory(safe_name)
    )
    manifest_path = project_dir / "project.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        segment = manifest["segments"][str(int(segment_index))]
        generation = str(int(segment["active_generation"]))
        generation_data = segment["generations"][generation]
        filename = h3_context_latent_filename(
            generation_data, resolution, allow_low_fallback=allow_low_fallback,
        )
    except (
        KeyError,
        OSError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ):
        return False
    if resolution == "high" and not filename and generation_data.get("render_context_frames"):
        frames = generation_data["render_context_frames"]
        if h3_render_context_source(safe_name, segment_index, frames, output_directory=output_directory) is None:
            return False
        filename = generation_data.get("render_latent")
    if not filename or (
        context_timeline_range is not None
        and generation_data.get("context_timeline_range") != context_timeline_range
    ):
        return False
    if joint_prefix_audio_source is not None and not (
        generation_data.get("joint_decode") is True
        and generation_data.get("direct_latent_context_extractable") is True
        and generation_data.get("video_cut_aligned") is True
        and generation_data.get("latent_stage") == "final"
        and generation_data.get("audio_source") == joint_prefix_audio_source
        and h3_render_latent_path(project_dir, generation_data) is not None
    ):
        return False
    latent_path = (project_dir / str(filename)).resolve()
    try:
        latent_path.relative_to(project_dir.resolve())
    except ValueError:
        return False
    return latent_path.is_file()


def h3_active_segment_is_passthrough(
    project_name: Any,
    segment_index: int,
    output_directory: str | Path | None = None,
) -> bool:
    """Check the saved mode of a segment's active generation."""
    safe_name = safe_h3_project_name(project_name)
    project_dir = (
        Path(output_directory).resolve() / "easy_media" / "projects" / safe_name
        if output_directory is not None
        else h3_project_directory(safe_name)
    )
    try:
        manifest = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
        segment = manifest["segments"][str(int(segment_index))]
        generation = segment["generations"][str(int(segment["active_generation"]))]
        mode = generation.get("task_mode", segment.get("task_mode"))
    except (
        AttributeError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ):
        return False
    return isinstance(mode, str) and mode.lower() == "passthrough"


def clear_h3_project_segments_from(
    project_name: Any,
    start_index: int,
    output_directory: str | Path | None = None,
) -> list[Path]:
    """Remove saved project segments at and after ``start_index``."""
    safe_name = safe_h3_project_name(project_name)
    project_dir = (
        Path(output_directory).resolve() / "easy_media" / "projects" / safe_name
        if output_directory is not None
        else h3_project_directory(safe_name)
    )
    manifest_path = project_dir / "project.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Project manifest was not found: {manifest_path}"
        ) from error
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Unable to read project manifest {manifest_path}: {error}"
        ) from error
    if not isinstance(manifest, dict):
        raise ValueError(f"Project manifest must be an object: {manifest_path}")

    threshold = max(0, int(start_index))
    raw_segments = manifest.get("segments", {})
    if not isinstance(raw_segments, dict):
        raise ValueError("Project manifest segments must be an object")

    retained_segments: dict[str, Any] = {}
    referenced_files: set[Path] = set()
    project_root = project_dir.resolve()
    for raw_index, segment in raw_segments.items():
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            retained_segments[str(raw_index)] = segment
            continue
        if index < threshold:
            retained_segments[str(raw_index)] = segment
            continue
        if not isinstance(segment, dict):
            continue
        generations = segment.get("generations", {})
        if not isinstance(generations, dict):
            continue
        for generation in generations.values():
            if not isinstance(generation, dict):
                continue
            for key in (
                "video",
                "audio",
                "locked_audio",
                "latent",
                "render_latent",
                "render_conditioning",
                "context_conditioning",
                "context_latent",
                "context_latent_low",
                "anchor_latent",
                "anchor_latent_low",
            ):
                filename = generation.get(key)
                if not filename:
                    continue
                candidate = (project_dir / str(filename)).resolve()
                try:
                    candidate.relative_to(project_root)
                except ValueError as error:
                    raise ValueError(
                        "Project artifact path escaped the project directory"
                    ) from error
                referenced_files.add(candidate)

    manifest["segments"] = retained_segments
    temporary_manifest = project_dir / ".project.json.tmp"
    try:
        temporary_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_manifest.replace(manifest_path)
    except (OSError, TypeError, ValueError) as error:
        if temporary_manifest.exists():
            temporary_manifest.unlink()
        raise RuntimeError(f"Failed to clear project segments: {error}") from error

    artifact_pattern = re.compile(
        r"^\.?(?:video|audio|locked_audio|latent|render_latent|render_conditioning|context_conditioning|context_latent|context_latent_low|anchor_latent|anchor_latent_low|staging_video)_"
        r"(\d+)(?:_|\.)"
    )
    for path in project_dir.iterdir():
        if not path.is_file():
            continue
        match = artifact_pattern.match(path.name)
        if match is not None and int(match.group(1)) >= threshold:
            referenced_files.add(path.resolve())

    removed_paths: list[Path] = []
    failures: list[str] = []
    for path in sorted(referenced_files):
        if not path.exists():
            continue
        try:
            path.unlink()
            removed_paths.append(path)
        except OSError as error:
            failures.append(f"{path.name}: {error}")
    if failures:
        raise RuntimeError(
            "Project segment records were cleared, but some artifacts could not "
            f"be deleted: {'; '.join(failures)}"
        )
    return removed_paths


def _load_h3_manifest(project_name: Any) -> tuple[Path, dict[str, Any]]:
    project_dir = h3_project_directory(project_name)
    manifest_path = project_dir / "project.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"H3 project manifest was not found: {manifest_path}"
        ) from error
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to read H3 project manifest {manifest_path}: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"H3 project manifest must be an object: {manifest_path}")
    return project_dir, manifest


def _project_child_path(project_dir: Path, filename: Any) -> Path:
    path = (project_dir / str(filename)).resolve()
    try:
        path.relative_to(project_dir.resolve())
    except ValueError as error:
        raise ValueError("H3 project media path escaped the project directory") from error
    if not path.is_file():
        raise FileNotFoundError(f"H3 project video was not found: {path}")
    return path


def delete_h3_project_video(project_name: str, segment_index: int, file_path: str) -> dict[str, Any]:
    """Delete one recorded generation and atomically persist the remaining project."""
    project_dir = h3_project_directory(project_name)
    if project_dir.is_symlink() or (project_dir / "project.json").is_symlink():
        raise ValueError("Project paths must not be symbolic links")
    project_dir, manifest = _load_h3_manifest(project_name)
    output_dir = Path(folder_paths.get_output_directory()).resolve()
    segments = manifest.get("segments", {})
    segment = segments.get(str(segment_index)) if isinstance(segments, dict) else None
    if not isinstance(segment, dict) or not isinstance(
        segment.get("generations"), dict
    ):
        raise ValueError("Project segment was not found")
    generations = segment["generations"]
    generation_keys = [
        key for key, generation in generations.items()
        if isinstance(generation, dict) and generation.get("video")
        and (project_dir / generation["video"]).relative_to(output_dir).as_posix() == file_path
    ]
    if not generation_keys:
        raise ValueError("Video does not belong to this project segment")

    artifact_keys = ("video", "locked_audio", "latent", "render_latent", "context_latent", "context_latent_low", "render_conditioning", "context_conditioning")
    artifacts: set[Path] = set()
    for key in generation_keys:
        for field in artifact_keys:
            filename = generations[key].get(field)
            if filename:
                try:
                    artifacts.add(_project_child_path(project_dir, filename))
                except FileNotFoundError:
                    # Missing artifacts should not prevent removing a stale record.
                    continue
        del generations[key]
    # Keep artifacts still referenced by another generation or segment.
    for other_segment in segments.values():
        for generation in other_segment.get("generations", {}).values():
            for field in artifact_keys:
                if generation.get(field):
                    artifacts.discard((project_dir / generation[field]).resolve())
    now = time.time()
    if not generations:
        del segments[str(segment_index)]
    elif str(segment.get("active_generation")) in generation_keys:
        task_layout, _ = h3_project_task_layout(manifest)
        task = task_layout.get(segment_index, {})
        available = [
            key for key, generation in generations.items()
            if generation.get("video") and (project_dir / generation["video"]).is_file()
        ]
        compatible = [
            key for key in available if h3_window_layout_matches(task, generations[key], segment_index)
        ]
        candidates = compatible or available or list(generations)
        segment["active_generation"] = int(max(
            candidates,
            key=lambda key: float(generations[key].get("updated_at", 0)),
        ))
    segment["updated_at"] = now
    manifest["updated_at"] = now
    manifest.pop("last_render", None)
    project_data = _h3_project_data(project_name, project_dir, manifest)

    # Stage files so a failed manifest write can restore the original project.
    staging = Path(tempfile.mkdtemp(prefix=".delete-generation-", dir=project_dir))
    moved: list[tuple[Path, Path]] = []
    temporary = staging / "project.json"
    try:
        for index, artifact in enumerate(sorted(artifacts)):
            staged = staging / str(index)
            artifact.replace(staged)
            moved.append((artifact, staged))
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(project_dir / "project.json")
    except (OSError, TypeError, ValueError) as error:
        for original, staged in reversed(moved):
            staged.replace(original)
        shutil.rmtree(staging)
        raise RuntimeError(f"Failed to delete project video: {error}") from error
    try:
        shutil.rmtree(staging)
    except OSError:
        logging.exception("Project updated, but staged deleted artifacts could not be cleaned up: %s", staging)
    return project_data


def select_h3_project_video(
    project_name: str,
    segment_index: int,
    file_path: str,
) -> dict[str, Any]:
    """Select the generation whose video supplies this segment's context latent."""
    project_dir = h3_project_directory(project_name)
    manifest_path = project_dir / "project.json"
    if project_dir.is_symlink() or manifest_path.is_symlink():
        raise ValueError("Project paths must not be symbolic links")
    project_dir, manifest = _load_h3_manifest(project_name)
    output_dir = Path(folder_paths.get_output_directory()).resolve()
    segments = manifest.get("segments", {})
    segment = segments.get(str(segment_index)) if isinstance(segments, dict) else None
    if not isinstance(segment, dict) or not isinstance(
        segment.get("generations"), dict
    ):
        raise ValueError("Project segment was not found")

    selected_generation: str | None = None
    task_layout, has_windows = h3_project_task_layout(manifest)
    for key, generation in segment["generations"].items():
        if not isinstance(generation, dict) or not generation.get("video"):
            continue
        if (has_windows and segment_index not in task_layout) or not h3_window_layout_matches(
            task_layout.get(segment_index, {}), generation, segment_index,
        ):
            continue
        try:
            candidate = _project_child_path(project_dir, generation["video"])
        except FileNotFoundError:
            continue
        if candidate.relative_to(output_dir).as_posix() == file_path:
            selected_generation = str(key)
            break
    if selected_generation is None:
        raise ValueError("Video does not belong to this project segment")
    try:
        active_generation = int(selected_generation)
    except (TypeError, ValueError) as error:
        raise ValueError("Project generation must be numeric") from error

    segment["active_generation"] = active_generation
    generation = segment["generations"][selected_generation]
    segment["continuity_mode"] = _h3_continuity_mode(
        generation.get("continuity_mode", segment.get("continuity_mode", "shot"))
    )
    temporary = project_dir / ".project.json.tmp"
    try:
        temporary.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(manifest_path)
    except (OSError, TypeError, ValueError) as error:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to select project video: {error}") from error
    return _h3_project_data(project_name, project_dir, manifest)


def load_h3_project_data(project_name: Any, *, allow_empty: bool = False) -> dict[str, Any]:
    """Build the compact editor payload for the active H3 project generations."""
    try:
        project_dir, manifest = _load_h3_manifest(project_name)
    except FileNotFoundError:
        project_dir = h3_project_directory(project_name)
        if not allow_empty or not project_dir.is_dir():
            raise
        manifest = {}
    return _h3_project_data(project_name, project_dir, manifest)


def _h3_project_data(
    project_name: Any, project_dir: Path, manifest: dict[str, Any]
) -> dict[str, Any]:
    from .video import ffprobe_info

    safe_name = safe_h3_project_name(project_name)
    output_dir = Path(folder_paths.get_output_directory()).resolve()
    raw_segments = manifest.get("segments", {})
    if not isinstance(raw_segments, dict):
        raise ValueError("H3 project manifest segments must be an object")
    task_segments_by_index, has_windows = h3_project_task_layout(manifest)

    clips: list[dict[str, Any]] = []
    for raw_index, segment in sorted(
        raw_segments.items(),
        key=lambda item: int(item[0]) if str(item[0]).isdigit() else 0x7FFFFFFF,
    ):
        if not isinstance(segment, dict):
            continue
        active_generation = str(segment.get("active_generation", ""))
        generations = segment.get("generations", {})
        generation = generations.get(active_generation) if isinstance(generations, dict) else None
        if not isinstance(generation, dict) or not generation.get("video"):
            continue
        index = _frame_value(raw_index, -1)
        if has_windows and index not in task_segments_by_index:
            continue
        task_segment = task_segments_by_index.get(index, {})
        if index < 0 or not h3_window_layout_matches(task_segment, generation, index):
            continue
        active_source = _project_child_path(project_dir, generation["video"])
        active_file_path = active_source.relative_to(output_dir).as_posix()
        fps = float(manifest.get("fps", 24) or 24)
        video_files: list[dict[str, Any]] = []
        seen_video_paths: set[str] = set()
        for _, candidate in sorted(
            generations.items(),
            key=lambda item: int(item[0]) if str(item[0]).isdigit() else 0x7FFFFFFF,
        ):
            if not isinstance(candidate, dict) or not candidate.get("video"):
                continue
            if not h3_window_layout_matches(task_segment, candidate, index):
                continue
            try:
                candidate_source = _project_child_path(project_dir, candidate["video"])
            except FileNotFoundError:
                continue
            candidate_path = candidate_source.relative_to(output_dir).as_posix()
            if candidate_path in seen_video_paths:
                continue
            seen_video_paths.add(candidate_path)
            media_info = ffprobe_info(str(candidate_source))
            target_frames = (
                candidate.get("target_valid_frames") if candidate.get("joint_decode") is True else None
            )
            if isinstance(target_frames, int) and target_frames > 0:
                candidate_frame_count = target_frames
            else:
                media_frames = media_info.get("frame_count")
                media_fps = media_info.get("fps")
                if isinstance(media_frames, int) and media_frames > 0:
                    if (
                        isinstance(media_fps, (int, float))
                        and media_fps > 0
                        and abs(float(media_fps) - fps) > 1e-6
                    ):
                        candidate_frame_count = max(1, round(media_frames * fps / float(media_fps)))
                    else:
                        candidate_frame_count = media_frames
                else:
                    duration = media_info.get("duration")
                    candidate_frame_count = max(1, round(float(duration) * fps)) if duration else 1
            if not isinstance(candidate_frame_count, int) or candidate_frame_count <= 0:
                duration = media_info.get("duration")
                candidate_frame_count = max(1, round(float(duration) * fps)) if duration else 1
            video_files.append({
                "file_path": candidate_path,
                "file_name": candidate_source.name,
                "media_revision": str(candidate_source.stat().st_mtime_ns),
                "source_frame_count": candidate_frame_count,
                "continuity_mode": _h3_continuity_mode(candidate.get(
                    "continuity_mode",
                    segment.get("continuity_mode", "shot"),
                )),
                "joint_decode": candidate.get("joint_decode") is True,
                **(
                    {
                        "locked_audio_path": _project_child_path(
                            project_dir,
                            candidate["locked_audio"],
                        ).relative_to(output_dir).as_posix()
                    }
                    if candidate.get("locked_audio")
                    and (project_dir / str(candidate["locked_audio"])).is_file()
                    else {}
                ),
            })
        active_file = next(
            (file for file in video_files if file["file_path"] == active_file_path),
            None,
        )
        if active_file is None:
            continue
        clips.append({
            "id": f"segment-{index}",
            "index": index,
            "file_path": active_file["file_path"],
            "file_name": active_file["file_name"],
            "media_revision": active_file["media_revision"],
            "source_start_frame": 0,
            "source_end_frame": active_file["source_frame_count"],
            "source_frame_count": active_file["source_frame_count"],
            "updated_at": float(segment.get("updated_at", 0) or 0),
            "continuity_mode": active_file["continuity_mode"],
            **(
                {"joint_decode": True}
                    if generation.get("joint_decode", task_segment.get("joint_decode")) is True
                else {}
            ),
            "audio_locked": task_segment.get("audio_locked") is True,
            "enabled": True,
            "video_files": video_files,
        })

    return {
        "project_name": safe_name,
        "width": int(manifest.get("width", 0) or 0),
        "height": int(manifest.get("height", 0) or 0),
        "frame_rate": float(manifest.get("fps", 24) or 24),
        "clips": clips,
        "updated_at": max(
            float(manifest.get("updated_at", 0) or 0),
            max(
                (float(segment.get("updated_at", 0) or 0) for segment in raw_segments.values() if isinstance(segment, dict)),
                default=0,
            ),
        ),
    }


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _joint_decode_module() -> Any:
    try:
        from ..modules.motion_context import joint_decode
    except ImportError:
        from modules.motion_context import joint_decode
    return joint_decode


def _resolve_h3_combine_clips(
    project_name: Any,
    project_data: Any = None,
) -> tuple[Path, dict[str, Any], dict[str, Any], list[Any], int]:
    """Resolve enabled timeline clips and manifest metadata without loading tensors."""
    JointClipDescriptor = _joint_decode_module().JointClipDescriptor

    output_dir = Path(folder_paths.get_output_directory()).resolve()
    project_dir, manifest = _load_h3_manifest(project_name)
    fresh_data = _h3_project_data(project_name, project_dir, manifest)
    if (fresh_data["width"], fresh_data["height"]) == (32, 32):
        raise ValueError(H3_AUDIO_ONLY_COMBINE_ERROR)

    requested = project_data
    if isinstance(requested, str):
        try:
            requested = json.loads(requested)
        except json.JSONDecodeError as error:
            raise ValueError(f"project_data is not valid JSON: {error}") from error
    if requested is not None and not isinstance(requested, dict):
        raise TypeError("project_data must be a dictionary or JSON object")

    fresh_by_index = {clip["index"]: clip for clip in fresh_data["clips"]}
    requested_clips = requested.get("clips") if isinstance(requested, dict) else None
    if not isinstance(requested_clips, list) or not requested_clips:
        requested_clips = fresh_data["clips"]
    else:
        requested_indices: set[int] = set()
        for clip in requested_clips:
            if not isinstance(clip, dict):
                continue
            try:
                requested_indices.add(int(clip.get("index")))
            except (TypeError, ValueError, OverflowError):
                continue
        # ComfyUI freezes widget inputs when the prompt is queued. During an
        # automatic project render, later segments can therefore be written to
        # the manifest after this snapshot was captured. Preserve the snapshot's
        # ordering and edits, then append only those newly generated segments.
        requested_clips = [
            *requested_clips,
            *(
                clip
                for clip in fresh_data["clips"]
                if clip["index"] not in requested_indices
            ),
        ]

    raw_segments = manifest.get("segments", {})
    if not isinstance(raw_segments, dict):
        raw_segments = {}

    resolved_clips: list[JointClipDescriptor] = []
    cursor = 0
    for clip in requested_clips:
        if not isinstance(clip, dict) or clip.get("enabled") is False:
            continue
        try:
            index = int(clip.get("index"))
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Every H3 render clip must contain a numeric index") from error
        source_clip = fresh_by_index.get(index)
        if source_clip is None:
            # A reset can remove later segments while the combine widget still
            # contains the project snapshot captured before generation started.
            # Reconcile that stale snapshot with the current manifest instead of
            # failing an otherwise valid render containing newly generated clips.
            continue
        requested_path = str(clip.get("file_path", ""))
        snapshot_updated_at = clip.get("updated_at")
        if snapshot_updated_at is None and isinstance(requested, dict):
            snapshot_updated_at = requested.get("updated_at")
        try:
            regenerated_after_snapshot = (
                snapshot_updated_at is not None
                and float(source_clip.get("updated_at", 0) or 0)
                > float(snapshot_updated_at)
            )
        except (TypeError, ValueError, OverflowError):
            regenerated_after_snapshot = False
        active_file = next(
            (
                file
                for file in source_clip.get("video_files", [])
                if file.get("file_path") == source_clip.get("file_path")
            ),
            source_clip,
        )
        selected_file = (
            active_file
            if regenerated_after_snapshot
            else next(
                (
                    file
                    for file in source_clip.get("video_files", [])
                    if file.get("file_path") == requested_path
                ),
                active_file,
            )
        )
        source_count = int(selected_file["source_frame_count"])
        try:
            source_start = max(0, min(source_count - 1, int(clip.get("source_start_frame", 0))))
            source_end = max(source_start + 1, min(source_count, int(clip.get("source_end_frame", source_count))))
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"H3 project segment {index} has invalid trim frames") from error
        # Preserve explicit timeline trims on regeneration, but expand an
        # untrimmed snapshot to the newly selected version's full duration.
        if source_start == 0 and clip.get("source_end_frame") == clip.get("source_frame_count"):
            source_start, source_end = 0, source_count
        duration = source_end - source_start
        source_path = output_dir / selected_file["file_path"]
        # Match the selected video file back to its manifest generation entry.
        seg_entry = raw_segments.get(str(index), {})
        generations = seg_entry.get("generations", {}) if isinstance(seg_entry, dict) else {}
        selected_gen_id = _frame_value(
            seg_entry.get("active_generation") if isinstance(seg_entry, dict) else 0, 0
        )
        generation: dict[str, Any] = {}
        selected_file_name = str(selected_file.get("file_name", source_path.name))
        if isinstance(generations, dict):
            matched_gen = next(
                (
                    (gen_key, gen_val)
                    for gen_key, gen_val in generations.items()
                    if isinstance(gen_val, dict) and str(gen_val.get("video", "")) == selected_file_name
                ),
                None,
            )
            if matched_gen is not None:
                selected_gen_id = _frame_value(matched_gen[0], selected_gen_id)
                generation = matched_gen[1]
            else:
                active_gen = generations.get(str(selected_gen_id))
                if isinstance(active_gen, dict):
                    generation = active_gen

        joint_decode = generation.get("joint_decode") is True
        saved_audio_source = generation.get("audio_source") if joint_decode else None
        audio_locked = (
            saved_audio_source == "locked"
            if saved_audio_source in ("locked", "generated", "silent")
            else source_clip.get("audio_locked") is True
        )
        locked_audio_path = (
            output_dir / selected_file["locked_audio_path"]
            if audio_locked and selected_file.get("locked_audio_path")
            else None
        )
        render_latent_name = generation.get("render_latent")
        render_latent_path: Path | None = None
        if isinstance(render_latent_name, str) and render_latent_name:
            try:
                render_latent_path = _project_child_path(project_dir, render_latent_name)
            except (FileNotFoundError, ValueError):
                render_latent_path = None
        render_latent_hash = str(generation.get("render_latent_hash", "") or "")
        if joint_decode and render_latent_path is not None and render_latent_path.is_file():
            current_hash = h3_artifact_file_sha256(render_latent_path)
            if render_latent_hash and render_latent_hash != current_hash:
                raise ValueError(f"Segment {index + 1} has a damaged or replaced render_latent. Regenerate the segment.")
            render_latent_hash = current_hash
        raw_summary = generation.get("render_latent_summary")
        raw_streams = generation.get("latent_streams")
        if not isinstance(raw_streams, (list, tuple)):
            raw_streams = raw_summary.get("streams", ()) if isinstance(raw_summary, dict) else ()
        render_latent_streams = tuple(
            stream for stream in raw_streams if isinstance(stream, dict)
        )
        continuity_mode = _h3_continuity_mode(
            generation.get(
                "continuity_mode",
                selected_file.get("continuity_mode", source_clip.get("continuity_mode", "shot")),
            )
        )
        valid_frame_start = _frame_value(generation.get("valid_frame_start"), 0)
        valid_frame_end_exclusive = _frame_value(
            generation.get("valid_frame_end_exclusive"),
            valid_frame_start + source_count,
        )
        audio_source = str(
            saved_audio_source
            or ("locked" if audio_locked else "generated")
        )
        has_windows = bool(generation.get("has_windows")) or bool(
            generation.get("window_members")
        )
        context_detail = generation.get("context_detail")

        resolved_clips.append(
            JointClipDescriptor(
                segment_index=index,
                generation_id=selected_gen_id,
                timeline_start_frame=cursor,
                timeline_end_frame=cursor + duration,
                source_start_frame=source_start,
                source_end_frame=source_end,
                source_frame_count=source_count,
                video_path=source_path,
                locked_audio_path=locked_audio_path,
                audio_locked=audio_locked,
                joint_decode=joint_decode,
                continuity_mode=continuity_mode,
                has_windows=has_windows,
                sampling_mode=str(generation.get("sampling_mode", "single") or "single"),
                render_latent_path=render_latent_path,
                render_latent_hash=render_latent_hash,
                render_latent_streams=render_latent_streams,
                parent_segment_index=_optional_int(generation.get("parent_segment_index")),
                parent_generation_id=_optional_int(generation.get("parent_generation_id")),
                parent_render_latent_hash=str(generation.get("parent_render_latent_hash", "") or ""),
                valid_frame_start=valid_frame_start,
                valid_frame_end_exclusive=valid_frame_end_exclusive,
                requested_overlap_frames=_frame_value(generation.get("requested_overlap_frames"), 0),
                actual_overlap_frames=_frame_value(generation.get("actual_overlap_frames"), 0),
                valid_start_video_step=_frame_value(
                    generation.get("valid_start_video_step", generation.get("overlap_video_steps")), 0,
                ),
                valid_end_video_step=_frame_value(generation.get("valid_end_video_step"), 0),
                video_cut_aligned=bool(generation.get("video_cut_aligned", False)),
                audio_source=audio_source,
                video_vae_id=str(generation.get("video_vae_id", "") or ""),
                audio_vae_id=str(generation.get("audio_vae_id", "") or ""),
                preview_decoder=str(generation.get("preview_decoder", "") or ""),
                geiru_drop=bool(generation.get("geiru_drop", False)),
                context_detail=context_detail if isinstance(context_detail, dict) else {},
            )
        )
        cursor += duration

    return project_dir, manifest, fresh_data, resolved_clips, cursor


def plan_h3_project_joint_decode(
    project_name: Any,
    project_data: Any = None,
    *,
    upstream_loader_signature: str = "",
    target_video_vae_id: str = "",
    target_audio_vae_id: str = "",
) -> tuple[Path, Any]:
    """Build a metadata-only ``JointDecodePlan`` for the selected project clips."""
    plan_joint_decode_groups = _joint_decode_module().plan_joint_decode_groups

    project_dir, _, fresh_data, resolved_clips, _ = _resolve_h3_combine_clips(
        project_name, project_data
    )
    plan = plan_joint_decode_groups(
        safe_h3_project_name(project_name),
        resolved_clips,
        width=int(fresh_data["width"]),
        height=int(fresh_data["height"]),
        fps=float(fresh_data["frame_rate"]),
        target_video_vae_id=target_video_vae_id,
        target_audio_vae_id=target_audio_vae_id,
        upstream_loader_signature=upstream_loader_signature,
    )
    return project_dir, plan


def h3_project_combine_needs_model_loader(
    project_name: Any,
    project_data: Any = None,
    *,
    upstream_loader_signature: str = "",
) -> bool:
    """Return True iff combining requires executing the lazy ``model_loader``."""
    lookup_joint_group_cache = _joint_decode_module().lookup_joint_group_cache

    try:
        project_dir, plan = plan_h3_project_joint_decode(
            project_name,
            project_data,
            upstream_loader_signature=upstream_loader_signature,
        )
    except (FileNotFoundError, TypeError, ValueError):
        return False
    if plan.errors or not plan.needs_model_loader:
        return False
    for group in plan.groups:
        if group.mode == "passthrough_video":
            continue
        if not upstream_loader_signature:
            return True
        cached = lookup_joint_group_cache(
            project_dir,
            group,
            expected_upstream_signature=upstream_loader_signature,
        )
        if cached is None:
            return True
    return False


def h3_project_combine_fingerprint(
    project_name: Any,
    project_data: Any = None,
    *,
    upstream_loader_signature: str = "",
) -> str:
    """Compute a fast cache-invalidation fingerprint for project video combine."""
    safe_name = safe_h3_project_name(project_name)
    manifest_mtime = 0
    manifest_size = 0
    asset_revisions = []
    try:
        manifest_path = h3_project_directory(safe_name) / "project.json"
        if manifest_path.is_file():
            stat = manifest_path.stat()
            manifest_mtime = stat.st_mtime_ns
            manifest_size = stat.st_size
            project_dir = manifest_path.parent
            cache_dir = project_dir / ".joint_decode_cache"
            assets = list(project_dir.glob("render_latent_*.safetensors"))
            if cache_dir.is_dir():
                assets.extend(cache_dir.glob("*.mp4"))
                assets.extend(asset for asset in cache_dir.glob("*.json") if asset.name != "joint_decode_report.json")
            for asset in sorted(assets):
                stat = asset.stat()
                asset_revisions.append((asset.name, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))
    except (OSError, ValueError):
        logger.debug("Could not read H3 project revisions for %s", safe_name, exc_info=True)
    payload = {
        "project_name": safe_name,
        "manifest_mtime": manifest_mtime,
        "manifest_size": manifest_size,
        "asset_revisions": asset_revisions,
        "upstream_loader_signature": upstream_loader_signature,
        "project_data": (
            project_data
            if isinstance(project_data, str)
            else json.dumps(project_data, sort_keys=True, ensure_ascii=False)
            if isinstance(project_data, dict)
            else ""
        ),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _clip_to_timeline_segment(clip: Any) -> dict[str, Any]:
    return {
        "source": str(clip.video_path),
        "start_frame": clip.timeline_start_frame,
        "end_frame": clip.timeline_end_frame,
        "source_start_frame": clip.source_start_frame,
        "audio_locked": clip.audio_locked,
        **(
            {"audio_source": str(clip.locked_audio_path)}
            if clip.audio_locked and clip.locked_audio_path is not None
            else {}
        ),
    }


def _release_render_conditioning(directory: Path, manifest: dict[str, Any], clips: list[Any]) -> None:
    """Release only the versions actually merged, provided the project is unchanged."""
    released = {}
    for clip in clips:
        version = manifest["segments"][str(clip.segment_index)]["generations"].get(str(clip.generation_id), {})
        expected = f"render_conditioning_{clip.segment_index}_{clip.generation_id}.safetensors"
        if version.get("render_conditioning") == expected:
            released[directory / expected] = version
    if not released:
        return
    path = directory / "project.json"
    original = path.read_text(encoding="utf-8")
    if json.loads(original) != manifest:
        logger.warning("Project changed during merge, retaining render conditioning")
        return
    for version in released.values():
        version.pop("render_conditioning")
    with tempfile.TemporaryDirectory(dir=directory, prefix=".release-conditioning-") as staging:
        publish_h3_project_artifacts(path, original, manifest, Path(staging), {}, overwrite=True, obsolete=released.keys())


def compose_h3_project_video(
    project_name: Any,
    project_data: Any = None,
    *,
    model_loader: Any | None = None,
    upstream_loader_signature: str = "",
    on_progress: Callable[[str, float | None], None] | None = None,
) -> Path:
    """Compose the selected H3 clips into a temporary video for downstream nodes."""
    jd = _joint_decode_module()
    MISSING_LOADER_ERROR = jd.MISSING_LOADER_ERROR
    encode_decoded_group_to_mp4 = jd.encode_decoded_group_to_mp4
    iter_decode_audio_halo = jd.iter_decode_audio_halo
    iter_decode_video_chunks = jd.iter_decode_video_chunks
    joint_cache_paths = jd.joint_cache_paths
    lookup_joint_group_cache = jd.lookup_joint_group_cache
    plan_joint_decode_groups = jd.plan_joint_decode_groups
    save_joint_group_cache_metadata = jd.save_joint_group_cache_metadata
    stitch_joint_group_latents = jd.stitch_joint_group_latents
    validate_official_decoders = jd.validate_official_decoders
    write_joint_decode_report = jd.write_joint_decode_report
    from .video import merge_video_track_with_ffmpeg

    project_dir, manifest, fresh_data, resolved_clips, cursor = _resolve_h3_combine_clips(
        project_name, project_data
    )
    if not resolved_clips:
        raise ValueError("At least one enabled H3 project clip is required for rendering")
    width = int(fresh_data["width"])
    height = int(fresh_data["height"])
    frame_rate = float(fresh_data["frame_rate"])
    if width <= 0 or height <= 0:
        raise ValueError("H3 project width and height must be greater than zero")

    def merge_timeline(
        timeline_segments: list[dict[str, Any]],
        *,
        video_copy_groups: list[tuple[Path, int]] | None = None,
    ) -> Path:
        progress_kwargs = {}
        if on_progress is not None:
            on_progress("merging", 0.0)
            progress_kwargs["on_progress"] = lambda frames: on_progress("merging", min(1.0, frames / cursor))
        if video_copy_groups:
            temporary = merge_video_track_with_ffmpeg(
                timeline_segments, cursor, frame_rate, width, height,
                video_copy_groups=video_copy_groups, **progress_kwargs,
            )
            if temporary is not None:
                return Path(temporary)
        temporary = merge_video_track_with_ffmpeg(
            timeline_segments, cursor, frame_rate, width, height, **progress_kwargs,
        )
        if temporary is None:
            raise RuntimeError("FFmpeg could not compose the H3 project video")
        return Path(temporary)

    def finish(result: Path) -> Path:
        try:
            _release_render_conditioning(project_dir, manifest, resolved_clips)
        except (OSError, ValueError, RuntimeError) as error:
            logger.warning("Unable to release project conditioning after merge: %s", error)
        return result

    has_joint_clips = any(clip.joint_decode for clip in resolved_clips)
    if not has_joint_clips:
        return finish(merge_timeline([_clip_to_timeline_segment(clip) for clip in resolved_clips]))

    safe_name = safe_h3_project_name(project_name)
    initial_plan = plan_joint_decode_groups(
        safe_name,
        resolved_clips,
        width=width,
        height=height,
        fps=frame_rate,
        upstream_loader_signature=upstream_loader_signature,
    )
    if initial_plan.errors:
        raise ValueError("\n".join(initial_plan.errors))

    vae = None
    audio_vae = None
    real_video_vae_id = ""
    real_audio_vae_id = ""
    active_plan = initial_plan
    if model_loader is not None:
        vae, audio_vae, real_video_vae_id, real_audio_vae_id = validate_official_decoders(
            model_loader,
            needs_audio_vae=initial_plan.needs_audio_vae,
            vae_fingerprint_fn=h3_vae_fingerprint,
        )
        active_plan = plan_joint_decode_groups(
            safe_name,
            resolved_clips,
            width=width,
            height=height,
            fps=frame_rate,
            target_video_vae_id=real_video_vae_id,
            target_audio_vae_id=real_audio_vae_id,
            upstream_loader_signature=upstream_loader_signature,
        )

    from fractions import Fraction

    fps_ratio = Fraction(str(frame_rate)).limit_denominator(100_000)
    timeline_segments: list[dict[str, Any]] = []
    copy_groups: list[tuple[Path, int]] = []
    group_results: list[dict[str, Any]] = []
    decode_frames = sum(group.total_frames for group in active_plan.groups if group.mode != "passthrough_video")
    decoded_frames = 0

    def with_decode_progress(chunks: Iterable[torch.Tensor], start_frame: int) -> Iterator[torch.Tensor]:
        assert on_progress is not None
        frames = start_frame
        on_progress("decoding", frames / decode_frames)
        for chunk in chunks:
            yield chunk
            frames += int(chunk.shape[0])
            on_progress("decoding", min(1.0, frames / decode_frames))

    for group in active_plan.groups:
        if group.mode == "passthrough_video":
            for clip in group.clips:
                timeline_segments.append(_clip_to_timeline_segment(clip))
            group_results.append({
                "group_id": group.group_id,
                "mode": group.mode,
                "status": "passthrough",
            })
            continue

        cached_mp4 = (
            lookup_joint_group_cache(project_dir, group, expected_upstream_signature=upstream_loader_signature)
            if upstream_loader_signature else None
        )
        if cached_mp4 is None and (real_video_vae_id or not upstream_loader_signature):
            cached_mp4 = lookup_joint_group_cache(
                project_dir, group,
                expected_video_vae_id=real_video_vae_id,
                expected_audio_vae_id=real_audio_vae_id,
            )
        if cached_mp4 is not None:
            if real_video_vae_id and upstream_loader_signature and cached_mp4.stem == group.cache_key:
                save_joint_group_cache_metadata(
                    project_dir,
                    group,
                    video_vae_id=real_video_vae_id,
                    audio_vae_id=real_audio_vae_id,
                    upstream_loader_signature=upstream_loader_signature,
                    frame_count=group.total_frames,
                )
            group_mp4 = cached_mp4
            group_results.append({
                "group_id": group.group_id,
                "mode": group.mode,
                "status": "cache_hit",
                "output": group_mp4.name,
                "break_reasons": list(group.break_reasons),
            })
        else:
            if vae is None:
                raise ValueError(MISSING_LOADER_ERROR)
            if on_progress is not None:
                on_progress("decoding", decoded_frames / decode_frames)
            loaded_latents = [
                load_h3_latent(clip.render_latent_path)
                for clip in group.clips
                if clip.render_latent_path is not None
            ]
            leading_video_latent = None
            if group.leading_video_context is not None:
                parent = group.leading_video_context
                parent_path = parent.render_latent_path
                if parent_path is None or h3_artifact_file_sha256(parent_path) != parent.render_latent_hash:
                    raise ValueError(f"H3 Halo source changed for segment {parent.segment_index + 1}")
                leading_video_latent = load_h3_latent(parent_path)
            stitched = stitch_joint_group_latents(
                group,
                loaded_latents,
                fps_num=fps_ratio.numerator,
                fps_den=fps_ratio.denominator,
                leading_video_latent=leading_video_latent,
            )
            del loaded_latents, leading_video_latent
            target_mp4, _ = joint_cache_paths(project_dir, group.cache_key)
            video_chunks = iter_decode_video_chunks(
                vae,
                stitched.video,
                crop_start_frame=stitched.crop_start_frame,
                crop_end_frame=stitched.crop_end_frame,
            )
            audio_chunks = (
                iter_decode_audio_halo(audio_vae, stitched.audio)
                if group.needs_audio_vae and stitched.audio is not None and audio_vae is not None
                else None
            )
            if on_progress is not None:
                if audio_chunks is not None:
                    on_progress("audio", None)
                video_chunks = with_decode_progress(video_chunks, decoded_frames)
            group_mp4 = encode_decoded_group_to_mp4(
                video_chunks,
                destination=target_mp4,
                fps=frame_rate,
                expected_frames=stitched.total_valid_frames,
                audio_chunks=audio_chunks,
                audio_crop_start_sample=stitched.audio_crop_start_sample,
                audio_crop_end_sample=stitched.audio_crop_end_sample,
            )
            save_joint_group_cache_metadata(
                project_dir,
                group,
                video_vae_id=real_video_vae_id,
                audio_vae_id=real_audio_vae_id,
                upstream_loader_signature=upstream_loader_signature,
                frame_count=stitched.total_valid_frames,
            )
            streaming_mode = jd.detect_video_vae_streaming_mode(vae)
            del stitched
            group_results.append({
                "group_id": group.group_id,
                "mode": group.mode,
                "status": "decoded",
                "video_streaming_mode": streaming_mode,
                "output": group_mp4.name,
                "break_reasons": list(group.break_reasons),
            })
        decoded_frames += group.total_frames

        if group.clips[0].audio_locked:
            copy_groups.append((group_mp4, group.total_frames))
            group_offset = 0
            for clip in group.clips:
                timeline_segments.append({
                    "source": str(group_mp4),
                    "start_frame": clip.timeline_start_frame,
                    "end_frame": clip.timeline_end_frame,
                    "source_start_frame": group_offset,
                    "audio_locked": True,
                    "audio_source": str(clip.locked_audio_path or clip.video_path),
                    "audio_source_start_frame": clip.source_start_frame,
                })
                group_offset += clip.duration_frames
        else:
            timeline_segments.append({
                "source": str(group_mp4),
                "start_frame": group.timeline_start_frame,
                "end_frame": group.timeline_end_frame,
                "source_start_frame": 0,
                "audio_locked": False,
            })

    write_joint_decode_report(project_dir, active_plan, group_results=group_results)

    return finish(merge_timeline(
        timeline_segments,
        video_copy_groups=copy_groups if len(copy_groups) == len(active_plan.groups) else None,
    ))


def h3_project_filename_prefix(project_name: Any) -> str:
    safe_name = safe_h3_project_name(project_name)
    return f"easy_media/projects/{safe_name}/out/{safe_name}"
MAX_MULTITRACK_PROJECT_IMAGES = 9


def _unwrap_list_scalar(value: object, default: object = None) -> object:
    if isinstance(value, list):
        return value[0] if value else default
    return value if value is not None else default


def _project_track_is_audible(
    track: dict,
    info: dict,
    has_solo_track: bool,
) -> bool:
    return not (
        audio_is_muted(info)
        or audio_is_muted(track)
        or (has_solo_track and track.get("solo") is not True)
    )


def _project_source_audio(
    track_type: str,
    content: dict,
    audio_items: list,
    video_items: list,
    video_audio_cache: dict | None = None,
) -> 'dict | None':
    if track_type == "audio":
        return _resolve_multitrack_audio(content, audio_items)
    video = _resolve_multitrack_video(content, video_items)
    if video is None:
        return None
    # Many segments can point at the same source video (especially when a long
    # video is split across the timeline). ``extract_video_audio`` (in
    # ``utils.video``) dedupes by source path via ``video_audio_cache`` so we
    # decode the file once and reuse the dict across segments.
    return extract_video_audio(video, cache=video_audio_cache)


def _project_shared_audio(
    content: dict,
    audio_items: list,
) -> 'dict | None':
    raw_index = content.get("shared_media_index", content.get("speaker_media_index"))
    try:
        media_index = int(raw_index)
    except (TypeError, ValueError):
        media_index = -1
    eager_audio = _media_output_for_index(audio_items, media_index)
    if isinstance(eager_audio, dict):
        return eager_audio
    return _resolve_multitrack_audio(content, audio_items)


def _project_shared_video(
    content: dict,
    video_items: list,
) -> tuple[object | None, bool]:
    raw_index = content.get("shared_media_index", content.get("speaker_media_index"))
    try:
        media_index = int(raw_index)
    except (TypeError, ValueError):
        media_index = -1
    eager_video = _media_output_for_index(video_items, media_index)
    if eager_video is not None:
        return eager_video, True
    return _resolve_multitrack_video(content, video_items), False


def prepare_multitrack_project_media(
    tracks_info: list | dict | str,
) -> tuple[dict, list[torch.Tensor], list[dict], list[object], dict | None]:
    """Materialize project-wide references and locked audio before its loop."""
    info = _parse_track_data(_unwrap_list_scalar(tracks_info, {}))
    task_info = dict(info)
    task_info["tracks"] = deepcopy(info.get("tracks", []))
    tracks = task_info.get("tracks", [])
    if not isinstance(tracks, list):
        return task_info, [], [], [], None

    image_items = _embedded_multitrack_media(info, "images")
    audio_items = _embedded_multitrack_media(info, "audio")
    video_items = _embedded_multitrack_media(info, "video")
    frame_rate = max(0.001, float(info.get("frame_rate", 24)))
    timeline_end = _multitrack_timeline_end(info)
    width = int(info.get("width", 544))
    height = int(info.get("height", 960))
    primary_video = multitrack_primary_video_track(tracks)
    resize_method = str(info.get("resize_method", "stretch"))
    has_solo_track = any(
        isinstance(track, dict)
        and track.get("type") in {"audio", "video"}
        and track.get("solo") is True
        for track in tracks
    )

    shared_images: list[torch.Tensor] = []
    shared_audio: list[dict] = []
    shared_video: list[object] = []
    locked_audio: dict | None = None
    locked_audio_priority = 0
    # Separate shots can switch between a locked video soundtrack and a locked audio track.
    keep_window_audio_sources = any(len(group) > 1 for group in h3_context_window_groups(info)) or any(
        isinstance(track, dict) and track.get("type") == "video" and track.get("audio_locked") is True
        for track in tracks
    )
    locked_audio_sources: dict[str, dict] = {}
    shared_image_identities: set[tuple[str, str]] = set()
    shared_image_sources: list[tuple[str, str] | None] = []
    shared_audio_identities: set[tuple[str, str]] = set()
    shared_video_identities: set[tuple[str, str]] = set()
    resize_cache: dict[tuple, object] = {}
    video_audio_cache: dict[object, dict | None] = {}

    for track in tracks:
        if not isinstance(track, dict):
            continue
        track_type = str(track.get("type", ""))
        segments = track.get("segments", [])
        if not isinstance(segments, list):
            continue

        if track_type == "task":
            for segment in segments:
                if not isinstance(segment, dict):
                    continue
                content = segment.get("content", {})
                images = content.get("images", []) if isinstance(content, dict) else []
                retained_images: list[dict] = []
                for image_info in images if isinstance(images, list) else []:
                    if not isinstance(image_info, dict):
                        continue
                    if multitrack_is_muted_image(image_info):
                        retained_images.append(image_info)
                        continue
                    identity = multitrack_media_identity(image_info)
                    if not multitrack_is_shared_reference(image_info):
                        retained_images.append(image_info)
                        continue
                    if identity is not None and identity in shared_image_identities:
                        continue
                    image = _resolve_timeline_image_item(image_info, image_items)
                    if image is None:
                        continue
                    panorama_view = image_info.get("panorama_view")
                    if panorama_view is not None:
                        image = equirectangular_to_perspective(
                            image, panorama_view, width, height,
                        )
                    shared_images.append(image)
                    shared_image_sources.append(identity)
                    if identity is not None:
                        shared_image_identities.add(identity)
                if isinstance(content, dict):
                    content["images"] = retained_images
            continue

        if track_type not in {"audio", "video"}:
            continue

        track_volume_db = (
            audio_volume_db(info) + audio_volume_db(track)
        )
        audible = _project_track_is_audible(
            track, info, has_solo_track,
        )
        if track.get("audio_locked") is True:
            resolved_segments: list[tuple[dict, dict]] = []
            if multitrack_audio_lock_is_effective(
                info,
                track,
                0,
                timeline_end,
                has_solo_track=has_solo_track,
            ):
                for local_segment in multitrack_segments_in_window(
                    track, 0, timeline_end,
                ):
                    content = local_segment.get("content", {})
                    if audio_is_muted(content):
                        continue
                    source_audio = _project_source_audio(
                        track_type, content, audio_items, video_items,
                        video_audio_cache,
                    )
                    if source_audio is not None:
                        resolved_segments.append((local_segment, source_audio))
            lock_priority = 2 if track_type == "audio" else 1
            if resolved_segments and (keep_window_audio_sources or lock_priority > locked_audio_priority):
                merged_lock_audio = _merge_audio_track(
                    resolved_segments,
                    timeline_end,
                    frame_rate,
                    track_volume_db,
                    not audible,
                )
                locked_audio_sources.setdefault(track_type, merged_lock_audio)
                if lock_priority > locked_audio_priority:
                    locked_audio = merged_lock_audio
                    locked_audio_priority = lock_priority
            if track_type == "audio":
                # The project-level locked audio replaces this track for every
                # task, so retaining it would add the same audio a second time.
                track["segments"] = []
                track.pop("media_index", None)
            continue

        retained_segments: list[dict] = []
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            content = segment.get("content", {})
            if (
                not isinstance(content, dict)
                or not multitrack_is_shared_reference(content)
            ):
                retained_segments.append(segment)
                continue
            identity = multitrack_media_identity(content)
            if track_type == "audio":
                if identity is not None and identity in shared_audio_identities:
                    continue
                source_audio = _project_shared_audio(content, audio_items)
                if source_audio is not None:
                    waveform = source_audio.get("waveform")
                    if isinstance(waveform, torch.Tensor):
                        gain = (
                            audio_db_to_gain(track_volume_db)
                            if audible and not audio_is_muted(content)
                            else 0.0
                        )
                        shared_audio.append({
                            "waveform": waveform * gain,
                            "sample_rate": int(source_audio.get("sample_rate", 44100)),
                        })
                        if identity is not None:
                            shared_audio_identities.add(identity)
            else:
                if identity is not None and identity in shared_video_identities:
                    continue
                source_video, eager = _project_shared_video(content, video_items)
                if source_video is not None:
                    video_target = (width, height, resize_method) if track is primary_video else None
                    resized_video = source_video
                    if video_target is not None:
                        resized_video = _resize_multitrack_video(
                            source_video, *video_target, resize_cache, lambda _ratio: None,
                        )
                    if info.get("format") == "MiniMax":
                        sampling = multitrack_reference_sampling(content, frame_rate)
                        if sampling is not None:
                            original = _resolve_multitrack_video(content, info.get("_reference_video_slots")) if eager else source_video
                            if original is not None:
                                sampled_video = sample_multitrack_shared_reference(
                                    original, segment, frame_rate, sampling,
                                    *multitrack_video_target(original, video_target),
                                )
                                if sampled_video is not None:
                                    sampled_video.easy_media_timeline_video = resized_video
                                    resized_video = sampled_video
                    shared_video.append(resized_video)
                    if identity is not None:
                        shared_video_identities.add(identity)
        track["segments"] = retained_segments
        if not retained_segments:
            track.pop("media_index", None)

    if shared_image_identities:
        for track in tracks:
            if not isinstance(track, dict) or track.get("type") != "task":
                continue
            for segment in track.get("segments", []):
                if not isinstance(segment, dict):
                    continue
                content = segment.get("content", {})
                if not isinstance(content, dict):
                    continue
                images = content.get("images", [])
                if isinstance(images, list):
                    content["images"] = [
                        image
                        for image in images
                        if not isinstance(image, dict)
                        or multitrack_is_muted_image(image)
                        or multitrack_media_identity(image)
                        not in shared_image_identities
                    ]

    task_info["_project_shared_image_sources"] = (
        shared_image_sources[:MAX_MULTITRACK_PROJECT_IMAGES]
    )
    if keep_window_audio_sources:
        task_info["_h3_window_audio_sources"] = locked_audio_sources

    return (
        task_info,
        shared_images[:MAX_MULTITRACK_PROJECT_IMAGES],
        shared_audio,
        shared_video,
        locked_audio,
    )


def crop_h3_window_locked_audio(
    task_info: dict[str, Any], start_frame: int, duration_frames: int, fps: float,
    ranges: list[tuple[int, int, str]],
) -> dict[str, Any] | None:
    sources = task_info.get("_h3_window_audio_sources", {})
    segments = []
    active_ranges = []
    for start, end, track_type in ranges:
        audio = sources.get(track_type) or sources.get("video")
        if audio is not None:
            clip = _trim_track_audio(audio, start_frame + start, end - start, fps)
            segments.append(({"start_frame": start, "end_frame": end}, clip))
            active_ranges.append((start, end))
    if not segments:
        return None
    channels = max(audio["waveform"].shape[1] for _, audio in segments)
    for _, audio in segments:
        waveform = audio["waveform"]
        if 1 < waveform.shape[1] < channels:
            audio["waveform"] = F.pad(waveform, (0, 0, 0, channels - waveform.shape[1]))
    # The mixer uses the first source to determine its output channels.
    segments.sort(key=lambda item: item[1]["waveform"].shape[1], reverse=True)
    return {
        **_merge_audio_track(segments, duration_frames, fps),
        "_h3_lock_ranges": active_ranges,
        "_h3_lock_fps": fps,
    }


def crop_multitrack_project_media(
    shared_audio: list[dict],
    shared_video: list[object],
    locked_audio: dict | None,
    start_frame: int,
    duration_frames: int,
    frame_rate: float,
    *,
    timeline_video: bool = False,
) -> tuple[list[dict], list[object], dict | None]:
    """Create task-length views of media already loaded for the project."""
    duration_frames = max(1, duration_frames)
    frame_rate = max(0.001, frame_rate)
    cropped_audio = [
        _trim_track_audio(audio, 0, duration_frames, frame_rate)
        for audio in shared_audio
    ]
    cropped_video: list[object] = []
    for video in shared_video:
        if getattr(video, "easy_media_reference_fps", None) is not None:
            if not timeline_video:
                cropped_video.append(trim_sampled_multitrack_reference(video, duration_frames, frame_rate))
                continue
            video = video.easy_media_timeline_video
        trimmed = video.as_trimmed(
            start_time=0.0,
            duration=duration_frames / frame_rate,
            strict_duration=False,
        )
        if trimmed is not None:
            cropped_video.append(trimmed)
    cropped_locked_audio = (
        _trim_track_audio(
            locked_audio,
            max(0, start_frame),
            duration_frames,
            frame_rate,
        )
        if isinstance(locked_audio, dict)
        else None
    )
    return cropped_audio, cropped_video, cropped_locked_audio


def prepare_multitrack_project_task_info(
    tracks_info: dict[str, Any],
    images: list[torch.Tensor],
    audio: list[dict[str, Any]],
    video: list[object],
    task_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach already-loaded project references to one task's runtime context."""
    task_info = dict(tracks_info)
    muted_sources: set[tuple[str, str]] = set()
    task = task_entry.get("task", {}) if isinstance(task_entry, dict) else {}
    content = task.get("content", {}) if isinstance(task, dict) else {}
    if isinstance(content, dict):
        task_images = content.get("images", [])
        for image in task_images if isinstance(task_images, list) else []:
            if multitrack_is_muted_image(image):
                identity = multitrack_media_identity(image)
                if identity is not None:
                    muted_sources.add(identity)
    image_sources = tracks_info.get("_project_shared_image_sources", [])
    selected_images = [
        image
        for index, image in enumerate(images)
        if not (
            isinstance(image_sources, list)
            and index < len(image_sources)
            and image_sources[index] in muted_sources
        )
    ]
    task_info["_preloaded_media"] = {
        "images": selected_images,
        "audio": list(audio),
        "video": list(video),
    }
    return task_info
