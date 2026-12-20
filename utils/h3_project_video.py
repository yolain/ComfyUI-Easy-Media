from __future__ import annotations

import json
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from .h3_conditioning_cache import load_project_conditioning
from .h3_project import (
    _frame_value,
    _load_h3_manifest,
    _project_child_path,
    choose_h3_generation,
    h3_project_directory,
    h3_artifact_file_sha256,
    h3_latent_stream_summary,
    h3_project_task_layout,
    h3_window_layout_matches,
    load_h3_latent,
    publish_h3_project_artifacts,
    save_h3_latent,
)
from .video import ffprobe_info, render_single_video_segment_with_ffmpeg

if TYPE_CHECKING:
    from comfy_api.latest import Input


def _active_video_generations(
    manifest: dict[str, Any], segment_start_number: int, segment_count: int,
) -> list[tuple[int, str, dict[str, Any], dict[str, Any]]]:
    if segment_start_number < 1 or segment_count < -1 or segment_count == 0:
        raise ValueError("Segment start must be at least 1 and maximum count must be positive or -1")
    segments = manifest.get("segments", {})
    if not isinstance(segments, dict):
        raise ValueError("H3 project manifest segments must be an object")
    task_layout, has_windows = h3_project_task_layout(manifest)
    start = segment_start_number - 1
    stop = start + segment_count if segment_count > 0 else None
    active = []
    for key, segment in segments.items():
        if not key.isdecimal() or not isinstance(segment, dict):
            continue
        index = int(key)
        if index < start or (stop is not None and index >= stop):
            continue
        if has_windows and index not in task_layout:
            continue
        generation_key = str(segment.get("active_generation", ""))
        generations = segment.get("generations")
        generation = generations.get(generation_key) if isinstance(generations, dict) else None
        if (
            generation_key.isdecimal() and isinstance(generation, dict) and generation.get("video")
            and h3_window_layout_matches(task_layout.get(index, {}), generation, index)
        ):
            active.append((index, generation_key, segment, generation))
    if not active:
        raise ValueError("The selected H3 project segment range contains no active videos")
    return sorted(active, key=lambda item: item[0])


def load_h3_project_video_paths(
    project_name: str, segment_start_number: int, segment_count: int,
) -> list[Path]:
    project_dir, manifest = _load_h3_manifest(project_name)
    return [
        _project_child_path(project_dir, generation["video"])
        for _, _, _, generation in _active_video_generations(
            manifest, segment_start_number, segment_count,
        )
    ]


def load_h3_project_segment(
    project_name: str, segment_number: int,
) -> tuple[Path, dict[str, Any] | None, list[Any] | None, int, int, int]:
    directory, manifest = _load_h3_manifest(project_name)
    _, _, _, version = _active_video_generations(manifest, segment_number, 1)[0]
    path = _project_child_path(directory, version["video"])
    info = ffprobe_info(str(path))
    width, height, frames = (int(info.get(key) or 0) for key in ("width", "height", "frame_count"))
    if min(width, height, frames) <= 0:
        raise ValueError(f"Unable to probe dimensions or frame count for {path.name}")
    stage = "render" if version.get("joint_decode") is True else "context"
    latent = version.get(f"{stage}_latent")
    conditioning = version.get(f"{stage}_conditioning")
    return (
        path,
        load_h3_latent(_project_child_path(directory, latent)) if latent else None,
        load_project_conditioning(_project_child_path(directory, conditioning)) if conditioning else None,
        width, height, frames,
    )


def _stage_replacement_video(
    video: Input.Video, original: Path, locked_audio: Path | None, staged: Path,
) -> None:
    info = ffprobe_info(str(original))
    fps = info.get("fps")
    width, height = info.get("width"), info.get("height")
    if not fps or not width or not height:
        raise ValueError(f"Unable to determine the original timing and dimensions of {original.name}")

    from comfy_api.latest import InputImpl, Types

    source = None
    source_info: dict[str, Any] = {}
    if isinstance(video, InputImpl.VideoFromFile) and video.get_active_trim_window() == (0, 0):
        raw_source = video.get_stream_source()
        if isinstance(raw_source, str) and Path(raw_source).is_file():
            raw_info = ffprobe_info(raw_source)
            dimensions = video.get_dimensions()
            if dimensions == (raw_info.get("width"), raw_info.get("height")):
                source = Path(raw_source)
                source_info = raw_info
                if (
                    locked_audio is None and source.suffix.lower() == ".mp4"
                    and raw_info.get("frame_count")
                    and raw_info.get("fps") == fps
                    and dimensions == (width, height)
                ):
                    shutil.copyfile(source, staged)
                    return

    temporary_source = staged.with_name("input.mkv")
    if source is None:
        # VideoInput.save_to applies any trim and crop already present on the input.
        video.save_to(str(temporary_source), format=Types.VideoContainer.MKV)
        source = temporary_source
        source_info = ffprobe_info(str(source))
    input_fps = source_info.get("fps")
    input_frames = source_info.get("frame_count")
    if not input_fps or not input_frames:
        raise ValueError(f"Unable to determine replacement video duration for {original.name}")
    frame_count = max(1, round(input_frames / input_fps * fps))
    result = render_single_video_segment_with_ffmpeg(
        str(source), 0, frame_count, fps, width, height, "pad",
        audio_source=str(locked_audio) if locked_audio is not None else None,
        destination=staged,
    )
    if result is None or ffprobe_info(result).get("frame_count") != frame_count:
        raise RuntimeError(f"Unable to render {frame_count} replacement frames for {original.name}")
    temporary_source.unlink(missing_ok=True)


def save_h3_project_videos(
    project_name: str,
    segment_start_number: int,
    segment_count: int,
    videos: list[Input.Video],
    *,
    project_save: str = "override",
    latents: list[dict[str, Any]] | None = None,
) -> int:
    """Save generations in segment order and publish the batch together."""
    if project_save not in {"new", "override"}:
        raise ValueError("project_save must be 'new' or 'override'")
    create_generation = project_save == "new"
    project_dir = h3_project_directory(project_name)
    manifest_path = project_dir / "project.json"
    if project_dir.is_symlink() or manifest_path.is_symlink():
        raise ValueError("Project paths must not be symbolic links")
    original_manifest = manifest_path.read_text(encoding="utf-8")
    _, manifest = _load_h3_manifest(project_name)
    targets = _active_video_generations(manifest, segment_start_number, segment_count)
    if segment_count > 0:
        videos = videos[:segment_count]
    if not videos or len(videos) > len(targets):
        raise ValueError("Supply at least one video and at most one per selected project segment")
    if latents is not None and len(latents) < len(videos):
        raise ValueError("Supply one latent per replacement video")

    task_segments = manifest.get("task_segments", [])
    locked_indices = {
        _frame_value(task.get("index"), position)
        for position, task in enumerate(task_segments if isinstance(task_segments, list) else [])
        if isinstance(task, dict) and task.get("audio_locked") is True
    }
    artifact_references = Counter(
        (project_dir / generation[field]).resolve()
        for segment in manifest["segments"].values()
        if isinstance(segment, dict) and isinstance(segment.get("generations"), dict)
        for generation in segment["generations"].values()
        if isinstance(generation, dict)
        for field in ("video", "render_latent", "context_latent", "context_latent_low", "render_conditioning", "context_conditioning")
        if isinstance(generation.get(field), str) and generation[field]
    )
    now = time.time()
    with tempfile.TemporaryDirectory(prefix=".save-project-video-", dir=project_dir) as temporary:
        staging = Path(temporary)
        artifacts: dict[Path, Path] = {}
        for position, (index, key, segment, source_generation) in enumerate(targets[:len(videos)]):
            original = _project_child_path(project_dir, source_generation["video"])
            generation = source_generation
            if create_generation:
                versions = segment["generations"]
                key = str(choose_h3_generation(
                    project_dir, index, override=False,
                    preserve_generations=(int(version) for version in versions if version.isdecimal()),
                ))
                generation = dict(source_generation)
                for field in ("render_latent", "render_latent_hash", "latent_streams", "render_context_frames"):
                    generation.pop(field, None)
                versions[key] = generation
                segment["active_generation"] = int(key)
            filename = f"video_{index}_{key}.mp4"
            destination = project_dir / filename
            resolved_destination = destination.resolve()
            owns_video = not create_generation and original == resolved_destination
            if artifact_references[resolved_destination] > int(owns_video):
                raise ValueError(f"Project video {filename} is shared with another generation")
            if index in locked_indices:
                audio_name = source_generation.get("locked_audio")
                audio_source = project_dir / str(audio_name) if audio_name else original
                locked_audio = original
                if audio_name and audio_source.is_file():
                    locked_audio = _project_child_path(project_dir, audio_name)
                if ffprobe_info(str(locked_audio)).get("has_audio") is not True:
                    raise ValueError(f"Locked audio is missing for project segment {index + 1}")
            else:
                locked_audio = None
            _stage_replacement_video(videos[position], original, locked_audio, staging / filename)
            artifacts[destination] = staging / filename
            generation["video"] = filename
            if latents is None:
                # A video-only edit must not decode the old render over the replacement.
                generation["joint_decode"] = False
            else:
                latent = latents[position]
                samples = latent.get("samples")
                if getattr(samples, "is_nested", False):
                    streams = tuple(samples.unbind())
                    if len(streams) != 2:
                        raise ValueError("The joint H3 latent must contain both video and audio streams")
                    samples = streams[0]
                if not isinstance(samples, torch.Tensor) or samples.ndim != 5:
                    raise ValueError("The H3 video stream must be a 5D tensor")
                latent_filename = f"render_latent_{index}_{key}.safetensors"
                destination = project_dir / latent_filename
                owns_render = not create_generation and source_generation.get("render_latent") == latent_filename
                if artifact_references[destination.resolve()] > int(owns_render):
                    raise ValueError(f"Project latent {latent_filename} is shared with another generation")
                staged = staging / latent_filename
                save_h3_latent(latent, staged)
                artifacts[destination] = staged
                generation["render_latent"] = latent_filename
                generation["render_latent_hash"] = h3_artifact_file_sha256(staged)
                generation["latent_streams"] = h3_latent_stream_summary(latent)["streams"]
                if source_generation.get("render_context_frames"):
                    generation["render_context_frames"] = source_generation["render_context_frames"]
            if create_generation:
                for field in ("context_latent", "context_latent_low", "context_conditioning", "render_conditioning"):
                    generation.pop(field, None)
                    previous_filename = source_generation.get(field)
                    if not previous_filename:
                        continue
                    try:
                        previous_path = _project_child_path(project_dir, previous_filename)
                    except FileNotFoundError:
                        continue
                    filename = f"{field}_{index}_{key}{previous_path.suffix}"
                    destination = project_dir / filename
                    if artifact_references[destination.resolve()]:
                        raise ValueError(f"Project context {filename} is shared with another generation")
                    shutil.copyfile(previous_path, staging / filename)
                    artifacts[destination] = staging / filename
                    generation[field] = filename
            generation["updated_at"] = segment["updated_at"] = now

        manifest["updated_at"] = now
        manifest.pop("last_render", None)
        publish_h3_project_artifacts(
            manifest_path, original_manifest, manifest, staging, artifacts,
            overwrite=not create_generation,
        )
    return targets[0][0]
