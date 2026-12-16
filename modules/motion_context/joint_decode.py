"""Pure H3 Joint AV Latent decode planner, chain stitcher, Halo audio decoder, and cache helpers."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Callable, Literal

import torch

from .core import AUDIO_HZ, FPS
from .planner import (
    H3_TOKENS_PER_CHUNK,
    SUPPORTED_OVERLAP_FRAMES,
    h3_audio_sample_range,
    h3_is_grid_aligned_frames,
    h3_pixel_frames,
    h3_steps_for_frames,
)
from .streaming_vae import (
    DEFAULT_GENERIC_DECODE_BUDGET_BYTES,
    detect_video_vae_streaming_mode,
    iter_decode_video_streaming,
)

logger = logging.getLogger(__name__)

JOINT_DECODE_IMPL_VERSION = "h3-joint-v2"
JOINT_DECODE_CACHE_DIRNAME = ".joint_decode_cache"
JOINT_DECODE_REPORT_FILENAME = "joint_decode_report.json"

BIGVGAN_HALO_CORE_TICKS = 256
BIGVGAN_HALO_TICKS = 32
H3_AUDIO_SAMPLE_RATE = 32000
H3_AUDIO_HOP_LENGTH = 800

MISSING_LOADER_ERROR = (
    "当前项目包含需要联合解码的片段，请连接模型加载器后重新执行视频合并。"
)

GroupMode = Literal["passthrough_video", "joint_chain", "formal_vae_halo"]


@dataclass(frozen=True)
class JointClipDescriptor:
    """Normalized metadata for one enabled timeline clip during combine."""

    segment_index: int
    generation_id: int
    timeline_start_frame: int
    timeline_end_frame: int
    source_start_frame: int
    source_end_frame: int
    source_frame_count: int
    video_path: Path
    locked_audio_path: Path | None = None
    audio_locked: bool = False
    joint_decode: bool = False
    continuity_mode: str = "shot"
    has_windows: bool = False
    sampling_mode: str = "single"
    render_latent_path: Path | None = None
    render_latent_hash: str = ""
    render_latent_streams: tuple[dict[str, Any], ...] = ()
    parent_segment_index: int | None = None
    parent_generation_id: int | None = None
    parent_render_latent_hash: str = ""
    valid_frame_start: int = 0
    valid_frame_end_exclusive: int = 0
    requested_overlap_frames: int = 0
    actual_overlap_frames: int = 0
    valid_start_video_step: int = 0
    valid_end_video_step: int = 0
    video_cut_aligned: bool = False
    audio_source: str = "generated"
    video_vae_id: str = ""
    audio_vae_id: str = ""
    preview_decoder: str = ""
    geiru_drop: bool = False
    context_detail: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_frames(self) -> int:
        return max(0, self.source_end_frame - self.source_start_frame)

    @property
    def needs_generated_audio(self) -> bool:
        return (not self.audio_locked) and self.audio_source == "generated"

    def video_stream_signature(self) -> tuple[tuple[int, int, int, int], str] | None:
        """Return ((B, C, H, W), dtype) of the video stream if known."""
        if not self.render_latent_streams:
            return None
        stream0 = self.render_latent_streams[0]
        shape = stream0.get("shape")
        dtype = str(stream0.get("dtype", ""))
        if not isinstance(shape, (list, tuple)) or len(shape) != 5:
            return None
        return ((int(shape[0]), int(shape[1]), int(shape[3]), int(shape[4])), dtype)


@dataclass(frozen=True)
class JointDecodeGroup:
    """One contiguous execution unit on the project combine timeline."""

    group_id: str
    mode: GroupMode
    clips: tuple[JointClipDescriptor, ...]
    break_reasons: tuple[str, ...] = ()
    needs_audio_vae: bool = False
    content_key: str = ""
    cache_key: str = ""
    cache_payload: dict[str, Any] = field(default_factory=dict)
    leading_video_context: JointClipDescriptor | None = None

    @property
    def leading_video_steps(self) -> int:
        if self.leading_video_context is None:
            return 0
        return self.leading_video_context.valid_end_video_step - self.clips[0].valid_start_video_step

    @property
    def timeline_start_frame(self) -> int:
        return self.clips[0].timeline_start_frame if self.clips else 0

    @property
    def timeline_end_frame(self) -> int:
        return self.clips[-1].timeline_end_frame if self.clips else 0

    @property
    def total_frames(self) -> int:
        return sum(clip.duration_frames for clip in self.clips)

    @property
    def render_latent_hashes(self) -> list[str]:
        return [clip.render_latent_hash for clip in self.clips]


@dataclass(frozen=True)
class JointDecodePlan:
    """Full combine decode plan covering passthrough, chain, and Halo groups."""

    project_name: str
    width: int
    height: int
    fps: float
    groups: tuple[JointDecodeGroup, ...]
    errors: tuple[str, ...] = ()

    @property
    def needs_model_loader(self) -> bool:
        return any(group.mode != "passthrough_video" for group in self.groups)

    @property
    def needs_audio_vae(self) -> bool:
        return any(group.needs_audio_vae for group in self.groups)

    def to_report(self, group_results: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return {
            "project_name": self.project_name,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "impl_version": JOINT_DECODE_IMPL_VERSION,
            "needs_model_loader": self.needs_model_loader,
            "needs_audio_vae": self.needs_audio_vae,
            "errors": list(self.errors),
            "groups": [
                {
                    "group_id": group.group_id,
                    "mode": group.mode,
                    "segment_indices": [clip.segment_index for clip in group.clips],
                    "generation_ids": [clip.generation_id for clip in group.clips],
                    "timeline_start_frame": group.timeline_start_frame,
                    "timeline_end_frame": group.timeline_end_frame,
                    "total_frames": group.total_frames,
                    "needs_audio_vae": group.needs_audio_vae,
                    "break_reasons": list(group.break_reasons),
                    "leading_video_context_segment": (
                        group.leading_video_context.segment_index if group.leading_video_context else None
                    ),
                    "leading_video_context_frames": h3_pixel_frames(group.leading_video_steps),
                    **({
                        "context_detail": [
                            {"segment_index": clip.segment_index, **clip.context_detail}
                            for clip in group.clips if clip.context_detail
                        ],
                    } if any(clip.context_detail for clip in group.clips) else {}),
                    "cache_key": group.cache_key,
                }
                for group in self.groups
            ],
            **({"results": group_results} if group_results is not None else {}),
        }


@dataclass
class StitchedGroupLatent:
    """Stitched AV latent tensors and exact pixel/audio crop coordinates."""

    video: torch.Tensor
    audio: torch.Tensor | None
    crop_start_frame: int
    crop_end_frame: int
    audio_crop_start_sample: int
    audio_crop_end_sample: int
    total_valid_frames: int


def _verified_upstream_vae_files(
    prompt: dict[str, Any], link: Any, verify_vae_file: Callable[[str], str],
) -> dict[str, str] | None:
    model_only_wrappers = {
        "fast modelSparseAttention", "fast h3VRAMOptimization", "fast lorasLoader", "fast lorasLoaderV2",
    }
    visited: set[str] = set()
    while isinstance(link, (list, tuple)) and len(link) == 2 and link[1] == 0:
        node_id = str(link[0])
        if node_id in visited:
            return None
        visited.add(node_id)
        loader = prompt.get(node_id)
        loader_inputs = loader.get("inputs") if isinstance(loader, dict) else None
        if not isinstance(loader_inputs, dict):
            return None
        kind = loader.get("class_type")
        if kind in model_only_wrappers:
            link = loader_inputs.get("模型加载器")
            continue

        filenames: dict[str, Any] = {}
        if kind == "fast h3Loader":
            # A connected start input may select a remote backend.
            if loader_inputs.get("开始加载") is not None:
                return None
            filenames = {"vae": loader_inputs.get("VAE"), "audio_vae": loader_inputs.get("音频VAE")}
        elif kind == "easy modelLoaderPack":
            for name in ("vae", "audio_vae"):
                upstream = loader_inputs.get(name)
                if name == "audio_vae" and upstream is None:
                    continue
                if not (isinstance(upstream, (list, tuple)) and len(upstream) == 2 and upstream[1] == 0):
                    return None
                vae_node = prompt.get(str(upstream[0]), {})
                if not isinstance(vae_node, dict) or vae_node.get("class_type") != "VAELoader":
                    return None
                vae_inputs = vae_node.get("inputs")
                filenames[name] = vae_inputs.get("vae_name") if isinstance(vae_inputs, dict) else None
        else:
            return None

        verified: dict[str, str] = {}
        for name, filename in filenames.items():
            if name == "audio_vae" and filename in (None, "None"):
                continue
            if not isinstance(filename, str) or not (digest := verify_vae_file(filename)):
                return None
            verified[name] = digest
        return verified
    return None


def compute_upstream_loader_signature(
    prompt: Any,
    unique_id: Any,
    *,
    input_name: str = "model_loader",
    verify_vae_file: Callable[[str], str] | None = None,
) -> str:
    """Deterministically hash the prompt subgraph feeding ``input_name``."""
    if not isinstance(prompt, dict):
        return ""
    node_key = str(unique_id or "")
    node = prompt.get(node_key)
    if not isinstance(node, dict):
        return ""
    inputs = node.get("inputs")
    if not isinstance(inputs, dict):
        return ""
    link = inputs.get(input_name)
    if not (isinstance(link, (list, tuple)) and len(link) == 2):
        return ""

    vae_files: dict[str, str] = {}
    if verify_vae_file is not None:
        verified = _verified_upstream_vae_files(prompt, link, verify_vae_file)
        if verified is None:
            return ""
        vae_files = verified

    visited: dict[str, int] = {}
    canonical_nodes: list[dict[str, Any]] = []

    def _visit(target_id: str) -> int:
        if target_id in visited:
            return visited[target_id]
        idx = len(canonical_nodes)
        visited[target_id] = idx
        placeholder: dict[str, Any] = {}
        canonical_nodes.append(placeholder)
        target_node = prompt.get(target_id)
        if not isinstance(target_node, dict):
            placeholder["missing"] = target_id
            return idx
        placeholder["class_type"] = str(target_node.get("class_type", ""))
        raw_inputs = target_node.get("inputs")
        serialized_inputs: dict[str, Any] = {}
        if isinstance(raw_inputs, dict):
            for key in sorted(raw_inputs.keys()):
                val = raw_inputs[key]
                if isinstance(val, (list, tuple)) and len(val) == 2 and str(val[0]) in prompt:
                    serialized_inputs[key] = ["$ref", _visit(str(val[0])), val[1]]
                else:
                    serialized_inputs[key] = _json_safe_value(val)
        placeholder["inputs"] = serialized_inputs
        return idx

    root_ref = [_visit(str(link[0])), _json_safe_value(link[1])]
    payload = {"root": root_ref, "nodes": canonical_nodes, "vae_files": vae_files}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _json_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    return repr(value)


def _check_chain_stitch_compatibility(
    prev: JointClipDescriptor,
    curr: JointClipDescriptor,
) -> tuple[bool, str]:
    """Return ``(can_stitch, reason)`` for appending ``curr`` after ``prev``."""
    if not prev.joint_decode or not curr.joint_decode:
        return False, "non_joint_segment"
    if prev.render_latent_path is None or curr.render_latent_path is None:
        return False, "missing_render_latent"
    if curr.segment_index != prev.segment_index + 1:
        return False, f"non_contiguous_segment:{prev.segment_index}->{curr.segment_index}"
    if prev.has_windows or curr.has_windows:
        return False, "context_window_boundary"
    if curr.continuity_mode != "context":
        return False, f"continuity_mode:{curr.continuity_mode}"
    if curr.parent_segment_index is None or curr.parent_generation_id is None:
        return False, "missing_parent_generation"
    if curr.parent_segment_index != prev.segment_index:
        return False, f"lineage_segment_mismatch:{curr.parent_segment_index}!={prev.segment_index}"
    if curr.parent_generation_id != prev.generation_id:
        return False, f"lineage_generation_mismatch:{curr.parent_generation_id}!={prev.generation_id}"
    if prev.source_end_frame != prev.source_frame_count or curr.source_start_frame != 0:
        return False, "trimmed_boundary"
    if not prev.video_cut_aligned or not h3_is_grid_aligned_frames(prev.valid_frame_end_exclusive):
        return False, f"non_grid_valid_end:{prev.valid_frame_end_exclusive}"
    if (
        prev.valid_end_video_step <= 0
        or prev.valid_end_video_step != h3_steps_for_frames(prev.valid_frame_end_exclusive)
    ):
        return False, f"non_phase2_valid_end_step:{prev.valid_end_video_step}"
    if (
        curr.actual_overlap_frames not in SUPPORTED_OVERLAP_FRAMES
        or curr.valid_frame_start != curr.actual_overlap_frames
        or curr.valid_start_video_step != h3_steps_for_frames(curr.actual_overlap_frames)
    ):
        return False, f"unsupported_overlap:{curr.actual_overlap_frames}"
    prev_sig = prev.video_stream_signature()
    curr_sig = curr.video_stream_signature()
    if prev_sig is not None and curr_sig is not None and prev_sig != curr_sig:
        return False, "latent_shape_or_dtype_mismatch"
    if prev.video_vae_id and curr.video_vae_id and prev.video_vae_id != curr.video_vae_id:
        return False, "video_vae_mismatch"
    if prev.audio_locked != curr.audio_locked:
        return False, "audio_lock_mismatch"
    if prev.audio_source != curr.audio_source:
        return False, f"audio_source_mismatch:{prev.audio_source}->{curr.audio_source}"
    if curr.needs_generated_audio and prev.audio_vae_id and curr.audio_vae_id and prev.audio_vae_id != curr.audio_vae_id:
        return False, "audio_vae_mismatch"
    if not curr.parent_render_latent_hash or curr.parent_render_latent_hash != prev.render_latent_hash:
        return False, "unverified_overlap_prefix"
    return True, ""


def _build_group_cache_payload(
    mode: GroupMode,
    clips: list[JointClipDescriptor],
    *,
    width: int,
    height: int,
    fps: float,
    needs_audio_vae: bool,
    target_video_vae_id: str,
    target_audio_vae_id: str,
    upstream_loader_signature: str,
    impl_version: str,
    leading_video_context: JointClipDescriptor | None = None,
) -> tuple[str, str, dict[str, Any]]:
    if mode == "passthrough_video":
        return "", "", {}
    resolved_video_vae_id = target_video_vae_id or next(
        (clip.video_vae_id for clip in clips if clip.video_vae_id), ""
    )
    resolved_audio_vae_id = (
        target_audio_vae_id
        or next((clip.audio_vae_id for clip in clips if clip.audio_vae_id), "")
        if needs_audio_vae
        else ""
    )
    content_payload: dict[str, Any] = {
        "impl_version": impl_version,
        "mode": mode,
        "width": int(width),
        "height": int(height),
        "fps": round(float(fps), 6),
        "needs_audio_vae": bool(needs_audio_vae),
        "members": [
            {
                "segment_index": clip.segment_index,
                "generation_id": clip.generation_id,
                "render_latent_hash": clip.render_latent_hash,
                "valid_frame_start": clip.valid_frame_start,
                "valid_frame_end_exclusive": clip.valid_frame_end_exclusive,
                "actual_overlap_frames": clip.actual_overlap_frames,
                "valid_start_video_step": clip.valid_start_video_step,
                "valid_end_video_step": clip.valid_end_video_step,
                "source_start_frame": clip.source_start_frame,
                "source_end_frame": clip.source_end_frame,
                "parent_segment_index": clip.parent_segment_index,
                "parent_generation_id": clip.parent_generation_id,
                "parent_render_latent_hash": clip.parent_render_latent_hash,
                "audio_source": clip.audio_source,
                "audio_locked": clip.audio_locked,
            }
            for clip in clips
        ],
    }
    if leading_video_context is not None:
        content_payload["leading_video_context"] = {
            "segment_index": leading_video_context.segment_index,
            "generation_id": leading_video_context.generation_id,
            "render_latent_hash": leading_video_context.render_latent_hash,
            "video_steps": leading_video_context.valid_end_video_step - clips[0].valid_start_video_step,
        }
    content_encoded = json.dumps(content_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    content_key = hashlib.sha256(content_encoded).hexdigest()
    payload: dict[str, Any] = {
        **content_payload,
        "video_vae_id": resolved_video_vae_id,
        "audio_vae_id": resolved_audio_vae_id,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    cache_key = hashlib.sha256(encoded).hexdigest()
    if upstream_loader_signature:
        payload["upstream_loader_signature"] = upstream_loader_signature
    return content_key, cache_key, payload


def plan_joint_decode_groups(
    project_name: str,
    clips: list[JointClipDescriptor],
    *,
    width: int,
    height: int,
    fps: float,
    target_video_vae_id: str = "",
    target_audio_vae_id: str = "",
    upstream_loader_signature: str = "",
    impl_version: str = JOINT_DECODE_IMPL_VERSION,
) -> JointDecodePlan:
    """Group timeline clips into passthrough, stitched chains, and formal Halo fallbacks."""
    groups: list[JointDecodeGroup] = []
    errors: list[str] = []

    active_joint: list[JointClipDescriptor] = []
    active_reasons: list[str] = []
    leading_video_context: JointClipDescriptor | None = None

    def _flush_joint() -> None:
        nonlocal active_joint, active_reasons, leading_video_context
        if not active_joint:
            return
        mode: GroupMode = "joint_chain" if len(active_joint) >= 2 else "formal_vae_halo"
        reasons = list(active_reasons)
        if mode == "formal_vae_halo" and not reasons:
            reasons.append("single_joint_segment")
        needs_audio = any(clip.needs_generated_audio for clip in active_joint)
        content_key, cache_key, cache_payload = _build_group_cache_payload(
            mode,
            active_joint,
            width=width,
            height=height,
            fps=fps,
            needs_audio_vae=needs_audio,
            target_video_vae_id=target_video_vae_id,
            target_audio_vae_id=target_audio_vae_id,
            upstream_loader_signature=upstream_loader_signature,
            impl_version=impl_version,
            leading_video_context=leading_video_context,
        )
        group_index = len(groups)
        groups.append(
            JointDecodeGroup(
                group_id=f"group_{group_index}_{mode}",
                mode=mode,
                clips=tuple(active_joint),
                break_reasons=tuple(reasons),
                needs_audio_vae=needs_audio,
                content_key=content_key,
                cache_key=cache_key,
                cache_payload=cache_payload,
                leading_video_context=leading_video_context,
            )
        )
        active_joint = []
        active_reasons = []
        leading_video_context = None

    for clip in clips:
        if not clip.joint_decode:
            _flush_joint()
            group_index = len(groups)
            groups.append(
                JointDecodeGroup(
                    group_id=f"group_{group_index}_passthrough_video",
                    mode="passthrough_video",
                    clips=(clip,),
                    break_reasons=(),
                    needs_audio_vae=False,
                    cache_key="",
                    cache_payload={},
                )
            )
            continue

        if clip.render_latent_path is None or not clip.render_latent_path.is_file():
            errors.append(
                f"片段 {clip.segment_index + 1} 已启用联合解码，但缺少完整 render_latent 文件；"
                "为避免静默导出 TAE 预览画质，已中止合并。请重新生成该片段。"
            )
            continue

        if not active_joint:
            active_joint = [clip]
            active_reasons = []
            continue

        can_stitch, reason = (
            _check_chain_stitch_compatibility(active_joint[-1], clip)
            if fps == FPS else (False, "non_native_frame_rate")
        )
        if can_stitch:
            active_joint.append(clip)
        else:
            previous = active_joint[-1]
            _flush_joint()
            if (
                reason == "unverified_overlap_prefix"
                and previous.timeline_end_frame == clip.timeline_start_frame
                and previous.valid_end_video_step > clip.valid_start_video_step
                and previous.video_stream_signature() is not None
                and previous.video_stream_signature() == clip.video_stream_signature()
                and previous.video_vae_id
                and previous.video_vae_id == clip.video_vae_id
                and previous.render_latent_hash
            ):
                leading_video_context = previous
            active_joint = [clip]
            active_reasons = [reason] if reason else []

    _flush_joint()
    return JointDecodePlan(
        project_name=project_name,
        width=int(width),
        height=int(height),
        fps=float(fps),
        groups=tuple(groups),
        errors=tuple(errors),
    )


def extract_av_streams(latent: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unpack an H3 AV NestedTensor or single-stream video latent into ``(video, audio)``."""
    samples = latent.get("samples") if isinstance(latent, dict) else None
    if getattr(samples, "is_nested", False) and hasattr(samples, "unbind"):
        streams = tuple(samples.unbind())
        if not streams:
            raise ValueError("H3 render_latent contains no tensor streams")
        video = streams[0]
        audio = streams[1] if len(streams) >= 2 else None
    elif isinstance(samples, (list, tuple)):
        if not samples:
            raise ValueError("H3 render_latent contains no tensor streams")
        video = samples[0]
        audio = samples[1] if len(samples) >= 2 else None
    elif isinstance(samples, torch.Tensor):
        video = samples
        audio = None
    else:
        raise ValueError("H3 render_latent does not contain a valid samples tensor")

    if not isinstance(video, torch.Tensor) or video.ndim != 5 or video.shape[1] != 24:
        raise ValueError(
            f"Expected H3 video latent [B, 24, T, H, W], got {getattr(video, 'shape', None)}"
        )
    if video.shape[0] != 1:
        raise ValueError(f"Joint decode requires batch size 1, got {video.shape[0]}")
    if audio is not None:
        if not isinstance(audio, torch.Tensor) or audio.ndim != 4 or audio.shape[1:3] != (32, 2):
            raise ValueError(
                f"Expected H3 audio latent [B, 32, 2, T_a], got {getattr(audio, 'shape', None)}"
            )
        if audio.shape[0] != 1:
            raise ValueError(f"Joint decode requires audio batch size 1, got {audio.shape[0]}")
    return video, audio


def stitch_joint_group_latents(
    group: JointDecodeGroup,
    loaded_latents: list[dict[str, Any]],
    *,
    fps_num: int = FPS,
    fps_den: int = 1,
    sample_rate: int = H3_AUDIO_SAMPLE_RATE,
    audio_hz: int = AUDIO_HZ,
    leading_video_latent: dict[str, Any] | None = None,
) -> StitchedGroupLatent:
    """Stitch a ``formal_vae_halo`` or ``joint_chain`` group into continuous AV latents."""
    if not group.clips or len(loaded_latents) != len(group.clips):
        raise ValueError("loaded_latents must align 1:1 with group.clips")

    unpacked = [extract_av_streams(latent) for latent in loaded_latents]
    first_clip = group.clips[0]
    first_video, first_audio = unpacked[0]
    total_valid_frames = sum(clip.duration_frames for clip in group.clips)
    crop_start_frame = first_clip.valid_frame_start + first_clip.source_start_frame
    crop_end_frame = crop_start_frame + total_valid_frames

    # --- Video stitching ---
    if len(group.clips) == 1:
        stitched_video = first_video
    else:
        video_parts: list[torch.Tensor] = []
        base_shape = (first_video.shape[0], first_video.shape[1], first_video.shape[3], first_video.shape[4])
        base_dtype = first_video.dtype
        for position, (clip, (video, _)) in enumerate(zip(group.clips, unpacked)):
            if (video.shape[0], video.shape[1], video.shape[3], video.shape[4]) != base_shape:
                raise ValueError(
                    f"Video latent spatial/channel mismatch at segment {clip.segment_index + 1}"
                )
            if video.dtype != base_dtype:
                video = video.to(dtype=base_dtype)
            is_first = position == 0
            is_last = position == len(group.clips) - 1
            if is_first:
                end_step = clip.valid_end_video_step
                if end_step <= 0 or end_step > video.shape[2] or end_step % H3_TOKENS_PER_CHUNK != 2:
                    raise ValueError(
                        f"Segment {clip.segment_index + 1} has invalid stitch end step {end_step}"
                    )
                video_parts.append(video[:, :, :end_step, :, :])
            else:
                start_step = clip.valid_start_video_step
                if start_step <= 0 or start_step >= video.shape[2] or start_step % H3_TOKENS_PER_CHUNK != 2:
                    raise ValueError(
                        f"Segment {clip.segment_index + 1} has invalid overlap start step {start_step}"
                    )
                if is_last:
                    video_parts.append(video[:, :, start_step:, :, :])
                else:
                    end_step = clip.valid_end_video_step
                    if end_step <= start_step or end_step > video.shape[2] or end_step % H3_TOKENS_PER_CHUNK != 2:
                        raise ValueError(
                            f"Segment {clip.segment_index + 1} has invalid interior end step {end_step}"
                        )
                    video_parts.append(video[:, :, start_step:end_step, :, :])
        stitched_video = torch.cat(video_parts, dim=2)

    decoded_total_frames = h3_pixel_frames(stitched_video.shape[2])
    if crop_end_frame > decoded_total_frames:
        raise ValueError(
            f"Stitched video latent produces {decoded_total_frames} frames, "
            f"fewer than required crop_end_frame={crop_end_frame}"
        )

    # --- Audio stitching (only when group needs generated audio) ---
    stitched_audio: torch.Tensor | None = None
    audio_crop_start_sample, audio_crop_end_sample = h3_audio_sample_range(
        crop_start_frame,
        crop_end_frame,
        fps_num=fps_num,
        fps_den=fps_den,
        sample_rate=sample_rate,
    )
    if group.needs_audio_vae:
        if any(audio is None for _, audio in unpacked):
            raise ValueError(
                f"Group {group.group_id} requires generated audio but a member render_latent has no audio stream"
            )
        if len(group.clips) == 1:
            stitched_audio = first_audio
        else:
            assert first_audio is not None
            audio_parts: list[torch.Tensor] = []
            base_audio_dtype = first_audio.dtype
            audio_hz_int = int(round(audio_hz))
            cumulative_frames = first_clip.valid_frame_end_exclusive
            cumulative_ticks = int(
                round(Fraction(cumulative_frames * audio_hz_int * fps_den, fps_num))
            )
            first_take = min(cumulative_ticks, first_audio.shape[-1])
            audio_parts.append(first_audio[:, :, :, :first_take])
            cumulative_ticks = first_take

            for position in range(1, len(group.clips)):
                clip = group.clips[position]
                audio = unpacked[position][1]
                assert audio is not None
                if audio.dtype != base_audio_dtype:
                    audio = audio.to(dtype=base_audio_dtype)
                prefix_ticks = int(
                    round(Fraction(clip.actual_overlap_frames * audio_hz_int * fps_den, fps_num))
                )
                prefix_ticks = min(prefix_ticks, max(0, audio.shape[-1] - 1))
                is_last = position == len(group.clips) - 1
                if is_last:
                    # Keep the trailing Geiru ticks as right Halo for BigVGAN decode;
                    # final waveform is cropped to exact rational sample count.
                    audio_parts.append(audio[:, :, :, prefix_ticks:])
                else:
                    seg_valid_frames = max(
                        0, clip.valid_frame_end_exclusive - clip.valid_frame_start
                    )
                    cumulative_frames += seg_valid_frames
                    target_ticks = int(
                        round(Fraction(cumulative_frames * audio_hz_int * fps_den, fps_num))
                    )
                    delta_ticks = max(0, target_ticks - cumulative_ticks)
                    end_tick = min(audio.shape[-1], prefix_ticks + delta_ticks)
                    if end_tick > prefix_ticks:
                        audio_parts.append(audio[:, :, :, prefix_ticks:end_tick])
                        cumulative_ticks += end_tick - prefix_ticks
            stitched_audio = torch.cat(audio_parts, dim=-1)

    if group.leading_video_context is not None:
        if leading_video_latent is None:
            raise ValueError(f"Group {group.group_id} is missing its leading video context")
        parent_video, _ = extract_av_streams(leading_video_latent)
        steps = group.leading_video_steps
        if (
            steps <= 0 or steps % H3_TOKENS_PER_CHUNK or steps > parent_video.shape[2]
            or parent_video.shape[:2] != stitched_video.shape[:2]
            or parent_video.shape[3:] != stitched_video.shape[3:]
            or parent_video.dtype != stitched_video.dtype
        ):
            raise ValueError(f"Group {group.group_id} has incompatible leading video context")
        # Keep the child's sampled prefix intact. Only the earlier parent frames
        # warm the decoder, and none of those frames are delivered.
        stitched_video = torch.cat((parent_video[:, :, :steps], stitched_video), dim=2)
        leading_frames = h3_pixel_frames(steps)
        crop_start_frame += leading_frames
        crop_end_frame += leading_frames

    return StitchedGroupLatent(
        video=stitched_video,
        audio=stitched_audio,
        crop_start_frame=crop_start_frame,
        crop_end_frame=crop_end_frame,
        audio_crop_start_sample=audio_crop_start_sample,
        audio_crop_end_sample=audio_crop_end_sample,
        total_valid_frames=total_valid_frames,
    )


def _is_preview_only_vae(vae: Any) -> bool:
    if vae is None:
        return True
    for candidate in (vae, getattr(vae, "first_stage_model", None)):
        name = type(candidate).__name__.lower()
        if getattr(candidate, "is_preview_vae", False) or "tae" in name or "tiny" in name:
            return True
    return not callable(getattr(vae, "decode", None))


def validate_official_decoders(
    model_loader: Any,
    *,
    needs_audio_vae: bool,
    vae_fingerprint_fn: Callable[[Any], str] | None = None,
) -> tuple[Any, Any | None, str, str]:
    """Validate and extract official Video/Audio VAEs from ``FAST_MODEL_LOADER``."""
    if not isinstance(model_loader, dict):
        raise ValueError(MISSING_LOADER_ERROR)

    vae = model_loader.get("vae")
    if vae is None:
        raise ValueError(
            "模型加载器中缺少官方 Video VAE，无法执行联合解码。请检查模型加载器配置。"
        )
    if _is_preview_only_vae(vae):
        raise ValueError(
            "禁止使用 TAE/预览解码器作为后(联合)解码的正式 Video VAE，请提供官方 Video VAE。"
        )

    audio_vae = model_loader.get("audio_vae")
    if needs_audio_vae:
        if audio_vae is None or not hasattr(audio_vae, "decode"):
            raise ValueError(
                "当前联合解码片段包含生成音频，但模型加载器缺少官方 Audio VAE（BigVGAN）。"
            )
    elif audio_vae is not None and not hasattr(audio_vae, "decode"):
        audio_vae = None

    video_vae_id = vae_fingerprint_fn(vae) if vae_fingerprint_fn is not None else ""
    audio_vae_id = (
        vae_fingerprint_fn(audio_vae)
        if needs_audio_vae and audio_vae is not None and vae_fingerprint_fn is not None
        else ""
    )
    return vae, (audio_vae if needs_audio_vae else None), video_vae_id, audio_vae_id


def _normalize_decoded_audio_tensor(decoded: Any) -> torch.Tensor:
    if isinstance(decoded, dict) and "waveform" in decoded:
        decoded = decoded["waveform"]
    if not isinstance(decoded, torch.Tensor):
        raise TypeError(f"Audio VAE decode returned unsupported type: {type(decoded).__name__}")
    waveform = decoded.detach().cpu().to(torch.float32)
    if waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
    elif waveform.ndim == 4:
        # Some wrappers return [B, C, 1, L] or [B, 1, C, L]
        if waveform.shape[2] == 1:
            waveform = waveform.squeeze(2)
        elif waveform.shape[1] == 1:
            waveform = waveform.squeeze(1)
        else:
            waveform = waveform.reshape(waveform.shape[0], -1, waveform.shape[-1])
    if waveform.ndim != 3:
        raise ValueError(f"Expected decoded audio [B, C, L], got shape {tuple(waveform.shape)}")
    return waveform


def iter_decode_audio_halo(
    audio_vae: Any,
    audio_latent: torch.Tensor,
    *,
    core_ticks: int = BIGVGAN_HALO_CORE_TICKS,
    halo_ticks: int = BIGVGAN_HALO_TICKS,
    hop_length: int = H3_AUDIO_HOP_LENGTH,
) -> Iterator[torch.Tensor]:
    """Yield seamless BigVGAN stereo audio chunks ``[1, C, L]`` via Halo windowing.

    Never applies per-chunk gain or loudness normalization so stitched audio
    remains continuous across window boundaries.
    """
    if audio_latent.ndim != 4 or audio_latent.shape[0] != 1:
        raise ValueError(
            f"Expected audio latent [1, 32, 2, T_a], got {tuple(audio_latent.shape)}"
        )
    total_ticks = int(audio_latent.shape[-1])
    if total_ticks <= 0:
        return
    core = max(1, int(core_ticks))
    halo = max(0, int(halo_ticks))

    with torch.no_grad():
        if total_ticks <= core:
            decoded = _normalize_decoded_audio_tensor(audio_vae.decode(audio_latent))
            yield decoded
            return

        pos = 0
        while pos < total_ticks:
            core_end = min(total_ticks, pos + core)
            win_start = max(0, pos - halo)
            win_end = min(total_ticks, core_end + halo)
            window_latent = audio_latent[:, :, :, win_start:win_end]
            decoded = _normalize_decoded_audio_tensor(audio_vae.decode(window_latent))
            window_ticks = win_end - win_start
            inferred_hop = decoded.shape[-1] // window_ticks if window_ticks > 0 else hop_length
            effective_hop = inferred_hop if inferred_hop > 0 else hop_length
            trim_left = (pos - win_start) * effective_hop
            keep_samples = (core_end - pos) * effective_hop
            chunk = decoded[:, :, trim_left : trim_left + keep_samples].contiguous()
            if chunk.shape[-1] > 0:
                yield chunk
            pos = core_end


def decode_audio_latent_halo(
    audio_vae: Any,
    audio_latent: torch.Tensor,
    *,
    crop_start_sample: int = 0,
    crop_end_sample: int | None = None,
    core_ticks: int = BIGVGAN_HALO_CORE_TICKS,
    halo_ticks: int = BIGVGAN_HALO_TICKS,
    hop_length: int = H3_AUDIO_HOP_LENGTH,
) -> torch.Tensor:
    """Decode audio latent with BigVGAN Halo windowing and exact sample crop."""
    chunks = list(
        iter_decode_audio_halo(
            audio_vae,
            audio_latent,
            core_ticks=core_ticks,
            halo_ticks=halo_ticks,
            hop_length=hop_length,
        )
    )
    if not chunks:
        return torch.zeros((1, 2, 0), dtype=torch.float32)
    waveform = torch.cat(chunks, dim=-1) if len(chunks) > 1 else chunks[0]
    start = max(0, int(crop_start_sample))
    end = waveform.shape[-1] if crop_end_sample is None else max(start, int(crop_end_sample))
    cropped = waveform[:, :, start:end]
    if crop_end_sample is not None:
        wanted = max(0, end - start)
        if cropped.shape[-1] < wanted:
            cropped = torch.nn.functional.pad(cropped, (0, wanted - cropped.shape[-1]))
    return cropped


def _normalize_decoded_video_chunk_to_uint8(chunk: torch.Tensor) -> torch.Tensor:
    """Convert a decoded video tensor to contiguous CPU ``uint8`` ``[T, H, W, 3]``."""
    tensor = chunk.detach().cpu()
    if tensor.ndim == 5:
        if tensor.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 decoded video, got {tuple(tensor.shape)}")
        if tensor.shape[1] == 3 and tensor.shape[-1] != 3:
            # [1, 3, T, H, W] -> [T, H, W, 3]
            tensor = tensor[0].permute(1, 2, 3, 0)
        elif tensor.shape[-1] == 3:
            # [1, T, H, W, 3] -> [T, H, W, 3]
            tensor = tensor[0]
        else:
            raise ValueError(f"Unsupported 5D decoded video shape: {tuple(tensor.shape)}")
    elif tensor.ndim == 4:
        if tensor.shape[1] == 3 and tensor.shape[-1] != 3:
            # [T, 3, H, W] -> [T, H, W, 3]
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


def iter_decode_video_chunks(
    vae: Any,
    video_latent: torch.Tensor,
    *,
    crop_start_frame: int = 0,
    crop_end_frame: int | None = None,
    max_generic_buffer_bytes: int = DEFAULT_GENERIC_DECODE_BUDGET_BYTES,
) -> Iterator[torch.Tensor]:
    """Yield cropped ``uint8`` ``[chunk_t, H, W, 3]`` video chunks from the official VAE.

    Uses bounded-memory native ``MiniMaxH3VideoVAE`` temporal/noncausal streaming
    whenever supported, with a guarded fallback to ``vae.decode`` for generic VAEs.
    """
    yield from iter_decode_video_streaming(
        vae,
        video_latent,
        crop_start_frame=crop_start_frame,
        crop_end_frame=crop_end_frame,
        max_generic_buffer_bytes=max_generic_buffer_bytes,
    )


def _write_cropped_audio_wav(
    audio_chunks: Iterable[torch.Tensor],
    *,
    crop_start_sample: int,
    crop_end_sample: int | None,
    sample_rate: int,
    destination: Path,
) -> bool:
    """Stream cropped float32 stereo audio chunks into a PCM-24 WAV file."""
    import soundfile as sf

    start = max(0, int(crop_start_sample))
    end = None if crop_end_sample is None else max(start, int(crop_end_sample))
    cursor = 0
    written = 0
    channels: int | None = None

    with sf.SoundFile(
        str(destination),
        mode="w",
        samplerate=int(sample_rate),
        channels=2,
        format="WAV",
        subtype="PCM_24",
    ) as wav_file:
        for chunk in audio_chunks:
            if not isinstance(chunk, torch.Tensor) or chunk.ndim != 3 or chunk.shape[-1] == 0:
                continue
            chunk_len = int(chunk.shape[-1])
            chunk_start = cursor
            chunk_end = cursor + chunk_len
            cursor = chunk_end

            if chunk_end <= start:
                continue
            if end is not None and chunk_start >= end:
                break

            local_start = max(0, start - chunk_start)
            local_end = chunk_len if end is None else min(chunk_len, end - chunk_start)
            if local_end <= local_start:
                continue

            sliced = chunk[0, :, local_start:local_end].detach().cpu().to(torch.float32)
            if sliced.shape[0] == 1:
                sliced = sliced.repeat(2, 1)
            elif sliced.shape[0] > 2:
                sliced = sliced[:2]
            channels = int(sliced.shape[0])
            wav_file.write(sliced.clamp(-1.0, 1.0).numpy().T)
            written += int(sliced.shape[-1])

        if end is not None:
            wanted = end - start
            if written < wanted:
                pad_samples = wanted - written
                pad = torch.zeros((pad_samples, channels or 2), dtype=torch.float32).numpy()
                wav_file.write(pad)
                written += pad_samples

    return written > 0


def _resolve_video_helpers() -> tuple[Callable[..., Any], Callable[..., Any]]:
    try:
        from ...utils.video import ffprobe_info, get_ffmpeg_path
    except ImportError:
        from utils.video import ffprobe_info, get_ffmpeg_path
    return ffprobe_info, get_ffmpeg_path


def encode_decoded_group_to_mp4(
    video_chunks: Iterable[torch.Tensor],
    *,
    destination: Path,
    fps: float,
    expected_frames: int,
    audio_chunks: Iterable[torch.Tensor] | None = None,
    audio_crop_start_sample: int = 0,
    audio_crop_end_sample: int | None = None,
    sample_rate: int = H3_AUDIO_SAMPLE_RATE,
    ffmpeg_path: str | None = None,
    ffprobe_fn: Callable[[str], dict[str, Any]] | None = None,
) -> Path:
    """Stream RGB24 uint8 frame chunks (and optional Halo audio) directly to an MP4."""
    default_ffprobe, get_ffmpeg_path = _resolve_video_helpers()
    probe = ffprobe_fn or default_ffprobe

    ffmpeg = ffmpeg_path or get_ffmpeg_path("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Joint decode requires FFmpeg to encode the decoded group MP4")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=".joint-encode-", dir=destination.parent))
    staged_mp4 = temp_dir / f"{destination.name}.tmp.mp4"
    staged_wav = temp_dir / "audio.wav"
    process: subprocess.Popen[bytes] | None = None
    try:
        has_audio = False
        if audio_chunks is not None:
            has_audio = _write_cropped_audio_wav(
                audio_chunks,
                crop_start_sample=audio_crop_start_sample,
                crop_end_sample=audio_crop_end_sample,
                sample_rate=sample_rate,
                destination=staged_wav,
            )

        written_frames = 0
        width: int | None = None
        height: int | None = None

        for raw_chunk in video_chunks:
            chunk = (
                raw_chunk
                if isinstance(raw_chunk, torch.Tensor)
                and raw_chunk.ndim == 4
                and raw_chunk.dtype == torch.uint8
                and raw_chunk.shape[-1] == 3
                else _normalize_decoded_video_chunk_to_uint8(raw_chunk)
            )
            if chunk.shape[0] == 0:
                continue
            if process is None:
                height = int(chunk.shape[1])
                width = int(chunk.shape[2])
                command = [
                    ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    str(fps),
                    "-i",
                    "pipe:0",
                ]
                if has_audio:
                    command.extend(["-i", str(staged_wav)])
                command.extend(["-map", "0:v:0"])
                if has_audio:
                    command.extend(["-map", "1:a:0"])
                command.extend(
                    [
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "18",
                        "-pix_fmt",
                        "yuv420p",
                    ]
                )
                if has_audio:
                    command.extend(["-c:a", "aac", "-b:a", "192k", "-ar", str(sample_rate)])
                command.extend(["-movflags", "+faststart", str(staged_mp4)])
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            elif int(chunk.shape[1]) != height or int(chunk.shape[2]) != width:
                raise ValueError(
                    f"Inconsistent video chunk resolution: expected {width}x{height}, "
                    f"got {chunk.shape[2]}x{chunk.shape[1]}"
                )

            assert process.stdin is not None
            process.stdin.write(chunk.contiguous().numpy().tobytes())
            written_frames += int(chunk.shape[0])

        if process is None:
            raise RuntimeError("Joint decode produced zero video frames")
        assert process.stdin is not None
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        returncode = process.wait(timeout=600)
        if returncode != 0:
            raise RuntimeError(
                "FFmpeg failed encoding joint-decoded group: "
                + stderr.decode(errors="replace")[-800:]
            )
        if written_frames != expected_frames:
            raise RuntimeError(
                f"Joint decode produced {written_frames} frames, expected {expected_frames}"
            )
        probed = probe(str(staged_mp4))
        if probed.get("has_video") is not True or probed.get("frame_count") != expected_frames:
            raise RuntimeError(
                f"Encoded joint MP4 failed verification: probed={probed}, expected={expected_frames}"
            )
        staged_mp4.replace(destination)
        return destination
    except Exception:
        if process is not None and process.poll() is None:
            try:
                process.kill()
                process.wait(timeout=5)
            except OSError:
                pass
        raise
    finally:
        for path in (staged_mp4, staged_wav):
            path.unlink(missing_ok=True)
        try:
            temp_dir.rmdir()
        except OSError:
            pass


def joint_cache_dir(project_dir: Path) -> Path:
    return project_dir / JOINT_DECODE_CACHE_DIRNAME


def joint_cache_paths(project_dir: Path, cache_key: str) -> tuple[Path, Path]:
    cache_root = joint_cache_dir(project_dir)
    return cache_root / f"{cache_key}.mp4", cache_root / f"{cache_key}.json"


def _signature_pointer_path(project_dir: Path, content_key: str, upstream_signature: str) -> Path:
    digest = hashlib.sha256(f"{content_key}:{upstream_signature}".encode("utf-8")).hexdigest()
    return joint_cache_dir(project_dir) / f"sig_{digest}.json"


def _verify_cached_group_files(
    project_dir: Path,
    group: JointDecodeGroup,
    candidate_cache_key: str,
    *,
    expected_video_vae_id: str = "",
    expected_audio_vae_id: str = "",
    expected_upstream_signature: str = "",
) -> Path | None:
    if len(candidate_cache_key) != 64 or any(letter not in "0123456789abcdef" for letter in candidate_cache_key):
        return None
    mp4_path, meta_path = joint_cache_paths(project_dir, candidate_cache_key)
    if not mp4_path.is_file() or not meta_path.is_file():
        return None
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(metadata, dict):
        return None
    if metadata.get("cache_key") != candidate_cache_key:
        return None
    if group.content_key and metadata.get("content_key") != group.content_key:
        return None
    if metadata.get("impl_version") != JOINT_DECODE_IMPL_VERSION:
        return None
    if metadata.get("frame_count") != group.total_frames:
        return None
    if metadata.get("render_latent_hashes") != group.render_latent_hashes:
        return None
    if expected_video_vae_id and metadata.get("video_vae_id") != expected_video_vae_id:
        return None
    if (
        group.needs_audio_vae
        and expected_audio_vae_id
        and metadata.get("audio_vae_id") != expected_audio_vae_id
    ):
        return None
    if (
        expected_upstream_signature
        and expected_upstream_signature not in (
            metadata.get("upstream_loader_signature"),
            *(metadata.get("upstream_loader_signatures") or ()),
        )
    ):
        return None
    try:
        if not metadata.get("mp4_size") or mp4_path.stat().st_size != metadata.get("mp4_size") or not metadata.get("mp4_sha256"):
            return None
        if _cached_media_digest(mp4_path) != metadata["mp4_sha256"]:
            return None
    except OSError:
        return None
    return mp4_path


def _cached_media_digest(path: Path) -> str:
    if __package__ == "modules.motion_context":
        from utils.h3_project import h3_artifact_file_sha256
    else:
        from ...utils.h3_project import h3_artifact_file_sha256
    return h3_artifact_file_sha256(path)


def lookup_joint_group_cache(
    project_dir: Path,
    group: JointDecodeGroup,
    *,
    expected_video_vae_id: str = "",
    expected_audio_vae_id: str = "",
    expected_upstream_signature: str = "",
) -> Path | None:
    """Return a verified cached group MP4 path, or ``None`` on miss/invalid entry."""
    if not group.cache_key or group.mode == "passthrough_video":
        return None

    # When an upstream loader signature is provided (e.g. during lazy check before
    # model_loader runs), resolve the exact cache_key recorded for that loader.
    if expected_upstream_signature and group.content_key and not expected_video_vae_id:
        pointer_path = _signature_pointer_path(
            project_dir, group.content_key, expected_upstream_signature
        )
        if pointer_path.is_file():
            try:
                pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
                pointed_key = str(pointer.get("cache_key", "")) if isinstance(pointer, dict) else ""
            except (OSError, json.JSONDecodeError):
                pointed_key = ""
            if pointed_key:
                hit = _verify_cached_group_files(
                    project_dir,
                    group,
                    pointed_key,
                    expected_upstream_signature=expected_upstream_signature,
                )
                if hit is not None:
                    return hit
        return None

    return _verify_cached_group_files(
        project_dir,
        group,
        group.cache_key,
        expected_video_vae_id=expected_video_vae_id,
        expected_audio_vae_id=expected_audio_vae_id,
        expected_upstream_signature=expected_upstream_signature,
    )


def save_joint_group_cache_metadata(
    project_dir: Path,
    group: JointDecodeGroup,
    *,
    video_vae_id: str,
    audio_vae_id: str,
    upstream_loader_signature: str,
    frame_count: int,
) -> Path:
    """Atomically write the verified sidecar JSON (and upstream signature index)."""
    mp4_path, meta_path = joint_cache_paths(project_dir, group.cache_key)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    signatures: list[str] = []
    if meta_path.is_file():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                old_sigs = existing.get("upstream_loader_signatures")
                if isinstance(old_sigs, list):
                    signatures.extend(str(s) for s in old_sigs if s)
                old_sig = existing.get("upstream_loader_signature")
                if isinstance(old_sig, str) and old_sig:
                    signatures.append(old_sig)
        except (OSError, json.JSONDecodeError):
            pass
    if upstream_loader_signature:
        signatures.append(upstream_loader_signature)
    deduped_sigs = list(dict.fromkeys(signatures))
    media_size = mp4_path.stat().st_size
    media_digest = _cached_media_digest(mp4_path)
    payload = {
        "content_key": group.content_key,
        "cache_key": group.cache_key,
        "impl_version": JOINT_DECODE_IMPL_VERSION,
        "group_id": group.group_id,
        "mode": group.mode,
        "frame_count": int(frame_count),
        "mp4_size": media_size,
        "mp4_sha256": media_digest,
        "render_latent_hashes": group.render_latent_hashes,
        "video_vae_id": video_vae_id,
        "audio_vae_id": audio_vae_id if group.needs_audio_vae else "",
        "upstream_loader_signature": upstream_loader_signature,
        "upstream_loader_signatures": deduped_sigs,
        "needs_audio_vae": group.needs_audio_vae,
        "break_reasons": list(group.break_reasons),
        "updated_at": time.time(),
    }
    tmp_path = meta_path.with_name(f".{meta_path.name}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(meta_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise
    if upstream_loader_signature and group.content_key:
        pointer_path = _signature_pointer_path(
            project_dir, group.content_key, upstream_loader_signature
        )
        pointer_tmp = pointer_path.with_name(f".{pointer_path.name}.tmp")
        try:
            pointer_tmp.write_text(
                json.dumps({"cache_key": group.cache_key, "content_key": group.content_key}),
                encoding="utf-8",
            )
            pointer_tmp.replace(pointer_path)
        except OSError:
            pointer_tmp.unlink(missing_ok=True)
            raise
    return meta_path


def write_joint_decode_report(
    project_dir: Path,
    plan: JointDecodePlan,
    *,
    group_results: list[dict[str, Any]],
) -> Path:
    """Persist the latest joint-decode plan and execution report for diagnostics."""
    report_path = joint_cache_dir(project_dir) / JOINT_DECODE_REPORT_FILENAME
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = report_path.with_name(f".{report_path.name}.tmp")
    payload = plan.to_report(group_results=group_results)
    payload["updated_at"] = time.time()
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(report_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise
    return report_path
