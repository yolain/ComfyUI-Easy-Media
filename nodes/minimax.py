from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

import folder_paths
import nodes as comfy_nodes
import torch
import torch.nn.functional as F
from comfy_api.latest import io
from comfy_execution.graph_utils import GraphBuilder

from ..modules.motion_context.core import (
    REENCODED_ANCHOR_FRAMES,
    apply_hires_anchor_continuity,
    apply_hires_continuity,
    apply_masked_motion_context,
    apply_motion_context,
    apply_reencoded_anchor_motion_context,
    build_hard_motion_context,
    capture_geiru_audio,
    extract_direct_context_latent,
    trim_motion_context_latent,
)
from ..modules.motion_context.drift_control_av import apply_context_swap_drift_control
from ..modules.motion_context.planner import realized_context_span_metadata
from ..utils import log_node_info, log_stage_time, synchronize_execution_device
from ..utils.h3_tela import tela_versions
from ..utils.h3_codecopsd import CodecReferences, codec_reader
from ..utils.h3_vlm import ReferenceRun
from ..utils.h3_ref2va import CODEC_NODE_ID, REFERENCE_BRIDGE_NODE_ID, Ref2VAOptions, ref2va_input
from ..utils.h3_project import (
    choose_h3_generation,
    compact_h3_task_segments,
    H3_CONTEXT_OVERLAP_OPTIONS,
    h3_context_latent_filename,
    h3_artifact_file_sha256,
    h3_latent_stream_summary,
    h3_render_context_source,
    h3_vae_fingerprint,
    load_h3_latent,
    matching_h3_parent_render_hash,
    parse_tracks_info,
    publish_h3_project_artifacts,
    safe_h3_project_name,
    save_h3_latent,
    save_h3_audio,
)
from ..utils.h3_conditioning_cache import (
    format_h3_conditioning_cache_stats,
    get_staged_h3_conditioning_cache,
    h3_conditioning_cache_matches,
    h3_conditioning_cache_path,
    h3_conditioning_input_signature,
    h3_conditioning_entry_signature,
    h3_encoder_signature,
    load_h3_conditioning_cache,
    prepare_h3_conditioning_cache_pool,
    save_h3_conditioning_cache,
    save_project_conditioning,
    stage_h3_conditioning_cache,
    touch_h3_conditioning_cache,
)
from ..utils.minimax import (
    encode_refmod_thumbnail,
    expand_image_inputs,
    flatten_media_inputs,
    h3_phase_aligned_video_suffix,
    remove_output_files_by_prefix,
    save_refmod_thumbnail,
)
from ..utils.project_events import notify_multitrack_project_refresh
from ..utils.prompt_override import build_minimax_prompt_override_json
from ..utils.video import stage_passthrough_video_media

if TYPE_CHECKING:
    from comfy_api.latest import Input


CATEGORY_MINIMAX = "EasyUse/MiniMax"
CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
MAX_PIXELS = 768 * 1344
REF_IMAGE_SHORT_EDGE = 2048
REF_IMAGE_SIZE_TOOLTIP = (
    "Match uses the output pixel count as the limit and preserves aspect ratio. "
    "Max caps the short edge at 2048 px to retain more subject detail. "
    "Both modes downscale as needed, then align width and height to multiples of 32 px. "
    "Reference tokens are used at every sampling step, so larger images can substantially "
    "increase VRAM use and sampling time."
)
FPS = 24
AUDIO_LATENT_FPS = 40
MAX_REF_IMAGES = 9
MAX_REF_VIDEOS = 3
MAX_REF_AUDIOS = 3
TYPE_TRACKS_INFO = io.Custom(io_type="TRACKS_INFO")
TYPE_H3_REF_LIST = io.Custom(io_type="H3_REF_LIST")
TYPE_H3_REF_MODS = io.Custom(io_type="H3_REF_MODS")


class EasyMiniMaxH3MediaToRefs(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy MiniMaxH3MediaToRefs",
            display_name="Media to H3 RefMod Refs",
            category="EasyUse/Minimax/refmod",
            description=(
                "Pack images and videos for the refs_bundle input of Create H3 RefMod. "
                "Images come first. Each video's frames form one reference."
            ),
            is_input_list=True,
            inputs=[
                io.Image.Input("images", optional=True),
                io.Video.Input("videos", optional=True),
            ],
            outputs=[TYPE_H3_REF_LIST.Output("refs")],
        )

    @classmethod
    def execute(
        cls,
        images: list[torch.Tensor] | None = None,
        videos: list[Input.Video] | None = None,
    ) -> io.NodeOutput:
        refs = expand_image_inputs(images)
        for index, video in enumerate(flatten_media_inputs(videos), start=1):
            try:
                frames = video.get_components().images
            except Exception as error:
                raise RuntimeError(
                    f"Unable to read frames from reference video {index}."
                ) from error
            refs.append(frames)
        return io.NodeOutput(refs)


class EasyMiniMaxSaveH3RefMods(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy MiniMaxSaveH3RefMods",
            display_name="Save H3 RefMods",
            category="EasyUse/Minimax/refmod",
            description=(
                "Save standalone H3 RefMods with an optional preview, or connect only a "
                "thumbnail to update an existing RefMod."
            ),
            is_output_node=True,
            is_input_list=True,
            inputs=[
                TYPE_H3_REF_MODS.Input("mods", optional=True),
                io.String.Input(
                    "filename_prefix",
                    default="",
                    tooltip="Export prefix when mods is connected, or the existing RefMod filename.",
                ),
                io.String.Input("subfolder", default=""),
                io.Image.Input(
                    "thumbnail",
                    optional=True,
                    tooltip="One image used as the model preview for each distinct RefMod.",
                ),
            ],
            outputs=[
                TYPE_H3_REF_MODS.Output("mods"),
                io.String.Output("saved_paths"),
            ],
        )

    @classmethod
    def execute(
        cls,
        mods: list[list[tuple[Any, float]]] | list[tuple[Any, float]] | None = None,
        filename_prefix: list[str] | str = "",
        subfolder: list[str] | str = "",
        thumbnail: list[torch.Tensor] | torch.Tensor | None = None,
    ) -> io.NodeOutput:
        images = flatten_media_inputs(thumbnail)
        if len(images) > 1:
            raise ValueError("The RefMod thumbnail input must contain one nonempty IMAGE.")
        png = encode_refmod_thumbnail(images[0]) if images else None
        if any(isinstance(value, list) and len(value) > 1 for value in (filename_prefix, subfolder)):
            raise ValueError("Use a single filename_prefix and subfolder for each RefMod save.")
        prefix = _first_input(filename_prefix, "")
        directory = _first_input(subfolder, "")
        saver = comfy_nodes.NODE_CLASS_MAPPINGS.get("MiniMaxH3RefModSave")
        if saver is None:
            raise RuntimeError("Install ComfyUI-MiniMaxH3Mod to use Save H3 RefMods with Thumbnail.")
        if mods is None:
            if png is None:
                raise ValueError("Connect a thumbnail image when mods is not connected.")
            name = prefix.strip().removesuffix(".safetensors")
            if not name:
                raise ValueError("Enter the existing RefMod filename in filename_prefix.")
            relative_name = "/".join(part for part in (directory.strip(), name) if part)
            mod_path = import_module(saver.__module__)._find_mod_path(relative_name)
            path = save_refmod_thumbnail(f"{mod_path}.safetensors", png)
            return io.NodeOutput([], path, ui={"text": [path]})

        saved = saver().save(flatten_media_inputs(mods), filename_prefix=prefix, subfolder=directory)
        if png is not None:
            for path in saved["ui"]["text"]:
                save_refmod_thumbnail(path, png)
        return io.NodeOutput(*saved["result"], ui=saved["ui"])


class EasyMinimaxPromptOverride(io.ComfyNode):
    """Assemble MiniMax H3 per-segment prompt override JSON."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy minimaxPromptOverride",
            display_name="MiniMax Prompt Override",
            category=CATEGORY_MINIMAX,
            description=(
                "Assemble per-segment MiniMax H3 prompts, durations, generation "
                "types, continuity modes, and track locks into a prompt_override "
                "JSON string."
            ),
            inputs=[
                io.String.Input(
                    "system_prompt",
                    optional=True,
                    force_input=True,
                    multiline=True,
                    tooltip=(
                        "Optional system prompt. When non-empty, this value is "
                        "written into every task segment's system_prompt in the "
                        "resulting TRACKS_INFO."
                    ),
                ),
                io.Autogrow.Input(
                    "prompts",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.String.Input(
                            "prompt",
                            multiline=True,
                            dynamic_prompts=True,
                        ),
                        prefix="prompt_",
                        min=1,
                        max=100,
                    ),
                    tooltip=(
                        "One prompt per MiniMax H3 clip. Use @imageN/@audioN/@videoN "
                        "or <Picture N>/<Audio N>/<Video N> to reference media slots."
                    ),
                ),
                io.String.Input(
                    "duration",
                    default="10",
                    tooltip=(
                        "Seconds per clip. A single value like 10 applies to every "
                        "clip; comma-separated values like 10,5,10 assign seconds "
                        "in order, and missing values reuse the last value. Each "
                        "value must be between 2 and 15 seconds."
                    ),
                ),
                io.String.Input(
                    "generation_type",
                    default="r2v",
                    tooltip=(
                        "Generation type per clip. Supported values are r2v, i2v, "
                        "and l2v; a single value applies to every clip, while "
                        "comma-separated values like r2v,i2v,r2v assign types in "
                        "order and reuse the last value when fewer are provided."
                    ),
                ),
                io.String.Input(
                    "continuity_mode",
                    default="shot",
                    tooltip=(
                        "Continuity mode per clip. Supported values are shot, "
                        "context, and context_drift (legacy context_swap); a single value "
                        "applies to every "
                        "clip, while comma-separated values like shot,context,context "
                        "assign modes in order and reuse the last value when fewer "
                        "are provided."
                    ),
                ),
                io.Int.Input(
                    "video_track_lock",
                    default=0,
                    min=0,
                    max=3,
                    step=1,
                    tooltip=(
                        "1-based index of the video track to lock; 0 disables "
                        "video track locking."
                    ),
                ),
                io.Int.Input(
                    "audio_track_lock",
                    default=0,
                    min=0,
                    max=3,
                    step=1,
                    tooltip=(
                        "1-based index of the audio track to lock; 0 disables "
                        "audio track locking."
                    ),
                ),
            ],
            outputs=[io.AnyType.Output("prompt_override")],
        )

    @classmethod
    def execute(
        cls,
        prompts: io.Autogrow.Type,
        duration: str = "10",
        generation_type: str = "r2v",
        continuity_mode: str = "shot",
        system_prompt: str | None = None,
        video_track_lock: int = 0,
        audio_track_lock: int = 0,
    ) -> io.NodeOutput:
        prompt_values = [
            value
            for _key, value in sorted(
                prompts.items(),
                key=lambda item: _minimax_prompt_slot_index(item[0]),
            )
            if value is not None
        ]
        payload = build_minimax_prompt_override_json(
            prompt_values,
            str(duration),
            str(generation_type),
            str(continuity_mode),
            system_prompt or "",
            int(video_track_lock or 0),
            int(audio_track_lock or 0),
        )
        return io.NodeOutput(payload)


def _minimax_prompt_slot_index(name: str) -> int:
    try:
        return int(str(name).rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 0


def _h3_project_source_path(video_path: str, output_dir: Path) -> Path:
    raw_path = Path(video_path)
    if raw_path.is_absolute():
        source = raw_path.resolve()
    else:
        parts = raw_path.parts[1:] if raw_path.parts[:1] == ("output",) else raw_path.parts
        source = output_dir.joinpath(*parts).resolve()
    try:
        source.relative_to(output_dir.resolve())
    except ValueError as error:
        raise ValueError("Saved H3 video path escaped the ComfyUI output directory") from error
    return source


def _align_frame_count(frame_count: int) -> int:
    while frame_count % 17 != 5:
        frame_count += 1
    return frame_count


def _video_latent_length(frame_count: int) -> int:
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def _temporal_shape(length: int) -> tuple[int, int, int]:
    frame_count = _align_frame_count(max(5, length))
    duration = frame_count / FPS
    return (
        frame_count,
        _video_latent_length(frame_count),
        round(duration * AUDIO_LATENT_FPS),
    )


def _empty_av_latent(
    width: int, height: int, length: int
) -> tuple[dict[str, Any], int]:
    try:
        import comfy.model_management
        import comfy.nested_tensor
    except ImportError as error:
        raise RuntimeError(
            "MiniMax H3 requires a ComfyUI version with nested AV latent support"
        ) from error

    frame_count, latent_length, audio_length = _temporal_shape(length)
    device = comfy.model_management.intermediate_device()
    video = torch.zeros(
        [1, 24, latent_length, height // 16, width // 16],
        device=device,
    )
    audio = torch.zeros([1, 32, 2, audio_length], device=device)
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}, frame_count


def _resize(image: torch.Tensor, width: int, height: int, crop: str) -> torch.Tensor:
    try:
        import comfy.utils
    except ImportError as error:
        raise RuntimeError(
            "MiniMax H3 requires ComfyUI image resize utilities"
        ) from error

    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, width, height, "lanczos", crop)
    return samples.movedim(1, -1)


def _adapt_canvas(width: int, height: int) -> tuple[int, int]:
    ratio = width / height
    if ratio >= 1.0:
        nominal_width, nominal_height = BASE_SHORT_EDGE * ratio, BASE_SHORT_EDGE
    else:
        nominal_width, nominal_height = BASE_SHORT_EDGE, BASE_SHORT_EDGE / ratio
    if nominal_width * nominal_height > MAX_PIXELS:
        scale = math.sqrt(MAX_PIXELS / (nominal_width * nominal_height))
        nominal_width *= scale
        nominal_height *= scale
    return (
        max(CANVAS_MULTIPLE, round(nominal_width / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
        max(CANVAS_MULTIPLE, round(nominal_height / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
    )


def _align_reference_video_frames(
    frames: torch.Tensor,
    frame_count: int,
) -> torch.Tensor:
    """Preserve the clip tail while aligning its frame count to H3's grid."""
    frames = frames[:frame_count]
    available_frames = frames.shape[0]
    if available_frames < 5:
        return frames
    aligned_frames = min(frame_count, _align_frame_count(available_frames))
    if aligned_frames == available_frames:
        return frames
    padding = frames[-1:].expand(aligned_frames - available_frames, *frames.shape[1:])
    return torch.cat((frames, padding), dim=0)


def _fit_reference_video_frames(
    frames: torch.Tensor,
    target_frame_count: int,
) -> torch.Tensor:
    """Spread a locked driving video uniformly across its generated timeline."""
    source_frame_count = int(frames.shape[0])
    if source_frame_count <= 0 or source_frame_count == target_frame_count:
        return frames
    if target_frame_count <= 0:
        raise ValueError("target_frame_count must be greater than zero")
    positions = torch.linspace(
        0,
        source_frame_count - 1,
        target_frame_count,
        device=frames.device,
    )
    indices = positions.round().to(dtype=torch.long)
    return frames.index_select(0, indices).contiguous()


def _prepare_reference_image(
    image: torch.Tensor, width: int, height: int, ref_image_size: str,
) -> torch.Tensor:
    image_height, image_width = image.shape[1], image.shape[2]
    if ref_image_size == "match":
        scale = min(
            1.0,
            math.sqrt((width * height) / (image_width * image_height)),
        )
    elif ref_image_size == "max":
        scale = min(
            1.0,
            REF_IMAGE_SHORT_EDGE / min(image_width, image_height),
        )
    else:
        raise ValueError("ref_image_size must be either 'match' or 'max'")
    resized_width = max(
        CANVAS_MULTIPLE,
        round(image_width * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE,
    )
    resized_height = max(
        CANVAS_MULTIPLE,
        round(image_height * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE,
    )
    return _resize(image[:1], resized_width, resized_height, "disabled")


def _prepare_reference_video_frames(
    frames: torch.Tensor,
    frame_count: int,
    *,
    sampled: bool = False,
    resize: bool = True,
) -> torch.Tensor:
    """Resize once, then preserve the clip tail while aligning to H3's grid."""
    resized = frames
    if resize:
        video_height, video_width = frames.shape[1], frames.shape[2]
        canvas_width, canvas_height = _adapt_canvas(video_width, video_height)
        if video_width * video_height < canvas_width * canvas_height:
            canvas_width = max(
                CANVAS_MULTIPLE,
                round(video_width / CANVAS_MULTIPLE) * CANVAS_MULTIPLE,
            )
            canvas_height = max(
                CANVAS_MULTIPLE,
                round(video_height / CANVAS_MULTIPLE) * CANVAS_MULTIPLE,
            )
        resized = _resize(frames if sampled else frames[:frame_count], canvas_width, canvas_height, "disabled")
    if sampled:
        # This padding belongs to the H3 VAE grid. The input and tokenizer use
        # the original sample count and reference clock.
        padding = _align_frame_count(max(5, resized.shape[0])) - resized.shape[0]
        return torch.cat((resized, resized[-1:].expand(padding, *resized.shape[1:])), dim=0)
    return _align_reference_video_frames(resized, frame_count)


def _set_conditioning_values(
    conditioning: Any,
    values: dict[str, Any],
) -> Any:
    try:
        import node_helpers
    except ImportError as error:
        raise RuntimeError(
            "MiniMax H3 requires ComfyUI conditioning helpers"
        ) from error
    return node_helpers.conditioning_set_values(conditioning, values)


def _first_input(value: Any, default: Any = None) -> Any:
    while isinstance(value, list):
        if not value:
            return default
        value = value[0]
    return default if value is None else value


def _audio_inputs(value: Any) -> list[dict[str, Any]]:
    audios: list[dict[str, Any]] = []
    for audio in flatten_media_inputs(value):
        if (
            not isinstance(audio, dict)
            or "waveform" not in audio
            or "sample_rate" not in audio
        ):
            raise TypeError("audios must contain AUDIO values")
        audios.append(audio)
    return audios


def _encode_ref_audio(
    audio_vae: Any, audio: dict[str, Any]
) -> tuple[torch.Tensor, int]:
    waveform = audio["waveform"]
    sample_rate = audio["sample_rate"]
    vae_sample_rate = getattr(audio_vae, "audio_sample_rate", 32000)
    if sample_rate != vae_sample_rate:
        try:
            import torchaudio
        except ImportError as error:
            raise RuntimeError(
                "torchaudio is required to resample MiniMax H3 reference audio"
            ) from error
        waveform = torchaudio.functional.resample(
            waveform,
            sample_rate,
            vae_sample_rate,
        )
    latent = audio_vae.encode(waveform[:1].movedim(1, -1))
    return latent, latent.shape[-1]


class MiniMaxH3ImageToVideoFallback(io.ComfyNode):
    """Compatibility copy used when ComfyUI does not ship the native H3 node."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3ImageToVideo",
            display_name="MiniMax H3 Image to Video",
            category="model/conditioning/minimax",
            description=(
                "Create MiniMax H3 text-to-video or first/last-frame "
                "conditioning with a joint audio-video latent."
            ),
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input(
                    "width",
                    default=1344,
                    min=32,
                    max=comfy_nodes.MAX_RESOLUTION,
                    step=32,
                ),
                io.Int.Input(
                    "height",
                    default=768,
                    min=32,
                    max=comfy_nodes.MAX_RESOLUTION,
                    step=32,
                ),
                io.Int.Input("length", default=124, min=5, max=3600, step=17),
                io.Image.Input("first_frame", optional=True),
                io.Image.Input("last_frame", optional=True),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip: Any,
        vae: Any,
        prompt: str,
        width: int,
        height: int,
        length: int,
        first_frame: torch.Tensor | None = None,
        last_frame: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        latent, frame_count = _empty_av_latent(width, height, length)
        token_images: list[torch.Tensor] = []
        keyframes: list[dict[str, Any]] = []
        if first_frame is not None:
            image = _resize(first_frame[:1], width, height, "disabled")
            token_images.append(image)
            keyframes.append({"resolved_frame_index": 0, "image": image})
        if last_frame is not None:
            image = _resize(last_frame[:1], width, height, "center")
            token_images.append(image)
            keyframes.append({"resolved_frame_index": frame_count - 1, "image": image})

        tokens = clip.tokenize(prompt, images=token_images)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        for keyframe in keyframes:
            keyframe["latent"] = vae.encode(keyframe.pop("image"))
        if keyframes:
            conditioning = _set_conditioning_values(
                conditioning,
                {
                    "minimax_keyframes": keyframes,
                    "minimax_frame_count": frame_count,
                },
            )
        return io.NodeOutput(conditioning, latent)


class MiniMaxH3ReferenceToVideoFallback(io.ComfyNode):
    """Compatibility copy used when ComfyUI does not ship the native H3 node."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3ReferenceToVideo",
            display_name="MiniMax H3 Reference to Video",
            category="model/conditioning/minimax",
            description=(
                "Create MiniMax H3 reference conditioning from images, videos, "
                "and audio using <Picture i>, <Video i>, and <Audio i> tags."
            ),
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae"),
                io.Vae.Input("audio_vae"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input(
                    "width",
                    default=1344,
                    min=32,
                    max=comfy_nodes.MAX_RESOLUTION,
                    step=32,
                ),
                io.Int.Input(
                    "height",
                    default=768,
                    min=32,
                    max=comfy_nodes.MAX_RESOLUTION,
                    step=32,
                ),
                io.Int.Input("length", default=124, min=5, max=3600, step=17),
                io.Combo.Input(
                    "ref_image_size",
                    options=["match", "max"],
                    default="match",
                    tooltip=REF_IMAGE_SIZE_TOOLTIP,
                ),
                io.Autogrow.Input(
                    "ref_images",
                    optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_image"),
                        prefix="ref_image_",
                        min=0,
                        max=MAX_REF_IMAGES,
                    ),
                ),
                io.Autogrow.Input(
                    "ref_videos",
                    optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_video"),
                        prefix="ref_video_",
                        min=0,
                        max=MAX_REF_VIDEOS,
                    ),
                ),
                io.Autogrow.Input(
                    "ref_video_audios",
                    optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Audio.Input("ref_video_audio"),
                        prefix="ref_video_audio_",
                        min=0,
                        max=MAX_REF_VIDEOS,
                    ),
                ),
                io.Autogrow.Input(
                    "ref_audios",
                    optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Audio.Input("ref_audio"),
                        prefix="ref_audio_",
                        min=0,
                        max=MAX_REF_AUDIOS,
                    ),
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip: Any,
        vae: Any,
        audio_vae: Any,
        prompt: str,
        width: int,
        height: int,
        length: int,
        ref_image_size: str = "match",
        ref_images: dict[str, torch.Tensor] | None = None,
        ref_videos: dict[str, torch.Tensor] | None = None,
        ref_video_audios: dict[str, dict[str, Any] | None] | None = None,
        ref_audios: dict[str, dict[str, Any]] | None = None,
        reference_fps: dict[str, float] | None = None,
    ) -> io.NodeOutput:
        return _encode_h3_references(
            clip=clip, vae=vae, audio_vae=audio_vae, prompt=prompt,
            width=width, height=height, length=length, ref_image_size=ref_image_size,
            ref_images=ref_images, ref_videos=ref_videos, ref_video_audios=ref_video_audios,
            ref_audios=ref_audios, reference_fps=reference_fps,
        )


def _encode_h3_references(
    *,
    clip: Any,
    vae: Any,
    audio_vae: Any,
    prompt: str,
    width: int,
    height: int,
    length: int,
    ref_image_size: str = "match",
    ref_images: dict[str, torch.Tensor] | None = None,
    ref_videos: dict[str, torch.Tensor] | None = None,
    ref_video_audios: dict[str, dict[str, Any] | None] | None = None,
    ref_audios: dict[str, dict[str, Any]] | None = None,
    reference_fps: dict[str, float] | None = None,
    codec: CodecReferences | None = None,
) -> io.NodeOutput:
    latent, frame_count = _empty_av_latent(width, height, length)
    reference_items: list[dict[str, Any]] = []
    reference_blocks: list[dict[str, Any]] = []

    for image in (ref_images or {}).values():
        if image is None:
            continue
        resized = (
            codec.prepare(image[:1]) if codec is not None
            else _prepare_reference_image(image, width, height, ref_image_size)
        )
        resized_height, resized_width = resized.shape[1:3]
        reference_items.append({"type": "image", "data": resized})
        reference_blocks.append(
            {
                "kind": "image",
                "latent_h": resized_height // 16,
                "latent_w": resized_width // 16,
                "latent": vae.encode(resized),
            }
        )

    video_audios = ref_video_audios or {}
    for name, frames in (ref_videos or {}).items():
        if frames is None:
            continue
        soundtrack = video_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
        cadence = (reference_fps or {}).get(name)
        sample_count = frames.shape[0]
        frames = _prepare_reference_video_frames(
            frames, frame_count, sampled=cadence is not None, resize=codec is None,
        )
        if frames.shape[0] < 5:
            raise ValueError(
                "MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)"
            )
        if cadence is None:
            sample_indexes = list(range(0, frames.shape[0], FPS // 2))
            timestamps = [index / 2.0 for index in range(len(sample_indexes))]
        else:
            sample_indexes = (
                list(range(sample_count)) if cadence <= 2 else
                [int(index * cadence / 2) for index in range(math.ceil(sample_count * 2 / cadence))]
            )
            timestamps = [index / cadence for index in sample_indexes]
        if codec is not None:
            frames = codec.prepare(frames, sample_indexes)
        canvas_height, canvas_width = frames.shape[1:3]
        video_latent = vae.encode(frames)
        audio_latent = None
        reference_audio_length = 0
        if soundtrack is not None:
            if audio_vae is None and not reference_fps and codec is None:
                raise ValueError(
                    "audio_vae is required when reference audio is provided"
                )
            if audio_vae is not None:
                audio_latent, reference_audio_length = _encode_ref_audio(audio_vae, soundtrack)
            reference_items.append({"type": "audio"})

        reference_items.append(
            {
                "type": "video",
                "data": frames[sample_indexes],
                "timestamps": timestamps,
            }
        )
        reference_blocks.append(
            {
                "kind": "video_audio" if reference_audio_length else "video",
                "latent_t": video_latent.shape[2],
                "latent_h": canvas_height // 16,
                "latent_w": canvas_width // 16,
                "ref_audio_t": reference_audio_length,
                "latent": video_latent,
                "audio_latent": audio_latent,
            }
        )

    for audio in (ref_audios or {}).values():
        if audio is None:
            continue
        if audio_vae is None:
            raise ValueError(
                "audio_vae is required when reference audio is provided"
            )
        audio_latent, reference_audio_length = _encode_ref_audio(audio_vae, audio)
        reference_items.append({"type": "audio"})
        reference_blocks.append(
            {
                "kind": "audio",
                "ref_audio_t": reference_audio_length,
                "audio_latent": audio_latent,
            }
        )

    tokens = clip.tokenize(prompt, minimax_ref_items=reference_items)
    metadata: dict[str, Any] = {"minimax_refs": reference_blocks}
    if codec is not None:
        conditioning, metadata["codecopsd"] = codec.encode(clip, tokens, reference_blocks)
    else:
        conditioning = clip.encode_from_tokens_scheduled(tokens)
    if reference_blocks:
        conditioning = _set_conditioning_values(conditioning, metadata)
    return io.NodeOutput(conditioning, latent)


def _reference_schema(node_id: str, display_name: str) -> io.Schema:
    """Use fixed ports for both internal nodes so expanded graphs need no Autogrow."""
    sizing = []
    if node_id == REFERENCE_BRIDGE_NODE_ID:
        sizing.append(io.Combo.Input("ref_image_size", options=["match", "max"], default="match"))
    return io.Schema(
        node_id=node_id,
        display_name=display_name,
        category=CATEGORY_MINIMAX,
        is_dev_only=True,
        inputs=[
            io.Clip.Input("clip"),
            io.Vae.Input("vae"),
            io.Vae.Input("audio_vae", optional=True),
            io.String.Input("prompt", multiline=True, dynamic_prompts=True),
            io.Int.Input(
                "width",
                default=1344,
                min=32,
                max=comfy_nodes.MAX_RESOLUTION,
                step=32,
            ),
            io.Int.Input(
                "height",
                default=768,
                min=32,
                max=comfy_nodes.MAX_RESOLUTION,
                step=32,
            ),
            io.Int.Input("length", default=124, min=5, max=3600, step=17),
            io.Int.Input(
                "locked_video_timing_frames",
                default=0,
                min=0,
                max=3600,
                optional=True,
                advanced=True,
            ),
            *sizing,
            io.Boolean.Input("vlm_bf16", default=False, optional=True),
            io.Boolean.Input("disable_ref_cache", default=False, optional=True),
            *[
                io.Image.Input(f"ref_image_{index}", optional=True)
                for index in range(MAX_REF_IMAGES)
            ],
            *[
                io.Image.Input(f"ref_video_{index}", optional=True)
                for index in range(MAX_REF_VIDEOS)
            ],
            *[
                io.Float.Input(f"ref_video_fps_{index}", optional=True, default=0.0, min=0.0)
                for index in range(MAX_REF_VIDEOS)
            ],
            *[
                io.Audio.Input(f"ref_video_audio_{index}", optional=True)
                for index in range(MAX_REF_VIDEOS)
            ],
            *[
                io.Audio.Input(f"ref_audio_{index}", optional=True)
                for index in range(MAX_REF_AUDIOS)
            ],
        ],
        outputs=[
            io.Conditioning.Output("positive"),
            io.Latent.Output("latent"),
        ],
    )


def _group_reference_inputs(
    reference_inputs: dict[str, Any], length: int, locked_video_timing_frames: int,
) -> dict[str, dict[str, Any]]:
    grouped_inputs: dict[str, dict[str, Any]] = {
        "ref_images": {},
        "ref_videos": {},
        "ref_video_audios": {},
        "ref_audios": {},
    }
    prefixes = (
        ("ref_image_", "ref_images"),
        ("ref_video_audio_", "ref_video_audios"),
        ("ref_video_", "ref_videos"),
        ("ref_audio_", "ref_audios"),
    )
    reference_fps: dict[str, float] = {}
    for name, value in reference_inputs.items():
        if value is None:
            continue
        if name.startswith("ref_video_fps_"):
            if value > 0:
                reference_fps[name.replace("ref_video_fps_", "ref_video_", 1)] = float(value)
            continue
        destination = next(
            (group for prefix, group in prefixes if name.startswith(prefix)),
            None,
        )
        if destination is None:
            raise TypeError(f"Unexpected MiniMax H3 reference input: {name}")
        grouped_inputs[destination][name] = value

    target_frame_count = _align_frame_count(max(5, int(length)))
    locked_timing_frames = int(locked_video_timing_frames)
    grouped_inputs["ref_videos"] = {
        name: (
            frames if name in reference_fps
            else _fit_reference_video_frames(frames, locked_timing_frames)
            if locked_timing_frames > 0
            else _align_reference_video_frames(frames, target_frame_count)
        )
        for name, frames in grouped_inputs["ref_videos"].items()
    }

    if reference_fps:
        grouped_inputs["reference_fps"] = reference_fps
    return grouped_inputs


class EasyMiniMaxH3ReferenceToVideoBridge(io.ComfyNode):
    """Call native H3 reference conditioning with grouped inputs."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return _reference_schema(REFERENCE_BRIDGE_NODE_ID, "Easy MiniMax H3 Reference Bridge")

    @classmethod
    def fingerprint_inputs(cls, disable_ref_cache: bool = False, **kwargs: Any) -> bool | float:
        return float("nan") if disable_ref_cache else False

    @classmethod
    def execute(
        cls,
        clip: Any,
        vae: Any,
        prompt: str,
        width: int,
        height: int,
        length: int,
        audio_vae: Any | None = None,
        ref_image_size: str = "match",
        locked_video_timing_frames: int = 0,
        vlm_bf16: bool = False,
        disable_ref_cache: bool = False,
        **reference_inputs: Any,
    ) -> io.NodeOutput:
        run = ReferenceRun(vlm_bf16, disable_ref_cache)
        grouped = _group_reference_inputs(reference_inputs, length, locked_video_timing_frames)
        nodes = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {})
        target = nodes.get("MiniMaxH3ReferenceToVideo", MiniMaxH3ReferenceToVideoFallback)
        if "reference_fps" in grouped:
            # The native IMAGE-only node interprets all references at 24 FPS.
            target = MiniMaxH3ReferenceToVideoFallback
        output = target.execute(
            **run.encoders(clip, vae, audio_vae), prompt=prompt,
            width=width, height=height, length=length, ref_image_size=ref_image_size,
            **grouped,
        )
        run.report()
        return output


class EasyCodecOPSDRef2VAEncode(io.ComfyNode):
    """Encode H3 references with Easy Media's own codec and vision pruning."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return _reference_schema(CODEC_NODE_ID, "Easy CodecOPSD Ref2VA Encode")

    @classmethod
    def fingerprint_inputs(cls, disable_ref_cache: bool = False, **kwargs: Any) -> bool | float:
        return float("nan") if disable_ref_cache else False

    @classmethod
    def execute(
        cls,
        clip: Any,
        vae: Any,
        prompt: str,
        width: int,
        height: int,
        length: int,
        audio_vae: Any | None = None,
        locked_video_timing_frames: int = 0,
        vlm_bf16: bool = False,
        disable_ref_cache: bool = False,
        **reference_inputs: Any,
    ) -> io.NodeOutput:
        reader = codec_reader()
        if reader is None:
            raise RuntimeError("Easy CodecOPSD Ref2VA Encode requires codecopsd-codec")
        run = ReferenceRun(vlm_bf16, disable_ref_cache)
        grouped = _group_reference_inputs(reference_inputs, length, locked_video_timing_frames)
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="h3_codec") as pool:
            codec = CodecReferences(reader, pool, width, height)
            output = _encode_h3_references(
                **run.encoders(clip, vae, audio_vae), prompt=prompt,
                width=width, height=height, length=length,
                codec=codec, **grouped,
            )
        run.report(codec)
        return output


def get_minimax_h3_fallback_nodes() -> list[type[io.ComfyNode]]:
    """Return only the compatibility nodes missing from this ComfyUI build."""
    fallbacks: list[type[io.ComfyNode]] = []
    node_mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {})
    if "MiniMaxH3ImageToVideo" not in node_mappings:
        fallbacks.append(MiniMaxH3ImageToVideoFallback)
    if "MiniMaxH3ReferenceToVideo" not in node_mappings:
        fallbacks.append(MiniMaxH3ReferenceToVideoFallback)
    return fallbacks


# Conditioning logic is based on
# https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context.
class EasyMiniMaxH3MotionContextHard(io.ComfyNode):
    """Apply native H3 context with a hard video boundary anchor."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy MiniMaxH3MotionContextHard",
            display_name="Easy MiniMax H3 Motion Context Hard",
            category=CATEGORY_MINIMAX,
            description=(
                "Use native Motion Context guides and hold the final five "
                "video frames by default. When Joint Decode holds the full "
                "video prefix, keep the audio guides without adding duplicate video guides."
            ),
            inputs=[
                io.Conditioning.Input("conditioning"),
                io.Vae.Input("vae"),
                io.Latent.Input("latent"),
                io.Latent.Input("context_latent"),
                io.Combo.Input(
                    "context_length",
                    options=["22", "5", "39", "56", "73", "90"],
                    default="22",
                    tooltip="Previous-clip video context length in frames.",
                ),
                io.Int.Input(
                    "video_transition_steps",
                    default=4,
                    min=0,
                    max=32,
                    tooltip="Video denoise-release steps inside the copied prefix.",
                ),
                io.Int.Input(
                    "audio_transition_steps",
                    default=4,
                    min=0,
                    max=80,
                    tooltip="Audio denoise-release steps inside the copied prefix.",
                ),
                io.Boolean.Input(
                    "video_anchor_only",
                    default=True,
                    tooltip=(
                        "Use the five-frame video-only anchor. Disable only for "
                        "internal audio-only project compatibility."
                    ),
                ),
                io.Boolean.Input(
                    "masked_hold",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="Experimentally hold the full audio/video prefix in the sampler latent.",
                ),
                io.Boolean.Input(
                    "geiru_drop",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="Use the previous project's saved Geiru audio handoff with masked hold.",
                ),
                io.Boolean.Input(
                    "hold_full_video_prefix", default=False, optional=True, advanced=True,
                    tooltip="Hold the full inherited video prefix for compatible Joint Decode clips. Preserve the audio lock and skip duplicate video guides.",
                ),
            ],
            outputs=[
                io.Conditioning.Output("conditioning"),
                io.Int.Output("trim_frames"),
                io.Latent.Output("latent"),
            ],
        )

    @classmethod
    def execute(
        cls,
        conditioning: Any,
        vae: Any,
        latent: dict[str, Any],
        context_latent: dict[str, Any],
        context_length: str = "22",
        video_transition_steps: int = 4,
        audio_transition_steps: int = 4,
        video_anchor_only: bool = True,
        masked_hold: bool = False,
        geiru_drop: bool = False,
        hold_full_video_prefix: bool = False,
    ) -> io.NodeOutput:
        if masked_hold:
            output, trim_frames, hard_latent = apply_masked_motion_context(
                conditioning=conditioning,
                latent=latent,
                context_latent=context_latent,
                context_length=context_length,
                geiru_drop=geiru_drop,
            )
            return io.NodeOutput(output, trim_frames, hard_latent)
        if video_anchor_only:
            output, trim_frames, hard_latent = (
                apply_reencoded_anchor_motion_context(
                    conditioning=conditioning,
                    vae=vae,
                    latent=latent,
                    context_latent=context_latent,
                    context_length=context_length,
                    anchor_length=str(REENCODED_ANCHOR_FRAMES),
                    **({"hold_full_video_prefix": True} if hold_full_video_prefix else {}),
                )
            )
            return io.NodeOutput(output, trim_frames, hard_latent)
        output, trim_frames = apply_motion_context(
            conditioning=conditioning,
            vae=vae,
            latent=latent,
            context_length=context_length,
            audio_context_length=0,
            context_latent=context_latent,
        )
        output, trim_frames, hard_latent = build_hard_motion_context(
            conditioning=output,
            trim_frames=trim_frames,
            latent=latent,
            context_latent=context_latent,
            video_transition_steps=video_transition_steps,
            audio_transition_steps=audio_transition_steps,
        )
        return io.NodeOutput(output, trim_frames, hard_latent)


class EasyMiniMaxH3ContextSwap(io.ComfyNode):
    """Use pure Drift-Control AV for context_swap without any context noise."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy MiniMaxH3ContextSwap",
            display_name="Easy MiniMax H3 Context Swap Pure Drift-Control AV",
            category=CATEGORY_MINIMAX,
            description=(
                "Internal context_swap continuation: copy the previous sampled "
                "H3 AV latent tail directly into the disposable target prefix, "
                "keep the saved predecessor clean, and release the video prefix "
                "with a sigma-matched dynamic denoise mask. No context noise or "
                "detail-refresh branch is applied."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Latent.Input("latent"),
                io.Latent.Input("context_latent"),
                io.Sigmas.Input("sigmas"),
                io.Combo.Input(
                    "context_length",
                    options=["22", "5", "39", "56", "73", "90"],
                    default="22",
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=io.ControlAfterGenerate.fixed,
                    tooltip=(
                        "Retained only for graph compatibility with older context_swap "
                        "patches. Pure Drift-Control ignores this value."
                    ),
                ),
                io.Boolean.Input(
                    "continue_audio",
                    default=True,
                    tooltip=(
                        "Copy the previous audio-latent tail and use an 8-tick "
                        "half-cosine soft release at the seam."
                    ),
                ),
                io.Boolean.Input(
                    "freeze_audio",
                    default=False,
                    tooltip=(
                        "Keep the current audio latent fully frozen. This is used "
                        "only when explicitly calling the node for hi-res video-prefix "
                        "continuity, but the default project patch uses ordinary hi-res refine."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output("model"),
                io.Latent.Output("latent"),
                io.Int.Output("trim_frames"),
            ],
            is_dev_only=True,
        )

    @classmethod
    def execute(
        cls,
        model: Any,
        latent: dict[str, Any],
        context_latent: dict[str, Any],
        sigmas: Any,
        context_length: str = "22",
        seed: int = 0,
        continue_audio: bool = True,
        freeze_audio: bool = False,
    ) -> io.NodeOutput:
        _ = seed
        patched_model, prepared_latent, trim_frames = (
            apply_context_swap_drift_control(
                model=model,
                target_latent=latent,
                context_latent=context_latent,
                sigmas=sigmas,
                context_length=context_length,
                continue_audio=continue_audio,
                freeze_audio=freeze_audio,
            )
        )
        return io.NodeOutput(patched_model, prepared_latent, trim_frames)


class EasyMiniMaxH3HiResContinuity(io.ComfyNode):
    """Prepare a context-linked high-resolution H3 second-pass latent."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy MiniMaxH3HiResContinuity",
            display_name="Easy MiniMax H3 HiRes Continuity",
            category=CATEGORY_MINIMAX,
            description=(
                "Hard-pin the previous five-frame video boundary in the current "
                "upscaled latent and freeze current audio during pass two."
            ),
            inputs=[
                io.Latent.Input("current_hires_latent"),
                io.Latent.Input("previous_hires_latent"),
                io.Combo.Input(
                    "context_length",
                    options=["22", "5", "39", "56", "73", "90"],
                    default="22",
                ),
                io.Int.Input(
                    "video_transition_steps",
                    default=4,
                    min=0,
                    max=32,
                ),
                io.Boolean.Input("video_anchor_only", default=True),
                io.Vae.Input("vae", optional=True),
            ],
            outputs=[
                io.Latent.Output("latent"),
                io.Int.Output("trim_frames"),
            ],
        )

    @classmethod
    def execute(
        cls,
        current_hires_latent: dict[str, Any],
        previous_hires_latent: dict[str, Any],
        context_length: str = "22",
        video_transition_steps: int = 4,
        video_anchor_only: bool = True,
        vae: Any | None = None,
    ) -> io.NodeOutput:
        if video_anchor_only:
            output, trim_frames = apply_hires_anchor_continuity(
                current_hires_latent=current_hires_latent,
                previous_hires_latent=previous_hires_latent,
                context_length=context_length,
                anchor_length=str(REENCODED_ANCHOR_FRAMES),
                vae=vae,
            )
            return io.NodeOutput(output, trim_frames)
        output, trim_frames = apply_hires_continuity(
            current_hires_latent=current_hires_latent,
            previous_hires_latent=previous_hires_latent,
            context_length=context_length,
            video_transition_steps=video_transition_steps,
        )
        return io.NodeOutput(output, trim_frames)


class EasyH3MotionContextLatentTrim(io.ComfyNode):
    """Keep only the CPU-resident AV tail required by Motion Context."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3MotionContextLatentTrim",
            display_name="H3 Motion Context Latent Trim",
            category="EasyUse/Minimax/dev",
            description=(
                "Internal H3 context-tail copier used to release full-resolution "
                "segment latents before the next segment starts."
            ),
            inputs=[
                io.Latent.Input("latent"),
                io.Image.Input("anchor_images", optional=True),
                io.Vae.Input("vae", optional=True),
                io.Combo.Input(
                    "context_length",
                    options=["5", "22", "39", "56", "73", "90"],
                    default="22",
                ),
                io.Latent.Input("geiru_source", optional=True),
                io.Int.Input("geiru_join_frame", default=0, min=0, optional=True),
                io.Boolean.Input("direct_extract", default=False, optional=True),
                io.Int.Input("valid_end_frames", default=0, min=0, optional=True),
                io.Boolean.Input("geiru_drop", default=False, optional=True),
            ],
            outputs=[io.Latent.Output("context_latent")],
            is_dev_only=True,
        )

    @classmethod
    def execute(
        cls,
        latent: dict[str, Any],
        context_length: str = "22",
        anchor_images: torch.Tensor | None = None,
        vae: Any | None = None,
        geiru_source: dict[str, Any] | None = None,
        geiru_join_frame: int = 0,
        direct_extract: bool = False,
        valid_end_frames: int = 0,
        geiru_drop: bool = False,
    ) -> io.NodeOutput:
        if direct_extract and int(valid_end_frames) > 0:
            output = extract_direct_context_latent(
                latent,
                int(valid_end_frames),
                context_length=context_length,
                geiru_drop=bool(geiru_drop),
            )
            if geiru_source is not None and "geiru_audio" not in output:
                output.update(capture_geiru_audio(geiru_source, geiru_join_frame))
            return io.NodeOutput(output)
        output = trim_motion_context_latent(latent, context_length=context_length)
        if geiru_source is not None:
            output.update(capture_geiru_audio(geiru_source, geiru_join_frame))
        if (anchor_images is None) != (vae is None):
            raise ValueError("anchor_images and vae must be connected together")
        if anchor_images is not None and vae is not None:
            if not isinstance(anchor_images, torch.Tensor) or anchor_images.ndim != 4:
                raise ValueError("anchor_images must have IMAGE shape [B,H,W,C]")
            if int(anchor_images.shape[0]) < REENCODED_ANCHOR_FRAMES:
                raise ValueError("H3 context anchor requires at least five frames")
            try:
                anchor_pixels = h3_phase_aligned_video_suffix(
                    anchor_images,
                    REENCODED_ANCHOR_FRAMES,
                )
                anchor_samples = vae.encode(
                    anchor_pixels[:, :, :, :3]
                )
            except (RuntimeError, TypeError, ValueError) as error:
                raise RuntimeError(f"Failed to encode H3 context anchor: {error}") from error
            if not isinstance(anchor_samples, torch.Tensor) or anchor_samples.ndim != 5:
                raise ValueError("H3 video VAE returned an invalid anchor latent")
            if int(anchor_samples.shape[2]) != 2:
                raise ValueError("H3 five-frame anchor must contain two temporal tokens")
            output["anchor_samples"] = anchor_samples
        return io.NodeOutput(output)


class EasyH3ProjectContextLatentLoad(io.ComfyNode):
    """Load the active context latent for a previously rendered segment."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3ProjectContextLatentLoad",
            display_name="H3 Project Context Latent Load",
            category="EasyUse/MiniMax",
            description="Internal H3 project context latent loader.",
            inputs=[
                io.String.Input("project_name"),
                io.Int.Input("segment_index", min=0),
                io.Combo.Input(
                    "resolution",
                    options=["high", "low", "checkpoint", "render_anchor"],
                    default="high",
                ),
                io.Int.Input("render_context_frames", min=0, default=0, optional=True),
            ],
            outputs=[io.Latent.Output("context_latent")],
            not_idempotent=True,
        )

    @classmethod
    def _latent_source(
        cls,
        project_name: str,
        segment_index: int,
        resolution: str = "high",
    ) -> tuple[Path, int]:
        if resolution not in {"high", "low", "checkpoint", "render_anchor"}:
            raise ValueError("Invalid H3 project latent resolution.")
        safe_name = safe_h3_project_name(project_name)
        output_dir = Path(folder_paths.get_output_directory()).resolve()
        project_dir = output_dir / "easy_media" / "projects" / safe_name
        manifest_path = project_dir / "project.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            segment = manifest["segments"][str(int(segment_index))]
            generation = str(int(segment["active_generation"]))
            generation_data = segment["generations"][generation]
            filename = h3_context_latent_filename(generation_data, resolution)
            frames = generation_data.get("render_context_frames", 0) if resolution == "high" and not filename else 0
            if frames:
                filename = generation_data.get("render_latent")
            if not filename:
                raise KeyError(f"{resolution} context latent")
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise FileNotFoundError(
                f"No active H3 {resolution}-resolution context latent for "
                f"segment {int(segment_index)} "
                f"in project {safe_name}."
            ) from error
        latent_path = (project_dir / str(filename)).resolve()
        try:
            latent_path.relative_to(project_dir.resolve())
        except ValueError as error:
            raise ValueError("H3 context latent path escaped the project directory") from error
        if not latent_path.is_file():
            raise FileNotFoundError(f"H3 context latent was not found: {latent_path}")
        return latent_path, frames

    @classmethod
    def fingerprint_inputs(
        cls, project_name: str, segment_index: int, resolution: str = "high",
        render_context_frames: int = 0,
    ) -> tuple[Any, ...] | float:
        try:
            if not render_context_frames:
                path, render_context_frames = cls._latent_source(project_name, segment_index, resolution)
            if render_context_frames:
                source = h3_render_context_source(project_name, segment_index, render_context_frames)
                if source is None:
                    return float("nan")
                path, valid_end, render_hash, geiru_drop = source
                context_signature = (valid_end, render_hash, geiru_drop)
            else:
                context_signature = ()
            stat = path.stat()
        except FileNotFoundError:
            return float("nan")
        return str(path), stat.st_ino, stat.st_mtime_ns, stat.st_size, *context_signature

    @classmethod
    def execute(
        cls, project_name: str, segment_index: int, resolution: str = "high",
        render_context_frames: int = 0,
    ) -> io.NodeOutput:
        if not render_context_frames:
            path, render_context_frames = cls._latent_source(project_name, segment_index, resolution)
        if render_context_frames:
            if resolution != "high":
                raise ValueError("The full H3 render latent can only restore high-resolution context.")
            source = h3_render_context_source(project_name, segment_index, render_context_frames)
            if source is None:
                raise FileNotFoundError(
                    f"Segment {segment_index + 1} has no compatible H3 render latent for "
                    f"{render_context_frames}-frame context."
                )
            path, valid_end, render_hash, geiru_drop = source
            if h3_artifact_file_sha256(path) != render_hash:
                raise ValueError(f"H3 render latent {path.name} changed. Regenerate or restore that segment.")
            return io.NodeOutput(extract_direct_context_latent(
                load_h3_latent(path), valid_end, render_context_frames, geiru_drop=geiru_drop,
            ))
        if resolution == "render_anchor":
            from safetensors import safe_open

            with safe_open(path, framework="pt", device="cpu") as source:
                return io.NodeOutput({"samples": source.get_slice("samples.0")[:, :, :1]})
        return io.NodeOutput(load_h3_latent(path))


class EasyH3ConditioningCache(io.ComfyNode):
    """Restore a matching H3 conditioning pass without rerunning the text encoder."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3ConditioningCache",
            display_name="H3 Conditioning Cache",
            category="EasyUse/Minimax/dev",
            description=(
                "Internal MiniMax H3 temp cache retaining five recent segments."
            ),
            is_dev_only=True,
            inputs=[
                io.String.Input("project_name"),
                io.Int.Input("segment_index", min=0),
                TYPE_TRACKS_INFO.Input("tracks_info"),
                io.String.Input("task_output_ready", force_input=True),
                io.String.Input("media_signature", optional=True),
                io.Combo.Input(
                    "mode",
                    options=["reference", "multi_frames", "last_frame"],
                    default="reference",
                ),
                io.Int.Input("width", default=1344, min=32, max=comfy_nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("height", default=768, min=32, max=comfy_nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("length", default=124, min=5, max=3600, step=17),
                io.Int.Input(
                    "locked_video_timing_frames",
                    default=0,
                    min=0,
                    max=3600,
                    optional=True,
                ),
                io.Combo.Input(
                    "ref_image_size",
                    options=["match", "max"],
                    default="match",
                ),
                io.Model.Input("model"),
                io.Clip.Input("clip"),
                io.Vae.Input("vae"),
                io.Vae.Input("audio_vae", optional=True),
                io.Conditioning.Input("conditioning", lazy=True),
                io.Latent.Input("latent", lazy=True),
                io.Int.Input("generation_frames", min=1, optional=True, force_input=True),
                io.String.Input("reference_encoder", optional=True, force_input=True),
                io.Boolean.Input("disable_ref_cache", default=False, optional=True),
            ],
            outputs=[
                io.Conditioning.Output("conditioning"),
                io.Latent.Output("latent"),
            ],
        )

    @classmethod
    def check_lazy_status(
        cls,
        project_name: str,
        segment_index: int,
        tracks_info: Any,
        task_output_ready: str,
        model: Any,
        clip: Any,
        vae: Any,
        media_signature: str | None = None,
        mode: str = "reference",
        width: int = 1344,
        height: int = 768,
        length: int = 124,
        locked_video_timing_frames: int = 0,
        ref_image_size: str = "match",
        audio_vae: Any | None = None,
        conditioning: Any | None = None,
        latent: dict[str, Any] | None = None,
        generation_frames: int | None = None,
        reference_encoder: str | None = None,
        disable_ref_cache: bool = False,
    ) -> list[str]:
        cache_path = cls._cache_path(segment_index)
        encoder_signature = h3_encoder_signature(
            clip, vae, audio_vae, model, reference_encoder=reference_encoder or Ref2VAOptions().signature,
        )
        input_signature = h3_conditioning_input_signature(
            prompt=task_output_ready,
            mode=mode,
            width=width,
            height=height,
            length=length,
            ref_image_size=ref_image_size,
            locked_video_timing_frames=locked_video_timing_frames,
            images=None,
            audios=None,
            videos=None,
            media_signature=media_signature,
        )
        scope_token, execution_id = cls._prepare_cache_pool(
            project_name,
            tracks_info,
            encoder_signature,
            invalidate=False,
        )
        signature = h3_conditioning_entry_signature(
            encoder_signature, task_output_ready, generation_frames,
        )
        staged_key = cls._staged_cache_key(
            cache_path,
            signature,
            scope_token,
            execution_id,
            input_signature,
        )
        if (
            conditioning is None
            and latent is None
            and not disable_ref_cache
            and scope_token is not None
        ):
            if get_staged_h3_conditioning_cache(staged_key) is not None:
                return []
            if h3_conditioning_cache_matches(
                cache_path,
                signature,
                scope_token,
                input_signature,
            ):
                try:
                    restored = load_h3_conditioning_cache(
                        cache_path,
                        signature,
                        scope_token,
                        input_signature,
                    )
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    cls._remove_cache_artifact(cache_path, error)
                else:
                    stage_h3_conditioning_cache(staged_key, restored)
                    return []
        required: list[str] = []
        if conditioning is None:
            required.append("conditioning")
        if latent is None:
            required.append("latent")
        return required

    @classmethod
    def execute(
        cls,
        project_name: str,
        segment_index: int,
        tracks_info: Any,
        task_output_ready: str,
        model: Any,
        clip: Any,
        vae: Any,
        media_signature: str | None = None,
        mode: str = "reference",
        width: int = 1344,
        height: int = 768,
        length: int = 124,
        locked_video_timing_frames: int = 0,
        ref_image_size: str = "match",
        audio_vae: Any | None = None,
        conditioning: Any | None = None,
        latent: dict[str, Any] | None = None,
        generation_frames: int | None = None,
        reference_encoder: str | None = None,
        disable_ref_cache: bool = False,
    ) -> io.NodeOutput:
        cache_path = cls._cache_path(segment_index)
        encoder_signature = h3_encoder_signature(
            clip, vae, audio_vae, model, reference_encoder=reference_encoder or Ref2VAOptions().signature,
        )
        input_signature = h3_conditioning_input_signature(
            prompt=task_output_ready,
            mode=mode,
            width=width,
            height=height,
            length=length,
            ref_image_size=ref_image_size,
            locked_video_timing_frames=locked_video_timing_frames,
            images=None,
            audios=None,
            videos=None,
            media_signature=media_signature,
        )
        scope_token, execution_id = cls._prepare_cache_pool(
            project_name,
            tracks_info,
            encoder_signature,
            invalidate=False,
        )
        signature = h3_conditioning_entry_signature(
            encoder_signature, task_output_ready, generation_frames,
        )
        staged_key = cls._staged_cache_key(
            cache_path,
            signature,
            scope_token,
            execution_id,
            input_signature,
        )
        if disable_ref_cache:
            if conditioning is None or latent is None:
                raise RuntimeError("Ref2VA cache bypass requires fresh conditioning and latent inputs")
            return io.NodeOutput(conditioning, latent)
        if conditioning is None and latent is None:
            if scope_token is None:
                raise RuntimeError(
                    "H3 conditioning cache inputs were skipped without a usable cache pool"
                )
            restored = get_staged_h3_conditioning_cache(staged_key, remove=True)
            if restored is None:
                try:
                    restored = load_h3_conditioning_cache(
                        cache_path,
                        signature,
                        scope_token,
                        input_signature,
                    )
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    cls._remove_cache_artifact(cache_path, error)
                    raise RuntimeError(
                        "Failed to restore H3 conditioning cache; rerun the project "
                        "to rebuild it"
                    ) from error
            touch_h3_conditioning_cache(cache_path)
            log_node_info(
                "H3 Conditioning Cache",
                f"segment={int(segment_index)} | Conditioning=cache hit",
            )
            return io.NodeOutput(*restored)

        if conditioning is None or latent is None:
            raise RuntimeError(
                "H3 conditioning cache miss requires conditioning and latent inputs"
            )
        if scope_token is None:
            log_node_info(
                "H3 Conditioning Cache",
                f"segment={int(segment_index)} | Cache write skipped: temp cache pool unavailable",
            )
            return io.NodeOutput(conditioning, latent)
        try:
            stats = save_h3_conditioning_cache(
                conditioning,
                latent,
                cache_path,
                signature,
                scope_token,
                input_signature,
            )
            log_node_info(
                "H3 Conditioning Cache",
                f"segment={int(segment_index)} | Conditioning=first load | "
                f"{format_h3_conditioning_cache_stats(stats)}",
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            log_node_info(
                "H3 Conditioning Cache",
                f"segment={int(segment_index)} | Cache write skipped: {error}",
            )
        return io.NodeOutput(conditioning, latent)

    @staticmethod
    def _cache_path(segment_index: int) -> Path:
        cache_dir = (
            Path(folder_paths.get_temp_directory()).resolve()
            / "easy_media"
            / "h3_conditioning_cache"
        )
        return h3_conditioning_cache_path(cache_dir, int(segment_index))

    @classmethod
    def _prepare_cache_pool(
        cls,
        project_name: str,
        tracks_info: Any,
        signature: str,
        *,
        invalidate: bool,
    ) -> tuple[str | None, str]:
        execution_id = cls._execution_id(tracks_info)
        scope_token = prepare_h3_conditioning_cache_pool(
            cls._cache_path(0).parent,
            safe_h3_project_name(project_name),
            signature,
            execution_id,
            invalidate=invalidate,
        )
        return scope_token, execution_id

    @staticmethod
    def _staged_cache_key(
        cache_path: Path,
        signature: str,
        scope_token: str | None,
        execution_id: str,
        input_signature: str,
    ) -> str:
        return ":".join(
            (
                str(cache_path),
                str(signature),
                str(scope_token),
                str(execution_id),
                str(input_signature),
            )
        )

    @staticmethod
    def _remove_cache_artifact(cache_path: Path, error: Exception) -> None:
        try:
            cache_path.unlink(missing_ok=True)
        except OSError as unlink_error:
            log_node_info(
                "H3 Conditioning Cache",
                f"Corrupted cache could not be deleted: {unlink_error}",
            )
        log_node_info(
            "H3 Conditioning Cache",
            f"Cache read failed; falling back to conditioning encoding: {error}",
        )

    @staticmethod
    def _execution_id(tracks_info: Any) -> str:
        try:
            from comfy_execution.utils import get_executing_context

            context = get_executing_context()
        except (ImportError, RuntimeError):
            context = None
        prompt_id = getattr(context, "prompt_id", None)
        if prompt_id:
            return str(prompt_id)
        return f"fallback:{id(_first_input(tracks_info, tracks_info))}"



class EasyH3SegmentSamplingStart(io.ComfyNode):
    """Notify and log immediately before a project sampling pass starts."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3SegmentSamplingStart",
            display_name="H3 Segment Sampling Start",
            category="EasyUse/Minimax/dev",
            inputs=[
                io.Noise.Input("noise"),
                io.Guider.Input("guider"),
                io.Sampler.Input("sampler"),
                io.Sigmas.Input("sigmas"),
                io.Latent.Input("latent_image"),
                io.String.Input("project_name"),
                io.Int.Input("segment_index", min=0),
                io.String.Input("sampling_pass"),
                io.AnyType.Input("previous", optional=True),
            ],
            hidden=[io.Hidden.extra_pnginfo],
            outputs=[
                io.Noise.Output("noise"),
                io.Guider.Output("guider"),
                io.Sampler.Output("sampler"),
                io.Sigmas.Output("sigmas"),
                io.Latent.Output("latent_image"),
            ],
            not_idempotent=True,
            is_dev_only=True,
        )

    @classmethod
    def execute(
        cls,
        noise: Any,
        guider: Any,
        sampler: Any,
        sigmas: Any,
        latent_image: dict[str, Any],
        project_name: str,
        segment_index: int,
        sampling_pass: str,
        previous: Any | None = None,
    ) -> io.NodeOutput:
        del previous
        notify_multitrack_project_refresh(
            getattr(cls, "hidden", None),
            project_name,
            "before",
            segment_index,
            sampling_pass,
        )
        # Read sampler_name.
        sampler_name = getattr(sampler, "sampler_name", None) if sampler is not None else None
        log_node_info(
            "MultiTrack Project",
            f"Sampling segment {segment_index} ({sampling_pass}): "
            f"sampler_name={sampler_name}, sigmas={sigmas}",
        )
        return io.NodeOutput(noise, guider, sampler, sigmas, latent_image)


def _h3_upscale_target_size(
    video: torch.Tensor,
    mode: dict[str, Any],
    align: int,
) -> tuple[int, int]:
    """Resolve a pixel-space resize request to H3 latent height and width."""
    if video.ndim not in (4, 5) or video.shape[1] != 24:
        raise ValueError(
            "MiniMax H3 latent upscale expects a 24-channel 4D/5D video latent"
        )
    source_height, source_width = video.shape[-2:]
    source_pixel_height = source_height * 16
    source_pixel_width = source_width * 16
    selected_mode = str(mode.get("mode", "scale by multiplier"))
    if selected_mode == "scale by multiplier":
        scale = float(mode.get("scale", 2.0))
        if not math.isfinite(scale) or not 1.0 <= scale <= 4.0:
            raise ValueError("MiniMax H3 upscale scale must be between 1 and 4")
        target_pixel_width = source_pixel_width * scale
        target_pixel_height = source_pixel_height * scale
    elif selected_mode == "target dimensions":
        target_pixel_width = float(mode.get("width", source_pixel_width))
        target_pixel_height = float(mode.get("height", source_pixel_height))
    elif selected_mode == "megapixels":
        megapixels = float(mode.get("megapixels", 1.0))
        if not math.isfinite(megapixels) or megapixels <= 0:
            raise ValueError("MiniMax H3 upscale megapixels must be positive")
        target_pixels = megapixels * 1_048_576
        aspect_ratio = source_pixel_width / source_pixel_height
        target_pixel_height = math.sqrt(target_pixels / aspect_ratio)
        target_pixel_width = target_pixel_height * aspect_ratio
    else:
        raise ValueError(f"Unsupported MiniMax H3 upscale mode: {selected_mode}")
    if (
        not math.isfinite(target_pixel_width)
        or not math.isfinite(target_pixel_height)
        or target_pixel_width <= 0
        or target_pixel_height <= 0
    ):
        raise ValueError("MiniMax H3 upscale target dimensions must be positive and finite")

    alignment = max(16, int(align))
    target_pixel_width = round(target_pixel_width / alignment) * alignment
    target_pixel_height = round(target_pixel_height / alignment) * alignment
    target_width = max(1, round(target_pixel_width / 16))
    target_height = max(1, round(target_pixel_height / 16))
    scale_height = target_height / source_height
    scale_width = target_width / source_width
    if scale_height < 1.0 or scale_width < 1.0:
        raise ValueError("MiniMax H3 latent upscale only supports upscaling")
    if scale_height > 4.0 or scale_width > 4.0:
        raise ValueError("MiniMax H3 latent upscale supports at most 4x per axis")
    return target_height, target_width


def _h3_latent_streams(samples: Any) -> tuple[list[torch.Tensor], bool]:
    if getattr(samples, "is_nested", False):
        streams = list(samples.unbind())
        if len(streams) != 2:
            raise ValueError("MiniMax H3 nested latent must contain video and audio")
        return streams, True
    if not isinstance(samples, torch.Tensor):
        raise TypeError("MiniMax H3 latent samples must be a tensor or nested AV latent")
    return [samples], False


def _pack_h3_latent_streams(streams: list[torch.Tensor], nested: bool) -> Any:
    if not nested:
        return streams[0]
    import comfy.nested_tensor

    return comfy.nested_tensor.NestedTensor(streams)


class EasyMiniMaxH3LatentUpscaler(io.ComfyNode):
    """Upscale MiniMax H3 video latents with the bundled learned 3D model."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        models = folder_paths.get_filename_list("latent_upscale_models")
        return io.Schema(
            node_id="easy minimaxH3LatentUpscaler",
            display_name="MiniMax H3 Latent Upscaler",
            category=CATEGORY_MINIMAX,
            description=(
                "Upscale a MiniMax H3 video latent with Easy Media's bundled "
                "3D latent-upscaler runtime. Nested AV inputs retain their audio stream."
            ),
            inputs=[
                io.Latent.Input("latent"),
                io.Combo.Input(
                    "model_name",
                    options=models or ["None"],
                    default=models[0] if models else "None",
                    tooltip=(
                        "Checkpoint under ComfyUI/models/latent_upscale_models."
                    ),
                ),
                io.DynamicCombo.Input(
                    "mode",
                    options=[
                        io.DynamicCombo.Option(
                            "scale by multiplier",
                            [
                                io.Float.Input(
                                    "scale", default=2.0, min=1.0, max=4.0, step=0.05
                                )
                            ],
                        ),
                        io.DynamicCombo.Option(
                            "target dimensions",
                            [
                                io.Int.Input(
                                    "width", default=1280, min=64, max=8192, step=8
                                ),
                                io.Int.Input(
                                    "height", default=704, min=64, max=8192, step=8
                                ),
                            ],
                        ),
                        io.DynamicCombo.Option(
                            "megapixels",
                            [
                                io.Float.Input(
                                    "megapixels",
                                    default=1.0,
                                    min=0.1,
                                    max=16.0,
                                    step=0.1,
                                )
                            ],
                        ),
                    ],
                ),
                io.Int.Input(
                    "align",
                    default=32,
                    min=16,
                    max=512,
                    step=16,
                    tooltip="Pixel-space alignment; 32 is recommended for MiniMax H3.",
                ),
                io.Boolean.Input(
                    "enable_temporal_chunking",
                    default=True,
                    tooltip=(
                        "Process long video latents in overlapping temporal chunks "
                        "to reduce peak memory usage."
                    ),
                ),
                io.Boolean.Input(
                    "force_unload",
                    default=True,
                    tooltip="Unload the latent upscaler from VRAM after execution.",
                ),
            ],
            outputs=[io.Latent.Output("latent")],
        )

    @classmethod
    def execute(
        cls,
        latent: dict[str, Any],
        model_name: str,
        mode: dict[str, Any],
        align: int = 32,
        enable_temporal_chunking: bool = True,
        force_unload: bool = True,
    ) -> io.NodeOutput:
        if model_name == "None":
            raise ValueError(
                "Place a MiniMax H3 upscaler checkpoint under "
                "ComfyUI/models/latent_upscale_models"
            )
        if not isinstance(latent, dict) or "samples" not in latent:
            raise TypeError("MiniMax H3 latent upscale requires a LATENT dictionary")
        streams, nested = _h3_latent_streams(latent["samples"])
        video = streams[0]
        target_height, target_width = _h3_upscale_target_size(video, mode, align)
        if video.shape[-2:] == (target_height, target_width):
            return io.NodeOutput(latent)

        from ..modules.selflift.h3_latent_upscale import learned_latent_lift

        was_4d = video.ndim == 4
        upscaler_input = video.unsqueeze(2) if was_4d else video
        try:
            upscaled_video = learned_latent_lift(
                upscaler_input,
                (target_height, target_width),
                str(model_name),
                enable_temporal_chunking=bool(enable_temporal_chunking),
                force_unload=bool(force_unload),
            )
        except (FileNotFoundError, RuntimeError, TypeError, ValueError) as error:
            raise RuntimeError(f"MiniMax H3 latent upscale failed: {error}") from error
        if was_4d:
            upscaled_video = upscaled_video.squeeze(2)

        result = latent.copy()
        result["samples"] = _pack_h3_latent_streams(
            [upscaled_video, *streams[1:]],
            nested,
        )
        noise_mask = latent.get("noise_mask")
        if noise_mask is not None:
            mask_streams, mask_nested = _h3_latent_streams(noise_mask)
            video_mask = mask_streams[0]
            temporal = video_mask.shape[-3] if video_mask.ndim == 5 else None
            size = (
                (temporal, target_height, target_width)
                if temporal is not None
                else (target_height, target_width)
            )
            resized_mask = F.interpolate(video_mask.float(), size=size, mode="nearest").to(
                video_mask
            )
            result["noise_mask"] = _pack_h3_latent_streams(
                [resized_mask, *mask_streams[1:]],
                mask_nested,
            )
        return io.NodeOutput(result)


class EasyMiniMaxH3SelfLiftSampler(io.ComfyNode):
    """Run an NFE-preserving low-to-high-resolution MiniMax H3 sample."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy minimaxH3SelfLiftSampler",
            display_name="MiniMax H3 SelfLift Sampler",
            category=CATEGORY_MINIMAX,
            description=(
                "Sample the early denoiser evaluations at low resolution, lift "
                "the clean endpoint, and finish the same Euler schedule at the "
                "target resolution. A saved low-resolution context can continue "
                "the low stage while the regular latent preserves the high-resolution "
                "boundary. The sampler is always standard Euler."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("positive"),
                io.Vae.Input("vae"),
                io.Latent.Input("latent_image"),
                io.Sigmas.Input("sigmas"),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=io.ControlAfterGenerate.fixed,
                ),
                io.Float.Input(
                    "transition_ratio",
                    default=0.6,
                    min=0.05,
                    max=0.95,
                    step=0.05,
                    tooltip=(
                        "Fraction of denoiser evaluations performed at low "
                        "resolution. This is an NFE ratio, not a sigma-value cutoff."
                    ),
                ),
                io.Float.Input(
                    "lowres_scale",
                    default=0.6,
                    min=0.25,
                    max=1.0,
                    step=0.001,
                    round=0.001,
                    extra_dict={"precision": 3},
                    tooltip=(
                        "Scale of the low-resolution prefix relative to the "
                        "target latent."
                    ),
                ),
                io.Float.Input(
                    "rho",
                    default=0.1,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Strength of the pixel/VAE artifact correction.",
                ),
                io.Float.Input(
                    "w_max",
                    default=0.7,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Maximum consistency weight used by artifact correction.",
                ),
                io.Float.Input(
                    "w_min",
                    default=0.25,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Minimum consistency weight used by artifact correction.",
                ),
                io.Combo.Input(
                    "upscaler_model",
                    options=["None"]
                    + folder_paths.get_filename_list("latent_upscale_models"),
                    default="None",
                    tooltip=(
                        "Optional MiniMax H3 latent upscaler. None uses nearest "
                        "latent lifting without a pixel/VAE round trip."
                    ),
                ),
                io.Boolean.Input(
                    "enabled_tiling",
                    default=False,
                    optional=True,
                    tooltip=(
                        "Split MiniMax H3 model evaluation into spatial tiles "
                        "during the high-resolution SelfLift stage."
                    ),
                ),
                io.Boolean.Input(
                    "highres_tiling",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Legacy alias for enabled_tiling. Kept for saved workflow "
                        "compatibility."
                    ),
                ),
                io.Int.Input(
                    "tile_count",
                    default=0,
                    min=0,
                    max=8,
                    step=1,
                    optional=True,
                    tooltip="Internal shared H3 tiling count; 0 keeps legacy auto planning.",
                ),
                io.Latent.Input("low_context_latent", optional=True),
                io.Vae.Input("preview_vae", optional=True),
                io.String.Input("preview_node_id", default="", optional=True),
                io.Int.Input("generated_frame_count", default=1, min=1, optional=True),
                io.Float.Input("preview_fps", default=24.0, min=0.01, optional=True),
                io.Int.Input("segment_index", default=0, min=0, optional=True),
                io.String.Input("sampling_pass", default="selflift", optional=True),
                io.AnyType.Input(
                    "previous",
                    optional=True,
                    tooltip="Optional project-loop execution dependency.",
                ),
                io.Model.Input("highres_model", optional=True),
            ],
            outputs=[
                io.Latent.Output("latent"),
                io.Latent.Output("low_context_latent"),
            ],
            is_dev_only=True,
        )

    @classmethod
    def execute(
        cls,
        model: Any,
        positive: Any,
        vae: Any,
        latent_image: dict[str, Any],
        sigmas: torch.Tensor,
        seed: int,
        transition_ratio: float = 0.6,
        lowres_scale: float = 0.6,
        rho: float = 0.1,
        w_max: float = 0.7,
        w_min: float = 0.25,
        upscaler_model: str = "None",
        enabled_tiling: bool = False,
        highres_tiling: bool = False,
        tile_count: int = 0,
        low_context_latent: dict[str, Any] | None = None,
        preview_vae: Any | None = None,
        preview_node_id: str = "",
        generated_frame_count: int = 1,
        preview_fps: float = 24.0,
        segment_index: int = 0,
        sampling_pass: str = "selflift",
        previous: Any | None = None,
        highres_model: Any | None = None,
    ) -> io.NodeOutput:
        del previous
        from ..modules.selflift.sampling import progressive_sample_h3

        tiling_enabled = bool(enabled_tiling or highres_tiling)
        preview_callback = None
        if preview_vae is not None and preview_node_id:
            from ..utils.sampling_preview import (
                create_preview_callback,
                preview_frame_count,
                preview_playback_fps,
            )

            preview_callback = create_preview_callback(
                model,
                preview_vae,
                node_id=preview_node_id,
                requested_frames=preview_frame_count(generated_frame_count),
                fps=preview_playback_fps(generated_frame_count, preview_fps),
                segment_index=int(segment_index),
                sampling_pass=sampling_pass,
            )

        lowres_factor = float(lowres_scale)
        if not math.isfinite(lowres_factor) or not 0.25 <= lowres_factor <= 1.0:
            raise ValueError(
                "MiniMax H3 SelfLift lowres_scale must be between 0.25 and 1"
            )
        correction_rho = float(rho)
        correction_min = float(w_min)
        correction_max = float(w_max)
        if not all(
            math.isfinite(value)
            for value in (correction_rho, correction_min, correction_max)
        ) or not (
            0.0 <= correction_rho <= 1.0
            and 0.0 <= correction_min <= correction_max <= 1.0
        ):
            raise ValueError(
                "MiniMax H3 SelfLift correction parameters must satisfy "
                "0 <= rho <= 1 and 0 <= w_min <= w_max <= 1"
            )

        selected_upscaler = str(upscaler_model)
        latent_lifter = None
        if selected_upscaler != "None":
            from ..modules.selflift.h3_latent_upscale import learned_latent_lift

            def latent_lifter(
                latent: torch.Tensor,
                target_size: tuple[int, int],
                *,
                temporal_split: int | None = None,
            ) -> torch.Tensor:
                return learned_latent_lift(
                    latent,
                    target_size,
                    selected_upscaler,
                    temporal_split=temporal_split,
                )

        log_node_info(
            "MiniMax H3 SelfLift Sampler",
            "Sampling with forced Euler, "
            f"transition_ratio={float(transition_ratio):.3f}, "
            f"lowres_scale={lowres_factor:.3f}, "
            f"rho={correction_rho:.3f}, "
            f"weights={correction_min:.3f}..{correction_max:.3f}, "
            f"upscaler_model={selected_upscaler}, "
            f"enabled_tiling={tiling_enabled}, "
            f"low_context={'saved' if low_context_latent is not None else 'derived'}, "
            "sampling_route=selflift",
        )
        try:
            sampled, low_context = progressive_sample_h3(
                model=model,
                highres_model=highres_model,
                positive=positive,
                vae=vae,
                latent_image=latent_image,
                sigmas=sigmas,
                seed=int(seed),
                transition_ratio=float(transition_ratio),
                lowres_scale=lowres_factor,
                latent_lifter=latent_lifter,
                low_context_latent=low_context_latent,
                rho=correction_rho,
                w_min=correction_min,
                w_max=correction_max,
                highres_tiling=tiling_enabled,
                tile_count=int(tile_count or 0),
                preview_callback=preview_callback,
            )
        except (RuntimeError, TypeError, ValueError) as error:
            raise RuntimeError(f"MiniMax H3 SelfLift sampling failed: {error}") from error
        return io.NodeOutput(sampled, low_context)


class EasyH3SegmentSaveEnd(io.ComfyNode):
    """Forward a staged project segment video path."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3SegmentSaveEnd",
            display_name="H3 Segment Save End",
            category="EasyUse/Minimax/dev",
            inputs=[
                io.String.Input("video_path"),
                io.String.Input("project_name"),
                io.Int.Input("segment_index", min=0),
            ],
            outputs=[io.String.Output("video_path")],
            not_idempotent=True,
            is_dev_only=True,
        )

    @classmethod
    def execute(
        cls,
        video_path: str,
        project_name: str,
        segment_index: int,
    ) -> io.NodeOutput:
        del project_name, segment_index
        return io.NodeOutput(video_path)


class EasyH3AudioContextLatent(io.ComfyNode):
    """Build audio-only continuity without decoding or encoding video."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3AudioContextLatent",
            display_name="H3 Audio Context Latent",
            category="EasyUse/Minimax/dev",
            inputs=[
                io.Latent.Input("audio_latent"),
                io.Int.Input("output_frames", min=1),
            ],
            outputs=[io.Latent.Output("latent")],
            is_dev_only=True,
        )

    @classmethod
    def execute(cls, audio_latent: dict[str, Any], output_frames: int) -> io.NodeOutput:
        import comfy.nested_tensor

        audio = audio_latent.get("samples")
        if not isinstance(audio, torch.Tensor) or audio.ndim != 4:
            raise ValueError("H3 audio latent must contain a four-dimensional tensor")
        video = audio.new_zeros(
            (audio.shape[0], 24, _temporal_shape(output_frames)[1], 2, 2)
        )
        return io.NodeOutput({"samples": comfy.nested_tensor.NestedTensor((video, audio))})


class EasyH3PassthroughVideo(io.ComfyNode):
    """Stage the first task video and expose only its continuation suffix."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3PassthroughVideo",
            display_name="H3 Passthrough Video",
            category="EasyUse/Minimax/dev",
            is_dev_only=True,
            is_input_list=True,
            inputs=[
                io.Video.Input("videos"),
                io.Int.Input("frame_count", min=1),
                io.Float.Input("fps", min=0.001),
                io.Int.Input("width", min=1),
                io.Int.Input("height", min=1),
                io.String.Input("project_name"),
                io.Int.Input("segment_index", min=0),
            ],
            outputs=[
                io.String.Output("video_path"),
                io.Image.Output("tail_images"),
                io.Audio.Output("tail_audio"),
            ],
            not_idempotent=True,
        )

    @classmethod
    def execute(
        cls,
        videos: list[object],
        frame_count: list[int],
        fps: list[float],
        width: list[int],
        height: list[int],
        project_name: list[str],
        segment_index: list[int],
    ) -> io.NodeOutput:
        video = videos[0] if videos else None
        safe_name = safe_h3_project_name(project_name[0])
        staging_path = (
            Path(folder_paths.get_output_directory()).resolve()
            / "easy_media" / "projects" / safe_name
            / f".staging_video_{int(segment_index[0])}.mp4"
        )
        video_path, tail_images, tail_audio = stage_passthrough_video_media(
            video, int(frame_count[0]), float(fps[0]),
            int(width[0]), int(height[0]), staging_path,
        )
        return io.NodeOutput(video_path, tail_images, tail_audio)


class EasyH3ContextMediaTrim(io.ComfyNode):
    """Remove H3 context frames and fit locked video timing when requested."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3ContextMediaTrim",
            display_name="H3 Context Media Trim",
            category="EasyUse/Minimax/dev",
            description=(
                "Internal exact-duration trim for context-linked H3 project clips."
            ),
            inputs=[
                io.Image.Input("images", optional=True),
                io.Audio.Input("audio"),
                io.Int.Input("trim_frames", min=0),
                io.Int.Input("output_frames", min=1),
                io.Boolean.Input("pad_audio", default=True),
                io.Boolean.Input("phase_align_video_encode", default=False),
                io.Boolean.Input("fit_video_duration", default=False),
                io.Boolean.Input("native_audio_timing", default=False, optional=True),
                io.Float.Input(
                    "fps",
                    default=24.0,
                    min=1.0,
                    max=240.0,
                    step=0.001,
                ),
            ],
            outputs=[
                io.Image.Output("images"),
                io.Audio.Output("audio"),
            ],
            is_dev_only=True,
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor | None = None,
        audio: dict[str, Any] | None = None,
        trim_frames: int = 0,
        output_frames: int = 1,
        pad_audio: bool = True,
        phase_align_video_encode: bool = False,
        fit_video_duration: bool = False,
        fps: float = 24.0,
        native_audio_timing: bool = False,
    ) -> io.NodeOutput:
        prefix = max(0, int(trim_frames))
        wanted_frames = max(1, int(output_frames))
        if bool(phase_align_video_encode):
            return io.NodeOutput(
                h3_phase_aligned_video_suffix(images, wanted_frames),
                audio,
            )

        frame_rate = float(fps)
        if not math.isfinite(frame_rate) or frame_rate <= 0:
            raise ValueError("fps must be a positive finite number")
        if images is not None:
            if not isinstance(images, torch.Tensor) or images.ndim < 1:
                raise ValueError("images must be an IMAGE tensor")
            if prefix + wanted_frames > int(images.shape[0]):
                raise ValueError(
                    "H3 context trim exceeds decoded video length: "
                    f"need frames {prefix}:{prefix + wanted_frames}, "
                    f"but only {int(images.shape[0])} are available"
                )

        waveform = audio.get("waveform") if isinstance(audio, dict) else None
        sample_rate = audio.get("sample_rate") if isinstance(audio, dict) else None
        if not isinstance(waveform, torch.Tensor) or not isinstance(sample_rate, int):
            raise ValueError(
                "audio must contain a tensor waveform and integer sample_rate"
            )
        audio_fps = FPS if native_audio_timing else frame_rate
        start_sample = max(0, round(prefix / audio_fps * sample_rate))
        wanted_samples = max(1, round(wanted_frames / audio_fps * sample_rate))
        end_sample = min(int(waveform.shape[-1]), start_sample + wanted_samples)
        if start_sample >= int(waveform.shape[-1]):
            raise ValueError("H3 context trim would remove all decoded audio")
        output_waveform = waveform[..., start_sample:end_sample]
        if bool(pad_audio) and output_waveform.shape[-1] < wanted_samples:
            output_waveform = F.pad(
                output_waveform,
                (0, wanted_samples - int(output_waveform.shape[-1])),
            )
        if audio_fps != frame_rate:
            timeline_samples = max(1, round(wanted_frames / frame_rate * sample_rate))
            output_waveform = F.interpolate(output_waveform, size=timeline_samples, mode="linear", align_corners=False)

        output_images = None
        if images is not None:
            available_images = images[prefix:]
            if bool(fit_video_duration) and len(available_images) > wanted_frames:
                if wanted_frames == 1:
                    output_images = available_images[:1]
                else:
                    positions = torch.linspace(
                        0,
                        len(available_images) - 1,
                        wanted_frames,
                        device=images.device,
                    )
                    output_images = available_images.index_select(
                        0,
                        positions.round().to(dtype=torch.long),
                    )
            else:
                output_images = available_images[:wanted_frames]

        return io.NodeOutput(
            output_images.contiguous() if output_images is not None else None,
            {"waveform": output_waveform, "sample_rate": sample_rate},
        )


class EasyH3LockedAudioDurationAlign(io.ComfyNode):
    """Align locked H3 audio to decoded video duration without changing video."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3LockedAudioDurationAlign",
            display_name="H3 Locked Audio Duration Align",
            category="EasyUse/Minimax/dev",
            description=(
                "Internal sub-frame duration correction for locked H3 audio."
            ),
            inputs=[
                io.Image.Input("images"),
                io.Audio.Input("audio"),
                io.Float.Input(
                    "fps",
                    default=24.0,
                    min=1.0,
                    max=240.0,
                    step=0.001,
                ),
            ],
            outputs=[io.Audio.Output("audio")],
            is_dev_only=True,
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        audio: dict[str, Any],
        fps: float = 24.0,
    ) -> io.NodeOutput:
        frame_rate = float(fps)
        if not math.isfinite(frame_rate) or frame_rate <= 0:
            raise ValueError("fps must be a positive finite number")
        if not isinstance(images, torch.Tensor) or images.ndim < 1:
            raise ValueError("images must be an IMAGE tensor")
        frame_count = int(images.shape[0])
        if frame_count <= 0:
            raise ValueError("images must contain at least one decoded frame")

        waveform = audio.get("waveform") if isinstance(audio, dict) else None
        sample_rate = audio.get("sample_rate") if isinstance(audio, dict) else None
        if (
            not isinstance(waveform, torch.Tensor)
            or waveform.ndim != 3
            or not isinstance(sample_rate, int)
            or sample_rate <= 0
        ):
            raise ValueError(
                "audio must contain a [B, C, T] waveform and positive integer sample_rate"
            )
        source_samples = int(waveform.shape[-1])
        if source_samples <= 0:
            raise ValueError("locked audio waveform must contain at least one sample")

        target_samples = max(1, round(frame_count * sample_rate / frame_rate))
        correction_samples = target_samples - source_samples
        max_correction_samples = max(1, math.ceil(sample_rate / AUDIO_LATENT_FPS))
        if abs(correction_samples) > max_correction_samples:
            correction_ms = correction_samples / sample_rate * 1000.0
            max_correction_ms = max_correction_samples / sample_rate * 1000.0
            raise ValueError(
                "Locked H3 audio/video duration mismatch is too large to align safely: "
                f"{correction_ms:+.3f} ms (limit {max_correction_ms:.3f} ms)."
            )
        if correction_samples == 0:
            return io.NodeOutput(audio)

        original_dtype = waveform.dtype
        aligned = F.interpolate(
            waveform.reshape(-1, 1, source_samples).float(),
            size=target_samples,
            mode="linear",
            align_corners=False,
        ).reshape(*waveform.shape[:-1], target_samples)
        aligned = aligned.to(
            device=waveform.device,
            dtype=original_dtype,
        ).contiguous()
        correction_ms = correction_samples / sample_rate * 1000.0
        log_node_info(
            "H3 Locked Audio Duration Align",
            f"Adjusted {source_samples} -> {target_samples} samples "
            f"({correction_ms:+.3f} ms) for {frame_count} video frames.",
        )
        return io.NodeOutput({**audio, "waveform": aligned, "sample_rate": sample_rate})


class EasyH3LockedAudioSelect(io.ComfyNode):
    """Use effective locked audio, falling back to generated task audio."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3LockedAudioSelect",
            display_name="H3 Locked Audio Select",
            category="EasyUse/Minimax/dev",
            description=(
                "Internal selector that ignores missing locked audio while "
                "preserving video timeline timing."
            ),
            inputs=[
                io.Audio.Input("generated_audio"),
                io.Audio.Input("locked_audio", optional=True),
            ],
            outputs=[io.Audio.Output("audio")],
            is_dev_only=True,
        )

    @classmethod
    def execute(
        cls,
        generated_audio: dict[str, Any],
        locked_audio: dict[str, Any] | None = None,
    ) -> io.NodeOutput:
        waveform = (
            locked_audio.get("waveform")
            if isinstance(locked_audio, dict)
            else None
        )
        sample_rate = (
            locked_audio.get("sample_rate")
            if isinstance(locked_audio, dict)
            else None
        )
        selected = (
            locked_audio
            if isinstance(waveform, torch.Tensor)
            and waveform.ndim == 3
            and waveform.shape[-1] > 0
            and isinstance(sample_rate, int)
            and sample_rate > 0
            else generated_audio
        )
        if selected is locked_audio and locked_audio is not None and "_h3_lock_ranges" in locked_audio:
            assert isinstance(waveform, torch.Tensor) and isinstance(sample_rate, int)
            fps = locked_audio["_h3_lock_fps"]
            generated = generated_audio["waveform"].to(waveform)
            generated_rate = generated_audio["sample_rate"]
            if generated_rate != sample_rate:
                import torchaudio

                generated = torchaudio.functional.resample(generated, generated_rate, sample_rate)
            channels = max(generated.shape[1], waveform.shape[1])
            output = waveform.new_zeros((generated.shape[0], channels, waveform.shape[-1]))
            samples = min(generated.shape[-1], output.shape[-1])
            if generated.shape[1] == 1:
                output[..., :samples] = generated[..., :samples]
            else:
                output[:, :generated.shape[1], :samples] = generated[..., :samples]
            for start, end in locked_audio["_h3_lock_ranges"]:
                first = round(start * sample_rate / fps)
                last = round(end * sample_rate / fps)
                locked = waveform[..., first:last]
                output[..., first:last] = (
                    locked if waveform.shape[1] == 1
                    else F.pad(locked, (0, 0, 0, channels - waveform.shape[1]))
                )
            selected = {**locked_audio, "waveform": output}
        return io.NodeOutput(selected)


class EasyH3JointProxyDecode(io.ComfyNode):
    """Decode a fast TAE proxy video and trimmed audio for joint-decode segments.

    TAE proxy pixels are strictly for preview MP4s and must never feed into
    Motion Context re-encoding or final joint-decoded exports.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3JointProxyDecode",
            display_name="H3 Joint Proxy Decode",
            category="EasyUse/Minimax/dev",
            description=(
                "Internal proxy video/audio decoder for joint-decode project segments."
            ),
            inputs=[
                io.Latent.Input("latent"),
                io.Vae.Input("vae"),
                io.Vae.Input("audio_vae"),
                io.Vae.Input("preview_vae", optional=True),
                io.Int.Input("trim_frames", default=0, min=0),
                io.Int.Input("output_frames", default=1, min=1),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, step=0.001),
                io.Boolean.Input("pad_audio", default=True, optional=True),
                io.Boolean.Input("fit_video_duration", default=False, optional=True),
                io.Boolean.Input("native_audio_timing", default=False, optional=True),
                io.Boolean.Input("has_locked_audio", default=False, optional=True),
                io.Audio.Input("locked_audio", optional=True),
            ],
            outputs=[
                io.Image.Output("images"),
                io.Audio.Output("audio"),
                io.String.Output("preview_decoder"),
            ],
            is_dev_only=True,
        )

    @classmethod
    def _decode_video_with_official_vae(cls, vae: Any, video_stream: torch.Tensor) -> torch.Tensor:
        decoded = vae.decode(video_stream)
        if isinstance(decoded, torch.Tensor) and decoded.ndim == 5:
            decoded = decoded.reshape(-1, *decoded.shape[-3:])
        return decoded

    @classmethod
    def _decode_audio_with_vae(cls, audio_vae: Any, audio_stream: torch.Tensor) -> dict[str, Any]:
        decoded = audio_vae.decode(audio_stream)
        if isinstance(decoded, torch.Tensor):
            if decoded.ndim == 3 and decoded.shape[-1] in (1, 2) and decoded.shape[1] > 2:
                decoded = decoded.movedim(-1, 1)
            elif decoded.ndim == 2:
                decoded = decoded.unsqueeze(0)
        sample_rate = int(
            getattr(audio_vae, "output_sample_rate", None)
            or getattr(audio_vae, "audio_sample_rate", None)
            or getattr(getattr(audio_vae, "first_stage_model", None), "sample_rate", 32000)
        )
        return {"waveform": decoded, "sample_rate": sample_rate}

    @classmethod
    def execute(
        cls,
        latent: dict[str, Any],
        vae: Any,
        audio_vae: Any,
        trim_frames: int = 0,
        output_frames: int = 1,
        fps: float = 24.0,
        preview_vae: Any | None = None,
        pad_audio: bool = True,
        fit_video_duration: bool = False,
        native_audio_timing: bool = False,
        has_locked_audio: bool = False,
        locked_audio: dict[str, Any] | None = None,
    ) -> io.NodeOutput:
        from ..modules.motion_context.core import _pixel_frames, _streams_from_latent
        from ..utils.sampling_preview import decode_proxy_video_frames

        streams = _streams_from_latent(latent)
        video_stream = streams[0]
        audio_stream = streams[1] if len(streams) > 1 else None
        sampled_frames = _pixel_frames(int(video_stream.shape[2]))

        preview_decoder = "tae"
        raw_images = decode_proxy_video_frames(preview_vae, latent, sampled_frames)
        if raw_images is None:
            reason = (
                "preview_vae not configured"
                if preview_vae is None
                else "TAE decode returned no frames"
            )
            log_node_info(
                "H3 Joint Proxy Decode",
                f"Falling back to official Video VAE for segment preview ({reason})",
            )
            raw_images = cls._decode_video_with_official_vae(vae, video_stream)
            preview_decoder = "vae_fallback"

        locked_valid = (
            bool(has_locked_audio)
            and isinstance(locked_audio, dict)
            and isinstance(locked_audio.get("waveform"), torch.Tensor)
            and locked_audio["waveform"].ndim == 3
            and locked_audio["waveform"].shape[-1] > 0
            and isinstance(locked_audio.get("sample_rate"), int)
            and locked_audio["sample_rate"] > 0
        )
        if locked_valid:
            assert locked_audio is not None
            # Reuse EasyH3ContextMediaTrim video slice logic without decoding generated audio.
            prefix = max(0, int(trim_frames))
            wanted = max(1, int(output_frames))
            if prefix + wanted > int(raw_images.shape[0]):
                raise ValueError(
                    "H3 joint proxy trim exceeds decoded video length: "
                    f"need frames {prefix}:{prefix + wanted}, got {int(raw_images.shape[0])}"
                )
            available = raw_images[prefix:]
            if bool(fit_video_duration) and len(available) > wanted:
                if wanted == 1:
                    trimmed_images = available[:1]
                else:
                    positions = torch.linspace(0, len(available) - 1, wanted, device=raw_images.device)
                    trimmed_images = available.index_select(0, positions.round().to(dtype=torch.long))
            else:
                trimmed_images = available[:wanted]
            return io.NodeOutput(trimmed_images.contiguous(), locked_audio, preview_decoder)

        if audio_stream is None:
            sample_rate = 32000
            samples = max(1, round(int(output_frames) / max(1.0, float(fps)) * sample_rate))
            raw_audio = {
                "waveform": torch.zeros((1, 2, samples), dtype=torch.float32),
                "sample_rate": sample_rate,
            }
            trimmed = EasyH3ContextMediaTrim.execute(
                images=raw_images,
                audio=raw_audio,
                trim_frames=trim_frames,
                output_frames=output_frames,
                pad_audio=pad_audio,
                fit_video_duration=fit_video_duration,
                fps=fps,
                native_audio_timing=native_audio_timing,
            )
            return io.NodeOutput(trimmed.values[0], trimmed.values[1], preview_decoder)

        raw_audio = cls._decode_audio_with_vae(audio_vae, audio_stream)
        trimmed = EasyH3ContextMediaTrim.execute(
            images=raw_images,
            audio=raw_audio,
            trim_frames=trim_frames,
            output_frames=output_frames,
            pad_audio=pad_audio,
            fit_video_duration=fit_video_duration,
            fps=fps,
            native_audio_timing=native_audio_timing,
        )
        return io.NodeOutput(trimmed.values[0], trimmed.values[1], preview_decoder)


def _register_h3_generation(
    project_dir: Path,
    safe_name: str,
    info: dict,
    segment_index: int,
    generation: int,
    target_media: Path,
    continuity_mode: str,
    sampling_pass: str,
    seed: int,
    *,
    reset_versions: bool = False,
) -> None:
    manifest_path = project_dir / "project.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Unable to update invalid H3 project manifest {manifest_path}: {error}"
            ) from error
        if not isinstance(manifest, dict):
            raise ValueError(f"H3 project manifest must be an object: {manifest_path}")
    else:
        manifest = {}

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
    segments = manifest.setdefault("segments", {})
    if not isinstance(segments, dict):
        segments = {}
        manifest["segments"] = segments
    segment_key = str(int(segment_index))
    segment_manifest = segments.setdefault(segment_key, {})
    if not isinstance(segment_manifest, dict):
        segment_manifest = {}
        segments[segment_key] = segment_manifest
    versions = segment_manifest.setdefault("generations", {})
    if not isinstance(versions, dict):
        versions = {}
        segment_manifest["generations"] = versions
    generation_manifest = {
        "video": target_media.name,
        "continuity_mode": continuity_mode,
        "seed": int(seed),
        "sampling_pass": sampling_pass,
        "updated_at": time.time(),
    }
    task_mode: str | None = None
    task_segments = manifest.get("task_segments", [])
    if isinstance(task_segments, list) and 0 <= int(segment_index) < len(task_segments):
        task_segment = task_segments[int(segment_index)]
        if isinstance(task_segment, dict):
            task_mode = str(task_segment.get("task_mode", "default"))
            generation_manifest["task_mode"] = task_mode
            for field in ("source_task_index", "window_members", "window_settings"):
                if field in task_segment:
                    generation_manifest[field] = task_segment[field]
    if reset_versions:
        versions.clear()
    versions[str(generation)] = generation_manifest
    segment_manifest["active_generation"] = generation
    segment_manifest["continuity_mode"] = continuity_mode
    if task_mode is not None:
        segment_manifest["task_mode"] = task_mode
    segment_manifest["updated_at"] = time.time()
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
        raise RuntimeError(f"Failed to save H3 project manifest: {error}") from error


class EasyTelaArtifact(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy telaArtifact",
            category="Easy Media/Internal",
            is_dev_only=True,
            not_idempotent=True,
            inputs=[
                io.String.Input("project_name"),
                TYPE_TRACKS_INFO.Input("tracks_info"),
                io.Custom(io_type="EASY_TELA_TASK").Input("task"),
                io.Custom(io_type="EASY_TELA_RESULT").Input("result"),
                io.Combo.Input("project_save", options=["new", "override"], default="new"),
                io.Boolean.Input("reset_versions", default=False),
                io.Boolean.Input("last_segment", default=False),
                io.Int.Input("timeline_frames", default=0, min=0, optional=True),
            ],
            hidden=[io.Hidden.extra_pnginfo],
            outputs=[io.String.Output("project_name")],
        )

    @classmethod
    def execute(
        cls,
        project_name: str,
        tracks_info: dict,
        task: dict,
        result: dict,
        project_save: str = "new",
        reset_versions: bool = False,
        last_segment: bool = False,
        timeline_frames: int = 0,
    ) -> io.NodeOutput:
        from ..utils.h3_project import clear_h3_project_segments_from
        from ..utils.video import ffprobe_info

        root = Path(folder_paths.get_output_directory()).resolve()
        staging = root / "easy_media" / ".tela-staging"
        relative = Path(result["staged_path"])
        source = root / relative
        job = result.get("job_id")
        if (
            not job
            or result.get("version") != 1
            or relative.is_absolute()
            or source.parent != staging
            or source.resolve() != source
            or not source.is_file()
            or not re.fullmatch(r"[a-f0-9]{32}-[a-f0-9]{64}\.mp4", relative.name)
        ):
            raise ValueError(f"Tela {job} 暂存文件无效。")
        pending = source
        backup = None
        try:
            probe = ffprobe_info(str(source))
            if (
                not probe.get("has_video")
                or not probe.get("has_audio")
                or [probe.get("width"), probe.get("height")] != task["output_size"]
                or probe.get("frame_count") != task["frames"]
                or probe.get("fps") != 24
            ):
                raise ValueError("请检查 ffprobe、视频尺寸、帧数、帧率和音轨。")
            prefix = task.get("extend", {}).get("frames", 0)
            if prefix and not timeline_frames:
                raise ValueError("Tela 上下文缺少时间线长度。")
            if timeline_frames + prefix > task["frames"]:
                raise ValueError("Tela 返回的视频短于所需的时间线。")
            if 0 < timeline_frames < task["frames"]:
                from ..utils.h3_tela import trim_tela_video

                trim_tela_video(source, timeline_frames, task["output_size"], prefix)
            info = parse_tracks_info(tracks_info)
            name = safe_h3_project_name(project_name)
            directory = root / "easy_media" / "projects" / name
            directory.mkdir(parents=True, exist_ok=True)
            index = int(task["segment_index"])
            versions = tela_versions(directory, index)
            if project_save not in ("new", "override") or (reset_versions and project_save != "override"):
                raise ValueError("无效的项目保存方式。")
            replace = project_save == "override"
            generation = choose_h3_generation(
                directory,
                index,
                replace,
                preserve_generations=None if replace else map(int, versions),
            )
            target = directory / f"video_{index}_{generation}.mp4"
            if target.exists():
                backup = source.with_suffix(".previous")
                target.replace(backup)
            source.replace(target)
            pending = target
            _register_h3_generation(
                directory,
                name,
                info,
                index,
                generation,
                target,
                "context_window" if "window" in task else "context" if prefix else "shot",
                "single" if task["sampling_mode"] == "single" else "second",
                task["seed"],
                reset_versions=reset_versions,
            )
        except Exception as error:
            if backup is not None and backup.exists():
                backup.replace(target)
            if pending == source or backup is None:
                pending.unlink(missing_ok=True)
            raise RuntimeError(f"Tela {job} 片段保存失败，远程任务已保留。{error}") from error

        # Only discard obsolete media after the new manifest is durable.
        try:
            if backup is not None:
                backup.unlink()
            if replace:
                obsolete = set(versions) if reset_versions else set()
                obsolete.add(str(generation))
                for number in obsolete:
                    if not number.isdecimal():
                        continue
                    for prefix in (
                        "video", "audio", "locked_audio", "context_latent", "context_latent_low",
                        "render_latent", "render_conditioning", "context_conditioning",
                    ):
                        for path in directory.glob(f"{prefix}_{index}_{number}.*"):
                            if path != target:
                                path.unlink()
                if reset_versions and last_segment:
                    clear_h3_project_segments_from(name, index + 1, root)
        except (OSError, ValueError, RuntimeError) as error:
            log_node_info("Tela", f"片段已保存，旧文件清理失败：{error}")
        notify_multitrack_project_refresh(getattr(cls, "hidden", None), name, "after_save", index)
        return io.NodeOutput(name)


class EasyH3ProjectArtifact(io.ComfyNode):
    """Save one video or audio segment and its continuity latent."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3ProjectArtifact",
            display_name="H3 Project Artifact",
            category="EasyUse/Minimax/dev",
            description="Internal H3 project artifact writer.",
            inputs=[
                io.String.Input("project_name"),
                io.Combo.Input(
                    "project_save",
                    options=["new", "override"],
                    default="new",
                ),
                io.Int.Input("segment_index", min=0),
                io.Latent.Input("context_latent"),
                io.Latent.Input("context_latent_low", optional=True),
                io.String.Input("video_path", default="", optional=True),
                TYPE_TRACKS_INFO.Input("tracks_info"),
                io.Combo.Input(
                    "continuity_mode",
                    options=["shot", "context", "context_drift", "context_swap"],
                    default="shot",
                ),
                io.Combo.Input(
                    "sampling_pass",
                    options=["single", "first", "second"],
                    default="single",
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    step=1,
                    optional=True,
                ),
                io.AnyType.Input("previous", optional=True),
                io.Audio.Input("audio", optional=True),
                io.Boolean.Input("geiru_drop", default=False, optional=True),
                io.Int.Input("geiru_context_frames", default=0, min=0, optional=True),
                io.Latent.Input("render_latent", optional=True),
                io.Conditioning.Input("conditioning", optional=True),
                io.String.Input("context_length", default="22", optional=True),
                io.String.Input("joint_metadata", default="", optional=True),
                io.String.Input("preview_decoder", default="", optional=True),
                io.Vae.Input("vae", optional=True),
                io.Vae.Input("audio_vae", optional=True),
                io.Int.Input("render_trim_frames", default=0, min=0, optional=True),
                io.Int.Input("render_valid_frames", min=1, optional=True),
            ],
            hidden=[io.Hidden.extra_pnginfo],
            outputs=[io.String.Output("project_name")],
            is_output_node=True,
            not_idempotent=True,
            is_dev_only=True
        )

    @classmethod
    def execute(
        cls,
        project_name: str,
        project_save: str,
        segment_index: int,
        context_latent: dict[str, Any],
        tracks_info: dict[str, Any],
        continuity_mode: str = "shot",
        sampling_pass: str = "single",
        seed: int = 0,
        context_latent_low: dict[str, Any] | None = None,
        previous: Any | None = None,
        video_path: str = "",
        audio: dict[str, Any] | None = None,
        geiru_drop: bool = False,
        geiru_context_frames: int = 0,
        render_latent: dict[str, Any] | None = None,
        context_length: str = "22",
        joint_metadata: str = "",
        preview_decoder: str = "",
        vae: Any | None = None,
        audio_vae: Any | None = None,
        render_trim_frames: int = 0,
        render_valid_frames: int | None = None,
        conditioning: list[Any] | None = None,
    ) -> io.NodeOutput:
        del previous
        safe_name = safe_h3_project_name(project_name)
        output_dir = Path(folder_paths.get_output_directory()).resolve()
        project_dir = output_dir / "easy_media" / "projects" / safe_name
        project_dir.mkdir(parents=True, exist_ok=True)
        if project_save not in {"new", "override"}:
            raise ValueError("project_save must be 'new' or 'override'")
        if sampling_pass not in {"single", "first", "second"}:
            raise ValueError("sampling_pass must be 'single', 'first', or 'second'")
        continuity_mode = str(continuity_mode).lower()
        if continuity_mode not in {"shot", "context", "context_drift", "context_swap", "context_window"}:
            raise ValueError(
                f"Unsupported project continuity mode: {continuity_mode}"
            )
        if continuity_mode == "context_swap":
            continuity_mode = "context_drift"
        manifest_path = project_dir / "project.json"
        if project_dir.is_symlink() or manifest_path.is_symlink():
            raise ValueError("Project paths must not be symbolic links")
        original_manifest = manifest_path.read_text(encoding="utf-8") if manifest_path.exists() else None
        manifest = json.loads(original_manifest) if original_manifest is not None else {}
        if not isinstance(manifest, dict):
            raise ValueError(f"H3 project manifest must be an object: {manifest_path}")
        parsed_joint = json.loads(joint_metadata) if joint_metadata else {}
        if not isinstance(parsed_joint, dict):
            raise ValueError("joint_metadata must be a JSON object")
        generation = choose_h3_generation(project_dir, int(segment_index), project_save == "override")
        info = parse_tracks_info(tracks_info)
        audio_only = (info["width"], info["height"]) == (32, 32)
        source_video = None

        with tempfile.TemporaryDirectory(prefix=".save-h3-segment-", dir=project_dir) as temporary:
            staging = Path(temporary)
            artifacts: dict[Path, Path] = {}
            if audio_only:
                target_media = project_dir / f"audio_{int(segment_index)}_{generation}.wav"
                save_h3_audio(audio, staging / target_media.name)
            else:
                source_video = _h3_project_source_path(str(video_path), output_dir)
                if not source_video.is_file():
                    raise FileNotFoundError(f"Staged H3 video was not found: {source_video}")
                target_media = project_dir / f"video_{int(segment_index)}_{generation}{source_video.suffix or '.mp4'}"
                shutil.copyfile(source_video, staging / target_media.name)
            artifacts[target_media] = staging / target_media.name

            target_context_latent = project_dir / f"context_latent_{int(segment_index)}_{generation}.safetensors"
            target_context_latent_low = None
            target_render_latent = None
            render_latent_hash = None
            render_latent_streams = None
            if context_latent_low is not None:
                target_context_latent_low = project_dir / f"context_latent_low_{int(segment_index)}_{generation}.safetensors"
                with log_stage_time(
                    "MultiTrack Project", f"{safe_name} / segment {segment_index} / save_latent_low",
                    synchronize=synchronize_execution_device,
                ):
                    save_h3_latent(context_latent_low, staging / target_context_latent_low.name)
                artifacts[target_context_latent_low] = staging / target_context_latent_low.name

            if render_latent is not None:
                target_render_latent = project_dir / f"render_latent_{int(segment_index)}_{generation}.safetensors"
                staged_render = staging / target_render_latent.name
                render_latent_streams = h3_latent_stream_summary(render_latent)["streams"]
                if render_valid_frames is not None:
                    if not render_latent_streams or len(render_latent_streams[0]["shape"]) != 5:
                        raise ValueError("H3 render_latent must include a 5D video stream")
                    parsed_joint = realized_context_span_metadata(
                        parsed_joint,
                        trim_frames=render_trim_frames,
                        valid_frames=render_valid_frames,
                        sampled_video_steps=render_latent_streams[0]["shape"][2],
                        sampled_audio_ticks=(
                            render_latent_streams[1]["shape"][-1] if len(render_latent_streams) > 1 else 0
                        ),
                    )
                with log_stage_time(
                    "MultiTrack Project", f"{safe_name} / segment {segment_index} / save_render_latent",
                    synchronize=synchronize_execution_device,
                ):
                    save_h3_latent(render_latent, staged_render)
                render_latent_hash = h3_artifact_file_sha256(staged_render)
                artifacts[target_render_latent] = staged_render

            # Only an aligned final AV span can reproduce the delivered tail.
            render_context_frames = min(int(context_length or 22), int(parsed_joint.get("valid_frame_end_exclusive") or 0))
            reuse_render = (
                target_render_latent is not None and render_valid_frames is not None
                and sampling_pass == "single" and parsed_joint.get("sampling_mode") == "single"
                and parsed_joint.get("direct_latent_context_extractable") is True
                and parsed_joint.get("video_cut_aligned") is True
                and render_latent_streams is not None and len(render_latent_streams) >= 2
                and render_context_frames in H3_CONTEXT_OVERLAP_OPTIONS
            )
            if not reuse_render:
                with log_stage_time(
                    "MultiTrack Project", f"{safe_name} / segment {segment_index} / save_latent_high",
                    synchronize=synchronize_execution_device,
                ):
                    high_context = (
                        context_latent if sampling_pass == "first" else
                        trim_motion_context_latent(context_latent, context_length=context_length or "22")
                    )
                    save_h3_latent(high_context, staging / target_context_latent.name)
                artifacts[target_context_latent] = staging / target_context_latent.name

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
            segments = manifest.setdefault("segments", {})
            if not isinstance(segments, dict):
                segments = {}
                manifest["segments"] = segments
            segment_key = str(int(segment_index))
            segment_manifest = segments.setdefault(segment_key, {})
            if not isinstance(segment_manifest, dict):
                segment_manifest = {}
                segments[segment_key] = segment_manifest
            versions = segment_manifest.setdefault("generations", {})
            if not isinstance(versions, dict):
                versions = {}
                segment_manifest["generations"] = versions
            generation_manifest = {
                **({"render_context_frames": render_context_frames} if reuse_render else
                   {"context_latent": target_context_latent.name}),
                ("audio" if audio_only else "video"): target_media.name,
                "continuity_mode": continuity_mode,
                "seed": int(seed),
                "sampling_pass": sampling_pass,
                "updated_at": time.time(),
            }
            if sampling_pass == "first":
                generation_manifest["first_pass_full_span"] = True
            if geiru_drop:
                generation_manifest["geiru_drop"] = True
                if geiru_context_frames:
                    generation_manifest["geiru_context_frames"] = int(geiru_context_frames)
            task_mode: str | None = None
            task_segments = manifest.get("task_segments", [])
            if isinstance(task_segments, list) and 0 <= int(segment_index) < len(task_segments):
                task_segment = task_segments[int(segment_index)]
                if isinstance(task_segment, dict):
                    task_mode = str(task_segment.get("task_mode", "default"))
                    generation_manifest["task_mode"] = task_mode
                    for field in ("source_task_index", "window_members", "window_settings"):
                        if field in task_segment:
                            generation_manifest[field] = task_segment[field]
            if target_context_latent_low is not None:
                generation_manifest["context_latent_low"] = (
                    target_context_latent_low.name
                )
            parent_manifest = None
            if (
                continuity_mode in {"context", "context_drift"}
                and int(segment_index) > 0
                and isinstance(segments.get(str(int(segment_index) - 1)), dict)
            ):
                prev_segment = segments[str(int(segment_index) - 1)]
                prev_active = prev_segment.get("active_generation")
                if prev_active is not None:
                    generation_manifest["parent_segment_index"] = int(segment_index) - 1
                    generation_manifest["parent_generation_id"] = int(prev_active)
                    parent_versions = prev_segment.get("generations")
                    if isinstance(parent_versions, dict):
                        parent_manifest = parent_versions.get(str(prev_active))
            protected = {
                "render_conditioning", "context_conditioning", "render_context_frames",
                "context_latent", "context_latent_low", "video", "audio", "render_latent",
                "render_latent_hash", "parent_segment_index", "parent_generation_id", "parent_render_latent_hash",
                "continuity_mode",
            }
            generation_manifest.update({
                key: value for key, value in parsed_joint.items()
                if key not in protected and value is not None
            })
            if target_render_latent is not None:
                generation_manifest["render_latent"] = target_render_latent.name
                generation_manifest["render_latent_hash"] = render_latent_hash
                generation_manifest["latent_streams"] = render_latent_streams
                generation_manifest["latent_stage"] = (
                    "first_pass" if sampling_pass == "first" else "final"
                )
                generation_manifest["joint_decode"] = True
                if continuity_mode == "context" and isinstance(parent_manifest, dict):
                    parent_hash = matching_h3_parent_render_hash(
                        project_dir, parent_manifest, generation_manifest, render_latent,
                    )
                    if parent_hash is not None:
                        generation_manifest["parent_render_latent_hash"] = parent_hash
                if preview_decoder:
                    generation_manifest["preview_decoder"] = str(preview_decoder)
                if vae is not None and not generation_manifest.get("video_vae_id"):
                    generation_manifest["video_vae_id"] = h3_vae_fingerprint(vae)
                if audio_vae is not None and not generation_manifest.get("audio_vae_id"):
                    generation_manifest["audio_vae_id"] = h3_vae_fingerprint(audio_vae)
            if conditioning is not None:
                field = "render_conditioning" if target_render_latent is not None else "context_conditioning"
                filename = f"{field}_{int(segment_index)}_{generation}.safetensors"
                save_project_conditioning(conditioning, staging / filename)
                artifacts[project_dir / filename] = staging / filename
                generation_manifest[field] = filename
            versions[str(generation)] = generation_manifest
            segment_manifest["active_generation"] = generation
            segment_manifest["continuity_mode"] = continuity_mode
            if task_mode is not None:
                segment_manifest["task_mode"] = task_mode
            segment_manifest["updated_at"] = time.time()
            obsolete = {
                target_context_latent,
                project_dir / f"render_conditioning_{int(segment_index)}_{generation}.safetensors",
                project_dir / f"context_conditioning_{int(segment_index)}_{generation}.safetensors",
                *project_dir.glob(f"video_{int(segment_index)}_{generation}.*"),
                *project_dir.glob(f"audio_{int(segment_index)}_{generation}.*"),
                project_dir / f"locked_audio_{int(segment_index)}_{generation}.wav",
                project_dir / f"context_latent_low_{int(segment_index)}_{generation}.safetensors",
                project_dir / f"render_latent_{int(segment_index)}_{generation}.safetensors",
            } - artifacts.keys()
            # Other saved generations can share context or media files.
            referenced = {
                project_dir / name
                for segment in segments.values() if isinstance(segment, dict)
                if isinstance(other_versions := segment.get("generations"), dict)
                for version in other_versions.values() if isinstance(version, dict)
                for field in (
                    "video", "audio", "locked_audio", "context_latent", "context_latent_low",
                    "render_latent", "render_conditioning", "context_conditioning",
                )
                if isinstance(name := version.get(field), str)
            }
            publish_h3_project_artifacts(
                manifest_path, original_manifest, manifest, staging, artifacts,
                overwrite=True, obsolete=obsolete - referenced,
            )
        if source_video is not None and source_video != target_media:
            try:
                source_video.unlink(missing_ok=True)
            except OSError as error:
                log_node_info("MultiTrack Project", f"Unable to remove staged video {source_video.name}: {error}")
        if audio_only:
            log_node_info("MultiTrack Project", f"Saved audio segment {segment_index}: {target_media.name}")
        # Refresh only after both the media move and the atomic manifest update
        # have completed.  Refreshing from H3SegmentSaveEnd races this artifact
        # writer and makes a new/empty project appear to contain no videos.
        notify_multitrack_project_refresh(
            getattr(cls, "hidden", None), safe_name, "after_save", segment_index
        )
        return io.NodeOutput(safe_name)




class EasyMiniMaxH3ToVideo(io.ComfyNode):

    @classmethod
    def fingerprint_inputs(cls, **kwargs: Any) -> str | float:
        options = Ref2VAOptions.parse(kwargs.get("ref2va_mode"))
        return float("nan") if options.disable_ref_cache else options.signature

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy minimaxH3ToVideo",
            display_name="MiniMax H3 To Video",
            category=CATEGORY_MINIMAX,
            description=(
                "Create MiniMax H3 reference, first/last-frame, or last-frame-only "
                "video conditioning. "
                "IMAGE batches and media lists are expanded automatically."
            ),
            is_input_list=True,
            enable_expand=True,
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae"),
                io.Vae.Input("audio_vae", optional=True),
                io.Image.Input("images", optional=True),
                io.Audio.Input("audios", optional=True),
                io.Video.Input("videos", optional=True),
                io.String.Input(
                    "prompt", default="", multiline=True, dynamic_prompts=True
                ),
                io.Combo.Input(
                    "mode",
                    options=["reference", "multi_frames", "last_frame"],
                    default="reference",
                ),
                io.Int.Input(
                    "width",
                    default=1344,
                    min=32,
                    max=comfy_nodes.MAX_RESOLUTION,
                    step=32,
                ),
                io.Int.Input(
                    "height",
                    default=768,
                    min=32,
                    max=comfy_nodes.MAX_RESOLUTION,
                    step=32,
                ),
                io.Int.Input(
                    "length",
                    default=124,
                    min=5,
                    max=3600,
                    step=17,
                    tooltip="Frame count at 24 fps, snapped up to the model's 17k+5 grid (124 = ~5s; trained range is ~124-362, longer is untested)",
                ),
                io.Int.Input(
                    "locked_video_timing_frames",
                    default=0,
                    min=0,
                    max=3600,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Internal locked-video driving span. When set, reference "
                        "video frames are distributed uniformly over this timeline."
                    ),
                ),
                io.Combo.Input(
                    "ref_image_size",
                    options=["match", "max"],
                    default="match",
                    tooltip=(
                        f"{REF_IMAGE_SIZE_TOOLTIP} CodecOPSD overrides this setting and adjusts "
                        "the reference short edge to 1024–2048 px."
                    ),
                ),
                ref2va_input(),
            ],
            outputs=[
                io.Conditioning.Output("positive"),
                io.Latent.Output("latent"),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip: list[Any] | Any,
        vae: list[Any] | Any,
        audio_vae: list[Any] | Any | None = None,
        images: list[Any] | Any | None = None,
        audios: list[Any] | Any | None = None,
        videos: list[Any] | Any | None = None,
        prompt: list[str] | str = "",
        mode: list[str] | str = "reference",
        width: list[int] | int = 1344,
        height: list[int] | int = 768,
        length: list[int] | int = 124,
        locked_video_timing_frames: list[int] | int = 0,
        ref_image_size: list[str] | str = "match",
        ref2va_mode: list[dict[str, Any]] | dict[str, Any] | str | None = None,
    ) -> io.NodeOutput:
        selected_mode = str(_first_input(mode, "reference"))
        frame_modes = {"multi_frames", "last_frame"}
        if selected_mode not in {"reference", *frame_modes}:
            raise ValueError(
                "mode must be 'reference', 'multi_frames', or 'last_frame'"
            )

        selected_clip = _first_input(clip)
        selected_vae = _first_input(vae)
        selected_audio_vae = _first_input(audio_vae)
        prompt_text = str(_first_input(prompt, ""))
        target_width = int(_first_input(width, 1344))
        target_height = int(_first_input(height, 768))
        target_length = int(_first_input(length, 124))
        locked_timing_frames = int(_first_input(locked_video_timing_frames, 0))
        expanded_images = expand_image_inputs(images)
        video_inputs = flatten_media_inputs(videos)
        standalone_audios = _audio_inputs(audios)
        graph = GraphBuilder()
        try:
            import comfy.utils
        except ImportError as error:
            raise RuntimeError("ComfyUI progress utilities are unavailable") from error
        progress_total = max(
            1,
            len(expanded_images) + len(video_inputs) + len(standalone_audios) + 1,
        )
        progress = comfy.utils.ProgressBar(progress_total)
        progress_value = 0

        def advance_progress(count: int = 1) -> None:
            nonlocal progress_value
            progress_value = min(progress_total, progress_value + count)
            progress.update_absolute(progress_value, progress_total)

        has_audio_or_video = bool(video_inputs or standalone_audios)
        has_media = bool(expanded_images or has_audio_or_video)
        use_frame_subgraph = selected_mode in frame_modes and not has_audio_or_video
        if use_frame_subgraph or not has_media:
            node_inputs: dict[str, Any] = {
                "clip": selected_clip,
                "vae": selected_vae,
                "prompt": prompt_text,
                "width": target_width,
                "height": target_height,
                "length": target_length,
            }
            if selected_mode == "multi_frames" and expanded_images:
                node_inputs["first_frame"] = expanded_images[0]
            if selected_mode == "last_frame" and expanded_images:
                node_inputs["last_frame"] = expanded_images[-1]
            elif len(expanded_images) > 1:
                node_inputs["last_frame"] = expanded_images[-1]
            for _ in expanded_images:
                advance_progress()
            conditioning = graph.node(
                "MiniMaxH3ImageToVideo",
                id="conditioning",
                **node_inputs,
            )
        else:
            media_limits = (
                ("images", len(expanded_images), MAX_REF_IMAGES),
                ("videos", len(video_inputs), MAX_REF_VIDEOS),
                ("audios", len(standalone_audios), MAX_REF_AUDIOS),
            )
            for media_name, media_count, media_limit in media_limits:
                if media_count > media_limit:
                    raise ValueError(
                        f"reference mode supports at most {media_limit} {media_name}"
                    )

            if standalone_audios and selected_audio_vae is None:
                raise ValueError(
                    "audio_vae is required when reference audio is provided"
                )
            node_inputs = {
                "clip": selected_clip,
                "vae": selected_vae,
                "audio_vae": selected_audio_vae,
                "prompt": prompt_text,
                "width": target_width,
                "height": target_height,
                "length": target_length,
            }
            options = Ref2VAOptions.parse(ref2va_mode)
            encoder_id = options.encoder_for(has_video=bool(video_inputs))
            if options.vlm_bf16:
                node_inputs["vlm_bf16"] = True
            if options.disable_ref_cache:
                node_inputs["disable_ref_cache"] = True
            if encoder_id == REFERENCE_BRIDGE_NODE_ID:
                node_inputs["ref_image_size"] = str(_first_input(ref_image_size, "match"))
            if locked_timing_frames > 0:
                node_inputs["locked_video_timing_frames"] = locked_timing_frames
            for index, image in enumerate(expanded_images):
                node_inputs[f"ref_image_{index}"] = image
                advance_progress()
            for index, video in enumerate(video_inputs):
                components = graph.node(
                    "GetVideoComponents",
                    id=f"video_components_{index}",
                    video=video,
                )
                node_inputs[f"ref_video_{index}"] = components.out(0)
                if getattr(video, "easy_media_reference_fps", None) is not None:
                    node_inputs[f"ref_video_fps_{index}"] = components.out(2)
                if components.out(1) is not None:
                    node_inputs[f"ref_video_audio_{index}"] = components.out(1)
                advance_progress()
            for index, audio in enumerate(standalone_audios):
                node_inputs[f"ref_audio_{index}"] = audio
                advance_progress()
            conditioning = graph.node(
                encoder_id,
                id="conditioning",
                **node_inputs,
            )

        advance_progress()
        return io.NodeOutput(
            conditioning.out(0),
            conditioning.out(1),
            expand=graph.finalize(),
        )


class EasyRemoveH3MotionContextLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy removeH3MotionContextLatent",
            display_name="!!Remove h3 motion context latent",
            category=CATEGORY_MINIMAX,
            description=(
                "Remove H3 Motion Context latent files after a loop finishes. "
                "The path is a file prefix relative to ComfyUI's output directory."
            ),
            inputs=[
                io.String.Input(
                    "filename_path",
                    default="h3_context/clip",
                    tooltip=(
                        "File prefix relative to the output directory. Slashes select "
                        "subdirectories; h3_context/clip removes files beginning with "
                        "clip inside output/h3_context."
                    ),
                ),
                io.AnyType.Input("input"),
            ],
            outputs=[io.AnyType.Output("output"), io.Int.Output("deleted_count")],
            is_output_node=True,
            not_idempotent=True,
        )

    @classmethod
    def execute(cls, input, filename_path: str = "h3_context/clip") -> io.NodeOutput:
        deleted_count = remove_output_files_by_prefix(
            folder_paths.get_output_directory(),
            filename_path,
        )
        return io.NodeOutput(input, deleted_count)
