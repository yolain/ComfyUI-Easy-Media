from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import folder_paths
import nodes as comfy_nodes
from comfy_api.latest import InputImpl, io
from comfy_execution.graph_utils import ExecutionBlocker, GraphBuilder, is_link
from comfy.utils import ProgressBar

from ..modules.motion_context.core import FPS as H3_NATIVE_FPS, motion_context_frame_count
from ..modules.motion_context.detail import (
    H3_CONTEXT_TAIL_NOISE_MAX, add_h3_shot_anchor, first_h3_video_token, patch_h3_context_tail_noise,
)
from ..modules.motion_context.joint_decode import compute_upstream_loader_signature
from ..modules.motion_context.planner import H3_FRAME_STEP, align_h3_context_chain, plan_context_span
from ..utils import instrument_node_timing, log_node_info
from ..utils.h3_first_pass_cache import h3_first_pass_cache_key, load_h3_first_pass, save_h3_first_pass
from ..utils.h3_presets import get_h3_preset_keys, load_h3_presets, select_h3_preset
from ..utils.h3_project import (
    H3_CONTEXT_WINDOW_DEFAULT_CONTINUATION,
    H3_CONTEXT_WINDOW_DEFAULT_OVERLAP,
    H3_CONTEXT_WINDOW_MODE,
    clear_h3_project_segments_from,
    compact_h3_task_segments,
    compose_h3_project_video,
    h3_active_segment_is_passthrough,
    h3_context_latent_frame_count,
    h3_context_overlap_frames,
    h3_context_window_groups,
    h3_context_window_length,
    h3_generation_mode,
    h3_joint_decode_enabled,
    h3_locked_audio_track,
    h3_locked_video_track,
    h3_project_combine_fingerprint,
    h3_project_combine_needs_model_loader,
    minimax_frame_count,
    h3_project_filename_prefix,
    h3_render_context_source,
    h3_second_pass_dimensions,
    h3_vae_file_identity,
    has_h3_context_latent,
    has_h3_first_pass_checkpoint,
    h3_task_entries,
    h3_task_is_passthrough,
    h3_task_type,
    initialize_h3_project,
    parse_tracks_info,
    crop_h3_window_locked_audio,
    crop_multitrack_project_media,
    prepare_multitrack_project_media,
    prepare_multitrack_project_task_info,
    safe_h3_project_name,
    select_h3_task_entries,
    validate_h3_project_outputs,
    validate_h3_window_restart,
)
from ..utils.h3_ref2va import Ref2VAOptions, ref2va_input
from ..utils.h3_tela import (
    encode_tela_references, tela_audio_lock, tela_engine, tela_policy, tela_route, tela_task,
    tela_extend_task, tela_previous_video, tela_second_loader,
)
from ..utils.minimax import flatten_media_inputs
from ..utils.models import detect_turbo_lora_from_prompt, detect_turbo_model
from ..utils.project_events import notify_multitrack_project_refresh, project_event_sender, send_project_event
from ..utils.project_memory import (
    BOUNDARY_META,
    SEGMENT_META,
    install_project_memory_cleanup,
)
from ..utils.prompt_builder import shift_h3_shot_timestamps
from ..utils.refmods import (
    REFMOD_OUTPUT_INDEX,
    RefModLoadCache,
    task_refmod_names,
    track_refmod_fingerprint,
)
from ..utils.multitrack import (
    MULTITRACK_RUNTIME_CACHE_KEY,
    multitrack_runtime_cache,
)

if TYPE_CHECKING:
    from comfy_api.latest import Input


TYPE_FAST_MODEL_LOADER = io.Custom(io_type="FAST_MODEL_LOADER")
TYPE_TRACKS_INFO = io.Custom(io_type="TRACKS_INFO")
TYPE_PROJECT_DATA = io.Custom(io_type="PROJECT_DATA")
TYPE_H3_PROJECT_STATIC_DATA = io.Custom(io_type="H3_PROJECT_STATIC_DATA")
H3_CONTEXT_CONTINUITY_MODES = {"context", "context_drift", "context_swap"}
H3_DEFAULT_UPSCALE_BY = 1.4
H3_CONTEXT_SOURCE_FRAMES = 22


def _first_input(value: Any, default: Any = None) -> Any:
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    return value if value is not None else default


def _h3_continuity_mode(entry: dict[str, Any]) -> str:
    task = entry.get("task", {})
    content = task.get("content", {}) if isinstance(task, dict) else {}
    mode = str(content.get("continuity_mode", "shot")).lower() if isinstance(content, dict) else "shot"
    return "context" if mode == "context_test" else mode


def _h3_detail_anchor_roots(
    groups: list[list[tuple[int, dict[str, Any]]]], info: dict[str, Any],
) -> dict[int, int]:
    """Track the clean first shot across adjacent, ordinary joint Context segments."""
    roots: dict[int, int] = {}
    root = None
    previous_end = None
    for index, group in enumerate(groups):
        _, entry = group[0]
        mode = _h3_continuity_mode(entry)
        content = entry.get("task", {}).get("content", {})
        if (
            len(group) != 1 or mode not in {"shot", "context"}
            or h3_task_is_passthrough(entry) or h3_locked_video_track(entry, info) is not None
            or not h3_joint_decode_enabled(content)
        ):
            root = None
        elif mode == "shot" or index == 0:
            root = index
        elif entry["start_frame"] != previous_end:
            root = None
        elif root is not None:
            roots[index] = root
        previous_end = entry["end_frame"]
    return roots


def _align_h3_project_context_groups(
    groups: list[list[tuple[int, dict[str, Any]]]], info: dict[str, Any], *, geiru_drop: bool,
) -> dict[int, list[int]]:
    """Apply one timeline plan before selecting a batch or resuming a segment."""
    aligned_ranges: dict[int, list[int]] = {}
    chain: list[int] = []

    def align_chain() -> None:
        if len(chain) < 2:
            return
        entries = [groups[index][0][1] for index in chain]
        boundaries = [entries[0]["start_frame"], *(entry["end_frame"] for entry in entries)]
        terminal_end_limit = None
        if chain[-1] == len(groups) - 1:
            original_end = boundaries[-1]
            terminal_end_limit = original_end + H3_FRAME_STEP - 1
            extended = {**entries[-1], "end_frame": terminal_end_limit}
            if h3_locked_audio_track(extended, info) or h3_locked_video_track(extended, info):
                terminal_end_limit = original_end
        cuts = align_h3_context_chain(
            boundaries,
            [0, *(h3_context_overlap_frames(entry["task"].get("content")) for entry in entries[1:])],
            geiru_drop=geiru_drop,
            terminal_end_limit=terminal_end_limit,
            continuity_modes=[_h3_continuity_mode(entry) for entry in entries],
        ) or boundaries
        for index, start, end in zip(chain, cuts, cuts[1:]):
            source, entry = groups[index][0]
            groups[index] = [(source, {**entry, "start_frame": start, "end_frame": end})]
            aligned_ranges[index] = [start, end]

    for index, group in enumerate(groups):
        _, entry = group[0]
        mode = _h3_continuity_mode(entry)
        eligible = (
            len(group) == 1
            and not h3_task_is_passthrough(entry)
            and h3_locked_audio_track(entry, info) is None
            and h3_locked_video_track(entry, info) is None
        )
        if (
            eligible and mode in H3_CONTEXT_CONTINUITY_MODES and chain
            and groups[chain[-1]][0][1]["end_frame"] == entry["start_frame"]
        ):
            chain.append(index)
        else:
            align_chain()
            chain = [index] if eligible and (mode == "shot" or (index == 0 and mode in H3_CONTEXT_CONTINUITY_MODES)) else []
    align_chain()
    return aligned_ranges


def _raw_project_input(value: Any) -> Any:
    """Unwrap list inputs without splitting a raw graph link."""
    if is_link(value):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 1 and is_link(value[0]):
        return value[0]
    return _first_input(value)


def _hidden_project_input_link(hidden_inputs: Any, name: str) -> Any | None:
    """Recover the original prompt link after an input was materialized."""
    prompt = _first_input(getattr(hidden_inputs, "prompt", None))
    unique_id = str(_first_input(getattr(hidden_inputs, "unique_id", None), ""))
    if not isinstance(prompt, dict) or not unique_id:
        return None
    node = prompt.get(unique_id)
    if not isinstance(node, dict):
        return None
    inputs = node.get("inputs")
    if not isinstance(inputs, dict):
        return None
    value = inputs.get(name)
    return value if is_link(value) else None


def _require_minimax_h3_model(model: Any) -> None:
    """Reject project expansion for models other than ComfyUI's MiniMaxH3."""
    base_model = getattr(model, "model", None)
    model_config = getattr(base_model, "model_config", None)
    config_name = type(model_config).__name__ if model_config is not None else "unknown"
    unet_config = getattr(model_config, "unet_config", None)
    image_model = (
        unet_config.get("image_model")
        if isinstance(unet_config, dict)
        else None
    )
    if config_name != "MiniMaxH3" and image_model != "minimax_h3":
        raise ValueError(
            "easy multitrackProject currently supports only MiniMaxH3 models; "
            f"received {config_name}."
        )


def _h3_node_mapping(node_id: str) -> Any | None:
    mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {})
    return mappings.get(node_id) if isinstance(mappings, dict) else None


def _h3_project_preview_vae(loader: dict[str, Any]) -> Any:
    preview_vae = loader.get("preview_vae")
    if preview_vae is not None:
        return preview_vae
    params = loader.get("params")
    filename = params.get("preview_vae_name") if isinstance(params, dict) else None
    if not isinstance(filename, str) or filename.lower() in ("", "none"):
        return None

    from ..utils.sampling_preview import load_kj_tiny_preview_vae

    return load_kj_tiny_preview_vae(filename, _h3_node_mapping("ModelPreviewOverrideKJ"))


def _h3_required_node_defaults(node_id: str) -> dict[str, Any]:
    node_class = _h3_node_mapping(node_id)
    if node_class is None:
        return {}
    input_types = getattr(node_class, "INPUT_TYPES", None)
    if not callable(input_types):
        return {}
    try:
        schema = input_types()
    except (AttributeError, RuntimeError, TypeError) as error:
        raise RuntimeError(f"Unable to inspect {node_id} inputs: {error}") from error
    required = schema.get("required", {}) if isinstance(schema, dict) else {}
    defaults: dict[str, Any] = {}
    for name, specification in required.items():
        if (
            isinstance(specification, (list, tuple))
            and len(specification) > 1
            and isinstance(specification[1], dict)
            and "default" in specification[1]
        ):
            defaults[name] = specification[1]["default"]
        elif (
            isinstance(specification, (list, tuple))
            and specification
            and isinstance(specification[0], (list, tuple))
            and specification[0]
        ):
            defaults[name] = specification[0][0]
    return defaults


def _h3_image_resize_inputs(
    image: Any, width: int, height: int
) -> dict[str, Any]:
    node_class = _h3_node_mapping("ImageResizeKJv2")
    if node_class is None:
        raise RuntimeError(
            "Dual H3 sampling without a latent upscale model requires "
            "ImageResizeKJv2 from ComfyUI-KJNodes."
        )
    input_types = getattr(node_class, "INPUT_TYPES", None)
    schema = input_types() if callable(input_types) else {}
    required = schema.get("required", {}) if isinstance(schema, dict) else {}
    method_spec = required.get("upscale_method")
    methods = method_spec[0] if isinstance(method_spec, (list, tuple)) else []
    if "nvidia_rtx_vsr" not in methods:
        raise RuntimeError(
            "The installed ImageResizeKJv2 does not support the required "
            "nvidia_rtx_vsr upscale method."
        )
    inputs = _h3_required_node_defaults("ImageResizeKJv2")
    inputs.update(
        {
            "image": image,
            "width": width,
            "height": height,
            "upscale_method": "nvidia_rtx_vsr",
        }
    )
    return inputs


def _h3_latent_upscale_inputs(
    latent: Any,
    model_name: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    return {
        "latent": latent,
        "model_name": model_name,
        "mode": "target dimensions",
        "mode.width": width,
        "mode.height": height,
        "align": 32,
        "enable_temporal_chunking": True,
        "force_unload": True,
    }


def _h3_encode_context_media(
    graph: GraphBuilder,
    images: Any,
    audio: Any,
    vae: Any,
    audio_vae: Any,
    node_prefix: str,
    context_frames: int = 22,
) -> Any:
    """Encode a phase-aligned video suffix and the delivered audio timeline."""
    video_tail = graph.node(
        "easy h3ContextMediaTrim",
        id=f"{node_prefix}_encode_trim",
        images=images,
        audio=audio,
        trim_frames=0,
        output_frames=int(context_frames),
        phase_align_video_encode=True,
    )
    encoded_video = graph.node(
        "VAEEncode",
        id=f"{node_prefix}_video_encode",
        pixels=video_tail.out(0),
        vae=vae,
    )
    encoded_audio = graph.node(
        "VAEEncodeAudio",
        id=f"{node_prefix}_audio_encode",
        audio=video_tail.out(1),
        vae=audio_vae,
    )
    return graph.node(
        "LTXVConcatAVLatent",
        id=f"{node_prefix}_concat",
        video_latent=encoded_video.out(0),
        audio_latent=encoded_audio.out(0),
    ).out(0)


def _h3_encode_audio_context(
    graph: GraphBuilder,
    audio: Any,
    audio_vae: Any,
    trim_frames: Any,
    output_frames: Any,
    fps: float,
    pad_audio: bool,
    prefix: str,
    *, native_audio_timing: bool = False,
) -> tuple[Any, Any]:
    """Trim and encode an audio-only context without touching the video VAE."""
    trimmed = graph.node(
        "easy h3ContextMediaTrim",
        id=f"{prefix}_trim",
        audio=audio,
        trim_frames=trim_frames,
        output_frames=output_frames,
        fps=fps,
        pad_audio=pad_audio,
        **({"native_audio_timing": True} if native_audio_timing else {}),
    ).out(1)
    encoded = graph.node(
        "VAEEncodeAudio", id=f"{prefix}_encode", audio=trimmed, vae=audio_vae,
    ).out(0)
    context = graph.node(
        "easy h3AudioContextLatent", id=f"{prefix}_latent",
        audio_latent=encoded, output_frames=output_frames,
    ).out(0)
    return trimmed, context

def _timed_h3_project_graph(
    graph: GraphBuilder,
    project_name: str,
    segment_nodes: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Tag timing and segment cache lifetimes without changing node inputs."""
    expanded = graph.finalize()
    timed_types = {
        "SamplerCustomAdvanced",
        "easy h3SamplingPreviewSampler",
        "easy h3JointProxyDecode",
        "VAEEncode",
        "VAEEncodeAudio",
        "VAEDecode",
        "VAEDecodeAudio",
        "MiniMaxH3RefModApply",
    }
    persistent_media_types = {
        "easy h3ProjectStaticPrepare",
        "easy multiTrackTaskOutput",
    }
    for node_id, node in expanded.items():
        if (
            segment_nodes is not None
            and node_id in segment_nodes
            and node["class_type"] not in persistent_media_types
        ):
            node.setdefault("_meta", {})[SEGMENT_META] = segment_nodes[node_id]
            if node["class_type"] == "easy h3ProjectArtifact":
                node["_meta"][BOUNDARY_META] = True
        if node["class_type"] not in timed_types:
            continue
        target = _h3_node_mapping(node["class_type"])
        if target is not None:
            instrument_node_timing(target)
        operation = node_id.rsplit(".", 1)[-1]
        node.setdefault("_meta", {})["easy_media_timing"] = f"{project_name} / {operation}"
    if segment_nodes:
        install_project_memory_cleanup()
    return expanded

def _h3_resolve_pass_sampling(
    graph: GraphBuilder,
    *,
    pass_name: str,
    sampler: Any,
    sigmas: Any,
    preset_name: str,
    has_second_pass: bool,
    is_turbo: bool,
) -> tuple[Any, Any]:
    if preset_name == "custom" or sampler is not None or sigmas is not None:
        if sampler is None or sigmas is None:
            raise ValueError(
                f"Custom H3 {pass_name.replace('_', ' ')} sampling requires "
                "both sampler and sigmas."
            )
        return sampler, sigmas

    preset = select_h3_preset(
        load_h3_presets(),
        preset_name,
        "dual" if has_second_pass else "single",
        is_turbo,
    )
    sampler_key = "sampler_2nd" if pass_name == "second_pass" else "sampler"
    sigmas_key = "sigmas_2nd" if pass_name == "second_pass" else "sigmas"
    sampler = graph.node(
        "KSamplerSelect",
        id=f"{pass_name}_sampler",
        sampler_name=preset.get(sampler_key, preset["sampler"]),
    ).out(0)
    sigma_node = graph.node(
        "ManualSigmas",
        id=f"{pass_name}_sigmas",
        sigmas=preset.get(sigmas_key, preset["sigmas"]),
    )
    sigmas = sigma_node.out(0)
    if has_second_pass and "split_step" in preset:
        split = graph.node(
            "SplitSigmas",
            id=f"{pass_name}_split_sigmas",
            sigmas=sigmas,
            step=int(preset["split_step"]),
        )
        sigmas = split.out(1 if pass_name == "second_pass" else 0)
    return sampler, sigmas


def _h3_resolve_context_second_pass_sigmas(
    graph: GraphBuilder,
    *,
    preset_name: str,
    is_turbo: bool,
    has_custom_second_pass_sampling: bool,
) -> Any | None:
    """Build the preset-only sigma schedule used by context pass two."""
    if has_custom_second_pass_sampling or preset_name == "custom":
        return None
    preset = select_h3_preset(
        load_h3_presets(),
        preset_name,
        "dual",
        is_turbo,
    )
    context_sigmas = preset.get("sigmas_2nd_context")
    if context_sigmas is None:
        return None
    return graph.node(
        "ManualSigmas",
        id="second_pass_context_sigmas",
        sigmas=context_sigmas,
    ).out(0)


def _h3_sampling_mode_config(value: Any) -> tuple[str, dict[str, Any]]:
    """Normalize the DynamicCombo value and accept a plain legacy mode value."""
    config = _first_input(value)
    if config is None:
        return "single", {}
    if isinstance(config, str):
        config = {"sampling_mode": config}
    if not isinstance(config, dict):
        raise TypeError("sampling_mode must be a DynamicCombo configuration dictionary.")

    sampling_mode = str(_first_input(config.get("sampling_mode"), "single"))
    # Keep workflows saved with the original mode name loadable.
    if sampling_mode == "dual_selflift":
        sampling_mode = "selflift"
    if sampling_mode not in {"single", "dual", "selflift", "passthrough"}:
        raise ValueError("sampling_mode must be 'single', 'dual', 'selflift', or 'passthrough'")
    return sampling_mode, config


def _h3_tiling_config(value: Any) -> tuple[bool, int]:
    config = _first_input(value)
    if config is None:
        return False, 0
    if isinstance(config, str):
        enabled = config.lower() == "true"
        return enabled, 2 if enabled else 0
    if not isinstance(config, dict):
        raise TypeError("enabled_tiling must be a DynamicCombo configuration dictionary")
    enabled = str(_first_input(config.get("enabled_tiling"), "false")).lower() == "true"
    if not enabled:
        return False, 0
    tile_count = int(_first_input(config.get("tile_count"), 2))
    if not 2 <= tile_count <= 8:
        raise ValueError("tile_count must be between 2 and 8")
    return True, tile_count


def _h3_resolve_selflift_sigmas(
    graph: GraphBuilder,
    *,
    sigmas: Any,
    preset_name: str,
    is_turbo: bool,
) -> Any:
    """Resolve one complete schedule for the progressive SelfLift sampler."""
    if sigmas is not None:
        return sigmas
    if preset_name == "custom":
        raise ValueError(
            "selflift with the custom sampling plan requires sigmas; "
            "the sampler itself is always Euler"
        )
    preset = select_h3_preset(
        load_h3_presets(),
        preset_name,
        "single",
        is_turbo,
    )
    return graph.node(
        "ManualSigmas",
        id="selflift_sigmas",
        sigmas=preset["sigmas"],
    ).out(0)


def _h3_second_pass_model(
    value: Any,
    *,
    model: Any,
) -> Any:
    """Resolve the optional second-pass model while preserving latent compatibility."""
    model_loader = _first_input(value)
    if model_loader is None:
        return model
    if not isinstance(model_loader, dict):
        raise TypeError("model_loader_2nd must contain a FAST_MODEL_LOADER dictionary.")

    second_model = model_loader.get("model")
    if second_model is None:
        raise ValueError("model_loader_2nd is missing required component: model")
    return second_model


class EasyH3SamplingPreviewSampler(io.ComfyNode):
    """SamplerCustomAdvanced with an optional preview-VAE event callback."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3SamplingPreviewSampler",
            display_name="H3 Sampling Preview Sampler",
            category="EasyUse/Minimax/dev",
            inputs=[
                io.Noise.Input("noise"),
                io.Guider.Input("guider"),
                io.Sampler.Input("sampler"),
                io.Sigmas.Input("sigmas"),
                io.Latent.Input("latent_image"),
                io.Boolean.Input("enabled_tiling", default=False, optional=True),
                io.Int.Input(
                    "tile_count",
                    default=2,
                    min=2,
                    max=8,
                    step=1,
                    optional=True,
                ),
                io.Vae.Input("preview_vae", optional=True),
                io.String.Input("preview_node_id", default="", optional=True),
                io.Int.Input(
                    "generated_frame_count", default=1, min=1, optional=True
                ),
                io.Float.Input("preview_fps", default=24.0, min=0.01, optional=True),
                io.Int.Input("segment_index", default=0, min=0, optional=True),
                io.String.Input("sampling_pass", default="sampling", optional=True),
            ],
            outputs=[
                io.Latent.Output(display_name="output"),
                io.Latent.Output(display_name="denoised_output"),
            ],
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
        enabled_tiling: bool = False,
        tile_count: int = 2,
        preview_vae: Any | None = None,
        preview_node_id: str = "",
        generated_frame_count: int = 1,
        preview_fps: float = 24.0,
        segment_index: int = 0,
        sampling_pass: str = "sampling",
    ) -> io.NodeOutput:
        import comfy.model_management
        import comfy.nested_tensor
        import comfy.sample
        import comfy.utils
        import latent_preview

        from ..utils.sampling_preview import (
            create_preview_callback,
            preview_frame_count,
            preview_playback_fps,
        )

        latent = latent_image.copy()
        samples = comfy.sample.fix_empty_latent_channels(
            guider.model_patcher,
            latent["samples"],
            latent.get("downscale_ratio_spacial"),
            latent.get("downscale_ratio_temporal"),
        )
        latent["samples"] = samples
        sampling_guider = guider
        if enabled_tiling:
            streams = (
                list(samples.unbind())
                if getattr(samples, "is_nested", False)
                else [samples]
            )
            from ..modules.selflift.h3_tiling import tiled_model

            patched_model = tiled_model(
                guider.model_patcher,
                [tuple(stream.shape) for stream in streams],
                tile_count=int(tile_count),
            )
            sampling_guider = copy.copy(guider)
            sampling_guider.model_patcher = patched_model
            sampling_guider.model_options = patched_model.model_options

        noise_mask = latent.get("noise_mask")
        x0_output: dict[str, Any] = {}
        if preview_vae is not None and preview_node_id:
            preview_callback = create_preview_callback(
                sampling_guider.model_patcher,
                preview_vae,
                node_id=preview_node_id,
                requested_frames=preview_frame_count(generated_frame_count),
                fps=preview_playback_fps(generated_frame_count, preview_fps),
                segment_index=int(segment_index),
                sampling_pass=sampling_pass,
            )
            progress = comfy.utils.ProgressBar(int(sigmas.shape[-1]) - 1)

            def callback(step: int, x0: Any, state: Any, total: int) -> None:
                x0_output["x0"] = x0
                preview_callback(step, x0, state, total)
                progress.update_absolute(step + 1, total)
        else:
            callback = latent_preview.prepare_callback(
                sampling_guider.model_patcher,
                int(sigmas.shape[-1]) - 1,
                x0_output,
            )

        disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
        sampled = sampling_guider.sample(
            noise.generate_noise(latent),
            samples,
            sampler,
            sigmas,
            denoise_mask=noise_mask,
            callback=callback,
            disable_pbar=disable_pbar,
            seed=noise.seed,
        ).to(comfy.model_management.intermediate_device())

        output = latent.copy()
        output.pop("downscale_ratio_spacial", None)
        output.pop("downscale_ratio_temporal", None)
        output["samples"] = sampled
        if "x0" not in x0_output:
            return io.NodeOutput(output, output)

        denoised = x0_output["x0"]
        if getattr(sampled, "is_nested", False) and not getattr(
            denoised, "is_nested", False
        ):
            latent_shapes = [tensor.shape for tensor in sampled.unbind()]
            denoised = comfy.nested_tensor.NestedTensor(
                comfy.utils.unpack_latents(denoised, latent_shapes)
            )
        denoised = sampling_guider.model_patcher.model.process_latent_out(
            denoised.cpu()
        )
        denoised_output = latent.copy()
        denoised_output["samples"] = denoised
        return io.NodeOutput(output, denoised_output)



class EasyH3ProjectStaticPrepare(io.ComfyNode):
    """Resolve seed-independent model, media, and sampling resources."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3ProjectStaticPrepare",
            display_name="H3 Project Static Prepare",
            category="EasyUse/Minimax/dev",
            is_dev_only=True,
            enable_expand=True,
            inputs=[
                TYPE_FAST_MODEL_LOADER.Input("model_loader", optional=True),
                TYPE_FAST_MODEL_LOADER.Input("model_loader_2nd", optional=True),
                TYPE_TRACKS_INFO.Input("tracks_info", optional=True),
                TYPE_H3_PROJECT_STATIC_DATA.Input("project_static", optional=True),
                io.AnyType.Input(
                    "previous",
                    optional=True,
                    tooltip="Optional dependency on the previous saved segment.",
                ),
                io.Int.Input("task_start_frame", default=0, min=0, optional=True),
                io.Int.Input("task_index", default=0, min=0, optional=True),
                io.Int.Input("task_duration_frames", default=1, min=1, optional=True),
                io.Float.Input("fps", default=24.0, min=0.001, optional=True),
                io.Combo.Input("generation_mode", options=["reference", "multi_frames", "last_frame", "passthrough"], default="multi_frames", optional=True),
                io.String.Input("sampling_plan", default="light", optional=True),
                io.Combo.Input("sampling_mode", options=["single", "dual", "selflift", "passthrough"], default="single", optional=True),
                io.Sampler.Input("sampler", optional=True, raw_link=True),
                io.Sigmas.Input("sigmas", optional=True, raw_link=True),
                io.Sampler.Input("sampler_2nd", optional=True, raw_link=True),
                io.Sigmas.Input("sigmas_2nd", optional=True, raw_link=True),
                io.Boolean.Input("run_second_pass", default=False, optional=True),
                io.Boolean.Input("has_context_second_pass", default=False, optional=True),
                io.Boolean.Input("turbo_hint", default=False, optional=True),
                io.AnyType.Input("refmod_context", optional=True),
                io.AnyType.Input("window_audio_ranges", optional=True),
                io.Boolean.Input("window_member", default=False, optional=True),
                io.Boolean.Input("aligned_timing", default=False, optional=True),
            ],
            outputs=[
                TYPE_H3_PROJECT_STATIC_DATA.Output("PROJECT_STATIC"),
                TYPE_TRACKS_INFO.Output("TASK_TRACKS_INFO"),
                io.Model.Output("MODEL"), io.Model.Output("MODEL_2ND"),
                io.Clip.Output("CLIP"), io.Vae.Output("VAE"),
                io.Vae.Output("AUDIO_VAE"), io.Vae.Output("PREVIEW_VAE"),
                io.Audio.Output("LOCKED_AUDIO"),
                io.Sampler.Output("SAMPLER"), io.Sigmas.Output("SIGMAS"),
                io.Sampler.Output("SAMPLER_2ND"), io.Sigmas.Output("SIGMAS_2ND"),
                io.Sigmas.Output("CONTEXT_SIGMAS_2ND"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model_loader: Any | None = None,
        model_loader_2nd: Any | None = None,
        tracks_info: Any | None = None,
        project_static: Any | None = None,
        previous: Any | None = None,
        task_start_frame: int = 0,
        task_index: int = 0,
        task_duration_frames: int = 1,
        fps: float = 24.0,
        generation_mode: str = "multi_frames",
        sampling_plan: str = "light",
        sampling_mode: str = "single",
        sampler: Any | None = None,
        sigmas: Any | None = None,
        sampler_2nd: Any | None = None,
        sigmas_2nd: Any | None = None,
        run_second_pass: bool = False,
        has_context_second_pass: bool = False,
        turbo_hint: bool = False,
        refmod_context: dict[str, Any] | None = None,
        window_audio_ranges: list[tuple[int, int, str]] | None = None,
        window_member: bool = False,
        aligned_timing: bool = False,
    ) -> io.NodeOutput:
        del previous
        try:
            if project_static is not None:
                if not isinstance(project_static, dict):
                    raise TypeError("project_static must contain H3 project static data")
                if refmod_context is not None and "cache" not in refmod_context:
                    stamp = refmod_context.get("fingerprint")
                    cached_stamp, refmod_loader = project_static.get("_refmod_loader", (None, None))
                    if refmod_loader is None or cached_stamp != stamp:
                        refmod_loader = RefModLoadCache()
                        project_static["_refmod_loader"] = (stamp, refmod_loader)
                    refmod_context = {**refmod_context, "cache": refmod_loader}
                if window_audio_ranges is not None:
                    audio = crop_h3_window_locked_audio(
                        project_static["task_tracks_info_base"], task_start_frame,
                        task_duration_frames, fps, window_audio_ranges,
                    )
                    return io.NodeOutput(
                        project_static, None, None, None, None, None, None, None,
                        audio, None, None, None, None, None,
                    )
                segment_cache = project_static.get("_segment_cache")
                segment_cache_key = (
                    "h3_project_segment",
                    int(task_start_frame),
                    int(task_index),
                    int(task_duration_frames),
                    float(fps),
                    str(generation_mode),
                    window_member,
                    aligned_timing,
                )
                cached_segment = (
                    segment_cache.get(segment_cache_key)
                    if isinstance(segment_cache, dict)
                    else None
                )
                if (
                    isinstance(cached_segment, tuple)
                    and len(cached_segment) == 2
                ):
                    cached_task_info = cached_segment[0]
                    cached_task_info["_easy_media_cache_status"] = {
                        **project_static.get("_cache_status", {}),
                        "segment_media": "命中恢复缓存",
                    }
                    if refmod_context is not None:
                        cached_task_info = {**cached_task_info, "_refmod_context": refmod_context}
                    return io.NodeOutput(
                        project_static,
                        cached_task_info,
                        None, None, None, None, None, None,
                        cached_segment[1],
                        None, None, None, None, None,
                    )
                task_audio, task_video, task_locked_audio = crop_multitrack_project_media(
                    project_static["shared_audio"], project_static["shared_video"],
                    project_static["full_locked_audio"], int(task_start_frame),
                    int(task_duration_frames), float(fps),
                    **({"timeline_video": True} if generation_mode == "passthrough" else {}),
                )
                task_info = prepare_multitrack_project_task_info(
                    project_static["task_tracks_info_base"], project_static["shared_images"],
                    task_audio if generation_mode in {"reference", "passthrough"} else [],
                    task_video if generation_mode in {"reference", "passthrough"} else [],
                    task_entry=next(
                        (entry for index, entry in enumerate(h3_task_entries(project_static["task_tracks_info_base"]))
                         if index == int(task_index)),
                        None,
                    ),
                )
                multitrack_runtime_cache(task_info, create=True)
                if window_member:
                    task_info["_h3_window_member"] = True
                if aligned_timing:
                    task_info["_h3_aligned_task_range"] = (task_start_frame, task_start_frame + task_duration_frames)
                if generation_mode == "passthrough":
                    task_info["_h3_timeline_video"] = True
                task_info["_easy_media_cache_status"] = {
                    **project_static.get("_cache_status", {}),
                    "segment_media": "首次加载",
                }
                if isinstance(segment_cache, dict):
                    segment_cache[segment_cache_key] = (
                        task_info,
                        task_locked_audio,
                    )
                if refmod_context is not None:
                    task_info = {**task_info, "_refmod_context": refmod_context}
                return io.NodeOutput(
                    project_static, task_info, None, None, None, None, None,
                    None, task_locked_audio,
                    None, None, None, None, None,
                )

            media_data = None
            locked = None
            if tracks_info is not None:
                runtime_cache = multitrack_runtime_cache(
                    tracks_info,
                    create=True,
                )
                cached_media = (
                    runtime_cache.get("h3_project_media")
                    if isinstance(runtime_cache, dict)
                    else None
                )
                if isinstance(cached_media, dict):
                    media_data = cached_media
                    locked = cached_media.get("full_locked_audio")
                    media_data["_cache_status"] = {
                        "project_media": "命中恢复缓存",
                    }
                else:
                    info = parse_tracks_info(tracks_info)
                    log_node_info(
                        "H3 Project Static Prepare",
                        "开始加载项目媒体（包括锁定视频原声）",
                    )
                    task_base, images, audio, video, locked = (
                        prepare_multitrack_project_media(info)
                    )
                    log_node_info("H3 Project Static Prepare", "项目媒体加载完成")
                    task_base.pop(MULTITRACK_RUNTIME_CACHE_KEY, None)
                    media_data = {
                        "task_tracks_info_base": task_base,
                        "shared_images": images,
                        "shared_audio": audio,
                        "shared_video": video,
                        "full_locked_audio": locked,
                        "_segment_cache": {},
                        "_cache_status": {
                            "project_media": "首次加载",
                        },
                    }
                    if isinstance(runtime_cache, dict):
                        runtime_cache["h3_project_media"] = media_data
                if model_loader is None:
                    return io.NodeOutput(
                        media_data, None, None, None, None, None, None, None,
                        locked, None, None, None, None, None,
                    )

            loader = _first_input(model_loader)
            if not isinstance(loader, dict):
                raise TypeError("model_loader must contain a FAST_MODEL_LOADER dictionary")
            model, clip, vae = loader.get("model"), loader.get("clip"), loader.get("vae")
            audio_vae, preview_vae = loader.get("audio_vae"), _h3_project_preview_vae(loader)
            missing = [name for name, value in (("model", model), ("clip", clip),
                       ("vae", vae), ("audio_vae", audio_vae)) if value is None]
            if missing:
                raise ValueError("model_loader is missing required components: " + ", ".join(missing))
            _require_minimax_h3_model(model)
            second_model = _h3_second_pass_model(model_loader_2nd, model=model)
            _require_minimax_h3_model(second_model)
            static_data = {
                "model": model, "second_model": second_model, "clip": clip,
                "vae": vae, "audio_vae": audio_vae,
                "preview_vae": preview_vae,
            }
            if media_data is not None:
                static_data = {**media_data, **static_data}
            first_is_turbo = detect_turbo_model(model).is_turbo or bool(turbo_hint)
            second_is_turbo = first_is_turbo
            if run_second_pass and second_model is not model:
                second_is_turbo = detect_turbo_model(second_model).is_turbo
            graph = GraphBuilder()
            first_sampler = None
            if sampling_mode == "passthrough":
                first_sampler = first_sigmas = None
            elif sampling_mode == "selflift":
                first_sigmas = _h3_resolve_selflift_sigmas(
                    graph, sigmas=sigmas, preset_name=str(sampling_plan),
                    is_turbo=first_is_turbo,
                )
            else:
                first_sampler, first_sigmas = _h3_resolve_pass_sampling(
                    graph, pass_name="first_pass", sampler=sampler, sigmas=sigmas,
                    preset_name=str(sampling_plan), has_second_pass=sampling_mode == "dual",
                    is_turbo=first_is_turbo,
                )
            second_sampler = second_sigmas = context_sigmas = None
            if run_second_pass:
                custom_second = sampler_2nd is not None or sigmas_2nd is not None
                second_sampler, second_sigmas = _h3_resolve_pass_sampling(
                    graph, pass_name="second_pass", sampler=sampler_2nd,
                    sigmas=sigmas_2nd, preset_name=str(sampling_plan),
                    has_second_pass=True, is_turbo=second_is_turbo,
                )
                if has_context_second_pass:
                    context_sigmas = _h3_resolve_context_second_pass_sigmas(
                        graph, preset_name=str(sampling_plan), is_turbo=second_is_turbo,
                        has_custom_second_pass_sampling=custom_second,
                    )
                # Consumers can only see the output link while building the graph.
                if context_sigmas is None:
                    context_sigmas = second_sigmas
            return io.NodeOutput(
                static_data, None, model, second_model, clip, vae, audio_vae,
                preview_vae, locked, first_sampler, first_sigmas, second_sampler,
                second_sigmas, context_sigmas, expand=graph.finalize(),
            )
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            raise RuntimeError(f"Failed to prepare H3 project static inputs: {error}") from error


class EasyH3ProjectContextWindows(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3ProjectContextWindows",
            display_name="H3 Project Context Windows",
            category="EasyUse/Minimax/dev",
            is_dev_only=True,
            enable_expand=True,
            inputs=[
                io.Model.Input("model"),
                io.Sigmas.Input("sigmas"),
                io.Int.Input("context_length", min=22),
                io.Int.Input("continuation_percent", default=H3_CONTEXT_WINDOW_DEFAULT_CONTINUATION, min=0, max=100, optional=True),
                io.Int.Input("context_overlap", default=H3_CONTEXT_WINDOW_DEFAULT_OVERLAP, min=5, step=17, optional=True),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls, model: Any, sigmas: Any, context_length: int,
        continuation_percent: int = H3_CONTEXT_WINDOW_DEFAULT_CONTINUATION,
        context_overlap: int = H3_CONTEXT_WINDOW_DEFAULT_OVERLAP,
    ) -> io.NodeOutput:
        graph = GraphBuilder()
        steps = max(0, len(sigmas) - 1)
        patch = graph.node(
            "MiniMaxH3ContextWindows",
            model=model,
            context_length=context_length,
            context_overlap=context_overlap,
            fuse_method="pyramid",
            freenoise=False,
            split_conds_to_windows=True,
            sequential_steps=(continuation_percent * steps + 50) // 100,
            carry_frames=5,
        )
        return io.NodeOutput(patch.out(0), expand=graph.finalize())


class EasyH3FirstPassCheckpoint(io.ComfyNode):
    """Reuse the last Dual result without retaining sampler tensors between jobs."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        execution_list = getattr(io.Hidden, "execution_list", None)
        return io.Schema(
            node_id="easy h3FirstPassCheckpoint",
            display_name="H3 First Pass Checkpoint",
            category="EasyUse/Minimax/dev",
            is_dev_only=True,
            inputs=[io.Latent.Input("latent", lazy=True)],
            outputs=[io.Latent.Output()],
            hidden=[io.Hidden.unique_id, execution_list] if execution_list is not None else [],
        )

    @classmethod
    def check_lazy_status(cls, latent: dict[str, Any] | None = None) -> list[str]:
        if latent is not None:
            return []
        hidden = getattr(cls, "hidden", None)
        execution_list = getattr(hidden, "execution_list", None)
        node_id = getattr(hidden, "unique_id", None)
        key = h3_first_pass_cache_key(execution_list, node_id)
        if key is not None and (restored := load_h3_first_pass(key)) is not None:
            # Hand the loaded tensors to execute without a second disk read.
            execution_list._easy_media_h3_first_pass = restored
            return []
        return ["latent"]

    @classmethod
    def execute(cls, latent: dict[str, Any] | None = None) -> io.NodeOutput:
        hidden = getattr(cls, "hidden", None)
        execution_list = getattr(hidden, "execution_list", None)
        node_id = getattr(hidden, "unique_id", None)
        if latent is None:
            latent = execution_list._easy_media_h3_first_pass
            del execution_list._easy_media_h3_first_pass
            log_node_info("MultiTrack Project", "Restored Dual first pass from the temporary checkpoint")
        elif (key := h3_first_pass_cache_key(execution_list, node_id)) is not None:
            save_h3_first_pass(key, latent)
        return io.NodeOutput(latent)


class EasyH3ContextPrompt(io.ComfyNode):
    """Translate clip-relative shot timestamps to the H3 sampling timeline."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3ContextPrompt",
            display_name="H3 Context Prompt",
            category="EasyUse/Minimax/dev",
            is_dev_only=True,
            inputs=[
                io.String.Input("prompt", force_input=True),
                io.Latent.Input("context_latent"),
                io.Int.Input("context_frames", min=1),
            ],
            outputs=[io.String.Output()],
        )

    @classmethod
    def execute(
        cls, prompt: str, context_latent: dict[str, Any], context_frames: int,
    ) -> io.NodeOutput:
        prefix = motion_context_frame_count(context_latent, context_frames)
        return io.NodeOutput(shift_h3_shot_timestamps(prompt, round(prefix * 1000 / H3_NATIVE_FPS)))


class EasyH3ContextSampleSpan(io.ComfyNode):
    """Size the sampler from the context latent that is actually available."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3ContextSampleSpan",
            display_name="H3 Context Sample Span",
            category="EasyUse/Minimax/dev",
            is_dev_only=True,
            inputs=[
                io.Int.Input("valid_frames", min=1),
                io.Int.Input("requested_overlap", min=1),
                io.Latent.Input("context_latent"),
                io.Latent.Input("hires_context_latent", optional=True),
                io.String.Input("continuity_mode", default="context"),
                io.Boolean.Input("preserve_source_timing", default=False),
                io.Boolean.Input("has_windows", default=False),
                io.Boolean.Input("geiru_drop", default=False),
                io.Boolean.Input("audio_only", default=False),
            ],
            outputs=[io.Int.Output("sampled_frames"), io.Int.Output("actual_overlap")],
        )

    @classmethod
    def execute(
        cls, valid_frames: int, requested_overlap: int, context_latent: dict[str, Any],
        hires_context_latent: dict[str, Any] | None = None, continuity_mode: str = "context",
        preserve_source_timing: bool = False, has_windows: bool = False,
        geiru_drop: bool = False, audio_only: bool = False,
    ) -> io.NodeOutput:
        available = motion_context_frame_count(context_latent, requested_overlap)
        if hires_context_latent is not None and available != requested_overlap:
            raise ValueError(
                f"Dual refinement needs {requested_overlap} saved context frames, but the first pass has {available}. "
                "Regenerate the preceding segment or lower the overlap."
            )
        if hires_context_latent is not None and motion_context_frame_count(hires_context_latent, requested_overlap) != available:
            raise ValueError("The high-resolution context is shorter than the first pass. Regenerate it or lower the overlap.")
        plan = plan_context_span(
            valid_frames, continuity_mode=continuity_mode, requested_overlap_frames=requested_overlap,
            available_history_frames=available, preserve_source_timing=preserve_source_timing,
            has_windows=has_windows, geiru_drop=geiru_drop, audio_only=audio_only,
        )
        if plan.exceeds_single_window_limit and not audio_only:
            raise ValueError(f"H3 needs {plan.sampled_frames} frames including context. Shorten the segment or use Context Window.")
        return io.NodeOutput(plan.sampled_frames, plan.actual_overlap_frames)


class EasyH3WindowConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3WindowConditioning",
            display_name="H3 Window Conditioning",
            category="EasyUse/Minimax/dev",
            is_dev_only=True,
            inputs=[
                io.Conditioning.Input("conditioning"),
                io.Int.Input("start_frame", min=0),
                io.Int.Input("duration_frames", min=1),
                io.Int.Input("prefix_frames", min=0, default=0),
            ],
            outputs=[io.Conditioning.Output()],
        )

    @classmethod
    def execute(
        cls, conditioning: list, start_frame: int, duration_frames: int, prefix_frames: int = 0,
    ) -> io.NodeOutput:
        offset = start_frame + prefix_frames
        result = []
        for embedding, metadata in conditioning:
            keyframes = metadata.get("minimax_keyframes")
            if keyframes:
                metadata = {**metadata, "minimax_keyframes": [
                    {**keyframe, "resolved_frame_index": offset + min(
                        keyframe["resolved_frame_index"], duration_frames - 1,
                    )}
                    for keyframe in keyframes
                ]}
            result.append([embedding, metadata])
        return io.NodeOutput(result)


def _h3_combine_window_conditions(
    graph: GraphBuilder, root: Any, members: list[tuple[Any, int, int]],
    task_index: int, pass_name: str, prefix_frames: Any = 0,
) -> Any:
    for position, (conditioning, start_frame, duration_frames) in enumerate(members):
        suffix = f"{pass_name}_{task_index}_{position}"
        positioned = graph.node(
            "easy h3WindowConditioning", id=f"window_conditioning_{suffix}",
            conditioning=conditioning, start_frame=start_frame,
            duration_frames=duration_frames, prefix_frames=prefix_frames,
        ).out(0)
        root = graph.node(
            "ConditioningCombine", id=f"window_combine_{suffix}",
            conditioning_1=root, conditioning_2=positioned,
        ).out(0)
    return root


class EasyH3FirstVideoToken(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3FirstVideoToken",
            display_name="H3 First Video Token",
            category="EasyUse/MiniMax",
            inputs=[io.Latent.Input("latent")],
            outputs=[io.Latent.Output("anchor")],
        )

    @classmethod
    def execute(cls, latent: dict[str, Any]) -> io.NodeOutput:
        return io.NodeOutput(first_h3_video_token(latent))


class EasyH3ContextDetail(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy h3ContextDetail",
            display_name="H3 Context Detail Guidance",
            category="EasyUse/MiniMax",
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("conditioning"),
                io.Latent.Input("latent"),
                io.Int.Input("prefix_frames", min=1),
                io.Boolean.Input("masked_hold"),
                io.Int.Input("seed", min=0, max=0xFFFFFFFFFFFFFFFF),
                io.Float.Input("tail_noise", default=0.0, min=0.0, max=H3_CONTEXT_TAIL_NOISE_MAX),
                io.Latent.Input("root_anchor", optional=True),
                io.Int.Input("frames_from_root", default=0, min=0, optional=True),
            ],
            outputs=[io.Model.Output("model"), io.Conditioning.Output("conditioning")],
        )

    @classmethod
    def execute(
        cls, model: Any, conditioning: Any, latent: dict[str, Any], prefix_frames: int,
        masked_hold: bool, seed: int, tail_noise: float = 0.0,
        root_anchor: dict[str, Any] | None = None, frames_from_root: int = 0,
    ) -> io.NodeOutput:
        if root_anchor is not None:
            conditioning = add_h3_shot_anchor(
                conditioning, latent, root_anchor, prefix_frames - frames_from_root,
            )
        model = patch_h3_context_tail_noise(
            model, latent, prefix_frames, masked_hold=masked_hold, strength=tail_noise, seed=seed,
        )
        return io.NodeOutput(model, conditioning)


class EasyTelaTask(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy telaTask",
            category="Easy Media/Internal",
            is_dev_only=True,
            is_input_list=True,
            inputs=[
                TYPE_FAST_MODEL_LOADER.Input("model_loader"),
                io.AnyType.Input("plan"),
                io.String.Input("text", force_input=True),
                io.Int.Input("frames", force_input=True),
                io.Image.Input("images"),
                io.Audio.Input("audios"),
                io.Video.Input("videos"),
                TYPE_FAST_MODEL_LOADER.Input("second", optional=True),
                io.Custom(io_type="EASY_TELA_TASK").Input("prior_task", optional=True),
                io.Custom(io_type="EASY_TELA_REFS").Input("prior_refs", optional=True),
                io.Audio.Input("locked_audio", optional=True),
                io.Sigmas.Input("sigmas", optional=True),
            ],
            outputs=[
                io.Custom(io_type="EASY_TELA_TASK").Output("task"),
                io.Custom(io_type="EASY_TELA_REFS").Output("refs"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, plan: list[dict] | dict, **kwargs: Any) -> float:
        # The active video can change between runs with identical workflow inputs.
        return float("nan") if "extend_project" in _first_input(plan, {}) else 0.0

    @classmethod
    def execute(
        cls,
        model_loader: list[dict],
        plan: list[dict],
        text: list[str],
        frames: list[int],
        images: list[Any],
        second: list[dict] | None = None,
        prior_task: list[dict] | None = None,
        prior_refs: list[tuple] | None = None,
        audios: list[Any] | None = None,
        videos: list[Any] | None = None,
        locked_audio: list[dict] | None = None,
        sigmas: list[Any] | None = None,
    ) -> io.NodeOutput:
        # Task Output returns a list. Never let ComfyUI fan it out into multiple renders.
        if any(len(items) != 1 for items in (model_loader, plan, text, frames)) or (
            second is not None and len(second) != 1
        ):
            raise ValueError("Tela 每次仅处理一个镜头的采样计划。")
        options = plan[0]
        if options.get("family") == "magi":
            from ..utils.magi_sampling import magi_sampling_steps, magi_video_sigmas
            from ..utils.tela_sdk.request import magi_frame_count

            duration = options.get("total_frames", frames[0])
            task = dict(options, prompt=text[0], frames=magi_frame_count(duration, options["fps"]))
            task.pop("total_frames", None)
            loras = tela_engine(model_loader[0])["loras"]
            preset = task.pop("preset")
            if preset == "custom":
                if not sigmas or len(sigmas) != 1 or sigmas[0] is None:
                    raise ValueError("MAGI-2 custom 需要一组 SIGMAS。")
                task["sigmas"] = magi_video_sigmas(sigmas[0].detach().cpu().flatten().tolist())
                task["steps"] = len(task["sigmas"]) - 1
            else:
                task["steps"] = magi_sampling_steps(
                    preset, (item["name"] for item in loras if item["strength"] != 0),
                )
            if _first_input(locked_audio) is not None:
                if flatten_media_inputs(audios):
                    raise ValueError("MAGI-2 锁定音频时不能同时使用独立参考音频。")
                task["audio"] = "forced"
                audios = locked_audio
            refs = encode_tela_references(images, videos, audios, task["ref_image_size"])
            if "window" in task:
                if task["audio"] == "forced":
                    raise ValueError("MAGI-2 上下文（窗口）暂不支持锁定音频。")
                if not text[0].strip() or "||" in text[0] or " | " in text[0]:
                    raise ValueError("窗口提示词不能为空或包含 Tela 窗口分隔符。")
                if prior_task:
                    if not prior_refs:
                        raise ValueError("MAGI-2 缺少前一窗口的参考素材。")
                    task["prompt"] = prior_task[0]["prompt"] + " || " + text[0]
                    return io.NodeOutput(task, prior_refs[0] + (refs,))
            return io.NodeOutput(task, (refs,))
        task = tela_task(options, model_loader[0], _first_input(second), text[0], frames[0])
        if "extend_project" in options:
            tela_extend_task(task, options["extend_project"], options["duration"], options["context_length"])
        if options.get("video_soundtrack"):
            if prior_task:
                task["audio"] = prior_task[0]["audio"]
            elif _first_input(locked_audio) is None:
                log_node_info("Tela", "锁定视频未提取到原声，保留视频时长并生成音频。")
                task["audio"] = "generate"
        forced = task["audio"] != "generate"
        if forced:
            if flatten_media_inputs(audios):
                raise ValueError("Tela 锁定音频时不能同时使用其他独立参考音频，请移除额外的音频参考。")
            if not prior_task:
                if not locked_audio or len(locked_audio) != 1 or not isinstance(locked_audio[0], dict):
                    raise ValueError("Tela 未读取到锁定音频，请检查音轨素材和时间范围。")
                audios = locked_audio
        refs = (encode_tela_references(images, videos, audios, task["ref_image_size"]),)
        if "window" in options:
            if not text[0].strip() or "||" in text[0] or " | " in text[0]:
                raise ValueError("窗口提示词不能为空或包含 Tela 窗口分隔符。")
            if task["upscale"] and task["upscale"]["mode"] == "split":
                raise ValueError("Tela 上下文（窗口）不支持 Split，请使用 Single 或 Dual Refine。")
            task["window"] = options["window"]
            if prior_task:
                if not prior_refs:
                    raise ValueError("缺少前一窗口的参考素材。")
                if forced:
                    # The entire window group uses one WAV, encoded by the first task.
                    refs = (replace(refs[0], audios=prior_refs[0][0].audios),)
                refs = prior_refs[0] + refs
                task["prompt"] = prior_task[0]["prompt"] + " || " + text[0]
        if options["policy"] == "tela_shared" and options["mode"] != "single":
            log_node_info(
                "Tela",
                "共用主分支的模型、LoRA 和注意力，跳过独立二阶配置。"
                f"采样器 {task['sampler']}，放大参数 {task['upscale']}",
            )
        return io.NodeOutput(task, refs)


class EasyTelaRender(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy telaRender",
            category="Easy Media/Internal",
            is_dev_only=True,
            not_idempotent=True,
            inputs=[
                TYPE_FAST_MODEL_LOADER.Input("model_loader"),
                io.Custom(io_type="EASY_TELA_TASK").Input("task"),
                io.Custom(io_type="EASY_TELA_REFS").Input("refs"),
                io.Custom(io_type="FAST_TELA_CONFIG").Input("tela_config", optional=True),
            ],
            outputs=[io.Custom(io_type="EASY_TELA_RESULT").Output("result")],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs: Any) -> float:
        return float("nan")

    @classmethod
    def execute(cls, model_loader: dict, task: dict, refs: tuple, tela_config: dict | None = None) -> io.NodeOutput:
        from comfy.model_management import throw_exception_if_processing_interrupted
        from ..utils import tela_sdk
        from ..utils.sampling_preview import create_tela_preview_callback

        tela_sdk.register_comfy_models_dir(folder_paths.models_dir)
        # ComfyUI maps this expanded node to the project. Updating the parent
        # directly leaves the running render at 0%, masking the project's bar.
        engine = tela_engine(model_loader)
        if tela_config is not None:
            from ..utils.tela_sdk.loader import apply_service_config

            engine = apply_service_config(engine, tela_config)
        progress = ProgressBar(100)
        result = tela_sdk.render(
            engine,
            task,
            refs,
            folder_paths.get_output_directory(),
            throw_exception_if_processing_interrupted,
            progress.update_absolute,
            preview=create_tela_preview_callback(task["project_node_id"], task["segment_index"]),
            log_message=lambda message: log_node_info("Tela", message),
        )
        for warning in result["warnings"]:
            log_node_info("Tela", warning)
        return io.NodeOutput(result)


class EasyTelaRelease(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy telaRelease",
            category="Easy Media/Internal",
            is_dev_only=True,
            not_idempotent=True,
            inputs=[
                io.Custom(io_type="EASY_TELA_RESULT").Input("result"),
                io.String.Input("project_name", force_input=True),
            ],
            outputs=[io.String.Output("project_name")],
        )

    @classmethod
    def execute(cls, result: dict, project_name: str) -> io.NodeOutput:
        from ..utils import tela_sdk

        try:
            tela_sdk.release(result)
        except (tela_sdk.TelaError, OSError, ValueError, KeyError, TypeError) as error:
            log_node_info("Tela", f"项目已保存，任务 {result.get('job_id')} 清理失败：{error}")
        return io.NodeOutput(project_name)


def _magi_tela_project(kwargs: dict, hidden: Any, loader: Any, info: dict) -> io.NodeOutput:
    def option(name: str, default: Any = None) -> Any:
        return _first_input(kwargs.get(name), default)

    fps = info["frame_rate"]
    size = [info["width"], info["height"]]
    if fps not in (12.5, 25) or any(n < 32 or n % 16 for n in size):
        raise ValueError("MAGI-2 需要 12.5 或 25 fps，宽高至少为 32 且为 16 的倍数。")
    mode, _ = _h3_sampling_mode_config(kwargs.get("sampling_mode"))
    if mode != "single" or _raw_project_input(kwargs.get("sampler")) is not None:
        raise ValueError("MAGI-2 请使用 Single 和 Tela 内置采样器，断开 sampler。")
    sigmas = _raw_project_input(kwargs.get("sigmas"))
    preset = "custom" if sigmas is not None else option("sampling_plan", "light")
    if preset == "custom" and sigmas is None:
        raise ValueError("MAGI-2 custom 请连接 SIGMAS。")
    project = safe_h3_project_name(option("project_name"))
    save_mode = option("project_save", "new")
    start = int(option("segment_start_number", 1)) - 1
    count = int(option("segment_count", -1))
    groups = h3_context_window_groups(info)
    selected = select_h3_task_entries([group[0][1] for group in groups], start, count)
    if not selected or start < 0 or save_mode not in ("new", "override"):
        raise ValueError("请检查 MAGI-2 起始片段、片段数量和保存方式。")
    graph = GraphBuilder()
    previous = {}
    for index, entry in selected:
        group = groups[index]
        continuity = _h3_continuity_mode(entry)
        if continuity != "shot":
            raise ValueError("MAGI-2 首段请选择分镜，后续仅支持分镜或上下文（窗口）。")
        duration = group[-1][1]["end_frame"] - entry["start_frame"]
        mode = entry["task"]["content"].get("task_mode", "default")
        if len(group) > 1:
            length = entry["end_frame"] - entry["start_frame"]
            if any(member["start_frame"] != entry["start_frame"] + i * length
                   or member["end_frame"] - member["start_frame"] != length
                   for i, (_, member) in enumerate(group)):
                raise ValueError("MAGI-2 上下文窗口需要等长且相邻的片段。")
        prior = {}
        for source_index, member in group:
            content = member["task"]["content"]
            if (member["end_frame"] <= member["start_frame"] or mode not in ("default", "ref")
                    or content.get("task_mode", "default") != mode or member.get("marker_mode")
                    or task_refmod_names(info, member)):
                raise ValueError("MAGI-2 请选择非空的默认或参考任务，窗口组内模式需一致，关闭标记和 RefMod。")
            output = graph.node(
                "easy multiTrackTaskOutput", tracks_info=_hidden_project_input_link(hidden, "tracks_info") or info,
                task_index=source_index, prompt_format="default", **previous,
            )
            plan = dict(
                family="magi", version=1, project_node_id=str(_first_input(getattr(hidden, "unique_id", None)) or "project"),
                segment_index=index, seed=int(option("seed", 42)), fps=fps, output_size=size,
                sampling_mode="single", preset=preset, task_mode=mode,
                ref_image_size=content.get("ref_image_size", "match"), audio="generate", upscale=None,
            )
            if len(group) > 1:
                plan.update(window={"count": len(group)}, total_frames=duration)
            task = graph.node(
                "easy telaTask", model_loader=loader, plan=plan, text=output.out(1), frames=output.out(3),
                images=output.out(4), audios=output.out(5), videos=output.out(6), locked_audio=output.out(8),
                **prior, **({"sigmas": sigmas} if sigmas is not None else {}),
            )
            prior = {"prior_task": task.out(0), "prior_refs": task.out(1)}
        result = graph.node("easy telaRender", model_loader=loader, task=task.out(0), refs=task.out(1))
        saved = graph.node(
            "easy telaArtifact", project_name=project, tracks_info=info, task=task.out(0), result=result.out(0),
            project_save=save_mode, reset_versions=save_mode == "override" and count == -1,
            last_segment=index == selected[-1][0], timeline_frames=duration,
        )
        done = graph.node("easy telaRelease", result=result.out(0), project_name=saved.out(0))
        previous = {"previous": done.out(0)}
    return io.NodeOutput(done.out(0), None, start + 1, len(selected), expand=graph.finalize())


def _tela_project(kwargs: dict, hidden: Any, loader: Any, policy: str, prompt: dict, tela_config: Any) -> io.NodeOutput:
    info = parse_tracks_info(kwargs["tracks_info"])
    if info.get("format") == "Magi":
        if tela_config is not None:
            raise ValueError("Magi 格式请直接连接 easy telaLoader 的模型输出，可串接 Tela LoRA。")
        return _magi_tela_project(kwargs, hidden, loader, info)
    uid = _first_input(getattr(hidden, "unique_id", None))
    validate_h3_project_outputs(info, prompt, uid)
    mode, config = _h3_sampling_mode_config(kwargs.get("sampling_mode"))

    def option(name: str, default: Any = None) -> Any:
        return _first_input(config.get(name), _first_input(kwargs.get(name), default))

    groups = h3_context_window_groups(info)
    start = int(option("segment_start_number", 1)) - 1
    selected = select_h3_task_entries([g[0][1] for g in groups], start, int(option("segment_count", -1)))
    windows = {}
    audio_locks = {}
    layout = compact_h3_task_segments(info)
    for index, root_entry in selected:
        group = groups[index]
        continuity = _h3_continuity_mode(root_entry)
        if continuity not in ("shot", "context") or (index == 0 and continuity != "shot"):
            raise ValueError("Tela 首段请选择独立镜头，后续段支持上下文或上下文（窗口）。")
        if continuity == "context":
            if len(group) > 1:
                raise ValueError("Tela 上下文锚点不能与窗口合并，请将窗口首段设为独立镜头。")
            if layout[index]["audio_locked"]:
                raise ValueError("Tela 上下文锚点暂不支持锁定音频，请解除锁定或改用上下文（窗口）。")
        if len(group) > 1:
            if mode == "selflift":
                raise ValueError("Tela 上下文（窗口）不支持 SelfLift，请使用 Single 或 Dual Refine。")
            length = h3_context_window_length(group, index)
            settings = layout[index]["window_settings"]
            if settings["context_overlap"] >= length:
                raise ValueError("窗口重叠帧数必须小于窗口长度。")
            duration = group[-1][1]["end_frame"] - root_entry["start_frame"]
            windows[index] = dict(
                window=dict(settings, length=length),
                total_frames=minimax_frame_count(duration, round_up=True),
            )
        for _, entry in group:
            content = entry["task"]["content"]
            if (
                (info["width"], info["height"]) == (32, 32)
                or content.get("ref_image_size", "match") not in ("match", "max")
                or entry.get("marker_mode")
                or Ref2VAOptions.parse(kwargs.get("ref2va_mode")).mode != "auto"
                or h3_task_type(entry, info) not in ("r2v", "rv2v")
                or h3_task_is_passthrough(entry)
                or task_refmod_names(info, entry)
                or float(info["frame_rate"]) != 24
            ):
                raise ValueError(
                    "Tela 请使用 24 fps 参考模式和自动 Ref2VA。暂不支持 RefMod 或标记模式。"
                )
        if layout[index]["audio_locked"]:
            audio_locks[index] = tela_audio_lock(group, info, mode)
    if not selected or start < 0:
        raise ValueError("请选择有效的起始片段和片段数量。")
    save_mode = option("project_save", "new")
    if save_mode not in ("new", "override"):
        raise ValueError("无效的项目保存方式。")
    sampling = {}
    for key in ("sampler", "sigmas", "sampler_2nd", "sigmas_2nd"):
        link = _raw_project_input(config.get(key, kwargs.get(key)))
        if link is None:
            continue
        kind, field = ("KSamplerSelect", "sampler_name") if key.startswith("sampler") else ("ManualSigmas", "sigmas")
        node = prompt.get(str(link[0]), {}) if is_link(link) and link[1] == 0 else {}
        value = node.get("inputs", {}).get(field)
        if node.get("class_type") != kind or not isinstance(value, str):
            raise ValueError(f"Tela 自定义 {key} 请直接连接 {kind} 并填写固定值。")
        sampling[key] = value
    if (
        mode not in ("single", "dual", "selflift")
        or option("1st_pass_only")
        or option("disable_2nd_noise")
        or _h3_tiling_config(kwargs.get("enabled_tiling"))[0]
        or option("highres_tiling")
        or (mode == "selflift" and (sampling or option("sampling_plan") == "custom"))
    ):
        raise ValueError("Tela 请关闭分块、仅首阶和禁用二阶噪声，SelfLift 请使用预设。")
    upscaler = option("upscale_model", "None")
    if mode != "single" and upscaler in ("None", "", None):
        raise ValueError("Tela 两阶段采样需要选择 latent 放大模型。")
    extra = {}
    if mode != "single" and policy == "strict":
        second = _raw_project_input(config.get("model_loader_2nd", kwargs.get("model_loader_2nd")))
        if second is not None:
            if tela_policy(second, prompt) is None:
                raise ValueError("Tela 严格匹配需要二阶也使用 Tela 模型加载器。")
            extra["second"] = tela_second_loader(second, prompt)

    size = [int(info["width"]), int(info["height"])]
    target = list(
        h3_second_pass_dimensions(*size, mode == "dual", float(option("upscale_by", H3_DEFAULT_UPSCALE_BY)))
    )
    project = safe_h3_project_name(option("project_name"))
    output_info = dict(info, width=target[0], height=target[1])
    root = Path(folder_paths.get_output_directory())
    validate_h3_window_restart(project, compact_h3_task_segments(output_info), start, root)
    if _h3_continuity_mode(selected[0][1]) == "context":
        tela_previous_video(project, start)
    detection = detect_turbo_lora_from_prompt(prompt, uid)
    plan = dict(
        node=str(uid or "project"),
        policy=policy,
        mode=mode,
        size=size,
        target=target,
        ratio=float(option("transition_ratio", 0.6)),
        scale=float(option("lowres_scale", 0.6)),
        upscaler=upscaler,
        preset=option("sampling_plan", "light"),
        sampling=sampling,
        seed=int(option("seed", 42)),
        turbo=bool(detection and detection.is_turbo),
    )
    graph = GraphBuilder()
    media = graph.node(
        "easy h3ProjectStaticPrepare", tracks_info=_hidden_project_input_link(hidden, "tracks_info") or info
    )
    previous = {}
    for index, root_entry in selected:
        prior = {}
        group_plan = dict(plan, index=index, **windows.get(index, {}))
        duration = groups[index][-1][1]["end_frame"] - root_entry["start_frame"]
        lock = audio_locks.get(index)
        preserve_timing = bool(lock) or any(h3_locked_video_track(member, info) for _, member in groups[index])
        if preserve_timing:
            group_plan["total_frames"] = minimax_frame_count(duration, round_up=True)
        if _h3_continuity_mode(root_entry) == "context":
            content = root_entry["task"]["content"]
            if "context_overlap_frames" not in content and "context_length" in content:
                legacy = content["context_length"]
                if isinstance(legacy, str) and legacy in ("5", "22", "39", "56"):
                    legacy = int(legacy)
                content = {"context_overlap_frames": legacy}
            group_plan.update(
                extend_project=project, duration=duration, context_length=h3_context_overlap_frames(content),
            )
            preserve_timing = True
        if lock:
            lock_start, lock_end = lock[0][0], lock[-1][1]
            group_plan["audio"] = "forced"
            group_plan["video_soundtrack"] = all(kind == "video" for _, _, kind in lock)
            if (lock_start, lock_end) != (0, duration):
                group_plan["audio"] = f"forced:{round(lock_start * 1000 / 24)}ms-{round(lock_end * 1000 / 24)}ms"
        for source_index, entry in groups[index]:
            segment = graph.node(
                "easy h3ProjectStaticPrepare",
                id=f"tela_segment_{source_index}",
                project_static=media.out(0),
                task_index=source_index,
                task_start_frame=entry["start_frame"],
                task_duration_frames=entry["end_frame"] - entry["start_frame"],
                fps=24.0,
                generation_mode="reference",
                window_member=index in windows,
                **previous,
            )
            if lock and not prior:
                audio_source = segment
                if index in windows or lock[0][2] == "video":
                    audio_source = graph.node(
                        "easy h3ProjectStaticPrepare",
                        id=f"tela_window_audio_{index}",
                        project_static=media.out(0),
                        task_start_frame=root_entry["start_frame"],
                        task_duration_frames=duration,
                        fps=24.0,
                        window_audio_ranges=lock,
                        **previous,
                    )
                prior["locked_audio"] = audio_source.out(8)
            output = graph.node(
                "easy multiTrackTaskOutput",
                tracks_info=segment.out(1),
                task_index=source_index,
                prompt_format="default",
            )
            task = graph.node(
                "easy telaTask",
                model_loader=loader,
                plan=dict(
                    group_plan,
                    ref_image_size=entry["task"]["content"].get("ref_image_size", "match"),
                ),
                text=output.out(1),
                frames=output.out(3),
                images=output.out(4),
                audios=output.out(5),
                videos=output.out(6),
                **extra,
                **prior,
            )
            prior = dict(prior_task=task.out(0), prior_refs=task.out(1))
        result = graph.node(
            "easy telaRender", model_loader=loader, task=task.out(0), refs=task.out(1),
            **({"tela_config": tela_config} if tela_config is not None else {}),
        )
        saved = graph.node(
            "easy telaArtifact",
            project_name=project,
            tracks_info=output_info,
            task=task.out(0),
            result=result.out(0),
            project_save=save_mode,
            reset_versions=save_mode == "override" and option("segment_count", -1) == -1,
            last_segment=index == selected[-1][0],
            timeline_frames=duration if preserve_timing else 0,
        )
        done = graph.node("easy telaRelease", result=result.out(0), project_name=saved.out(0))
        previous = {"previous": done.out(0)}
    full_locked_audio = media.out(8) if any(item["audio_locked"] for item in layout) else None
    return io.NodeOutput(done.out(0), full_locked_audio, start + 1, len(selected), expand=graph.finalize())


class EasyMultiTrackProject(io.ComfyNode):
    @classmethod
    def _sampling_plan_options(cls) -> list[str]:
        """Return sorted sampling plan keys: user presets first, then 'custom'."""
        return get_h3_preset_keys()

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy multitrackProject",
            display_name="MultiTrack Project",
            category="EasyUse/MultiTrackEditor",
            description=(
                "Render a Tela MAGI-2 project in Single mode or a MiniMax H3 project with optional "
                "first-pass and second-pass sampling."
            ),
            is_input_list=True,
            enable_expand=True,
            not_idempotent=True,
            inputs=[
                TYPE_TRACKS_INFO.Input("tracks_info"),
                TYPE_FAST_MODEL_LOADER.Input(
                    "model_loader", raw_link=True, lazy=True,
                ),
                TYPE_FAST_MODEL_LOADER.Input(
                    "model_loader_2nd",
                    optional=True,
                    raw_link=True,
                    lazy=True,
                    tooltip=(
                        "Optional second-pass model for Dual sampling or the "
                        "high-resolution SelfLift stage. Encoding and VAE "
                        "components remain from the first-pass loader."
                    ),
                ),
                io.Sampler.Input(
                    "sampler", optional=True, raw_link=True, lazy=True,
                ),
                io.Sampler.Input("sampler_2nd", optional=True, raw_link=True, lazy=True, tooltip=(
                    "Optional second-pass sampler. "
                )),
                io.Sigmas.Input(
                    "sigmas", optional=True, raw_link=True, lazy=True,
                ),
                io.Sigmas.Input("sigmas_2nd", optional=True, raw_link=True, lazy=True, tooltip=(
                    "Optional second-pass sigmas. "
                )),
                io.String.Input("project_name", default=""),
                io.Combo.Input(
                    "project_save",
                    options=["new", "override"],
                    default="override",
                ),
                io.Int.Input(
                    "segment_start_number",
                    default=1,
                    min=1,
                    max=0x7FFFFFFF,
                    step=1,
                    tooltip="The task segment start number. Each Context Window group uses its starting segment's number."
                ),
                io.Int.Input(
                    "segment_count",
                    default=-1,
                    min=-1,
                    max=0x7FFFFFFF,
                    step=1,
                    tooltip=(
                        "Maximum task segments in this queue. When set to -1, "
                        "override mode deletes saved segments from "
                        "segment_start_number onward before regeneration; new "
                        "mode preserves existing video and latent files."
                    ),
                ),
                io.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    step=1,
                    control_after_generate=io.ControlAfterGenerate.fixed,
                ),
                io.Combo.Input(
                    "sampling_plan",
                    options=cls._sampling_plan_options(),
                    default="light",
                ),
                io.DynamicCombo.Input(
                    "sampling_mode",
                    options=[
                        io.DynamicCombo.Option("single", []),
                        io.DynamicCombo.Option("dual", []),
                        io.DynamicCombo.Option(
                            "selflift",
                            [
                                io.Float.Input(
                                    "transition_ratio",
                                    default=0.6,
                                    min=0.05,
                                    max=0.95,
                                    step=0.05,
                                    tooltip=(
                                        "Fraction of denoiser evaluations performed "
                                        "at low resolution."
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
                                        "Scale of the low-resolution prefix relative "
                                        "to the target latent."
                                    ),
                                ),
                            ],
                        ),
                        io.DynamicCombo.Option("passthrough", []),
                    ],
                ),
                io.Boolean.Input(
                    "1st_pass_only",
                    default=False,
                    tooltip=(
                        "Run and save only the first selected segment's "
                        "first pass. Turn this off on the next run to "
                        "resume directly from that checkpoint at pass two."
                    ),
                ),
                io.Boolean.Input("disable_2nd_noise", default=False, tooltip="Disable noise in second-pass for dual-sampling"),
                io.Float.Input(
                    "upscale_by",
                    default=H3_DEFAULT_UPSCALE_BY,
                    min=1.0,
                    max=8.0,
                    step=0.001,
                    round=0.001,
                    extra_dict={"precision": 3},
                ),
                io.Combo.Input(
                    "upscale_model",
                    options=["None"]
                    + folder_paths.get_filename_list("latent_upscale_models"),
                    default="None",
                ),
                io.DynamicCombo.Input(
                    "enabled_tiling",
                    options=[
                        io.DynamicCombo.Option("false", []),
                        io.DynamicCombo.Option(
                            "true",
                            [
                                io.Int.Input(
                                    "tile_count",
                                    default=2,
                                    min=2,
                                    max=8,
                                    step=1,
                                    tooltip="Spatial tile count shared by Dual and SelfLift high-res sampling.",
                                ),
                            ],
                        ),
                    ],
                    tooltip="Enable shared high-resolution H3 spatial tiling.",
                ),
                ref2va_input(),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
            outputs=[
                io.String.Output("PROJECT_NAME"),
                io.Audio.Output("LOCKED_AUDIO"),
                io.Int.Output("SEGMENT_NUMBER"),
                io.Int.Output("SEGMENT_COUNT"),
            ],
        )

    @classmethod
    def fingerprint_inputs(
        cls,
        tracks_info: list | tuple | dict | str | None = None,
        **kwargs: Any,
    ) -> tuple[Any, ...]:
        options = Ref2VAOptions.parse(kwargs.get("ref2va_mode"))
        if options.disable_ref_cache:
            return (float("nan"),)
        if _first_input(tracks_info) is None:
            return (options.signature,)
        return (options.signature, track_refmod_fingerprint(parse_tracks_info(tracks_info)))

    @classmethod
    def execute(cls, **kwargs: Any) -> io.NodeOutput:
        node_name = "MultiTrack Project"
        progress_total = 100
        progress_bar = ProgressBar(progress_total)
        progress_value = 0

        def report_step(target: float) -> None:
            nonlocal progress_value
            progress_value = max(
                progress_value,
                min(progress_total, int(round(target))),
            )
            progress_bar.update_absolute(progress_value, progress_total)

        report_step(0)
        selected_model_loader = _raw_project_input(kwargs.get("model_loader"))
        uses_linked_prepare = is_link(selected_model_loader)
        if not uses_linked_prepare and not isinstance(selected_model_loader, dict):
            raise TypeError("model_loader must contain a FAST_MODEL_LOADER dictionary.")

        hidden = getattr(cls, "hidden", None)
        prompt = _first_input(getattr(hidden, "prompt", None)) or {}
        policy, tela_config = tela_route(selected_model_loader, prompt)
        if policy:
            return _tela_project(kwargs, hidden, selected_model_loader, policy, prompt, tela_config)

        model = None if uses_linked_prepare else selected_model_loader.get("model")
        clip = None if uses_linked_prepare else selected_model_loader.get("clip")
        vae = None if uses_linked_prepare else selected_model_loader.get("vae")
        audio_vae = None if uses_linked_prepare else selected_model_loader.get("audio_vae")
        preview_node_id = str(
            _first_input(
                getattr(getattr(cls, "hidden", None), "unique_id", None),
                "",
            )
        )
        preview_vae = (
            _h3_project_preview_vae(selected_model_loader)
            if not uses_linked_prepare and preview_node_id
            else None
        )
        has_sampling_preview = bool(preview_node_id) and (uses_linked_prepare or preview_vae is not None)
        missing_components = [] if uses_linked_prepare else [
            name
            for name, value in (("model", model), ("clip", clip), ("vae", vae))
            if value is None
        ]
        if missing_components:
            raise ValueError(
                "model_loader is missing required components: "
                + ", ".join(missing_components)
            )
        if not uses_linked_prepare:
            _require_minimax_h3_model(model)
        info = parse_tracks_info(kwargs.get("tracks_info"))
        if info.get("format") == "Magi":
            raise ValueError("Magi 格式请连接 easy telaLoader 的模型输出。")
        hidden_inputs = getattr(cls, "hidden", None)
        validate_h3_project_outputs(
            info,
            getattr(hidden_inputs, "prompt", None),
            getattr(hidden_inputs, "unique_id", None),
        )
        report_step(5)

        sampling_mode, sampling_config = _h3_sampling_mode_config(
            kwargs.get("sampling_mode")
        )
        is_passthrough = sampling_mode == "passthrough"
        is_selflift = sampling_mode == "selflift"
        has_second_pass = sampling_mode == "dual"
        transition_ratio = 0.6
        lowres_scale = 0.6
        ref2va = Ref2VAOptions.parse(kwargs.get("ref2va_mode"))
        tiling_enabled, tile_count = _h3_tiling_config(kwargs.get("enabled_tiling"))
        if is_selflift:
            transition_ratio = float(
                _first_input(sampling_config.get("transition_ratio"), 0.6)
            )
            lowres_scale = float(
                _first_input(sampling_config.get("lowres_scale"), 0.6)
            )
            legacy_highres_tiling = bool(
                _first_input(sampling_config.get("highres_tiling"), False)
            )
            if legacy_highres_tiling and not tiling_enabled:
                tiling_enabled = True
                tile_count = 0
        first_pass_only = bool(
            _first_input(
                sampling_config.get("1st_pass_only"),
                _first_input(kwargs.get("1st_pass_only"), False),
            )
        )
        run_second_pass = has_second_pass and not first_pass_only
        if is_selflift:
            first_pass_only = False
        disable_2nd_noise = bool(
            _first_input(
                sampling_config.get("disable_2nd_noise"),
                _first_input(kwargs.get("disable_2nd_noise"), False),
            )
        )
        second_model = model
        second_model_loader = None
        if run_second_pass or is_selflift:
            configured_second_loader = sampling_config.get("model_loader_2nd")
            second_model_loader = _raw_project_input(
                configured_second_loader if configured_second_loader is not None
                else kwargs.get("model_loader_2nd")
            )
            if not uses_linked_prepare:
                second_model = _h3_second_pass_model(second_model_loader, model=model)
                _require_minimax_h3_model(second_model)
        report_step(10)

        hidden_inputs = getattr(cls, "hidden", None)
        prompt_turbo_detection = None
        turbo_detection = None if uses_linked_prepare else detect_turbo_model(model)
        if uses_linked_prepare or not turbo_detection.is_turbo:
            prompt_turbo_detection = detect_turbo_lora_from_prompt(
                getattr(hidden_inputs, "prompt", None),
                getattr(hidden_inputs, "unique_id", None),
            )
            if uses_linked_prepare or prompt_turbo_detection is not None:
                turbo_detection = prompt_turbo_detection
        first_is_turbo = bool(turbo_detection and turbo_detection.is_turbo)
        report_step(15)
        second_turbo_detection = turbo_detection
        if run_second_pass and not uses_linked_prepare and second_model is not model:
            second_turbo_detection = detect_turbo_model(second_model)
            report_step(16)
        second_is_turbo = bool(second_turbo_detection and second_turbo_detection.is_turbo)

        safe_project_name = safe_h3_project_name(kwargs.get("project_name"))
        project_save = str(_first_input(kwargs.get("project_save"), "new"))
        if project_save not in {"new", "override"}:
            raise ValueError("project_save must be 'new' or 'override'")
        upscale_by = float(
            _first_input(
                sampling_config.get("upscale_by"),
                _first_input(kwargs.get("upscale_by"), H3_DEFAULT_UPSCALE_BY),
            )
        )
        if not math.isfinite(upscale_by) or upscale_by < 1:
            raise ValueError(
                "upscale_by must be a finite value greater than or equal to 1"
            )

        first_pass_width = int(info["width"])
        first_pass_height = int(info["height"])
        audio_only = (first_pass_width, first_pass_height) == (32, 32)
        fps = float(info["frame_rate"])
        supports_masked_hold = (
            sampling_mode in {"single", "dual"}
            and not audio_only
            and math.isclose(fps, H3_NATIVE_FPS)
        )
        target_width, target_height = h3_second_pass_dimensions(
            first_pass_width,
            first_pass_height,
            run_second_pass,
            upscale_by,
        )
        # Keep task inputs at the configured size; exports use the final size.
        output_info = {**info, "width": target_width, "height": target_height}
        if is_passthrough:
            output_info["_h3_ignore_context_windows"] = True
        task_groups = h3_context_window_groups(output_info)
        aligned_ranges = (
            _align_h3_project_context_groups(task_groups, info, geiru_drop=supports_masked_hold)
            if fps == H3_NATIVE_FPS and not audio_only and not is_passthrough
            else {}
        )
        all_entries = [group[0][1] for group in task_groups]
        supports_native_single_pass = sampling_mode == "single" and fps == H3_NATIVE_FPS and not audio_only
        tail_noise = 0.02
        detail_anchor_roots = (
            _h3_detail_anchor_roots(task_groups, info) if supports_native_single_pass else {}
        )
        segment_start_number = int(_first_input(kwargs.get("segment_start_number"), 1))
        if segment_start_number < 1:
            raise ValueError("segment_start_number must be at least 1")
        segment_start_index = segment_start_number - 1
        segment_count = int(_first_input(kwargs.get("segment_count"), -1))
        selected_entries = select_h3_task_entries(
            all_entries,
            segment_start_index,
            segment_count,
        )
        if not selected_entries:
            raise ValueError(
                "No H3 task segments are available from segment_start_number."
            )
        output_directory = folder_paths.get_output_directory()
        detail_root_indices = {detail_anchor_roots[index] for index, _ in selected_entries if index in detail_anchor_roots}
        for root_index in sorted(detail_root_indices):
            if root_index < segment_start_index and not has_h3_context_latent(
                safe_project_name, root_index, resolution="render_anchor", output_directory=output_directory,
                context_timeline_range=aligned_ranges.get(root_index),
            ):
                log_node_info(node_name, f"Segment {root_index + 1} has no compatible anchor. Continuing without it.")
                detail_anchor_roots = {
                    index: root for index, root in detail_anchor_roots.items() if root != root_index
                }
        task_layout = compact_h3_task_segments(output_info)
        checkpoint_layout_matches = validate_h3_window_restart(
            safe_project_name, task_layout, segment_start_index, output_directory,
        )
        if first_pass_only and has_second_pass:
            selected_entries = selected_entries[:1]
        window_lengths = {
            index: h3_context_window_length(task_groups[index], index)
            for index, entry in selected_entries
            if not is_passthrough and (len(task_groups[index]) > 1 or _h3_continuity_mode(entry) == H3_CONTEXT_WINDOW_MODE)
        }
        if window_lengths:
            if _h3_node_mapping("MiniMaxH3ContextWindows") is None:
                raise RuntimeError("Update ComfyUI to a version with MiniMaxH3ContextWindows.")
            if is_selflift:
                raise ValueError("Context Window requires Single or Dual sampling. SelfLift uses a fixed step callback schedule.")
            for index in window_lengths:
                if index > 0 and _h3_continuity_mode(all_entries[index]) in {"context_drift", "context_swap"}:
                    raise ValueError(f"Set the start of Context Window segment {index + 1} to Shot or Context. Drift Control requires a single latent span.")
        has_sampling_tasks = not is_passthrough and any(
            not h3_task_is_passthrough(entry) for _, entry in selected_entries
        )

        geiru_segments = set()
        if supports_masked_hold:
            geiru_segments = {
                index for index, entry in selected_entries
                if index > 0
                and _h3_continuity_mode(entry) == "context"
                and index not in window_lengths
                and not h3_task_is_passthrough(entry)
                and h3_locked_audio_track(entry, info) is None
                and h3_locked_video_track(entry, info) is None
            }
        first_selected_index, first_selected_entry = selected_entries[0]
        first_selected_continuity = _h3_continuity_mode(first_selected_entry)
        first_selected_content = (
            first_selected_entry.get("task", {}).get("content", {})
            if isinstance(first_selected_entry.get("task"), dict)
            else {}
        )
        first_selected_overlap = (
            h3_context_overlap_frames(first_selected_content)
            if first_selected_continuity in H3_CONTEXT_CONTINUITY_MODES
            else H3_CONTEXT_SOURCE_FRAMES
        )
        resume_render_context_frames = 0
        if (
            first_selected_index > 0
            and first_selected_continuity in H3_CONTEXT_CONTINUITY_MODES
            and not is_passthrough
            and not h3_task_is_passthrough(first_selected_entry)
        ):
            previous_index = first_selected_index - 1
            if not has_h3_context_latent(
                safe_project_name,
                previous_index,
                resolution="high",
                output_directory=folder_paths.get_output_directory(),
            ):
                raise ValueError(
                    f"Cannot start segment {first_selected_index + 1} with "
                    f"{first_selected_continuity}: segment {previous_index + 1} "
                    "has no active context latent. Generate or restore the "
                    "previous segment first."
                )
            if previous_index in aligned_ranges and not has_h3_context_latent(
                safe_project_name, previous_index, resolution="high", output_directory=output_directory,
                context_timeline_range=aligned_ranges[previous_index],
            ):
                raise ValueError(
                    f"Segment {previous_index + 1}'s saved context does not match the aligned timeline. "
                    "Regenerate that segment before continuing."
                )
            if first_selected_overlap > H3_CONTEXT_SOURCE_FRAMES:
                available_context_frames = h3_context_latent_frame_count(
                    safe_project_name,
                    previous_index,
                    resolution="high",
                    output_directory=folder_paths.get_output_directory(),
                )
                if (
                    available_context_frames is not None
                    and available_context_frames < first_selected_overlap
                ):
                    if supports_native_single_pass and h3_render_context_source(
                        safe_project_name, previous_index, first_selected_overlap,
                        output_directory=output_directory, context_timeline_range=aligned_ranges.get(previous_index),
                    ) is not None:
                        resume_render_context_frames = first_selected_overlap
                        log_node_info(
                            node_name, f"Restoring {first_selected_overlap}-frame context from segment "
                            f"{previous_index + 1}'s saved render latent.",
                        )
                    else:
                        raise ValueError(
                            f"Cannot start segment {first_selected_index + 1} with "
                            f"{first_selected_overlap}-frame overlap: segment "
                            f"{previous_index + 1} only saved {available_context_frames} "
                            "context frames. Regenerate the previous segment or lower "
                            "context_overlap_frames."
                        )
            previous_is_passthrough = (
                h3_active_segment_is_passthrough(
                    safe_project_name,
                    previous_index,
                    folder_paths.get_output_directory(),
                )
                if is_selflift else False
            )
            if is_selflift and not has_h3_context_latent(
                safe_project_name,
                previous_index,
                resolution="low",
                output_directory=folder_paths.get_output_directory(),
                allow_low_fallback=previous_is_passthrough,
            ):
                raise ValueError(
                    f"Cannot start SelfLift segment {first_selected_index + 1} "
                    f"with {first_selected_continuity}: segment "
                    f"{previous_index + 1} has no active low-resolution context "
                    "latent. Regenerate the previous segment with SelfLift first."
                )
        resume_task_index: int | None = None
        if run_second_pass and checkpoint_layout_matches:
            first_selected_index = selected_entries[0][0]
            if has_h3_first_pass_checkpoint(
                safe_project_name,
                first_selected_index,
                folder_paths.get_output_directory(),
                geiru_drop=first_selected_index in geiru_segments,
                geiru_context_frames=(
                    first_selected_overlap if first_selected_index in geiru_segments else 0
                ),
                require_full_span=(
                    first_selected_index in window_lengths
                    or (first_selected_index > 0 and first_selected_continuity in H3_CONTEXT_CONTINUITY_MODES)
                ),
                window_settings=task_layout[first_selected_index].get("window_settings"),
                **({"context_timeline_range": aligned_ranges[first_selected_index]} if first_selected_index in aligned_ranges else {}),
            ):
                resume_task_index = first_selected_index
                log_node_info(
                    node_name,
                    f"Resuming segment {first_selected_index} from its first-pass checkpoint",
                )

        segment_refmods = {
            source_index: task_refmod_names(info, member)
            for task_index, _ in selected_entries
            for source_index, member in task_groups[task_index]
        }
        active_refmods = any(
            segment_refmods[source_index]
            for task_index, entry in selected_entries
            if not is_passthrough and not h3_task_is_passthrough(entry)
            for source_index, _ in task_groups[task_index]
        )
        if active_refmods and not _h3_node_mapping("MiniMaxH3RefModApply"):
            raise RuntimeError("Install ComfyUI-MiniMaxH3Mod to apply multitrack RefMods.")
        refmod_cache = RefModLoadCache() if active_refmods and not uses_linked_prepare else None
        refmod_fingerprint = track_refmod_fingerprint(info) if active_refmods and uses_linked_prepare else ()

        initialize_h3_project(safe_project_name, output_info, output_directory)
        if project_save == "override" and segment_count == -1:
            clear_h3_project_segments_from(
                safe_project_name,
                (
                    resume_task_index + 1
                    if resume_task_index is not None
                    else segment_start_index
                ),
                folder_paths.get_output_directory(),
            )
            report_step(19)

        log_node_info(
            node_name,
            f"Found {len(all_entries)} segments; processing {len(selected_entries)}",
        )
        report_step(20)
        first_pass_seed = int(_first_input(kwargs.get("seed"), 42))
        second_pass_seed = first_pass_seed
        selected_upscale_model = str(
            _first_input(
                sampling_config.get("upscale_model"),
                _first_input(kwargs.get("upscale_model"), "None"),
            )
        )
        if not uses_linked_prepare and audio_vae is None:
            raise ValueError(
                "model_loader must include audio_vae to decode MiniMax H3 audio."
            )
        report_step(25)

        graph = GraphBuilder()
        report_step(27)
        preset_name = str(_first_input(kwargs.get("sampling_plan"), "medium"))
        has_context_second_pass = run_second_pass and has_sampling_tasks and any(
            task_index > 0
            and not h3_task_is_passthrough(entry)
            and _h3_continuity_mode(entry) in H3_CONTEXT_CONTINUITY_MODES
            for task_index, entry in selected_entries
        )
        if uses_linked_prepare:
            def raw_sampling_input(name: str) -> Any:
                value = sampling_config.get(name)
                return _raw_project_input(value if value is not None else kwargs.get(name))

            tracks_info_link = _hidden_project_input_link(
                hidden_inputs,
                "tracks_info",
            )
            project_media_static = graph.node(
                "easy h3ProjectStaticPrepare",
                id="project_media_prepare",
                tracks_info=tracks_info_link or info,
            )
            model_inputs = {
                "model_loader": selected_model_loader,
                "sampling_plan": preset_name,
                "sampling_mode": sampling_mode if has_sampling_tasks else "passthrough",
                "turbo_hint": first_is_turbo,
            }
            for name, value in (
                ("model_loader_2nd", second_model_loader if is_selflift else None),
                ("sampler", raw_sampling_input("sampler")),
                ("sigmas", raw_sampling_input("sigmas")),
            ):
                if value is not None:
                    model_inputs[name] = value
            project_model_static = graph.node(
                "easy h3ProjectStaticPrepare",
                id="project_model_prepare",
                **model_inputs,
            )
            model, second_model = project_model_static.out(2), project_model_static.out(3)
            clip, vae = project_model_static.out(4), project_model_static.out(5)
            audio_vae, preview_vae = project_model_static.out(6), project_model_static.out(7)
            full_locked_audio = project_media_static.out(8)
            first_pass_sampler, first_pass_sigmas = project_model_static.out(9), project_model_static.out(10)
            second_pass_sampler = second_pass_sigmas = context_second_pass_sigmas = None
            if run_second_pass and has_sampling_tasks:
                second_model_inputs = {
                    "model_loader": selected_model_loader,
                    "sampling_plan": preset_name,
                    "sampling_mode": "passthrough",
                    "turbo_hint": first_is_turbo,
                    "run_second_pass": True,
                    "has_context_second_pass": has_context_second_pass,
                }
                for name, value in (
                    ("model_loader_2nd", second_model_loader),
                    ("sampler_2nd", raw_sampling_input("sampler_2nd")),
                    ("sigmas_2nd", raw_sampling_input("sigmas_2nd")),
                ):
                    if value is not None:
                        second_model_inputs[name] = value
                second_pass_prepare = graph.node(
                    "easy h3ProjectStaticPrepare", id="project_second_pass_prepare",
                    **second_model_inputs,
                )
                second_model = second_pass_prepare.out(3)
                second_pass_sampler, second_pass_sigmas = second_pass_prepare.out(11), second_pass_prepare.out(12)
                context_second_pass_sigmas = second_pass_prepare.out(13)
            task_tracks_info_base = shared_images = shared_audio = shared_video = None
        else:
            (task_tracks_info_base, shared_images, shared_audio, shared_video,
             full_locked_audio) = prepare_multitrack_project_media(info)
            first_pass_sampler = first_pass_sigmas = None
            if has_sampling_tasks and any(
                task_index != resume_task_index and not h3_task_is_passthrough(entry)
                for task_index, entry in selected_entries
            ):
                if is_selflift:
                    first_pass_sigmas = _h3_resolve_selflift_sigmas(
                        graph, sigmas=_first_input(kwargs.get("sigmas")),
                        preset_name=preset_name, is_turbo=first_is_turbo)
                else:
                    first_pass_sampler, first_pass_sigmas = _h3_resolve_pass_sampling(
                        graph, pass_name="first_pass", sampler=_first_input(kwargs.get("sampler")),
                        sigmas=_first_input(kwargs.get("sigmas")), preset_name=preset_name,
                        has_second_pass=has_second_pass, is_turbo=first_is_turbo)
            second_pass_sampler = second_pass_sigmas = context_second_pass_sigmas = None
            if run_second_pass and has_sampling_tasks:
                configured_sampler = _first_input(sampling_config.get("sampler_2nd"), _first_input(kwargs.get("sampler_2nd")))
                configured_sigmas = _first_input(sampling_config.get("sigmas_2nd"), _first_input(kwargs.get("sigmas_2nd")))
                custom_second = configured_sampler is not None or configured_sigmas is not None
                second_pass_sampler, second_pass_sigmas = _h3_resolve_pass_sampling(
                    graph, pass_name="second_pass", sampler=configured_sampler,
                    sigmas=configured_sigmas, preset_name=preset_name,
                    has_second_pass=True, is_turbo=second_is_turbo)
                if has_context_second_pass:
                    context_second_pass_sigmas = _h3_resolve_context_second_pass_sigmas(
                        graph, preset_name=preset_name, is_turbo=second_is_turbo,
                        has_custom_second_pass_sampling=custom_second)
        report_step(31)

        report_step(33)

        previous_hires_context_latent: Any | None = None
        previous_low_context_latent: Any | None = None
        previous_joint_audio_source: str | None = None
        previous_artifact: Any | None = None
        detail_anchors: dict[int, Any] = {}
        last_project_output: Any | None = None
        report_step(35)

        def prepare_task(
            task_index: int, entry: dict[str, Any], *, window_member: bool = False, aligned_timing: bool = False,
        ) -> tuple[Any, Any, Any, str, bool, list[str]]:
            task_type = h3_task_type(entry, info)
            generation_mode = h3_generation_mode(task_type)
            task_is_passthrough = is_passthrough or h3_task_is_passthrough(entry)
            refmod_names = [] if task_is_passthrough else segment_refmods[task_index]
            refmod_context = (
                {
                    "names": refmod_names,
                    "use_track_video": generation_mode == "reference",
                    **({"fingerprint": refmod_fingerprint} if uses_linked_prepare else {"cache": refmod_cache}),
                }
                if segment_refmods[task_index] else None
            )
            task_start_frame = max(0, int(entry.get("start_frame", 0)))
            task_end_frame = max(
                task_start_frame,
                int(entry.get("end_frame", task_start_frame)),
            )
            task_duration_frames = max(1, task_end_frame - task_start_frame)
            if uses_linked_prepare:
                segment_static = graph.node(
                    "easy h3ProjectStaticPrepare", id=f"segment_static_prepare_{task_index}",
                    project_static=project_media_static.out(0), task_start_frame=task_start_frame,
                    task_index=task_index,
                    task_duration_frames=task_duration_frames, fps=fps,
                    generation_mode="passthrough" if task_is_passthrough else generation_mode,
                    **({"window_member": True} if window_member else {}),
                    **({"aligned_timing": True} if aligned_timing else {}),
                    **({"refmod_context": refmod_context} if refmod_context is not None else {}),
                    **(
                        {"previous": previous_artifact}
                        if previous_artifact is not None
                        else {}
                    ),
                )
                task_tracks_info, task_locked_audio = segment_static.out(1), segment_static.out(8)
                task_output = graph.node(
                    "easy multiTrackTaskOutput",
                    id=f"task_{task_index}",
                    tracks_info=task_tracks_info,
                    task_index=task_index,
                    prompt_format="default",
                )
            else:
                task_shared_audio, task_shared_video, task_locked_audio = crop_multitrack_project_media(
                    shared_audio, shared_video, full_locked_audio, task_start_frame,
                    task_duration_frames, fps,
                    **({"timeline_video": True} if task_is_passthrough else {}),
                )
                task_tracks_info = prepare_multitrack_project_task_info(
                    task_tracks_info_base, shared_images,
                    task_shared_audio if generation_mode == "reference" or task_is_passthrough else [],
                    task_shared_video if generation_mode == "reference" or task_is_passthrough else [],
                    task_entry=entry,
                )
                if refmod_context is not None:
                    task_tracks_info["_refmod_context"] = refmod_context
                if window_member:
                    task_tracks_info["_h3_window_member"] = True
                if aligned_timing:
                    task_tracks_info["_h3_aligned_task_range"] = (task_start_frame, task_end_frame)
                if task_is_passthrough:
                    task_tracks_info["_h3_timeline_video"] = True
                task_output = graph.node(
                    "easy multiTrackTaskOutput", id=f"task_{task_index}",
                    tracks_info=task_tracks_info,
                    **({"previous": previous_artifact} if previous_artifact is not None else {}),
                    task_index=task_index, prompt_format="default",
                )
            return task_output, task_tracks_info, task_locked_audio, generation_mode, task_is_passthrough, refmod_names

        def encode_task(
            task_index: int, entry: dict[str, Any], task_output: Any, task_tracks_info: Any,
            generation_mode: str, refmod_names: list[str], length: Any, locked_video_length: Any,
            *, cache_by_length: bool, prompt: Any | None = None,
        ) -> tuple[Any, Any, Any]:
            content = entry.get("task", {}).get("content", {})
            if prompt is None:
                prompt = task_output.out(1)
            ref_image_size = str(content.get("ref_image_size", "match")).lower() if isinstance(content, dict) else "match"
            conditioning_inputs = {
                "clip": clip, "vae": vae, "audio_vae": audio_vae,
                "images": task_output.out(4), "prompt": prompt,
                "mode": generation_mode,
                "width": target_width if is_selflift else first_pass_width,
                "height": target_height if is_selflift else first_pass_height,
                "length": length, "ref_image_size": ref_image_size,
            }
            if generation_mode == "reference":
                conditioning_inputs.update({
                    **ref2va.graph_inputs(),
                    "audios": task_output.out(5),
                    "videos": task_output.out(6),
                })
                if locked_video_length is not None:
                    conditioning_inputs["locked_video_timing_frames"] = locked_video_length
            encoded_conditioning = graph.node(
                "easy minimaxH3ToVideo",
                id=f"conditioning_{task_index}",
                **conditioning_inputs,
            )
            conditioning = graph.node(
                "easy h3ConditioningCache",
                id=f"conditioning_cache_{task_index}",
                project_name=safe_project_name,
                segment_index=task_index,
                # The disk cache has one encoder scope for the entire project.
                reference_encoder=ref2va.signature,
                disable_ref_cache=generation_mode == "reference" and ref2va.disable_ref_cache,
                tracks_info=task_tracks_info,
                task_output_ready=prompt,
                model=model,
                clip=clip,
                vae=vae,
                audio_vae=audio_vae,
                conditioning=encoded_conditioning.out(0),
                latent=encoded_conditioning.out(1),
                **({"generation_frames": length} if cache_by_length else {}),
            )
            base_positive = second_pass_positive = conditioning.out(0)
            if refmod_names:
                base_positive = second_pass_positive = graph.node(
                    "MiniMaxH3RefModApply",
                    id=f"refmods_{task_index}",
                    conditioning=base_positive,
                    mods=task_output.out(REFMOD_OUTPUT_INDEX),
                ).out(0)
            # Reference conditioning has no canvas-sized keyframes. Its text and
            # media embeddings can be shared by both sampling resolutions.
            if run_second_pass and generation_mode != "reference" and (
                first_pass_width,
                first_pass_height,
            ) != (target_width, target_height):
                second_inputs = {
                    **conditioning_inputs,
                    "width": target_width,
                    "height": target_height,
                }
                second_pass_positive = graph.node(
                    "easy minimaxH3ToVideo",
                    id=f"second_pass_conditioning_{task_index}",
                    **second_inputs,
                ).out(0)
                if refmod_names:
                    second_pass_positive = graph.node(
                        "MiniMaxH3RefModApply",
                        id=f"second_pass_refmods_{task_index}",
                        conditioning=second_pass_positive,
                        mods=task_output.out(REFMOD_OUTPUT_INDEX),
                    ).out(0)
            initial_latent = conditioning.out(1)
            return base_positive, second_pass_positive, initial_latent

        segment_total = len(selected_entries)
        segment_nodes: dict[str, int] = {}
        for segment_position, (task_index, entry) in enumerate(selected_entries):
            previous_graph_nodes = set(graph.nodes)
            def report_segment_step(
                phase: float,
                *,
                current_position: int = segment_position,
            ) -> None:
                target = 35 + 60 * (current_position + phase) / segment_total
                report_step(target)

            group = task_groups[task_index]
            source_index = group[0][0]
            has_windows = len(group) > 1
            group_end_frame = group[-1][1]["end_frame"]
            task_start_frame = entry["start_frame"]
            task_duration_frames = max(1, group_end_frame - task_start_frame)
            audio_lock_ranges = [
                (member["start_frame"] - task_start_frame, member["end_frame"] - task_start_frame, track["type"])
                for _, member in group if (track := h3_locked_audio_track(member, info)) is not None
            ]
            has_task_locked_audio = bool(audio_lock_ranges)
            locked_video_track = h3_locked_video_track(entry, info)
            preserve_source_timing = has_windows or (
                not audio_only and (has_task_locked_audio or locked_video_track is not None)
            )
            fit_locked_video_timing = preserve_source_timing and locked_video_track is not None and not has_windows
            report_segment_step(0.04)
            task_output, task_tracks_info, task_locked_audio, generation_mode, task_is_passthrough, refmod_names = prepare_task(
                source_index, entry, window_member=has_windows, aligned_timing=task_index in aligned_ranges,
            )
            base_task_length = task_duration_frames if preserve_source_timing else task_output.out(3)
            if has_windows and has_task_locked_audio:
                if uses_linked_prepare:
                    task_locked_audio = graph.node(
                        "easy h3ProjectStaticPrepare", id=f"window_locked_audio_{task_index}",
                        project_static=project_media_static.out(0), task_index=source_index,
                        task_start_frame=task_start_frame, task_duration_frames=task_duration_frames, fps=fps,
                        window_audio_ranges=audio_lock_ranges,
                    ).out(8)
                else:
                    task_locked_audio = crop_h3_window_locked_audio(
                        task_tracks_info_base, task_start_frame, task_duration_frames, fps, audio_lock_ranges,
                    )
            if task_is_passthrough:
                if audio_only:
                    raise ValueError("Passthrough requires a video project, not audio-only mode")
                passthrough = graph.node(
                    "easy h3PassthroughVideo",
                    id=f"passthrough_video_{task_index}",
                    videos=task_output.out(6),
                    frame_count=task_duration_frames,
                    fps=fps,
                    width=target_width,
                    height=target_height,
                    project_name=safe_project_name,
                    segment_index=task_index,
                )
                context_latent = _h3_encode_context_media(
                    graph, passthrough.out(1), passthrough.out(2), vae, audio_vae,
                    f"passthrough_context_{task_index}",
                )
                runtime_context_latent = graph.node(
                    "easy h3MotionContextLatentTrim",
                    id=f"trim_hires_context_latent_{task_index}",
                    latent=context_latent,
                    context_length=str(H3_CONTEXT_SOURCE_FRAMES),
                ).out(0)
                saved_video_end = graph.node(
                    "easy h3SegmentSaveEnd",
                    id=f"save_end_{task_index}",
                    video_path=passthrough.out(0),
                    project_name=safe_project_name,
                    segment_index=task_index,
                )
                artifact_inputs = {
                    "project_name": safe_project_name,
                    "project_save": project_save,
                    "segment_index": task_index,
                    "context_latent": runtime_context_latent,
                    "video_path": saved_video_end.out(0),
                    "tracks_info": output_info,
                    "continuity_mode": "shot",
                    "seed": first_pass_seed,
                    "sampling_pass": "single",
                }
                if previous_artifact is not None:
                    artifact_inputs["previous"] = previous_artifact
                artifact = graph.node(
                    "easy h3ProjectArtifact",
                    id=f"artifact_{task_index}",
                    **artifact_inputs,
                )
                previous_artifact = last_project_output = artifact.out(0)
                previous_hires_context_latent = runtime_context_latent
                previous_low_context_latent = runtime_context_latent
                previous_joint_audio_source = None
                segment_nodes.update({
                    node_id: task_index
                    for node_id in graph.nodes.keys() - previous_graph_nodes
                })
                report_segment_step(1.0)
                continue
            continuity_mode = _h3_continuity_mode(entry)
            geiru_drop = task_index in geiru_segments
            uses_context = continuity_mode in H3_CONTEXT_CONTINUITY_MODES
            uses_swap = continuity_mode in {"context_drift", "context_swap"}
            entry_content = (
                entry.get("task", {}).get("content", {})
                if isinstance(entry.get("task"), dict)
                else {}
            )
            aligned_task_length: Any = (
                minimax_frame_count(base_task_length, round_up=True)
                if preserve_source_timing
                else base_task_length
            )
            task_length: Any = aligned_task_length
            will_have_context_continuity = (
                uses_context
                and (previous_hires_context_latent is not None or task_index > 0)
            )
            context_source_frames = (
                h3_context_overlap_frames(entry_content)
                if uses_context
                else H3_CONTEXT_SOURCE_FRAMES
            )
            next_context_source_frames = H3_CONTEXT_SOURCE_FRAMES
            if task_index + 1 < len(all_entries):
                next_entry = all_entries[task_index + 1]
                if not is_passthrough and not h3_task_is_passthrough(next_entry):
                    next_mode = _h3_continuity_mode(next_entry)
                    if next_mode in H3_CONTEXT_CONTINUITY_MODES:
                        next_content = (
                            next_entry.get("task", {}).get("content", {})
                            if isinstance(next_entry.get("task"), dict)
                            else {}
                        )
                        next_context_source_frames = h3_context_overlap_frames(next_content)
            save_context_frames = max(H3_CONTEXT_SOURCE_FRAMES, next_context_source_frames)
            joint_requested = any(
                h3_joint_decode_enabled(
                    member.get("task", {}).get("content", {})
                    if isinstance(member.get("task"), dict)
                    else None
                )
                for _, member in group
            )
            joint_fallback = None
            if audio_only:
                joint_fallback = "audio-only generation"
            elif fit_locked_video_timing:
                joint_fallback = "locked video timing"
            elif first_pass_only and has_second_pass:
                joint_fallback = "first-pass checkpoint"
            segment_joint_decode = joint_requested and joint_fallback is None
            if joint_requested and joint_fallback:
                log_node_info(node_name, f"Segment {task_index + 1} uses standard delivery for {joint_fallback}.")
            audio_source = "locked" if has_task_locked_audio else "generated"
            joint_prefix_hold = (
                segment_joint_decode and supports_masked_hold and fps == H3_NATIVE_FPS
                and not has_windows and continuity_mode == "context" and task_index > 0
                and all_entries[task_index - 1]["end_frame"] == task_start_frame
                and (
                    has_h3_context_latent(
                        safe_project_name, task_index - 1, output_directory=output_directory,
                        context_timeline_range=aligned_ranges.get(task_index - 1),
                        joint_prefix_audio_source=audio_source,
                    )
                    if previous_hires_context_latent is None else previous_joint_audio_source == audio_source
                )
            )
            use_aligned_timeline = task_index in aligned_ranges
            if use_aligned_timeline:
                base_task_length = task_duration_frames
            planned_valid_frames = (
                task_duration_frames
                if preserve_source_timing or use_aligned_timeline
                else minimax_frame_count(task_duration_frames)
            )
            project_fps = Fraction(str(fps)).limit_denominator(100_000)
            span_plan = plan_context_span(
                planned_valid_frames,
                continuity_mode=continuity_mode if will_have_context_continuity else "shot",
                requested_overlap_frames=context_source_frames if will_have_context_continuity else None,
                geiru_drop=geiru_drop,
                preserve_source_timing=preserve_source_timing,
                locked_audio_only=has_task_locked_audio and locked_video_track is None,
                hold_full_video_prefix=joint_prefix_hold,
                has_windows=has_windows,
                audio_only=audio_only,
                fps_num=project_fps.numerator,
                fps_den=project_fps.denominator,
            )
            if not will_have_context_continuity and not audio_only and span_plan.exceeds_single_window_limit:
                raise ValueError(f"Segment {task_index + 1} needs {span_plan.sampled_frames} frames. Shorten it or use Context Window.")
            actual_overlap: Any = 0
            report_segment_step(0.10)
            if (
                uses_context
                and previous_hires_context_latent is None
                and task_index > 0
            ):
                report_segment_step(0.14)
                loaded_hires_context = graph.node(
                    "easy h3ProjectContextLatentLoad",
                    id=f"load_hires_context_{task_index}",
                    project_name=safe_project_name,
                    segment_index=task_index - 1,
                    resolution="high",
                    **({"render_context_frames": resume_render_context_frames} if resume_render_context_frames else {}),
                )
                previous_hires_context_latent = loaded_hires_context.out(0)
                if has_second_pass or is_selflift:
                    loaded_low_context = graph.node(
                        "easy h3ProjectContextLatentLoad",
                        id=f"load_low_context_{task_index}",
                        project_name=safe_project_name,
                        segment_index=task_index - 1,
                        resolution="low",
                    )
                    previous_low_context_latent = loaded_low_context.out(0)
                else:
                    previous_low_context_latent = previous_hires_context_latent
                report_segment_step(0.18)
            context_trim_frames: Any | None = None
            first_pass_context_trim_frames: Any | None = None
            first_pass_context_latent = (
                previous_low_context_latent
                if has_second_pass
                else previous_hires_context_latent
            )
            has_context_continuity = (
                uses_context
                and first_pass_context_latent is not None
            )
            prompt = task_output.out(1)
            if has_context_continuity:
                context_span = graph.node(
                    "easy h3ContextSampleSpan", id=f"context_length_{task_index}",
                    valid_frames=base_task_length, requested_overlap=context_source_frames,
                    context_latent=first_pass_context_latent, continuity_mode=continuity_mode,
                    preserve_source_timing=preserve_source_timing, has_windows=has_windows,
                    audio_only=audio_only, geiru_drop=geiru_drop,
                    **({"hires_context_latent": previous_hires_context_latent} if run_second_pass and has_second_pass else {}),
                )
                task_length = context_span.out(0)
                actual_overlap = context_span.out(1)
                prompt = graph.node(
                    "easy h3ContextPrompt",
                    id=f"context_prompt_{task_index}",
                    prompt=prompt,
                    context_latent=first_pass_context_latent,
                    context_frames=context_source_frames,
                ).out(0)
            root_duration = max(1, entry["end_frame"] - task_start_frame)
            root_length = minimax_frame_count(root_duration, round_up=True) if has_windows else task_length
            base_positive, second_pass_positive, initial_latent = encode_task(
                source_index, entry, task_output, task_tracks_info, generation_mode, refmod_names,
                root_length, minimax_frame_count(root_duration, round_up=True)
                if has_windows and locked_video_track is not None else aligned_task_length
                if fit_locked_video_timing else None,
                cache_by_length=geiru_drop or has_windows or use_aligned_timeline, prompt=prompt,
            )
            first_window_conditions: list[tuple[Any, int, int]] = []
            second_window_conditions: list[tuple[Any, int, int]] = []
            if has_windows:
                initial_latent = graph.node(
                    "EmptyMiniMaxH3LatentAV", id=f"window_latent_{task_index}",
                    width=first_pass_width, height=first_pass_height, length=task_length,
                ).out(0)
                base_positive = graph.node(
                    "easy h3WindowConditioning", id=f"window_start_conditioning_{task_index}",
                    conditioning=base_positive, start_frame=0, duration_frames=root_duration,
                ).out(0)
                for member_index, member in group[1:]:
                    member_task, member_info, _, member_mode, _, member_mods = prepare_task(
                        member_index, member, window_member=True,
                    )
                    member_duration = member["end_frame"] - member["start_frame"]
                    member_length = minimax_frame_count(member_duration, round_up=True)
                    member_positive, member_second_positive, _ = encode_task(
                        member_index, member, member_task, member_info, member_mode, member_mods,
                        member_length, member_length if h3_locked_video_track(member, info) is not None else None,
                        cache_by_length=True,
                    )
                    offset = member["start_frame"] - task_start_frame
                    first_window_conditions.append((member_positive, offset, member_duration))
                    second_window_conditions.append((member_second_positive, offset, member_duration))
            positive = base_positive

            # Lock task audio after the context source is known so its timeline
            # can be shifted behind the copied source prefix. The extra 12
            # generated frames required by H3's temporal grid are removed from
            # the tail after decoding, not from the task's opening frames.
            if has_task_locked_audio:
                report_segment_step(0.20)
                initial_latent = graph.node(
                    "easy minimaxH3AudioLock",
                    id=f"audio_lock_{task_index}",
                    latent=initial_latent,
                    audio_vae=audio_vae,
                    audio=task_locked_audio,
                    remix_strength=1.0,
                    short_audio_mode="silence",
                    prepend_frames=actual_overlap,
                    frame_rate=fps,
                ).out(0)

            first_pass_sampling_model = model
            context_detail: dict[str, int | float] = {}
            if has_context_continuity:
                report_segment_step(0.22)
                if uses_swap:
                    context_swap = graph.node(
                        "easy MiniMaxH3ContextSwap",
                        id=f"first_pass_context_swap_noise_{task_index}",
                        model=model,
                        latent=initial_latent,
                        context_latent=first_pass_context_latent,
                        sigmas=first_pass_sigmas,
                        context_length=str(context_source_frames),
                        seed=(first_pass_seed + task_index) & 0xFFFFFFFFFFFFFFFF,
                        continue_audio=True,
                        freeze_audio=False,
                    )
                    first_pass_sampling_model = context_swap.out(0)
                    initial_latent = context_swap.out(1)
                    first_pass_context_trim_frames = context_swap.out(2)
                    context_trim_frames = first_pass_context_trim_frames
                else:
                    masked_hold = supports_masked_hold and not preserve_source_timing and task_index != resume_task_index
                    motion_context = graph.node(
                        "easy MiniMaxH3MotionContextHard",
                        id=f"hard_motion_context_{task_index}",
                        conditioning=positive,
                        vae=vae,
                        latent=initial_latent,
                        context_latent=first_pass_context_latent,
                        context_length=str(context_source_frames),
                        video_transition_steps=4,
                        audio_transition_steps=4,
                        video_anchor_only=not audio_only,
                        **({"masked_hold": True} if masked_hold else {}),
                        **({"geiru_drop": True} if geiru_drop else {}),
                        **({"hold_full_video_prefix": True} if joint_prefix_hold and not masked_hold else {}),
                    )
                    positive = motion_context.out(0)
                    first_pass_context_trim_frames = motion_context.out(1)
                    context_trim_frames = first_pass_context_trim_frames
                    initial_latent = motion_context.out(2)
                    anchor_root = detail_anchor_roots.get(task_index)
                    if (
                        supports_native_single_pass and segment_joint_decode and not has_windows
                        and continuity_mode == "context"
                    ):
                        detail_inputs: dict[str, Any] = {}
                        if anchor_root is not None:
                            if anchor_root not in detail_anchors:
                                detail_anchors[anchor_root] = graph.node(
                                    "easy h3ProjectContextLatentLoad", id=f"load_detail_anchor_{anchor_root}",
                                    project_name=safe_project_name, segment_index=anchor_root, resolution="render_anchor",
                                ).out(0)
                            detail_inputs.update(
                                root_anchor=detail_anchors[anchor_root],
                                frames_from_root=task_start_frame - all_entries[anchor_root]["start_frame"],
                            )
                            context_detail["first_segment_index"] = anchor_root
                        context_detail["tail_noise"] = tail_noise
                        detail = graph.node(
                            "easy h3ContextDetail", id=f"context_detail_{task_index}",
                            model=model, conditioning=positive, latent=initial_latent,
                            prefix_frames=first_pass_context_trim_frames, masked_hold=masked_hold or joint_prefix_hold,
                            seed=(first_pass_seed + task_index) & 0xFFFFFFFFFFFFFFFF, tail_noise=tail_noise,
                            **detail_inputs,
                        )
                        first_pass_sampling_model, positive = detail.out(0), detail.out(1)
            else:
                report_segment_step(0.22)

            if has_windows and task_index != resume_task_index:
                positive = _h3_combine_window_conditions(
                    graph, positive, first_window_conditions, task_index, "first",
                    first_pass_context_trim_frames if first_pass_context_trim_frames is not None else 0,
                )
                first_pass_sampling_model = graph.node(
                    "easy h3ProjectContextWindows", id=f"first_pass_context_windows_{task_index}",
                    model=first_pass_sampling_model, sigmas=first_pass_sigmas,
                    context_length=window_lengths[task_index],
                    **task_layout[task_index]["window_settings"],
                ).out(0)

            report_segment_step(0.28)
            selflift_low_latent: Any | None = None
            if is_selflift:
                report_segment_step(0.38)
                selflift_inputs: dict[str, Any] = {
                    "model": first_pass_sampling_model,
                    "highres_model": (
                        second_model
                        if second_model_loader is not None
                        else first_pass_sampling_model
                    ),
                    "positive": positive,
                    "vae": vae,
                    "latent_image": initial_latent,
                    "sigmas": first_pass_sigmas,
                    "seed": first_pass_seed,
                    "transition_ratio": transition_ratio,
                    "lowres_scale": lowres_scale,
                    "rho": 0.1 if has_context_continuity else 0.0,
                    "w_max": 0.7,
                    "w_min": 0.25,
                    "upscaler_model": selected_upscale_model,
                    "enabled_tiling": tiling_enabled,
                    "tile_count": tile_count,
                }
                if has_sampling_preview:
                    selflift_inputs.update({
                        "preview_vae": preview_vae,
                        "preview_node_id": preview_node_id,
                        "generated_frame_count": task_length,
                        "preview_fps": fps,
                        "segment_index": task_index,
                        "sampling_pass": "selflift",
                    })
                if (
                    has_context_continuity
                    and previous_low_context_latent is not None
                ):
                    selflift_inputs["low_context_latent"] = previous_low_context_latent
                if previous_artifact is not None:
                    selflift_inputs["previous"] = previous_artifact
                selflift_sample = graph.node(
                    "easy minimaxH3SelfLiftSampler",
                    id=f"selflift_sample_{task_index}",
                    **selflift_inputs,
                )
                first_pass_latent = selflift_sample.out(0)
                selflift_low_latent = selflift_sample.out(1)
            else:
                first_pass_guider = graph.node(
                    "BasicGuider",
                    id=f"first_pass_guider_{task_index}",
                    model=first_pass_sampling_model,
                    conditioning=positive,
                )
                if task_index == resume_task_index:
                    report_segment_step(0.38)
                    first_pass_latent = graph.node(
                        "easy h3ProjectContextLatentLoad",
                        id=f"resume_first_pass_{task_index}",
                        project_name=safe_project_name,
                        segment_index=task_index,
                        resolution="checkpoint",
                    ).out(0)
                else:
                    report_segment_step(0.32)
                    first_pass_noise = graph.node(
                        "RandomNoise",
                        id=f"first_pass_noise_{task_index}",
                        noise_seed=first_pass_seed,
                    )
                    report_segment_step(0.38)
                    sampling_inputs: dict[str, Any] = {
                        "noise": first_pass_noise.out(0),
                        "guider": first_pass_guider.out(0),
                        "sampler": first_pass_sampler,
                        "sigmas": first_pass_sigmas,
                        "latent_image": initial_latent,
                        "project_name": safe_project_name,
                        "segment_index": task_index,
                    }
                    if previous_artifact is not None:
                        sampling_inputs["previous"] = previous_artifact
                    sampling_start = graph.node(
                        "easy h3SegmentSamplingStart",
                        id=f"sampling_start_{task_index}",
                        sampling_pass="first",
                        **sampling_inputs,
                    )
                    preview_inputs = (
                        {
                            "preview_vae": preview_vae,
                            "preview_node_id": preview_node_id,
                            "generated_frame_count": task_length,
                            "preview_fps": fps,
                            "segment_index": task_index,
                            "sampling_pass": "first",
                        }
                        if has_sampling_preview
                        else {}
                    )
                    first_pass_sample = graph.node(
                        "easy h3SamplingPreviewSampler"
                        if has_sampling_preview
                        else "SamplerCustomAdvanced",
                        id=f"first_pass_sample_{task_index}",
                        noise=sampling_start.out(0),
                        guider=sampling_start.out(1),
                        sampler=sampling_start.out(2),
                        sigmas=sampling_start.out(3),
                        latent_image=sampling_start.out(4),
                        **preview_inputs,
                    )
                    first_pass_latent = first_pass_sample.out(1)
                    if run_second_pass:
                        first_pass_latent = graph.node(
                            "easy h3FirstPassCheckpoint",
                            id=f"first_pass_checkpoint_{task_index}",
                            latent=first_pass_latent,
                        ).out(0)
            final_latent = first_pass_latent
            report_segment_step(0.42)

            if run_second_pass:
                segment_second_pass_sigmas = second_pass_sigmas
                if (
                    uses_context
                    and previous_hires_context_latent is not None
                    and context_second_pass_sigmas is not None
                ):
                    segment_second_pass_sigmas = context_second_pass_sigmas
                if audio_only or upscale_by <= 1:
                    report_segment_step(0.46)
                    upscaled_latent = final_latent
                else:
                    report_segment_step(0.45)
                    separated = graph.node(
                        "LTXVSeparateAVLatent",
                        id=f"separate_first_pass_{task_index}",
                        av_latent=final_latent,
                    )
                    if selected_upscale_model != "None":
                        report_segment_step(0.50)
                        upscaled_video = graph.node(
                            "easy minimaxH3LatentUpscaler",
                            id=f"latent_upscale_{task_index}",
                            **_h3_latent_upscale_inputs(
                                separated.out(0),
                                selected_upscale_model,
                                target_width,
                                target_height
                            ),
                        )
                        video_latent = upscaled_video.out(0)
                    else:
                        report_segment_step(0.48)
                        first_pass_images = graph.node(
                            "VAEDecode",
                            id=f"first_pass_decode_{task_index}",
                            samples=separated.out(0),
                            vae=vae,
                        )
                        report_segment_step(0.51)
                        resized = graph.node(
                            "ImageResizeKJv2",
                            id=f"first_pass_resize_{task_index}",
                            **_h3_image_resize_inputs(
                                first_pass_images.out(0),
                                target_width,
                                target_height,
                            ),
                        )
                        report_segment_step(0.54)
                        encoded_video = graph.node(
                            "VAEEncode",
                            id=f"first_pass_reencode_{task_index}",
                            pixels=resized.out(0),
                            vae=vae,
                        )
                        video_latent = encoded_video.out(0)

                    report_segment_step(0.57)
                    upscaled_latent = graph.node(
                        "LTXVConcatAVLatent",
                        id=f"first_pass_recombine_{task_index}",
                        video_latent=video_latent,
                        audio_latent=separated.out(1),
                    ).out(0)

                second_pass_sampling_model = second_model
                if (
                    uses_context
                    and previous_hires_context_latent is not None
                ):
                    report_segment_step(0.59)
                    # Second pass is deliberately kept as an ordinary hi-res refine path.
                    # No context noise, no split-prior, and no Drift-Control patching here.
                    hires_continuity = graph.node(
                        "easy MiniMaxH3HiResContinuity",
                        id=f"hires_continuity_{task_index}",
                        current_hires_latent=upscaled_latent,
                        previous_hires_latent=previous_hires_context_latent,
                        context_length=str(context_source_frames),
                        video_transition_steps=0 if joint_prefix_hold else 4,
                        video_anchor_only=not audio_only and not joint_prefix_hold,
                        vae=vae,
                    )
                    upscaled_latent = hires_continuity.out(0)
                    context_trim_frames = hires_continuity.out(1)

                if has_windows:
                    prefix = context_trim_frames if context_trim_frames is not None else 0
                    second_pass_positive = graph.node(
                        "easy h3WindowConditioning", id=f"second_window_start_conditioning_{task_index}",
                        conditioning=second_pass_positive, start_frame=0,
                        duration_frames=root_duration, prefix_frames=prefix,
                    ).out(0)
                    second_pass_positive = _h3_combine_window_conditions(
                        graph, second_pass_positive, second_window_conditions, task_index, "second", prefix,
                    )
                    second_pass_sampling_model = graph.node(
                        "easy h3ProjectContextWindows", id=f"second_pass_context_windows_{task_index}",
                        model=second_pass_sampling_model, sigmas=segment_second_pass_sigmas,
                        context_length=window_lengths[task_index],
                        **task_layout[task_index]["window_settings"],
                    ).out(0)

                report_segment_step(0.62)
                second_pass_noise = graph.node(
                    "DisableNoise" if disable_2nd_noise else "RandomNoise",
                    id=f"second_pass_noise_{task_index}",
                    **({} if disable_2nd_noise else {"noise_seed": second_pass_seed}),
                )
                report_segment_step(0.66)
                second_pass_guider = graph.node(
                    "BasicGuider",
                    id=f"second_pass_guider_{task_index}",
                    model=second_pass_sampling_model,
                    conditioning=second_pass_positive,
                )
                report_segment_step(0.71)
                second_sampling_start = graph.node(
                    "easy h3SegmentSamplingStart",
                    id=f"second_sampling_start_{task_index}",
                    noise=second_pass_noise.out(0),
                    guider=second_pass_guider.out(0),
                    sampler=second_pass_sampler,
                    sigmas=segment_second_pass_sigmas,
                    latent_image=upscaled_latent,
                    project_name=safe_project_name,
                    segment_index=task_index,
                    sampling_pass="second",
                )
                second_preview_inputs = (
                    {
                        "preview_vae": preview_vae,
                        "preview_node_id": preview_node_id,
                        "generated_frame_count": task_length,
                        "preview_fps": fps,
                        "segment_index": task_index,
                        "sampling_pass": "second",
                    }
                    if has_sampling_preview
                    else {}
                )
                if tiling_enabled:
                    second_preview_inputs.update({
                        "enabled_tiling": True,
                        "tile_count": tile_count,
                    })
                second_pass_sample = graph.node(
                    "easy h3SamplingPreviewSampler"
                    if has_sampling_preview or tiling_enabled
                    else "SamplerCustomAdvanced",
                    id=f"second_pass_sample_{task_index}",
                    noise=second_sampling_start.out(0),
                    guider=second_sampling_start.out(1),
                    sampler=second_sampling_start.out(2),
                    sigmas=second_sampling_start.out(3),
                    latent_image=second_sampling_start.out(4),
                    **second_preview_inputs,
                )
                final_latent = second_pass_sample.out(1)
            else:
                report_segment_step(0.71)

            if task_index in detail_root_indices:
                detail_anchors[task_index] = graph.node(
                    "easy h3FirstVideoToken", id=f"detail_anchor_{task_index}", latent=final_latent,
                ).out(0)

            low_stage_context_latent = (
                selflift_low_latent
                if is_selflift and selflift_low_latent is not None
                else first_pass_latent
                if has_second_pass
                else final_latent
            )
            hires_context_reencoded = False
            low_context_reencoded = False
            use_direct_context_extract = (
                span_plan.direct_latent_context_extractable
                and (segment_joint_decode or use_aligned_timeline or has_task_locked_audio)
            )
            joint_preview_decoder: Any | None = None
            if audio_only:
                output_audio = graph.node(
                    "VAEDecodeAudio",
                    id=f"decode_audio_{task_index}",
                    samples=final_latent,
                    vae=audio_vae,
                ).out(0)
                project_hires_context_latent = final_latent
                project_low_context_latent = low_stage_context_latent
                if context_trim_frames is not None or has_windows:
                    output_audio, project_hires_context_latent = _h3_encode_audio_context(
                        graph, output_audio, audio_vae, context_trim_frames if context_trim_frames is not None else 0,
                        base_task_length, fps, not has_task_locked_audio,
                        f"hires_audio_context_{task_index}",
                        native_audio_timing=has_windows,
                    )
                    if (has_second_pass and run_second_pass) or (
                        is_selflift and selflift_low_latent is not None
                    ):
                        low_audio = graph.node(
                            "VAEDecodeAudio", id=f"low_audio_context_decode_{task_index}",
                            samples=low_stage_context_latent, vae=audio_vae,
                        ).out(0)
                        _, project_low_context_latent = _h3_encode_audio_context(
                            graph, low_audio, audio_vae, first_pass_context_trim_frames if first_pass_context_trim_frames is not None else 0,
                            base_task_length, fps, not has_task_locked_audio,
                            f"low_audio_context_{task_index}",
                            native_audio_timing=has_windows,
                        )
                    else:
                        project_low_context_latent = project_hires_context_latent

                report_segment_step(0.89)
                saved_audio = output_audio
                if has_task_locked_audio:
                    saved_audio = graph.node(
                        "easy h3LockedAudioSelect",
                        id=f"locked_audio_select_{task_index}",
                        generated_audio=output_audio,
                        locked_audio=task_locked_audio,
                    ).out(0)
                saved_media_inputs = {
                    "audio": saved_audio,
                }
            elif segment_joint_decode:
                report_segment_step(0.76)
                proxy_inputs: dict[str, Any] = {
                    "latent": final_latent,
                    "vae": vae,
                    "audio_vae": audio_vae,
                    "trim_frames": (
                        context_trim_frames if context_trim_frames is not None else 0
                    ),
                    "output_frames": base_task_length,
                    "fps": fps,
                    "pad_audio": has_windows or not has_task_locked_audio,
                    "fit_video_duration": fit_locked_video_timing,
                    "native_audio_timing": has_windows,
                    "has_locked_audio": has_task_locked_audio,
                }
                if uses_linked_prepare or preview_vae is not None:
                    proxy_inputs["preview_vae"] = preview_vae
                if has_task_locked_audio:
                    proxy_inputs["locked_audio"] = task_locked_audio
                proxy_decode = graph.node(
                    "easy h3JointProxyDecode",
                    id=f"joint_proxy_decode_{task_index}",
                    **proxy_inputs,
                )
                output_images = proxy_decode.out(0)
                saved_audio = proxy_decode.out(1)
                joint_preview_decoder = proxy_decode.out(2)
                report_segment_step(0.84)

                project_hires_context_latent = final_latent
                project_low_context_latent = low_stage_context_latent
                low_delivered_images: Any | None = None
                if not use_direct_context_extract and (
                    context_trim_frames is not None or preserve_source_timing or use_aligned_timeline
                ):
                    # Rebuild context at the exact delivery cut using the official VAE.
                    official_images = graph.node(
                        "VAEDecode",
                        id=f"joint_context_video_decode_{task_index}",
                        samples=final_latent,
                        vae=vae,
                    ).out(0)
                    official_audio = graph.node(
                        "VAEDecodeAudio",
                        id=f"joint_context_audio_decode_{task_index}",
                        samples=final_latent,
                        vae=audio_vae,
                    ).out(0)
                    official_trimmed = graph.node(
                        "easy h3ContextMediaTrim",
                        id=f"joint_context_trim_{task_index}",
                        images=official_images,
                        audio=official_audio,
                        trim_frames=(
                            context_trim_frames if context_trim_frames is not None else 0
                        ),
                        output_frames=base_task_length,
                        pad_audio=has_windows or not has_task_locked_audio,
                        **(
                            {"fit_video_duration": True}
                            if fit_locked_video_timing
                            else {}
                        ),
                        fps=fps,
                        **({"native_audio_timing": True} if has_windows else {}),
                    )
                    project_hires_context_latent = _h3_encode_context_media(
                        graph,
                        official_trimmed.out(0),
                        saved_audio if has_windows else official_trimmed.out(1),
                        vae,
                        audio_vae,
                        f"hires_context_{task_index}",
                        context_frames=save_context_frames,
                    )
                    hires_context_reencoded = True
                    if (has_second_pass and run_second_pass) or (
                        is_selflift and selflift_low_latent is not None
                    ):
                        low_context_images = graph.node(
                            "VAEDecode",
                            id=f"low_context_video_decode_{task_index}",
                            samples=low_stage_context_latent,
                            vae=vae,
                        )
                        low_context_audio = graph.node(
                            "VAEDecodeAudio",
                            id=f"low_context_audio_decode_{task_index}",
                            samples=low_stage_context_latent,
                            vae=audio_vae,
                        )
                        low_context_media = graph.node(
                            "easy h3ContextMediaTrim",
                            id=f"low_context_trim_{task_index}",
                            images=low_context_images.out(0),
                            audio=low_context_audio.out(0),
                            trim_frames=(
                                first_pass_context_trim_frames
                                if first_pass_context_trim_frames is not None
                                else 0
                            ),
                            output_frames=base_task_length,
                            **(
                                {"fit_video_duration": True}
                                if fit_locked_video_timing
                                else {}
                            ),
                            fps=fps,
                            **({"native_audio_timing": True} if has_windows else {}),
                        )
                        low_delivered_images = low_context_media.out(0)
                        project_low_context_latent = _h3_encode_context_media(
                            graph,
                            low_context_media.out(0),
                            low_context_media.out(1),
                            vae,
                            audio_vae,
                            f"low_context_{task_index}",
                            context_frames=save_context_frames,
                        )
                        low_context_reencoded = True
                    else:
                        project_low_context_latent = project_hires_context_latent
                        low_context_reencoded = hires_context_reencoded
                report_segment_step(0.89)
                saved_video = graph.node(
                    "easy saveVideo",
                    id=f"save_video_{task_index}",
                    input_mode="images+audio",
                    **{
                        "input_mode.images": output_images,
                        "input_mode.audio": saved_audio,
                        "input_mode.fps": fps,
                        "output_mode": "hide&save",
                    },
                    filename_prefix=(
                        f"easy_media/projects/{safe_project_name}/"
                        f".staging_video_{task_index}"
                    ),
                )
                saved_video_end = graph.node(
                    "easy h3SegmentSaveEnd",
                    id=f"save_end_{task_index}",
                    video_path=saved_video.out(1),
                    project_name=safe_project_name,
                    segment_index=task_index,
                )
                saved_media_inputs = {"video_path": saved_video_end.out(0)}
            else:
                report_segment_step(0.76)
                decoded_images = graph.node(
                    "VAEDecode",
                    id=f"decode_video_{task_index}",
                    samples=final_latent,
                    vae=vae,
                )
                report_segment_step(0.80)
                decoded_audio = graph.node(
                    "VAEDecodeAudio",
                    id=f"decode_audio_{task_index}",
                    samples=final_latent,
                    vae=audio_vae,
                )
                output_images = decoded_images.out(0)
                output_audio = decoded_audio.out(0)
                if context_trim_frames is not None or preserve_source_timing or use_aligned_timeline:
                    report_segment_step(0.84)
                    trimmed = graph.node(
                        "easy h3ContextMediaTrim",
                        id=f"motion_context_trim_{task_index}",
                        images=output_images,
                        audio=output_audio,
                        trim_frames=(
                            context_trim_frames if context_trim_frames is not None else 0
                        ),
                        output_frames=base_task_length,
                        pad_audio=has_windows or not has_task_locked_audio,
                        **(
                            {"fit_video_duration": True}
                            if fit_locked_video_timing
                            else {}
                        ),
                        fps=fps,
                        **({"native_audio_timing": True} if has_windows else {}),
                    )
                    output_images = trimmed.out(0)
                    output_audio = trimmed.out(1)
                else:
                    report_segment_step(0.84)

                if has_task_locked_audio and not has_windows:
                    locked_audio_align = graph.node(
                        "easy h3LockedAudioDurationAlign",
                        id=f"locked_audio_duration_align_{task_index}",
                        images=output_images,
                        audio=output_audio,
                        fps=fps,
                    )
                    output_audio = locked_audio_align.out(0)

                saved_audio = output_audio
                if has_task_locked_audio:
                    saved_audio = graph.node(
                        "easy h3LockedAudioSelect",
                        id=f"locked_audio_select_{task_index}",
                        generated_audio=output_audio,
                        locked_audio=task_locked_audio,
                    ).out(0)

                project_hires_context_latent = final_latent
                project_low_context_latent = low_stage_context_latent
                low_delivered_images: Any | None = None
                if not use_direct_context_extract and (
                    context_trim_frames is not None or preserve_source_timing or use_aligned_timeline
                ):
                    # Rebuild continuity from the delivered span after removing
                    # the optional context head and temporal-grid tail.
                    project_hires_context_latent = _h3_encode_context_media(
                        graph,
                        output_images,
                        saved_audio if has_windows else output_audio,
                        vae,
                        audio_vae,
                        f"hires_context_{task_index}",
                        context_frames=save_context_frames,
                    )
                    hires_context_reencoded = True
                    if (has_second_pass and run_second_pass) or (
                        is_selflift and selflift_low_latent is not None
                    ):
                        low_context_images = graph.node(
                            "VAEDecode",
                            id=f"low_context_video_decode_{task_index}",
                            samples=low_stage_context_latent,
                            vae=vae,
                        )
                        low_context_audio = graph.node(
                            "VAEDecodeAudio",
                            id=f"low_context_audio_decode_{task_index}",
                            samples=low_stage_context_latent,
                            vae=audio_vae,
                        )
                        low_context_media = graph.node(
                            "easy h3ContextMediaTrim",
                            id=f"low_context_trim_{task_index}",
                            images=low_context_images.out(0),
                            audio=low_context_audio.out(0),
                            trim_frames=(
                                first_pass_context_trim_frames
                                if first_pass_context_trim_frames is not None
                                else 0
                            ),
                            output_frames=base_task_length,
                            **(
                                {"fit_video_duration": True}
                                if fit_locked_video_timing
                                else {}
                            ),
                            fps=fps,
                            **({"native_audio_timing": True} if has_windows else {}),
                        )
                        low_delivered_images = low_context_media.out(0)
                        project_low_context_latent = _h3_encode_context_media(
                            graph,
                            low_context_media.out(0),
                            low_context_media.out(1),
                            vae,
                            audio_vae,
                            f"low_context_{task_index}",
                            context_frames=save_context_frames,
                        )
                        low_context_reencoded = True
                    else:
                        project_low_context_latent = project_hires_context_latent
                        low_context_reencoded = hires_context_reencoded
                report_segment_step(0.89)
                # Keep decoded audio for latent continuity, but deliver the original
                # task audio in the video so the project needs no separate WAV.
                saved_video = graph.node(
                    "easy saveVideo",
                    id=f"save_video_{task_index}",
                    input_mode="images+audio",
                    **{
                        "input_mode.images": output_images,
                        "input_mode.audio": saved_audio,
                        "input_mode.fps": fps,
                        "output_mode": "hide&save",
                    },
                    filename_prefix=(
                        f"easy_media/projects/{safe_project_name}/"
                        f".staging_video_{task_index}"
                    ),
                )
                saved_video_end = graph.node(
                    "easy h3SegmentSaveEnd",
                    id=f"save_end_{task_index}",
                    video_path=saved_video.out(1),
                    project_name=safe_project_name,
                    segment_index=task_index,
                )
                saved_media_inputs = {"video_path": saved_video_end.out(0)}

            saved_hires_context_latent = project_hires_context_latent
            saved_low_context_latent = project_low_context_latent
            hires_valid_end: Any = span_plan.valid_frame_end_exclusive
            if context_trim_frames is not None and (use_direct_context_extract or geiru_drop):
                hires_valid_end = graph.node(
                    "ComfyMathExpression",
                    id=f"{'context_valid_end' if use_direct_context_extract else 'geiru_join_frame'}_{task_index}",
                    expression="a + b",
                    **{"values.a": base_task_length, "values.b": context_trim_frames},
                ).out(1)
            geiru_inputs: dict[str, Any] = {}
            if geiru_drop and context_trim_frames is not None:
                # Both resolutions inherit the audio that was actually delivered.
                geiru_inputs = {"geiru_source": final_latent, "geiru_join_frame": hires_valid_end}
            hires_trim_inputs: dict[str, Any] = {
                "latent": saved_hires_context_latent,
                "context_length": str(save_context_frames),
                **geiru_inputs,
            }
            if use_direct_context_extract:
                hires_trim_inputs.update({
                    "direct_extract": True,
                    "valid_end_frames": hires_valid_end,
                })
            elif not audio_only and not hires_context_reencoded and not segment_joint_decode:
                hires_trim_inputs.update({"anchor_images": output_images, "vae": vae})
            runtime_hires_context_latent = graph.node(
                "easy h3MotionContextLatentTrim",
                id=f"trim_hires_context_latent_{task_index}",
                **hires_trim_inputs,
            ).out(0)
            if has_second_pass or is_selflift:
                low_trim_inputs: dict[str, Any] = {
                    "latent": saved_low_context_latent,
                    "context_length": str(save_context_frames),
                    **geiru_inputs,
                }
                if use_direct_context_extract:
                    low_valid_end = hires_valid_end
                    if (
                        first_pass_context_trim_frames is not None
                        and first_pass_context_trim_frames != context_trim_frames
                    ):
                        low_valid_end = graph.node(
                            "ComfyMathExpression",
                            id=f"low_context_valid_end_{task_index}",
                            expression="a + b",
                            **{"values.a": base_task_length, "values.b": first_pass_context_trim_frames},
                        ).out(1)
                    low_trim_inputs.update({
                        "direct_extract": True,
                        "valid_end_frames": low_valid_end,
                    })
                elif not audio_only and not low_context_reencoded and not segment_joint_decode:
                    low_anchor_images = low_delivered_images
                    if low_anchor_images is None:
                        if (has_second_pass and run_second_pass) or (
                            is_selflift and selflift_low_latent is not None
                        ):
                            low_anchor_images = graph.node(
                                "VAEDecode",
                                id=f"low_anchor_decode_video_{task_index}",
                                samples=low_stage_context_latent,
                                vae=vae,
                            ).out(0)
                        else:
                            low_anchor_images = output_images
                    low_trim_inputs.update(
                        {"anchor_images": low_anchor_images, "vae": vae}
                    )
                runtime_low_context_latent = graph.node(
                    "easy h3MotionContextLatentTrim",
                    id=f"trim_low_context_latent_{task_index}",
                    **low_trim_inputs,
                ).out(0)
            else:
                runtime_low_context_latent = runtime_hires_context_latent
            completed_sampling_pass = (
                "first"
                if first_pass_only and has_second_pass
                else "second"
                if has_second_pass
                else "single"
            )
            # A pass-two resume needs the full sampled span, while continuity
            # uses the tail ending at the delivered boundary.
            artifact_inputs: dict[str, Any] = {
                "project_name": safe_project_name,
                "project_save": project_save,
                "segment_index": task_index,
                "context_latent": (
                    first_pass_latent
                    if completed_sampling_pass == "first"
                    else runtime_hires_context_latent
                ),
                **saved_media_inputs,
                "tracks_info": output_info,
                "continuity_mode": H3_CONTEXT_WINDOW_MODE if has_windows else continuity_mode,
                "seed": first_pass_seed,
                "sampling_pass": completed_sampling_pass,
            }
            if not audio_only:
                artifact_inputs["conditioning"] = second_pass_positive if run_second_pass else positive
            if save_context_frames != H3_CONTEXT_SOURCE_FRAMES:
                artifact_inputs["context_length"] = str(save_context_frames)
            timing_metadata = (
                {"context_timeline_range": aligned_ranges[task_index]} if use_aligned_timeline else {}
            )
            if timing_metadata:
                artifact_inputs["joint_metadata"] = json.dumps(timing_metadata)
            if segment_joint_decode:
                joint_meta = {
                    **timing_metadata,
                    **span_plan.to_metadata(
                        timeline_start_frame=task_start_frame,
                        fps_num=project_fps.numerator,
                        fps_den=project_fps.denominator,
                    ),
                    "schema_version": 2,
                    "joint_decode": True,
                    "audio_source": audio_source,
                    "sampling_mode": sampling_mode,
                    "has_windows": has_windows,
                }
                if context_detail:
                    joint_meta["context_detail"] = context_detail
                if joint_prefix_hold:
                    joint_meta["hold_full_video_prefix"] = True
                artifact_inputs.update({
                    "render_latent": final_latent,
                    "render_trim_frames": context_trim_frames if context_trim_frames is not None else 0,
                    "render_valid_frames": base_task_length,
                    "joint_metadata": json.dumps(joint_meta, ensure_ascii=False),
                    "vae": vae,
                    "audio_vae": audio_vae,
                })
                if joint_preview_decoder is not None:
                    artifact_inputs["preview_decoder"] = joint_preview_decoder
            if geiru_drop:
                artifact_inputs["geiru_drop"] = True
                artifact_inputs["geiru_context_frames"] = actual_overlap
            if has_second_pass or is_selflift:
                artifact_inputs["context_latent_low"] = runtime_low_context_latent
            if previous_artifact is not None:
                artifact_inputs["previous"] = previous_artifact
            report_segment_step(0.95)
            artifact = graph.node(
                "easy h3ProjectArtifact",
                id=f"artifact_{task_index}",
                **artifact_inputs,
            )
            previous_artifact = artifact.out(0)
            last_project_output = artifact.out(0)
            previous_hires_context_latent = runtime_hires_context_latent
            previous_low_context_latent = runtime_low_context_latent
            previous_joint_audio_source = audio_source if segment_joint_decode and use_direct_context_extract else None
            segment_nodes.update({
                node_id: task_index
                for node_id in graph.nodes.keys() - previous_graph_nodes
            })
            report_segment_step(1.0)

        if last_project_output is None:
            log_node_info(node_name, "Project graph produced no task output")
            raise RuntimeError("H3 project graph produced no task output")
        report_step(100)
        return io.NodeOutput(
            last_project_output,
            full_locked_audio,
            segment_start_number,
            segment_total,
            expand=_timed_h3_project_graph(graph, safe_project_name, segment_nodes),
        )


class EasyMultiTrackProjectVideoCombine(io.ComfyNode):
    """Combine a project timeline configured by the React project widget."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy multitrackProjectVideoCombine",
            display_name="MultiTrack Project Video Combine",
            category="EasyUse/MultiTrackEditor",
            description=(
                "Preview and combine the active videos from a MultiTrack project."
            ),
            inputs=[
                io.String.Input("project_name", force_input=True),
                TYPE_PROJECT_DATA.Input("project_data"),
                TYPE_FAST_MODEL_LOADER.Input(
                    "model_loader",
                    optional=True,
                    lazy=True,
                    tooltip=(
                        "Optional model loader providing official Video/Audio VAEs "
                        "when the project contains uncached joint-decode segments."
                    ),
                ),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.extra_pnginfo, io.Hidden.prompt],
            outputs=[
                io.Video.Output("VIDEO"),
                io.String.Output("FILENAME_PREFIX"),
            ],
            not_idempotent=True,
        )

    @classmethod
    def _parse_combine_project_data(
        cls,
        project_name: str,
        project_data: Any,
    ) -> tuple[str, dict[str, Any], bool]:
        data = project_data
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError as error:
                raise ValueError(f"project_data is not valid JSON: {error}") from error
        if not isinstance(data, dict):
            raise TypeError("project_data must contain a dictionary or JSON object")
        auto_combine = data.get("auto_combine", True) is not False
        safe_name = safe_h3_project_name(project_name)
        if safe_h3_project_name(data.get("project_name")) != safe_name:
            data = {"project_name": safe_name, "clips": []}
        return safe_name, data, auto_combine

    @classmethod
    def _upstream_loader_signature(cls) -> str:
        hidden = getattr(cls, "hidden", None)
        if hidden is None:
            return ""
        prompt = _first_input(getattr(hidden, "prompt", None))
        unique_id = _first_input(getattr(hidden, "unique_id", None))
        return compute_upstream_loader_signature(prompt, unique_id, verify_vae_file=h3_vae_file_identity)

    @classmethod
    def fingerprint_inputs(
        cls,
        project_name: str,
        project_data: Any,
        model_loader: Any | None = None,
    ) -> str | float:
        del model_loader
        if project_name is None or project_data is None:
            # ComfyUI does not resolve linked inputs during fingerprinting.
            return float("NaN")
        try:
            safe_name, data, _ = cls._parse_combine_project_data(project_name, project_data)
        except (TypeError, ValueError):
            return str(project_name)
        upstream_sig = cls._upstream_loader_signature()
        return h3_project_combine_fingerprint(
            safe_name,
            data,
            upstream_loader_signature=upstream_sig,
        )

    @classmethod
    def check_lazy_status(
        cls,
        project_name: str,
        project_data: Any,
        model_loader: Any | None = None,
    ) -> list[str]:
        if model_loader is not None:
            return []
        try:
            safe_name, data, auto_combine = cls._parse_combine_project_data(
                project_name, project_data
            )
        except (TypeError, ValueError):
            return []
        if not auto_combine:
            return []
        hidden = getattr(cls, "hidden", None)
        # ComfyUI's make_input_strong_link raises NodeInputError if an input
        # requested by check_lazy_status is not actually connected in prompt.
        if _hidden_project_input_link(hidden, "model_loader") is None:
            return []
        upstream_sig = cls._upstream_loader_signature()
        if h3_project_combine_needs_model_loader(
            safe_name,
            data,
            upstream_loader_signature=upstream_sig,
        ):
            return ["model_loader"]
        return []

    @classmethod
    def execute(
        cls,
        project_name: str,
        project_data: Any,
        model_loader: Any | None = None,
    ) -> io.NodeOutput:
        safe_name, data, auto_combine = cls._parse_combine_project_data(
            project_name, project_data
        )
        hidden = getattr(cls, "hidden", None)
        send_project_event(
            hidden,
            "easy-media.project.selected",
            node_id=str(getattr(hidden, "unique_id", "")),
            project_name=safe_name,
        )
        if not auto_combine:
            blocker = ExecutionBlocker(None)
            return io.NodeOutput(blocker, blocker)
        send_progress = project_event_sender(hidden)
        last_progress: tuple[str, int | None] | None = None

        def report(stage: str, fraction: float | None) -> None:
            nonlocal last_progress
            percent = round(fraction * 100) if fraction is not None else None
            if last_progress == (stage, percent):
                return
            last_progress = (stage, percent)
            send_progress(
                "easy-media.project.combine-progress",
                node_id=str(getattr(hidden, "unique_id", "")), project_name=safe_name,
                stage=stage, percent=percent,
            )

        report("preparing", None)
        try:
            upstream_sig = cls._upstream_loader_signature()
            composed_path = compose_h3_project_video(
                safe_name,
                data,
                model_loader=model_loader,
                upstream_loader_signature=upstream_sig,
                on_progress=report,
            )
        finally:
            report("finished", None)
        return io.NodeOutput(
            InputImpl.VideoFromFile(str(composed_path)),
            h3_project_filename_prefix(safe_name),
        )


def _project_segment_inputs() -> list[io.Input]:
    return [
        io.String.Input("project_name", default=""),
        io.Int.Input("segment_number", default=1, min=1, max=0x7FFFFFFF, step=1),
    ]


class EasyGetVideosFromProject(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy getVideosFromProject",
            display_name="Get Video from Project",
            category="EasyUse/MultiTrackEditor",
            description="Read the selected version of a single project segment.",
            inputs=_project_segment_inputs(),
            outputs=[
                io.Video.Output("VIDEO"),
                io.Latent.Output("LATENT"),
                io.Conditioning.Output("CONDITIONING"),
                io.Int.Output("width"),
                io.Int.Output("height"),
                io.Int.Output("frames"),
            ],
            not_idempotent=True,
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs: Any) -> float:
        return float("nan")

    @classmethod
    def execute(cls, project_name: str, segment_number: int) -> io.NodeOutput:
        from ..utils.h3_project_video import load_h3_project_segment

        path, latent, conditioning, width, height, frames = load_h3_project_segment(project_name, segment_number)
        return io.NodeOutput(
            InputImpl.VideoFromFile(str(path)),
            latent if latent is not None else ExecutionBlocker(None),
            conditioning if conditioning is not None else ExecutionBlocker(None),
            width, height, frames,
        )


class EasySaveVideosToProject(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy saveProjectVideos",
            display_name="Save Video to Project",
            category="EasyUse/MultiTrackEditor",
            description="Replace the selected version or create a new version of one project segment.",
            inputs=[
                io.Video.Input("video"),
                io.Latent.Input("latent", optional=True, tooltip="Full render latent for this version."),
                *_project_segment_inputs(),
                io.Combo.Input("project_save", options=["override", "new"], default="override"),
            ],
            hidden=[io.Hidden.extra_pnginfo],
            outputs=[io.String.Output("project_name")],
            is_output_node=True,
            not_idempotent=True,
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs: Any) -> float:
        return float("nan")

    @classmethod
    def execute(
        cls, video: Input.Video, project_name: str, segment_number: int,
        project_save: str = "override", latent: dict[str, Any] | None = None,
    ) -> io.NodeOutput:
        from ..utils.h3_project_video import save_h3_project_videos

        safe_name = safe_h3_project_name(project_name)
        index = save_h3_project_videos(
            safe_name, segment_number, 1, [video], project_save=project_save,
            latents=[latent] if latent is not None else None,
        )
        notify_multitrack_project_refresh(getattr(cls, "hidden", None), safe_name, "after_save", index)
        return io.NodeOutput(safe_name)
