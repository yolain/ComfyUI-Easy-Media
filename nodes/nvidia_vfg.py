from __future__ import annotations

import logging
import platform
import time
from dataclasses import replace
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, TypedDict

import torch
from comfy_api.latest import Input, InputImpl, io

from ..utils.vfg import output_count, output_rate, source_position

if TYPE_CHECKING:
    from nvvfx import VideoFrameGeneration

MAX_OUTPUT_BYTES = 8 * 1024**3
REQUIREMENTS = (
    "NVIDIA VFG requires CUDA on Windows x64 (Ada/Blackwell, driver >=570.65) "
    "or Linux x64 (Ada/Hopper/Blackwell, driver 570.190+, 580.82+ or 590.44+). "
    "RTX 30 series and earlier are unsupported."
)
logger = logging.getLogger(__name__)


def _create_vfg(device: torch.device, quality: str, detection: bool) -> VideoFrameGeneration:
    if not torch.cuda.is_available() or device.type != "cuda":
        raise RuntimeError(REQUIREMENTS)
    cc = torch.cuda.get_device_capability(device)
    system = platform.system()
    supported = cc == (8, 9) or cc >= (12, 0) or (system == "Linux" and cc == (9, 0))
    if (
        not supported
        or system not in ("Linux", "Windows")
        or platform.machine().lower() not in ("amd64", "x86_64")
    ):
        raise RuntimeError(f"{torch.cuda.get_device_name(device)} (cc {cc[0]}.{cc[1]}). {REQUIREMENTS}")
    try:
        from nvvfx import VideoFrameGeneration
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(
            'Install in the ComfyUI Python environment: pip install "nvidia-vfx>=0.2.0.0". '
            f"{REQUIREMENTS} SDK error: {exc}"
        ) from exc
    return VideoFrameGeneration(
        mode=getattr(VideoFrameGeneration.Mode, quality),
        automatic_shot_change_detection_enabled=detection,
        device=device.index if device.index is not None else torch.cuda.current_device(),
    )


class MultiplierMode(TypedDict):
    mode: Literal["multiplier"]
    multiplier: float


class TargetMode(TypedDict):
    mode: Literal["target_fps"]
    target_fps: float


class NvidiaVFGFrameInterpolation(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy nvidiaVFGFrameInterpolation",
            display_name="NVIDIA VFG Frame Interpolation",
            category="EasyUse/Video",
            description="Increase video FPS with NVIDIA VFG (8-bit SDR), preserving audio.",
            inputs=[
                io.Video.Input("video"),
                io.DynamicCombo.Input(
                    "mode",
                    options=[
                        io.DynamicCombo.Option(
                            "multiplier",
                            [
                                io.Float.Input(
                                    "multiplier",
                                    default=2.0,
                                    min=1,
                                    max=8,
                                    step=0.01,
                                    tooltip="Multiply the source FPS by this value.",
                                ),
                            ],
                        ),
                        io.DynamicCombo.Option(
                            "target_fps",
                            [
                                io.Float.Input(
                                    "target_fps",
                                    default=25.0,
                                    min=1,
                                    max=240,
                                    step=0.001,
                                    tooltip="Set the output FPS directly.",
                                ),
                            ],
                        ),
                    ],
                ),
                io.Combo.Input("quality", options=["LOW", "MEDIUM", "HIGH"], default="HIGH"),
                io.Boolean.Input("shot_change_detection", default=True),
            ],
            outputs=[io.Video.Output("video")],
        )

    @classmethod
    def execute(
        cls,
        video: Input.Video,
        mode: MultiplierMode | TargetMode,
        quality: str,
        shot_change_detection: bool,
    ) -> io.NodeOutput:
        start = time.perf_counter()
        value = mode["multiplier"] if mode["mode"] == "multiplier" else mode["target_fps"]
        if mode["mode"] == "multiplier" and value == 1:
            return io.NodeOutput(video)
        if mode["mode"] == "target_fps" and video.get_frame_rate() == Fraction(str(value)):
            return io.NodeOutput(video)

        components = video.get_components()
        source = components.frame_rate
        rate = output_rate(source, mode["mode"], value)
        if rate == source:
            return io.NodeOutput(video)

        frames = components.images
        n, height, width, channels = frames.shape
        ratio = rate / source
        total = output_count(n, ratio)
        alpha = getattr(components, "alpha", None)
        if channels not in (3, 4):
            raise ValueError("VFG expects RGB or RGBA video.")
        size = total * (height * width * channels + (alpha[0].numel() if alpha is not None else 0)) * 4
        logger.info("VFG estimated output %.3f GiB", size / 1024**3)
        if size > MAX_OUTPUT_BYTES:
            raise ValueError(
                f"VFG output requires {size / 1024**3:.3f} GiB (limit 8 GiB). "
                "Shorten the clip, lower resolution or split into segments."
            )

        from comfy import model_management
        from comfy.utils import ProgressBar

        device = model_management.get_torch_device()
        cache: dict[int, torch.Tensor] = {}

        def rgb(index: int) -> torch.Tensor:
            if index not in cache:
                if len(cache) == 2:
                    del cache[min(cache)]
                cache[index] = (
                    frames[index, ..., :3].permute(2, 0, 1).to(device, torch.float32).clamp(0, 1).contiguous()
                )
            return cache[index]

        progress = ProgressBar(total)
        with _create_vfg(device, quality, shot_change_detection) as vfg:
            vfg.input_width = width
            vfg.input_height = height
            vfg.load()
            out = torch.empty((total, height, width, channels), dtype=torch.float32, device="cpu")
            masks = None
            if alpha is not None:
                masks = torch.empty((total, *alpha.shape[1:]), dtype=torch.float32, device="cpu")
            for j in range(total):
                model_management.throw_exception_if_processing_interrupted()
                i, t = source_position(j, ratio, n)
                if not t:
                    out[j].copy_(frames[i])
                else:
                    result = vfg.run_at_timestep(rgb(i), rgb(i + 1), float(t))
                    # Copy synchronously before VFG reuses its DLPack buffer.
                    out[j, ..., :3].copy_(torch.from_dlpack(result.image).permute(1, 2, 0))
                    if channels == 4:
                        out[j, ..., 3].copy_(torch.lerp(frames[i, ..., 3], frames[i + 1, ..., 3], float(t)))
                if masks is not None:
                    masks[j].copy_(torch.lerp(alpha[i], alpha[i + 1], float(t)) if t else alpha[i])
                progress.update(1)

        logger.info(
            "VFG %d @ %s fps -> %d @ %s fps, %s, %.2fs",
            n,
            source,
            total,
            rate,
            quality,
            time.perf_counter() - start,
        )
        updated = replace(components, images=out, frame_rate=rate)
        if masks is not None:
            updated.alpha = masks
        return io.NodeOutput(InputImpl.VideoFromComponents(updated))
