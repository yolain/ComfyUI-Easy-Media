"""Panorama camera validation and equirectangular perspective sampling."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn.functional as F


DEFAULT_PANORAMA_VIEW: dict[str, float | int | str] = {
    "version": 1,
    "projection": "equirectangular",
    "yaw": 0.0,
    "pitch": 0.0,
    "hfov": 90.0,
    "aspect_ratio": 1.0,
}


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"panorama {name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"panorama {name} must be a finite number")
    return number


def _normalize_yaw(yaw: float) -> float:
    return (yaw + 180.0) % 360.0 - 180.0


def normalize_panorama_view(view: dict[str, Any]) -> dict[str, float | int | str]:
    """Validate and normalize the shared version-1 panorama camera contract."""
    if not isinstance(view, dict):
        raise ValueError("panorama view must be an object")
    if view.get("version") != 1:
        raise ValueError("unsupported panorama view version")
    if view.get("projection") != "equirectangular":
        raise ValueError("unsupported panorama projection")

    yaw = _finite_number(view.get("yaw"), "yaw")
    pitch = _finite_number(view.get("pitch"), "pitch")
    hfov = _finite_number(view.get("hfov"), "hfov")
    aspect_ratio = _finite_number(view.get("aspect_ratio"), "aspect_ratio")
    if aspect_ratio <= 0:
        raise ValueError("panorama aspect_ratio must be positive")

    return {
        "version": 1,
        "projection": "equirectangular",
        "yaw": _normalize_yaw(yaw),
        "pitch": _normalize_yaw(pitch),
        "hfov": min(120.0, max(30.0, hfov)),
        "aspect_ratio": aspect_ratio,
    }


def equirectangular_to_perspective(
    image: torch.Tensor,
    view: dict[str, Any],
    width: int,
    height: int,
) -> torch.Tensor:
    """Render a rectilinear view from a ``[B,H,W,C]`` equirectangular tensor."""
    if image.ndim != 4:
        raise ValueError("panorama image must have shape [B,H,W,C]")
    if not image.is_floating_point():
        raise ValueError("panorama image tensor must use a floating-point dtype")
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError("panorama output width must be a positive integer")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError("panorama output height must be a positive integer")
    if image.shape[1] <= 0 or image.shape[2] <= 0:
        raise ValueError("panorama image dimensions must be positive")

    normalized = normalize_panorama_view(view)
    return next(_perspective_frames(
        image, width, height, float(normalized["pitch"]), float(normalized["hfov"]),
        iter([float(normalized["yaw"])]), "equirectangular",
    ))


def _perspective_frames(
    image: torch.Tensor, width: int, height: int, pitch: float, hfov: float,
    headings: Iterator[float], projection: str,
) -> Iterator[torch.Tensor]:
    """Yaw only shifts longitude. Compute the camera rays once for the entire turn."""
    dtype, device = image.dtype, image.device
    scale = 2 * math.tan(math.radians(hfov) / 2) / width
    right = (torch.arange(width, device=device, dtype=dtype) + 0.5 - width / 2) * scale
    up = (height / 2 - 0.5 - torch.arange(height, device=device, dtype=dtype))[:, None] * scale
    angle = math.radians(pitch)
    forward = math.cos(angle) - up * math.sin(angle)
    vertical = math.sin(angle) + up * math.cos(angle)
    longitude = torch.atan2(right, forward)
    radius = torch.hypot(right, forward)
    if projection == "cylindrical":
        # A cylinder unrolled at constant scale has radius W / (2*pi) pixels.
        grid_y = -vertical / radius.clamp_min(1e-8) * (image.shape[2] / (math.pi * image.shape[1]))
        if grid_y.abs().max() > 1:
            raise ValueError("View exceeds cylindrical coverage. Reduce pitch or field of view.")
    elif projection == "equirectangular":
        grid_y = torch.atan2(vertical, radius) * (-2 / math.pi)
    else:
        raise ValueError(f"Unknown panorama projection: {projection}")

    source = image.permute(0, 3, 1, 2)
    source = torch.cat((source[..., -1:], source, source[..., :1]), dim=-1)
    grid = image.new_empty((height, width, 2))
    grid[..., 1] = grid_y
    base = longitude / math.pi
    for yaw in headings:
        grid[..., 0] = ((base + (yaw / 180 + 1)) % 2 - 1) * (image.shape[2] / source.shape[-1])
        sampled = F.grid_sample(
            source, grid.expand(image.shape[0], -1, -1, -1),
            mode="bilinear", padding_mode="border", align_corners=False,
        )
        yield sampled.permute(0, 2, 3, 1)


def render_panorama_frames(
    image: torch.Tensor, *, width: int, height: int, fps: int,
    seconds: int, start_yaw: float, pitch: float, hfov: float, direction: str,
    projection: str, progress: Callable[[int], None],
) -> torch.Tensor:
    """Sample one turn directly into a ComfyUI image batch."""
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] not in (3, 4):
        raise ValueError("Expected a single RGB or RGBA panorama")
    if image.shape[1] < 1 or image.shape[2] != 2 * image.shape[1]:
        raise ValueError("Expected a 2:1 panorama (width = 2 × height)")
    if min(width, height, fps, seconds) <= 0 or width % 2 or height % 2:
        raise ValueError("Use positive fps, duration and even output dimensions")
    if direction not in ("clockwise", "counterclockwise"):
        raise ValueError("Unknown turn direction")
    count = fps * seconds
    step = (360 if direction == "clockwise" else -360) / count
    frames = _perspective_frames(
        image[..., :3].float(), width, height, pitch, hfov,
        (start_yaw + step * i for i in range(count)), projection,
    )

    return collect_frames((pixels[0] for pixels in frames), count, width, height, progress)


def collect_frames(
    frames: Iterator[np.ndarray | torch.Tensor], count: int, width: int, height: int,
    progress: Callable[[int], None],
) -> torch.Tensor:
    """Preallocate a single CPU batch. Only browser screenshots use the 0–255 scale."""
    required = count * width * height * 3 * 4
    if required > psutil.virtual_memory().available:
        raise ValueError(f"Image batch needs {required / 2**30:.2f} GiB. Reduce duration, FPS or resolution.")
    batch = torch.empty((count, height, width, 3), dtype=torch.float32, device="cpu")
    written = 0
    for written, frame in enumerate(frames, 1):
        if written > count or frame.shape != (height, width, 3):
            raise ValueError(f"Unexpected panorama frame {written} with shape {frame.shape}")
        dest = batch[written - 1]
        if isinstance(frame, np.ndarray):
            dest.copy_(torch.from_numpy(frame)).div_(255)
        else:
            dest.copy_(frame.detach()).clamp_(0, 1)
        progress(written)
    if written != count:
        raise ValueError(f"Expected {count} panorama frames, received {written}")
    return batch
