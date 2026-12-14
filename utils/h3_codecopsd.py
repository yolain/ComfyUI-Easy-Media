"""Optional MiniMax H3 Ref2VA integration for the standalone codecopsd-codec reader.

Mask format and training settings follow Wang et al., CodecOPSD
(https://arxiv.org/abs/2611.31184, https://github.com/Kiteretsu77/CodecOPSD/tree/main/comfyui).
Use ComfyUI's loaded VAE and Qwen model, including for Easy Media's sampled clips.
"""
from __future__ import annotations

import logging
import math
import os
import subprocess
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .minimax import H3_FRAMES_PER_TOKEN
from .video import get_ffmpeg_path

_VIDEO_TIERS = ((320, 576), (480, 832), (544, 960), (576, 1024), (768, 1344))
Reader = Callable[[str, int, int, int, int], tuple[bytes, bytes, bytes]]
Masks = tuple[torch.Tensor, torch.Tensor]


def codec_reader() -> Reader | None:
    """Check the optional native binding at execution, after custom nodes load."""
    try:
        from codecopsd_codec import read
    except (ImportError, OSError) as error:
        if not isinstance(error, ModuleNotFoundError) or error.name != "codecopsd_codec":
            logging.warning("Cannot load codecopsd-codec, using native H3: %s", error)
        return None
    return read


def _size(height: int, width: int, short_edge: int, image: bool) -> tuple[int, int]:
    if image:
        short = min(height, width)
        scale = min(2048, max(1024, short)) / short
    else:
        if not 0.25 <= width / height <= 4:
            raise ValueError("CodecOPSD video aspect ratio must be between 1:4 and 4:1")
        h, w = next((tier for tier in _VIDEO_TIERS if tier[0] >= short_edge), _VIDEO_TIERS[-1])
        scale = min(h / min(height, width), math.sqrt(h * w / (height * width)))
    return max(1, round(width * scale / 32)) * 32, max(1, round(height * scale / 32)) * 32


def _rank(values: np.ndarray) -> np.ndarray:
    """Percentile with tied values assigned their average rank."""
    _, indices, counts = np.unique(values.ravel(), return_inverse=True, return_counts=True)
    midpoints = counts.cumsum() - (counts + 1) / 2
    return (midpoints[indices] / max(1, values.size - 1)).astype(np.float32)


def _masks(reader: Reader, pixels: np.ndarray, drop: float, samples: list[int]) -> Masks:
    count, height, width, _ = pixels.shape
    image = count == 1
    preset, crf, gop = ("superfast", 35, 1) if image else ("ultrafast", 33, 250)
    ffmpeg = get_ffmpeg_path()
    if ffmpeg is None:
        try:
            import imageio_ffmpeg
        except ImportError as error:
            raise RuntimeError("CodecOPSD requires FFmpeg with libx264 or imageio-ffmpeg") from error
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "ref.mp4")
        # Changing x264's thread count also changes its block decisions.
        subprocess.run([
            ffmpeg, "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", "16", "-i", "pipe:0",
            "-c:v", "libx264", "-pix_fmt", "yuv444p", "-threads", str(height // 32),
            "-preset", preset, "-crf", str(crf), "-g", str(gop), "-x264-params",
            f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0:ref=1:aq-mode=0", path,
        ], input=memoryview(pixels).cast("B"), check=True)
        motion, residual, skipped = reader(path, count, height, width, min(8, os.cpu_count() or 1))

    # Each H3 token covers 2x2 macroblocks in one VAE temporal group.
    shape = (count, height // 32, 2, width // 32, 2)
    coded = np.frombuffer(skipped, np.uint8).reshape(shape) == 0
    starts = [0]
    while starts[-1] < count:
        phase = (len(starts) - 1) % len(H3_FRAMES_PER_TOKEN)
        starts.append(starts[-1] + H3_FRAMES_PER_TOKEN[phase])
    vectors = (np.frombuffer(motion, np.int32).reshape(shape) * coded).max(axis=(2, 4))
    errors = (np.frombuffer(residual, np.int32).reshape(shape) * coded).sum(axis=(2, 4))
    speed = np.sqrt(np.maximum.reduceat(vectors, starts[:-1]), dtype=np.float32)
    detail = np.maximum.reduceat(errors, starts[:-1]).astype(np.float32) / 1024
    speed_limit = np.float32((4 if image else 5) * math.sqrt(height * width / (480 * 640)))
    detail_limit = np.float32(1.5 * math.sqrt(1024 / max(1024, min(height, width))) if image else 1.0)
    keep = (speed >= speed_limit) | (detail > detail_limit)
    if not image and keep.mean() > 1 - drop:
        priorities = _rank(detail) * (1 + _rank(speed))
        best = np.argsort(-priorities, kind="stable")[:max(1, round(keep.size * (1 - drop)))]
        keep.fill(False)
        keep.flat[best] = True
    if not keep.any():
        keep.flat[0] = True

    if image:
        vision = keep | (speed >= speed_limit / 4) | (detail > detail_limit / 4)
    else:
        # Each Qwen block spans through the second sampled frame of a pair.
        # Use actual sample positions so VAE tail padding adds no extra blocks.
        pairs = []
        first = 0
        for i in range(0, len(samples), 2):
            last = samples[min(i + 1, len(samples) - 1)]
            lo, hi = np.searchsorted(starts, [first, last], side="right")
            pairs.append(keep[lo - 1:hi].any(axis=0))
            first = last + 1
        vision = np.stack(pairs)
    return torch.from_numpy(keep.ravel()), torch.from_numpy(vision)


def _encode_vision(clip: Any, tokens: Any, masks: list[torch.Tensor]) -> tuple[Any, torch.Tensor]:
    """Select Qwen rows after RoPE positions and DeepStack features are built."""
    try:
        model = clip.cond_stage_model.qwen3vl_32b.transformer.model
    except AttributeError as error:
        raise ValueError("CodecOPSD Ref2VA requires the MiniMax H3 Qwen3-VL 32B CLIP") from error
    owner = threading.get_ident()
    text_rows = None

    def prune(_module: Any, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        nonlocal text_rows
        if threading.get_ident() != owner:
            return
        visual = kwargs["visual_pos_masks"]
        images = sorted((e for e in kwargs["embeds_info"] if e["type"] == "image"), key=lambda e: e["index"])
        selected = []
        for entry, mask in zip(images, masks, strict=True):
            h, w = entry["extra"]["grid"].reshape(-1)[-2:].tolist()
            pooled = F.adaptive_max_pool2d(mask[None].float(), (h // 2, w // 2))
            selected.append(pooled.bool().flatten())
        keep = torch.cat(selected).to(visual.device)
        if keep.numel() != int(visual.sum()):
            raise ValueError("CodecOPSD mask length does not match MiniMax H3 vision tokens")
        rows = torch.ones_like(visual[0])
        rows[visual[0]] = keep
        text_rows = rows.cpu()
        kwargs["embeds"] = kwargs["embeds"][:, rows]
        kwargs["position_ids"] = kwargs["position_ids"][..., rows]
        kwargs["visual_pos_masks"] = visual[:, rows]
        kwargs["deepstack_embeds"] = [layer[keep] for layer in kwargs["deepstack_embeds"]]
        if kwargs.get("attention_mask") is not None:
            kwargs["attention_mask"] = kwargs["attention_mask"][:, rows]

    with model.register_forward_pre_hook(prune, with_kwargs=True):
        conditioning = clip.encode_from_tokens_scheduled(tokens)
    if text_rows is None:
        raise RuntimeError("MiniMax H3 CLIP did not invoke the Qwen vision path")
    for _, metadata in conditioning:
        metadata["minimax_token_tags"] = metadata["minimax_token_tags"][text_rows]
    return conditioning, text_rows


class CodecReferences:
    """Overlap CPU codec analysis with VAE encoding for one reference request."""

    def __init__(self, reader: Reader, pool: ThreadPoolExecutor, width: int, height: int) -> None:
        self.reader = reader
        self.pool = pool
        self.short_edge = min(width, height)
        area = min(768 * 1344, max(320 * 576, width * height))
        ratio = (area - 480 * 832) / (768 * 1344 - 480 * 832)
        self.drop = 0.66 * (1 - ratio) + 0.70 * ratio
        self.jobs: list[Future[tuple[Masks, float]]] = []
        self.worker_seconds = 0.0
        self.wait_seconds = 0.0
        self.stats: dict[str, int] = {}

    def _analyze(self, pixels: np.ndarray, samples: list[int]) -> tuple[Masks, float]:
        start = perf_counter()
        masks = _masks(self.reader, pixels, self.drop, samples)
        return masks, perf_counter() - start

    def prepare(self, frames: torch.Tensor, samples: list[int] | None = None) -> torch.Tensor:
        height, width = frames.shape[1:3]
        size = _size(height, width, self.short_edge, samples is None)
        pixels = frames[..., :3].float().clamp(0, 1).mul_(255).round_().byte().cpu().contiguous().numpy()
        if size != (width, height):
            pixels = np.stack([np.asarray(Image.fromarray(f).resize(size, Image.Resampling.LANCZOS)) for f in pixels])
        self.jobs.append(self.pool.submit(self._analyze, pixels, samples or [0]))
        return torch.from_numpy(pixels).float().div_(255)

    def encode(self, clip: Any, tokens: Any, blocks: list[dict[str, Any]]) -> tuple[Any, dict[str, Any]]:
        start = perf_counter()
        completed = [job.result() for job in self.jobs]
        self.wait_seconds = perf_counter() - start
        self.worker_seconds = sum(seconds for _, seconds in completed)
        results = [result for result, _ in completed]
        masks = [mask for _, vision in results for mask in vision]
        if masks:
            conditioning, rows = _encode_vision(clip, tokens, masks)
        else:
            # Standalone audio contributes a label but has no vision rows.
            conditioning, rows = clip.encode_from_tokens_scheduled(tokens), None
        visual = (block for block in blocks if block["kind"] != "audio")
        for block, (keep, _) in zip(visual, results, strict=True):
            block["codecopsd"] = {"keep": keep, "text_rows": rows}
        self.stats = {
            "kept": sum(int(keep.sum()) for keep, _ in results),
            "total": sum(keep.numel() for keep, _ in results),
        }
        return conditioning, {"pruning": "default", "drop": self.drop, "vlm_drop": bool(masks), **self.stats}
