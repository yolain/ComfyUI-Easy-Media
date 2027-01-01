"""MAGI-2 sampling policy shared by engine adapters.

Both Tela and MAGI-2-ComfyUI derive separate audio/video schedules from
the step count. Never pass H3's already shifted sigmas into either engine.
"""

import math
import re
from collections.abc import Iterable

# (base, DMD2). The v3/v4 distillation guide advises against four steps.
MAGI_STEPS = {
    "ultra_light": (8, 6),
    "light": (12, 8),
    "medium": (16, 10),
    "high": (24, 12),
}


def magi_sampling_steps(plan: str, active_loras: Iterable[str]) -> int:
    if plan not in MAGI_STEPS:
        raise ValueError(f"MAGI-2 不支持采样方案 {plan}，请使用内置方案或 custom。")
    base, distilled = MAGI_STEPS[plan]
    if any(re.search(r"(?<![a-z0-9])dmd[-_ ]?2(?![a-z0-9])", name, re.I) for name in active_loras):
        return distilled
    return base


def magi_video_sigmas(values: Iterable[float]) -> list[float]:
    """Normalize ComfyUI SIGMAS as MAGI-2-ComfyUI's build_video_sigmas does."""
    sigmas = [float(value) for value in values]
    if (len(sigmas) < 2 or sigmas[-1] != 0 or not all(math.isfinite(s) for s in sigmas)
            or any(a <= b for a, b in zip(sigmas, sigmas[1:]))):
        raise ValueError("MAGI-2 SIGMAS 必须严格递减并以 0 结束。")
    scale = sigmas[0] if sigmas[0] > 1.01 else 1.0
    normalized = [min(s / scale, 1.0) for s in sigmas]
    if normalized[1] == 1.0:
        raise ValueError("MAGI-2 SIGMAS 归一化后不能包含重复值。")
    return normalized
