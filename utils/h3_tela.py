"""Project planning for Tela. Loader-specific graph traversal ends at tela_policy."""

import json
from pathlib import Path
from typing import Any

from .h3_presets import load_h3_presets, parse_h3_sigmas, select_h3_preset
from .minimax import selflift_transition_step


def tela_versions(directory: Path, target: list[int], index: int) -> dict[str, Any]:
    """Check before rendering and again when committing the downloaded video."""
    manifest = directory / "project.json"
    existing = json.loads(manifest.read_text("utf-8")) if manifest.exists() else {}
    if existing.get("segments") and [existing.get("width"), existing.get("height")] != target:
        raise ValueError("已有项目尺寸不同，请使用新的项目名称。")
    return existing.get("segments", {}).get(str(index), {}).get("generations", {})


def tela_engine(loader: dict[str, Any]) -> dict[str, Any]:
    engine = loader.get("engine")
    if not isinstance(engine, dict) or engine.get("kind") != "tela" or engine.get("version") != 1:
        raise ValueError("请检查模型加载器，预期 Tela v1 模型描述。")
    if engine.get("two_stage_policy") not in ("strict", "tela_shared"):
        raise ValueError("Tela 两阶段策略无效。")
    return engine


def tela_policy(loader: Any, prompt: dict[str, Any]) -> str | None:
    if isinstance(loader, dict):
        return tela_engine(loader)["two_stage_policy"] if "engine" in loader else None
    seen = set()
    while isinstance(loader, (tuple, list)) and len(loader) == 2:
        key = str(loader[0])
        if key in seen:
            raise ValueError("模型加载器存在循环连接")
        seen.add(key)
        node = prompt.get(key, {})
        inputs = node.get("inputs", {})
        if node.get("class_type") == "fast h3Loader":
            link = inputs.get("开始加载")
            if not isinstance(link, (list, tuple)) or not link:
                return None
            config = prompt.get(str(link[0]), {})
            if config.get("class_type") != "fast telaConfig":
                return None
            values = config["inputs"]
            if values.get("enabled") is False:
                return None
            if values.get("enabled", True) is not True:
                raise ValueError("启用 Tela 仅支持固定布尔值。")
            policy = values.get("two_stage_policy", "严格匹配")
            if policy not in ("严格匹配", "共用主分支"):
                raise ValueError("请固定选择 Tela 两阶段策略。")
            return "strict" if policy == "严格匹配" else "tela_shared"
        loader = inputs.get("模型加载器", inputs.get("model_loader"))
    return None


def tela_task(
    plan: dict[str, Any], loader: dict[str, Any], second: dict[str, Any] | None, prompt: str, frames: int
) -> dict[str, Any]:
    engine = tela_engine(loader)
    policy = engine["two_stage_policy"]
    if policy != plan["policy"]:
        raise ValueError("Tela 两阶段策略已更改，请重新排队。")
    mode = plan["mode"]
    turbo = plan["turbo"]
    if not turbo:
        from .models import _has_turbo_name

        turbo = _has_turbo_name(engine["model_id"]) or any(
            _has_turbo_name(item["name"]) for item in engine["loras"]
        )
    preset = select_h3_preset(
        load_h3_presets(), plan["preset"], "dual" if mode == "dual" else "single", turbo
    )
    sigmas = parse_h3_sigmas(preset["sigmas"], "sigmas")
    count = len(sigmas) - 1
    source = plan["size"]
    upscale = None
    differences = []
    if mode != "single":
        if second is not None and policy == "strict":
            other = tela_engine(second)
            differences.extend(
                k for k in ("profile", "model_id", "loras", "attention") if other.get(k) != engine.get(k)
            )
        upscale = {"model": plan["upscaler"]}
        if mode == "dual" and "split_step" not in preset:
            if policy == "strict":
                differences.append(f"{preset['sampler_2nd']} / sigmas_2nd")
            upscale.update(mode="refine", denoise=parse_h3_sigmas(preset["sigmas_2nd"], "sigmas_2nd")[0])
        else:
            if mode == "selflift":
                source = [max(32, round(n * plan["scale"] / 32) * 32) for n in source]
                split = selflift_transition_step(count, plan["ratio"])
            else:
                split = preset["split_step"]
            upscale.update(mode="split", steps=[split, count - split])
    if differences:
        raise ValueError("Tela 无法严格匹配 " + ", ".join(differences) + "，请选择共用主分支或切回原生。")
    return dict(
        version=1,
        project_node_id=plan["node"],
        segment_index=plan["index"],
        prompt=prompt,
        frames=frames,
        seed=plan["seed"],
        fps=24,
        audio="generate",
        ref_image_size="match",
        sampling_mode=mode,
        input_size=source,
        output_size=plan["target"],
        sampler="euler" if mode == "selflift" else preset["sampler"],
        sigmas=sigmas,
        upscale=upscale,
    )
