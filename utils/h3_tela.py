"""Project planning for Tela. Loader-specific graph traversal ends at tela_policy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .tela_sdk.references import References

from .h3_presets import DEFAULT_H3_PRESETS, load_h3_presets, parse_h3_sigmas, select_h3_preset
from .minimax import selflift_transition_step


def tela_audio_lock(
    group: list[tuple[int, dict[str, Any]]], info: dict[str, Any], mode: str,
) -> list[tuple[int, int, str]]:
    """Keep the source for each part of the contiguous Tela audio lock."""
    from .h3_project import h3_locked_audio_track

    origin = group[0][1]["start_frame"]
    spans = []
    for _, entry in group:
        track = h3_locked_audio_track(entry, info)
        if track is None:
            continue
        start, end = entry["start_frame"] - origin, entry["end_frame"] - origin
        if spans and spans[-1][1] == start and spans[-1][2] == track["type"]:
            start = spans.pop()[0]
        spans.append((start, end, track["type"]))
    if not spans:
        raise ValueError("Tela 未找到有效的锁定音轨。")
    if any(left[1] < right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("Tela 每组窗口只能锁定一段连续音频，请将不连续的部分拆成独立镜头。")
    start, end = spans[0][0], spans[-1][1]
    if mode != "single" and (start or end != group[-1][1]["end_frame"] - origin):
        raise ValueError("Tela 两阶段采样需要锁定整组窗口的音频，局部锁定请使用 Single。")
    return spans


def tela_previous_video(project: str, index: int) -> Path:
    from .h3_project import _load_h3_manifest, _project_child_path

    try:
        directory, manifest = _load_h3_manifest(project)
        segment = manifest["segments"][str(index - 1)]
        generation = segment["generations"][str(segment["active_generation"])]
        return _project_child_path(directory, generation["video"])
    except (FileNotFoundError, KeyError) as error:
        raise ValueError(f"Tela 上下文需要先生成或恢复第 {index} 段视频。") from error


def tela_extend_task(task: dict[str, Any], project: str, duration: int, length: int) -> None:
    """Send only the active clip's tail. Locked AV boundaries start at 39 frames."""
    from tempfile import TemporaryDirectory
    from .h3_project import minimax_frame_count
    from .video import ffprobe_info, render_single_video_segment_with_ffmpeg

    source = tela_previous_video(project, task["segment_index"])
    probe = ffprobe_info(str(source))
    count = probe.get("frame_count") or 0
    if probe.get("fps") != 24 or count < 5:
        raise ValueError("Tela 上下文需要上一段视频为 24 fps 且至少有 5 帧。")
    prefix = min(length, 5 + (count - 5) // 17 * 17)
    with TemporaryDirectory() as tmp:
        clip = Path(tmp) / "anchor.mp4"
        if not render_single_video_segment_with_ffmpeg(
            str(source), count - prefix, prefix, 24, *task["output_size"], "stretch", destination=clip,
        ):
            raise RuntimeError("Tela 上下文需要 FFmpeg 提取上一段视频的尾帧。")
        anchor = ffprobe_info(str(clip))
        if anchor.get("frame_count") != prefix:
            raise RuntimeError("Tela 上下文锚点帧数异常。")
        task["extend"] = dict(frames=prefix, video=clip.read_bytes(), audio=bool(anchor.get("has_audio") and prefix == 39))
    task["frames"] = minimax_frame_count(duration + prefix, round_up=True)


def trim_tela_video(source: Path, frames: int, size: list[int], start: int = 0, fps: float = 24) -> None:
    """Drop continuation anchors and grid padding before saving the segment."""
    from .video import ffprobe_info, render_single_video_segment_with_ffmpeg

    trimmed = source.with_suffix(".trim.mp4")
    try:
        if not render_single_video_segment_with_ffmpeg(
            str(source), start, frames, fps, *size, "stretch", destination=trimmed,
        ):
            raise RuntimeError("Tela 需要 FFmpeg 将视频裁剪至时间线长度。")
        probe = ffprobe_info(str(trimmed))
        if probe.get("frame_count") != frames or not probe.get("has_audio"):
            raise RuntimeError("Tela 裁剪后的视频长度或音轨异常。")
        trimmed.replace(source)
    finally:
        trimmed.unlink(missing_ok=True)


def tela_versions(directory: Path, index: int) -> dict[str, Any]:
    """Keep earlier generations when a new render changes resolution."""
    manifest = directory / "project.json"
    existing = json.loads(manifest.read_text("utf-8")) if manifest.exists() else {}
    return existing.get("segments", {}).get(str(index), {}).get("generations", {})


def tela_engine(loader: dict[str, Any]) -> dict[str, Any]:
    engine = loader.get("engine")
    if not isinstance(engine, dict) or engine.get("kind") != "tela" or engine.get("version") != 1:
        raise ValueError("请检查模型加载器，预期 Tela v1 模型描述。")
    if engine.get("two_stage_policy") not in ("strict", "tela_shared"):
        raise ValueError("Tela 两阶段策略无效。")
    return engine


def tela_route(loader: Any, prompt: dict[str, Any]) -> tuple[str | None, Any]:
    if isinstance(loader, dict):
        return (tela_engine(loader)["two_stage_policy"] if "engine" in loader else None), None
    seen = set()
    while isinstance(loader, (tuple, list)) and len(loader) == 2:
        key = str(loader[0])
        if key in seen:
            raise ValueError("模型加载器存在循环连接")
        seen.add(key)
        node = prompt.get(key, {})
        inputs = node.get("inputs", {})
        if node.get("class_type") == "easy telaLoader":
            return "tela_shared", None
        if node.get("class_type") == "fast h3Loader":
            link = inputs.get("开始加载")
            if not isinstance(link, (list, tuple)) or not link:
                return None, None
            config = prompt.get(str(link[0]), {})
            if config.get("class_type") == "easy telaLoader":
                if len(link) != 2 or link[1] != 0:
                    raise ValueError("请将 Tela 加载器的「Tela 服务配置」输出连接到 H3 的「开始加载」")
                from .tela_sdk.loader import service_profile

                # FastUse falls back to native H3 for a disabled service config.
                if service_profile() is None:
                    return None, None
                return "tela_shared", link
            if config.get("class_type") != "fast telaConfig":
                return None, None
            values = config["inputs"]
            enabled = values.get("启用Tela", values.get("enabled", True))
            if enabled is False:
                return None, None
            if enabled is not True:
                raise ValueError("启用 Tela 仅支持固定布尔值。")
            policy = values.get("两阶段策略", values.get("two_stage_policy", "严格匹配"))
            if policy not in ("严格匹配", "共用主分支"):
                raise ValueError("请固定选择 Tela 两阶段策略。")
            return ("strict" if policy == "严格匹配" else "tela_shared"), None
        loader = inputs.get("模型加载器", inputs.get("model_loader"))
    return None, None


def tela_policy(loader: Any, prompt: dict[str, Any]) -> str | None:
    return tela_route(loader, prompt)[0]


def tela_second_loader(loader: Any, prompt: dict[str, Any]) -> Any:
    """Skip second-pass LoRA nodes before FastUse resolves their unused weights."""
    seen = set()
    while isinstance(loader, (tuple, list)) and len(loader) == 2 and loader[1] == 0:
        key = str(loader[0])
        node = prompt.get(key, {})
        if node.get("class_type") not in ("fast lorasLoader", "easy telaLoraLoader"):
            break
        if key in seen:
            raise ValueError("模型加载器存在循环连接")
        seen.add(key)
        inputs = node.get("inputs", {})
        loader = inputs.get("模型加载器", inputs.get("model_loader"))
    return loader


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

        turbo = _has_turbo_name(engine["model_id"], diffusion_model=True) or any(
            _has_turbo_name(item["name"]) for item in engine["loras"]
        )
    name = plan["preset"]
    overrides = plan.get("sampling", {})
    spectral = engine.get("spectral", "off") in ("on", "speed")
    if (overrides or name == "custom") and not spectral:
        raise ValueError("Tela 请使用预设采样计划，自定义输入需要开启 Spectral。")
    preset = {}
    builtin = False
    if name != "custom":
        branch = "dual" if mode == "dual" else "single"
        preset = select_h3_preset(load_h3_presets(), name, branch, turbo)
        builtin = preset == DEFAULT_H3_PRESETS.get(name, {}).get(branch, {}).get(
            "is_turbo" if turbo else "non_turbo"
        )
        if spectral and builtin:
            preset["sampler"] = "euler"
            if "sampler_2nd" in preset:
                preset["sampler_2nd"] = "euler"
    if spectral:
        from .tela_sdk.request import validate_spectral_sampler

        preset.update(overrides)
        for key in ("sampler", "sampler_2nd"):
            if key in preset:
                validate_spectral_sampler(preset[key], key)
        if not {"sampler", "sigmas"} <= preset.keys():
            raise ValueError("Tela 自定义采样需要连接 sampler 和 sigmas。")
        if mode == "dual" and "split_step" not in preset:
            if not {"sampler_2nd", "sigmas_2nd"} <= preset.keys():
                raise ValueError("Tela 自定义二采需要连接 sampler_2nd 和 sigmas_2nd。")
        elif "sampler_2nd" in overrides or "sigmas_2nd" in overrides:
            raise ValueError("Tela 单采和 split 方案不支持独立二采输入。")
    sigmas = parse_h3_sigmas(preset["sigmas"], "sigmas")
    count = len(sigmas) - 1
    source = plan["size"]
    upscale = None
    differences = []
    if mode != "single":
        if second is not None and policy == "strict":
            other = tela_engine(second)
            differences.extend(
                k for k in ("profile", "model_id", "attention", "components") if other.get(k) != engine.get(k)
            )
        upscale = {"model": plan["upscaler"]}
        if mode == "dual" and "split_step" not in preset:
            # Refine shares the main sampler. Preserve strict checks for custom sampler pairs.
            if policy == "strict" and (not builtin or overrides) and preset["sampler_2nd"] != preset["sampler"]:
                differences.append("sampler_2nd")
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
        frames=plan.get("total_frames", frames),
        seed=plan["seed"],
        fps=24,
        audio=plan.get("audio", "generate"),
        ref_image_size=plan.get("ref_image_size", "match"),
        sampling_mode=mode,
        input_size=source,
        output_size=plan["target"],
        sampler="euler" if mode == "selflift" else preset["sampler"],
        sigmas=sigmas,
        upscale=upscale,
    )


def encode_tela_references(
    images: list[Any], videos: list[Any] | None, audios: list[Any] | None, size: str
) -> References:
    """Serialize Task Output values, including trims, gain and embedded soundtracks."""
    from io import BytesIO
    from tempfile import TemporaryDirectory
    from PIL import Image
    from .h3_project import save_h3_audio
    from .minimax import expand_image_inputs, flatten_media_inputs
    from .tela_sdk.references import References

    pictures = []
    for image in expand_image_inputs(images):
        if image.shape[-1] != 3:
            raise ValueError("Tela 参考图需要 RGB 格式。")
        pixels = image[0].detach().float().cpu().clamp(0, 1).mul(255).round().byte().numpy()
        stream = BytesIO()
        Image.fromarray(pixels).save(stream, format="PNG")
        pictures.append(stream.getvalue())

    clips, sounds = [], []
    video_items = flatten_media_inputs(videos)
    audio_items = flatten_media_inputs(audios)
    if len(video_items) > 16 or len(audio_items) > 16:
        raise ValueError("Tela 每次最多支持 16 段参考视频和 16 段独立参考音频。")
    if video_items or audio_items:
        with TemporaryDirectory(prefix="easy-tela-") as directory:
            for i, video in enumerate(video_items):
                # get_stream_source may expose the untrimmed original.
                path = Path(directory) / f"video-{i}.mp4"
                video.save_to(str(path), format="mp4")
                clips.append(path.read_bytes())
            for i, audio in enumerate(audio_items):
                path = Path(directory) / f"audio-{i}.wav"
                save_h3_audio(audio, path)
                sounds.append(path.read_bytes())
    return References(tuple(pictures), tuple(clips), tuple(sounds), size)
