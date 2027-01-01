from __future__ import annotations

from base64 import b64encode
import math
import re

from .references import References, reference_fields

SAMPLERS = {
    "lcm",
    "euler",
    "piflow",
    "res_2s",
    "euler_ancestral",
    "res_multistep",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "er_sde",
    "dpmpp_3m_sde",
}


SPECTRAL_SAMPLERS = ("lcm", "euler", "piflow", "res_multistep", "dpmpp_2m")


def validate_spectral_sampler(sampler: str, field: str = "sampler") -> None:
    if sampler not in SPECTRAL_SAMPLERS:
        raise ValueError(
            f"Tela Spectral 不支持 {field}={sampler}，请选择 " + "、".join(SPECTRAL_SAMPLERS)
        )


def asset(name: str) -> str:
    if (
        not isinstance(name, str)
        or not name.strip()
        or name != name.strip()
        or name.lower() in (".", "..", "off", "none", "default", "tela")
        or re.search(r"[:/\\,=\x00-\x1f]", name)
    ):
        raise ValueError("Tela 模型及权重必须使用服务端文件名或编号，请检查别名映射")
    return name


def number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def attention_options(attention: dict | None, warnings: list[str]) -> list[str]:
    if attention is None:
        return ["spark=off"]
    if attention.get("end_percent") != 1:
        raise ValueError("fast modelSparseAttention 请将结束比例 end_percent 设为 1 或切回原生")
    if attention["method"] == "sol-attn":
        warnings.append("fast modelSparseAttention 已跳过 Sol，未应用 tau，Spark 关闭。")
        return ["spark=off"]
    keep, start = attention.get("keep_percent"), attention.get("start_percent")
    if (
        attention["method"] != "spark-attn"
        or not number(keep)
        or not 0 < keep <= 100
        or not number(start)
        or not 0 <= start <= 1
    ):
        raise ValueError("fast modelSparseAttention 请检查方法、保留比例和开始比例")
    warnings.append("Spark 开始比例近似换算为预热评估次数，短序列可能使用稠密注意力。")
    return ["spark=on", f"spark-topk={keep / 100}", f"spark-warmup={start}", "spark-min-rows=12288"]


def upscale_option(task: dict, count: int, warnings: list[str]) -> str:
    mode = task["sampling_mode"]
    src, dst, up = task["input_size"], task["output_size"], task["upscale"]
    for size in (src, dst):
        if (
            not isinstance(size, (list, tuple))
            or len(size) != 2
            or any(type(n) is not int or n <= 0 or n % 32 for n in size)
        ):
            raise ValueError("Project 请使用按 32 对齐的宽度和高度")
    if mode == "single":
        if up is not None or src != dst:
            raise ValueError("Project Single 须关闭放大并保持输出尺寸")
        return "latent-upscaler=off"
    if mode not in ("dual", "selflift") or not isinstance(up, dict) or any(a >= b for a, b in zip(src, dst)):
        raise ValueError("Project Dual 或 SelfLift 请指定 latent 放大模型和更大的输出尺寸")
    name = asset(up.get("model"))
    warnings.append("Tela 两阶段交接时种子加 1。")
    if mode == "selflift" and (up["mode"] != "split" or task["sampler"] != "euler"):
        raise ValueError("Project SelfLift 需要 Euler 和 Split 步数")
    if up["mode"] == "split" and set(up) == {"model", "mode", "steps"}:
        steps = up["steps"]
        if (
            not isinstance(steps, (list, tuple))
            or len(steps) != 2
            or any(type(n) is not int or n < 1 for n in steps)
            or sum(steps) != count
        ):
            raise ValueError("Project Split 两阶段各至少 1 步，合计必须等于 sigmas 数量减 1")
        modifier = f"{steps[0]}+{steps[1]}"
    elif up["mode"] == "refine" and set(up) == {"model", "mode", "denoise"}:
        strength = up["denoise"]
        if not number(strength) or not 0 < strength <= 1:
            raise ValueError("Project Refine 的 denoise 必须大于 0 且不超过 1")
        modifier = f"denoise={strength}"
        steps = max(min(count, 4), math.ceil(count * strength - 1e-6))
        audio_note = "满足条件时锁定首阶音频 latent" if task["audio"] == "generate" else "沿用锁定音频"
        warnings.append(
            f"Tela Refine 沿用主采样器，仅取二阶首个 sigma 作为降噪强度，预计 {steps} 步，{audio_note}。"
        )
    else:
        raise ValueError("Project 放大只支持 Split 的 steps 或 Refine 的 denoise，不能混用")
    return f"latent-upscaler={name}:{modifier}:size={dst[0]}x{dst[1]}"


def request_loras(engine: dict, task: dict) -> list[dict]:
    """Windowed MultiDiffusion needs full tokens and cannot use the codec reference adapter."""
    if "window" not in task:
        return engine["loras"]
    return [item for item in engine["loras"] if not asset(item["name"]).casefold().startswith("codecopsd")]


def _lora_options(loras: list[dict]) -> list[str]:
    options = ["lora=none"]
    codec = False
    seen = set()
    for item in loras:
        name = asset(item["name"])
        if name in seen:
            raise ValueError(f"fast lorasLoader 请合并重复的 {name}，Tela 只会保留最后一项")
        seen.add(name)
        if not number(item["strength"]) or item["mode"] not in ("fold", "branch"):
            raise ValueError("fast lorasLoader 请检查权重和加载方式")
        strength = int(item["strength"]) if float(item["strength"]).is_integer() else item["strength"]
        mode = item["mode"]
        if name.casefold().startswith("codecopsd"):
            if codec:
                raise ValueError("Tela 每次只能使用一个 CodecOPSD 参考 LoRA")
            codec = True
            mode = "ref"
        options.append(f"lora={name}:{strength}:{mode}")
    if codec:
        options.append("ref-tokens=codec")
    return options


def magi_frame_count(duration: int, fps: float) -> int:
    """Match MAGI-2 schedule.h, with at least two temporal tokens for video."""
    if type(duration) is not int or duration < 1 or fps not in (12.5, 25):
        raise ValueError("MAGI-2 需要正整数帧数和 12.5 或 25 fps。")
    base = 2 if fps == 25 else 1
    return base + 4 * max(1, (duration - base + 3) // 4)


def _magi_request(engine: dict, task: dict, media: bytes | tuple[References, ...]) -> tuple[dict, list[str]]:
    w, h = task["output_size"]
    if any(type(n) is not int or n < 32 or n % 16 for n in (w, h)):
        raise ValueError("MAGI-2 宽高至少为 32 且为 16 的倍数。")
    if task["frames"] != magi_frame_count(task["frames"], task["fps"]):
        raise ValueError("MAGI-2 帧数未对齐。")
    if type(task["steps"]) is not int or task["steps"] < 1:
        raise ValueError("MAGI-2 采样步数必须为正整数。")
    if engine.get("spectral", "off") != "off":
        raise ValueError("MAGI-2 不支持 Spectral，请关闭。")
    if task["sampling_mode"] != "single" or task["upscale"] or task["task_mode"] not in ("default", "ref"):
        raise ValueError("MAGI-2 仅支持 Single 默认或参考任务。")
    if isinstance(media, bytes):
        media = (References(images=(media,)),)
    count = task.get("window", {}).get("count", 1)
    if not 1 <= count <= 64 or len(media) != count:
        raise ValueError("MAGI-2 窗口与素材组数量不一致或超过 64 个窗口。")
    group = media[0]
    if task["audio"] == "forced" and len(group.audios) != 1:
        raise ValueError("MAGI-2 锁定音频需要一条独立音轨。")
    warnings = list(engine["warnings"])
    options = _lora_options(request_loras(engine, task))
    options.extend(attention_options(engine.get("attention"), warnings))
    options.extend(["audio-shift=3.0", "window-rope=global"])
    if count > 1:
        # Tela starts windows at equal token strides and pins the last to the end.
        # Solve T = W + (count - 1) * stride with at least four shared tokens.
        total = 1 + (task["frames"] - 1) // 4
        stride = min((total - 4) // count, (total - 9) // (count - 1))
        if stride < 1:
            raise ValueError("MAGI-2 窗口组太短，请增加片段时长或减少窗口数。")
        width = total - (count - 1) * stride
        options.extend([f"window-frames={1 + 4 * (width - 1)}", f"window-overlap={4 * (width - stride)}"])
        options.append("window-blend=warmup:auto:13")
    else:
        # A positive full-length window bypasses Tela's automatic VRAM splitting.
        options.append(f"window-frames={task['frames']}")
    if "sigmas" in task:
        # Tela applies the video shift to knots. Invert it once so the supplied
        # video sigmas survive and the audio schedule remains coupled.
        sigmas = task["sigmas"]
        if (not isinstance(sigmas, list) or len(sigmas) != task["steps"] + 1
                or not all(number(s) and 0 <= s <= 1 for s in sigmas)
                or sigmas[-1] != 0 or any(a <= b for a, b in zip(sigmas, sigmas[1:]))):
            raise ValueError("MAGI-2 视频 SIGMAS 无效。")
        knots = [s / (7.0 - 6.0 * s) for s in sigmas]
        options.extend(["shift=7.0", "knots=" + ",".join(map(str, knots))])
    if task["task_mode"] == "default":
        if any(item.images for item in media[1:]) or len(group.images) > 1:
            raise ValueError("MAGI-2 默认模式仅支持窗口组首段的一张首帧图，多图请使用参考模式。")
        if group.images:
            options.append("first-frame=data:image/png;base64," + b64encode(group.images[0]).decode("ascii"))
            media = (References(videos=group.videos, audios=group.audios), *media[1:])
    fields = reference_fields(media, allow_empty=True) if any(g.images or g.audios or g.videos for g in media) else {}
    prompt = task["prompt"]
    for tag, alias in (("图片|图像|Picture|Image", "figure"), ("视频|Video", "video"), ("音频|Audio", "audio")):
        prompt = re.sub(rf"(?:@(?:{tag})\s*([1-9]\d*)|<(?:{tag})\s*([1-9]\d*)>)",
                        lambda m: f"{alias}_{m[1] or m[2]}", prompt, flags=re.I)
    return {
        "model": asset(engine["model_id"]), "prompt": prompt, "size": f"{w}x{h}",
        "frames": task["frames"], "fps": task["fps"], "steps": task["steps"],
        "seed": task["seed"], "audio": task["audio"], "options": options, **fields,
    }, warnings


def build_request(engine: dict, task: dict, png: bytes | tuple[References, ...]) -> tuple[dict, list[str]]:
    if engine.get("kind") != "tela" or engine.get("version") != 1 or task.get("version") != 1:
        raise ValueError("Easy Media Tela 需要 Tela v1 模型描述和任务")
    if engine.get("two_stage_policy") not in ("strict", "tela_shared"):
        raise ValueError("fast telaConfig 两阶段策略无效")
    required = {
        "project_node_id",
        "segment_index",
        "prompt",
        "ref_image_size",
        "audio",
        "seed",
        "frames",
        "fps",
        "sampling_mode",
        "input_size",
        "output_size",
        "sampler",
        "sigmas",
        "upscale",
        "version",
    }
    magi = task.get("family") == "magi"
    if magi:
        required.difference_update(("sampler", "sigmas", "input_size"))
        required.update(("family", "task_mode", "steps"))
        if "sigmas" in task:
            required.add("sigmas")
    if "window" in task:
        required.add("window")
    if not magi and "extend" in task:
        required.add("extend")
    if required != task.keys():
        fields = ", ".join(sorted(required.symmetric_difference(task)))
        raise ValueError(f"Easy Media Tela 请检查 Project v1 缺失或不支持的参数 {fields}")
    if (
        not isinstance(task["project_node_id"], str)
        or not task["project_node_id"].isprintable()
        or not task["project_node_id"]
        or type(task["segment_index"]) is not int
        or task["segment_index"] < 0
    ):
        raise ValueError("Project 请提供有效的 project_node_id 和 segment_index")
    if (not magi and task["fps"] != 24) or task["ref_image_size"] not in ("match", "max"):
        raise ValueError("Project 仅支持 24 fps 和 match 或 max 参考图")
    if not isinstance(task.get("prompt"), str) or not task["prompt"].strip():
        raise ValueError("Project 请提供 USER_PROMPT")
    if type(task.get("seed")) is not int or not 0 <= task["seed"] < 2**64:
        raise ValueError("Project seed 必须为非负 64 位整数")
    if type(task.get("frames")) is not int or task["frames"] <= 0:
        raise ValueError("Project frames 必须为正整数")
    audio = task["audio"]
    if magi:
        if audio not in ("generate", "forced"):
            raise ValueError("MAGI-2 音频模式无效。")
        return _magi_request(engine, task, png)
    if audio not in ("generate", "forced"):
        match = re.fullmatch(r"forced:([0-9]{1,10})ms-([0-9]{1,10})ms", audio) if isinstance(audio, str) else None
        if not match or "window" not in task or task["upscale"]:
            raise ValueError("Tela 音频仅支持生成、锁定或 Single 窗口内连续区间锁定。")
        start, end = map(int, match.groups())
        if not 0 <= start < end <= round(task["frames"] * 1000 / 24):
            raise ValueError("Tela 锁定音频时间范围无效。")
    warnings = list(engine["warnings"])
    spectral = engine.get("spectral", "off")
    if spectral not in ("off", "on", "speed"):
        raise ValueError("Tela Spectral 模式仅支持 off、on 或 speed")
    if spectral != "off" and task["upscale"] is not None:
        warnings.append("Tela 不支持同时启用 Spectral 和 latent 放大，本次保留放大并关闭 Spectral。")
        spectral = "off"
    if spectral != "off":
        validate_spectral_sampler(task.get("sampler", ""))
    if task.get("sampler") not in SAMPLERS:
        raise ValueError("Project 请选择 Tela 支持的 H3 采样器")
    sigmas = task["sigmas"]
    if (
        not isinstance(sigmas, (list, tuple))
        or len(sigmas) < 2
        or not all(number(x) for x in sigmas)
        or sigmas[-1] != 0
        or sigmas[0] > 1
        or any(a <= b for a, b in zip(sigmas, sigmas[1:]))
    ):
        raise ValueError("Project sigmas 必须在 0 到 1 之间递减且以 0 结束")
    loras = request_loras(engine, task)
    options = _lora_options(loras)
    if "extend" in task:
        if spectral != "off" or "window" in task or audio != "generate":
            raise ValueError("Tela 上下文锚点不能与 Spectral、窗口或锁定音频同时使用。")
        anchor = task["extend"]
        prefix = anchor["frames"]
        if (
            type(prefix) is not int or prefix not in (5, 22, 39, 56, 73, 90)
            or prefix >= task["frames"] or not anchor["video"]
        ):
            raise ValueError("Tela 上下文锚点无效。")
        modifiers = "" if anchor["audio"] else ":no-audio"
        if task["upscale"]:
            modifiers += ":soft"
        data = b64encode(anchor["video"]).decode("ascii")
        options.append(f"extend=data:video/mp4;base64,{data}:{prefix}{modifiers}")
    if spectral != "off":
        options.append(f"spectral={spectral}")
    if "window" in task:
        options.append("ref-tokens=full")
        if len(loras) != len(engine["loras"]):
            warnings.append("Tela 上下文窗口不支持 CodecOPSD，本组已跳过该 LoRA，使用完整参考特征。")
    # Validate Single dimensions even when omitting the explicit latent-upscaler=off flag.
    upscale = upscale_option(task, len(sigmas) - 1, warnings)
    if spectral == "off":
        options.append(upscale)
    options.extend(attention_options(engine.get("attention"), warnings))
    options.extend(["sampler=" + task["sampler"], "knots=" + ",".join(str(float(n)) for n in sigmas)])
    if "window" in task:
        window = task["window"]
        length, overlap = window["length"], window["context_overlap"]
        percent = window["continuation_percent"]
        if not all(type(n) is int for n in (length, overlap, percent)) or not (
            5 <= overlap < length < task["frames"] and 0 <= percent <= 100
        ):
            raise ValueError("Tela 窗口长度、重叠或连续比例无效。")
        if task["upscale"] and task["upscale"]["mode"] == "split":
            raise ValueError("Tela Split 不支持窗口。")
        count = len(sigmas) - 1
        sequential = (percent * count + 50) // 100
        if task["sampler"] not in {"lcm", "euler", "piflow", "res_2s", "euler_ancestral"}:
            if sequential != count:
                warnings.append("Tela 多步采样器只支持 pin，窗口连续比例按 100% 处理。")
            sequential = count
        blend = "pin:5" if sequential == count else f"warmup:{sequential}:5" if sequential else "average"
        options.extend(
            ["cfg=1.0", f"window-frames={length}", f"window-overlap={overlap}", f"window-blend={blend}"]
        )
        if count <= 4 and "spark=on" in options:
            options.append("spark-reblock-reuse=off")
        warnings.append("Tela 按重叠窗口分配提示词，多余窗口沿用末段提示词，切换点可能与时间线不同。")
    groups = (References(images=(png,), size=task["ref_image_size"]),) if isinstance(png, bytes) else png
    if len(groups) > 1 and "window" not in task:
        raise ValueError("多个素材组需要上下文（窗口）。")
    if audio != "generate" and (not groups or len(groups[0].audios) != 1):
        raise ValueError("Tela 锁定音频需要且仅支持一条独立音轨。")
    anchor_only = "extend" in task and len(groups) == 1 and not (
        groups[0].images or groups[0].videos or groups[0].audios
    )
    w, h = task["input_size"]
    return {
        "model": asset(engine["model_id"]),
        "prompt": task["prompt"],
        **({} if anchor_only else reference_fields(groups)),
        "size": f"{w}x{h}",
        "frames": task["frames"],
        "seed": task["seed"],
        "audio": audio,
        "options": options,
    }, warnings
