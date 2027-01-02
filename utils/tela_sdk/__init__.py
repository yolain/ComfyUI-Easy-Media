"""Easy Media Tela SDK, adapted from the FastUse v1 protocol. No ComfyUI or tensor dependencies."""

from __future__ import annotations

import hmac
import os
import secrets
import time
from pathlib import Path
from typing import Callable

from .client import MIN_VERSION, Client, PreviewCallback, TelaError, log
from .profiles import normalize_vram_budget, profile, register_comfy_models_dir, register_upscaler
from .references import References
from .request import asset, build_request, request_loras
from .service import active_job, ensure_ready, stop

__all__ = [
    "MIN_VERSION",
    "Client",
    "TelaError",
    "asset",
    "build_request",
    "ensure_ready",
    "register_comfy_models_dir",
    "profile",
    "release",
    "render",
    "stop",
]
__version__ = "1.0.0"
_staging = Path("easy_media/.tela-staging")
_signing_key = secrets.token_bytes(32)
_COMPONENT_PATH_KEYS = (
    "diffusion_model",
    "text_encoder",
    "video_vae",
    "audio_vae",
    "turbo_vae",
    "tokenizer",
    "audio_latent_stats",
)


def _model_log_entries(p: dict, engine: dict, task: dict) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    paths = p.get("component_paths") or {}
    components = engine.get("components") or {}
    for key in _COMPONENT_PATH_KEYS:
        value = paths.get(key)
        if not value and key == "video_vae" and "turbo_vae" in paths:
            continue
        if not value:
            component = components.get(key)
            if component == "auto":
                value = "auto"
            elif component and component != "Select…":
                value = component
        if value:
            entries.append((key, str(value)))
    models_dir = Path(p.get("models_dir") or "")
    for index, item in enumerate(request_loras(engine, task), 1):
        name = item["name"]
        candidate = models_dir / "loras" / name if models_dir else None
        entries.append((f"lora[{index}]", str(candidate) if candidate and candidate.is_file() else name))
    if task.get("upscale"):
        name = task["upscale"]["model"]
        candidate = models_dir / "latent_upscale_models" / name if models_dir else None
        entries.append(("latent_upscaler", str(candidate) if candidate and candidate.is_file() else name))
    return entries


def _log_model_paths(
    p: dict,
    engine: dict,
    task: dict,
    log_message: Callable[[str], None] | None,
) -> None:
    for label, value in _model_log_entries(p, engine, task):
        message = f"模型路径 | {label}={value}"
        if log_message is not None:
            log_message(message)
        else:
            log.info("Tela %s", message)


def _filename(p: dict, job_id: str, nonce: str) -> str:
    # The result can pass through other nodes. Bind DELETE to the original server and job.
    data = "\0".join((p["id"], p["endpoint"], job_id, nonce)).encode()
    return nonce + "-" + hmac.digest(_signing_key, data, "sha256").hex() + ".mp4"


def render(
    engine: dict,
    task: dict,
    png: bytes | tuple[References, ...],
    output_dir: str | Path,
    interrupt: Callable[[], None],
    progress: Callable[[int], None],
    preview: PreviewCallback | None = None,
    log_message: Callable[[str], None] | None = None,
) -> dict:
    payload, warnings = build_request(engine, task, png)
    p = profile(engine["profile"])
    if "components" in engine:
        from .loader import bind_components

        p = bind_components(p, engine["components"])
        vram_budget = normalize_vram_budget(engine.get("vram_budget"))
        if vram_budget != "auto":
            p = dict(p, vram_budget=vram_budget)
        if ("turbo_vae" in p.get("component_paths", {})) != (task.get("family") == "magi"):
            raise TelaError("请检查模型与多轨 format 是否匹配，MAGI-2 请选择 Magi。")
        if Path(engine["components"]["diffusion_model"]).name != payload["model"]:
            raise TelaError("Tela 底模配置不一致")
    _log_model_paths(p, engine, task, log_message)
    assets = []
    registered = p.get("loras", {}).get(engine["model_id"], {})
    for item in request_loras(engine, task):
        if not any(
            entry.get("model_only") is True
            and entry.get("name") == item["name"]
            and entry.get("mode") == item["mode"]
            for entry in registered.values()
        ):
            raise ValueError(f"fast lorasLoader 请核对当前模型的 LoRA 映射 {item['name']}")
        assets.append(("loras", item["name"]))
    upscaler = task["upscale"]["model"] if task["upscale"] else None
    if upscaler:
        assets.append(("latent_upscale_models", upscaler))
    root = Path(output_dir).resolve()
    directory = root / _staging
    if directory.resolve() != directory:
        raise TelaError("Tela 暂存目录不能经过符号链接")
    directory.mkdir(parents=True, exist_ok=True)
    client = Client(p)
    with active_job(client.endpoint):
        if ensure_ready(client, payload["model"], interrupt, assets):
            warnings.append("Tela 常驻策略或目录变更待重启，沿用当前服务。")
        if not client.supports_preview(task.get("family")):
            preview = None
        if preview is not None:
            payload["preview"] = True
        interrupt()
        if task.get("family") == "magi":
            log.info("Tela MAGI-2 size=%s frames=%s fps=%s steps=%s vram_budget=%s %s",
                     payload["size"], task["frames"], task["fps"], payload["steps"],
                     p.get("vram_budget", "auto"),
                     " ".join(o for o in payload["options"] if o.startswith("window-")))
        job_id = client.submit(payload)
        log.info("Tela Project %s segment %s job %s", task["project_node_id"], task["segment_index"], job_id)
        if "window" in task and task.get("family") != "magi":
            log.info(
                "Tela %s frames=%s audio=%s sampler=%s steps=%s groups=%s %s",
                job_id, task["frames"], payload["audio"], task["sampler"], len(task["sigmas"]) - 1,
                len(png) if isinstance(png, tuple) else 1,
                " ".join(option for option in payload["options"] if option.startswith(("window-", "ref-tokens="))),
            )
        deadline = time.monotonic() + p["job_timeout_s"]
        name = _filename(p, job_id, secrets.token_hex(16))
        dest = directory / name
        partial = dest.with_suffix(".part")
        try:
            client.wait(job_id, deadline, interrupt, progress, preview)
            with partial.open("xb") as file:
                client.download(job_id, file, deadline, interrupt)
            interrupt()
            os.replace(partial, dest)
        except (TelaError, OSError) as exc:
            raise TelaError(f"Tela {job_id} 渲染或下载失败 ({exc})，请核对该任务") from None
        except BaseException:
            log.warning("Tela 中断，尝试清理 %s", job_id)
            try:
                client.delete(job_id)
            except TelaError as exc:
                log.warning("Tela 中断，未能清理 %s (%s)，请稍后检查", job_id, exc)
            raise
        finally:
            partial.unlink(missing_ok=True)
        if upscaler and upscaler not in p.get("latent_upscalers", []):
            try:
                register_upscaler(p, upscaler)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                log.warning("Tela %s 自动登记放大模型失败 (%s)", p["id"], exc)
                warnings.append(f"Tela 已完成渲染，未能保存放大模型 {upscaler} 到配置。")
        return {
            "version": 1,
            "profile": p["id"],
            "job_id": job_id,
            "staged_path": (_staging / name).as_posix(),
            "warnings": warnings,
        }


def release(result: dict) -> None:
    p = profile(result["profile"])
    path = Path(result["staged_path"])
    nonce = path.name.partition("-")[0]
    job_id = result["job_id"]
    if result.get("version") != 1 or path.parent != _staging or path.name != _filename(p, job_id, nonce):
        raise TelaError("无法确认本次渲染的服务和任务，已跳过清理")
    Client(p).delete(job_id)
