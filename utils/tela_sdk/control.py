"""Fixed local engine controls. Workflow data cannot supply executable paths or URLs."""
from __future__ import annotations

import threading
from pathlib import Path

from . import installer, service
from .client import Client, TelaError
from .loader import PROFILE, bind_components, configure, discover_profile, local_profile, resolve_components
from .profiles import profiles, resolve_tela_executable

_action = threading.Lock()
_operation = ""
_percent = 0


def status() -> dict:
    p = discover_profile()
    executable = p.get("executable") if p else None
    installed = bool(executable and Path(executable).is_file())
    info = service.managed_status(p) if p and p["mode"] == "managed" else {"state": "stopped"}
    version = p.get("installed_version") if installed else None
    if installed and p["mode"] == "managed" and info["state"] == "stopped":
        version = service.installed_version(Path(executable)) or version
    return dict(info, installed=installed, executable=executable or "",
                installed_version=version,
                operation=_operation, percent=_percent)


def _progress(value: int) -> None:
    global _percent
    _percent = value


def control(action: str, data: dict) -> dict:
    global _operation
    if action not in ("start", "stop", "free", "install", "configure"):
        raise ValueError("未知 Tela 操作")
    if not _action.acquire(blocking=False):
        raise TelaError("Tela 正在执行其他操作")
    try:
        _progress(0)
        _operation = action
        if action in ("install", "configure") and status()["state"] != "stopped":
            raise TelaError("请先停止 Tela 进程再修改引擎")
        if action == "configure":
            executable = resolve_tela_executable(data.get("executable"))
            existing = profiles().get(PROFILE, {})
            if existing.get("executable") != str(executable):
                configure(executable)
        elif action == "install":
            installer.install(data.get("cuda", "cu128"), data.get("mirror", "github"), _progress)
        elif action == "start":
            p = local_profile()
            components = resolve_components(p, data.get("components"))
            p = bind_components(p, components)
            model = components["diffusion_model"]
            with service.active_job(p["endpoint"]):
                service.ensure_ready(Client(p), model, lambda: None)
        elif action == "stop":
            service.stop(local_profile())
        else:
            service.free_vram(local_profile())
    finally:
        _operation = ""
        _action.release()
    return status()
