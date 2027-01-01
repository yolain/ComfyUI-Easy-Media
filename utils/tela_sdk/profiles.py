from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from urllib.parse import urlsplit


_VRAM_BUDGET_UNIT = re.compile(r"^(\d+(?:\.\d+)?)(gib|gb|mib|mb)$", re.IGNORECASE)


def normalize_vram_budget(value: object) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return "auto"
    if not isinstance(value, str):
        raise ValueError("Tela vram_budget 必须为字符串")
    text = value.strip().lower()
    if text in ("auto", "off", "none"):
        return "auto"
    if text == "0":
        return "0"
    match = _VRAM_BUDGET_UNIT.fullmatch(text)
    if not match or float(match.group(1)) <= 0:
        raise ValueError("Tela vram_budget 仅支持 auto、0 或带 mb/gb 单位的正数")
    return text


def endpoint_url(value: object, managed: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError("请填写 Tela 服务地址")
    try:
        url = urlsplit(value)
        port = url.port
        host = url.hostname
    except ValueError:
        raise ValueError("Tela 服务地址格式错误，请检查主机和端口") from None
    if (
        not host
        or url.scheme not in ("http", "https")
        or url.username is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
        or port == 0
        or re.search(r"[\\\s\x00-\x1f?#%]", value)
    ):
        raise ValueError("Tela 服务地址只能包含协议、主机和端口，不能包含密钥或路径")
    if host == "localhost":
        host = "127.0.0.1"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if managed and (not ip or not ip.is_loopback or url.scheme != "http"):
        raise ValueError("Tela 本机托管只支持 HTTP 回环地址")
    if ip:
        host = f"[{ip}]" if ip.version == 6 else str(ip)
    default = 443 if url.scheme == "https" else 80
    return f"{url.scheme}://{host}" + (f":{port}" if port and port != default else "")


_comfy_models_dir = None


def register_comfy_models_dir(path: str) -> None:
    """Called by the host, never with workflow input."""
    global _comfy_models_dir
    _comfy_models_dir = str(Path(path).resolve())


_TELA_BINARY = "tela.exe" if os.name == "nt" else "tela"


def _managed_executable(value: object) -> str:
    if not isinstance(value, str) or not value:
        return ""
    path = Path(value)
    if path.is_absolute() and path.is_dir():
        for candidate in (path / "bin" / _TELA_BINARY, path / _TELA_BINARY):
            if candidate.is_file():
                return str(candidate)
    return value


def _local_path(value: object) -> Path:
    raw = value.strip().strip('"') if isinstance(value, str) else ""
    if not Path(raw).is_absolute() or raw.replace("\\", "/").startswith("//") or "\x00" in raw:
        raise ValueError("请填写 ComfyUI 主机上的本地绝对路径")
    return Path(raw)


def _validate_engine_location(path: Path) -> None:
    import folder_paths

    if str(path).startswith(("//", "\\\\")):
        raise ValueError("请使用本地 Tela 安装目录")
    for directory in (folder_paths.get_input_directory(), folder_paths.get_output_directory(),
                      folder_paths.get_temp_directory(), folder_paths.get_user_directory()):
        if directory and path.is_relative_to(Path(directory).resolve()):
            raise ValueError("不能在 ComfyUI 上传、输出、临时或用户数据目录安装或启动引擎")


def resolve_install_dir(value: object) -> Path:
    """Validate a host-selected directory without creating it before confirmation."""
    root = _local_path(value).resolve()
    _validate_engine_location(root)
    if root.exists() and not root.is_dir():
        raise ValueError("Tela 下载位置必须是目录")
    return root


def resolve_tela_executable(value: object) -> Path:
    """Only accept a local Tela installation, never a command or uploaded file."""
    path = Path(_managed_executable(str(_local_path(value)))).resolve()
    _validate_engine_location(path)
    if path.name.lower() != _TELA_BINARY or not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"请检查路径和执行权限，未找到有效的 {_TELA_BINARY}")
    return path


_profile_lock = threading.Lock()


def _profiles_path() -> Path:
    return Path(os.environ.get("TELA_PROFILES_FILE", "~/.config/tela/profiles.json")).expanduser()


@contextmanager
def edit_profile(name: str, *, create: bool = False) -> Iterator[dict]:
    """Atomically edit one entry without persisting expanded paths or defaults."""
    with _profile_lock:
        path = _profiles_path().resolve()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        original = path.read_bytes() if path.exists() else None
        config = json.loads(original) if original is not None else {"profiles": []}
        entries = config.get("profiles") if isinstance(config, dict) else None
        if not isinstance(entries, list) or not all(isinstance(p, dict) for p in entries):
            raise ValueError("Tela profiles 格式错误")
        matches = [p for p in entries if p.get("id") == name]
        if not matches and create:
            matches.append({"id": name})
            entries.append(matches[0])
        if len(matches) != 1:
            raise ValueError("Tela 配置已变更")
        yield matches[0]
        if original is not None and config == json.loads(original):
            return
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temp = Path(directory) / path.name
            temp.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temp.chmod((path.stat().st_mode & 0o777) if original is not None else 0o600)
            if (path.read_bytes() if path.exists() else None) != original:
                raise ValueError("Tela 配置已变更")
            os.replace(temp, path)


def register_upscaler(profile: dict, name: str) -> None:
    with edit_profile(profile["id"]) as entry:
        if endpoint_url(entry.get("endpoint")) != profile["endpoint"]:
            raise ValueError("Tela 配置已变更")
        names = entry.setdefault("latent_upscalers", [])
        if not isinstance(names, list):
            raise ValueError("latent_upscalers 应为文件名列表")
        if name not in names:
            names.append(name)


def profiles() -> dict[str, dict]:
    path = _profiles_path()
    if not path.exists():
        return {}
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))["profiles"]
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError("无法读取 Tela profiles.json，请检查权限和 JSON 格式") from None
    if not isinstance(entries, list) or not all(isinstance(p, dict) for p in entries):
        raise ValueError("Tela profiles 必须为配置列表")
    result = {}
    for p in entries:
        name = p.get("id")
        if not isinstance(name, str) or name in result or not re.fullmatch(r"[\w.-]+", name):
            raise ValueError("Tela 配置名称缺失、重复或格式错误")
        if p.setdefault("mode", "external") not in ("managed", "external"):
            raise ValueError(f"Tela {name} 的 mode 无效")
        p["endpoint"] = endpoint_url(p.get("endpoint", ""), p["mode"] == "managed")
        if p.setdefault("residency", "server") not in ("server", "keep", "park"):
            raise ValueError(f"Tela {name} 的 residency 无效")
        for key, default in (("startup_timeout_s", 180), ("request_timeout_s", 15), ("job_timeout_s", 3600)):
            value = p.setdefault(key, default)
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Tela {name} 的 {key} 必须为正数")
        if not isinstance(p.get("model_aliases", {}), dict) or not isinstance(p.get("loras", {}), dict):
            raise ValueError(f"Tela {name} 的模型和 LoRA 映射应为字典")
        if not isinstance(p.get("latent_upscalers", []), list):
            raise ValueError(f"Tela {name} 的 latent_upscalers 应为文件名列表")
        if "vram_budget" in p:
            budget = normalize_vram_budget(p["vram_budget"])
            if budget == "auto":
                p.pop("vram_budget", None)
            else:
                p["vram_budget"] = budget
        if p["mode"] == "managed":
            p["executable"] = _managed_executable(p.get("executable"))
            if _comfy_models_dir and not p.get("models_dir"):
                p["models_dir"] = _comfy_models_dir
        result[name] = p
    return result


def profile(name: str) -> dict:
    p = profiles().get(name)
    if not p:
        raise ValueError("Tela 配置未登记，请检查 profiles.json 并刷新节点")
    return p


def api_key(p: dict) -> str:
    name = p.get("api_key_env")
    if not name:
        return ""
    key = os.environ.get(name, "")
    if not key or not key.isascii() or not key.isprintable():
        raise ValueError(f"Tela {p['id']} 的密钥环境变量未设置或无效")
    return key
