from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlsplit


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


_profile_lock = threading.Lock()


def _profiles_path() -> Path:
    return Path(os.environ.get("TELA_PROFILES_FILE", "~/.config/tela/profiles.json")).expanduser()


def register_upscaler(profile: dict, name: str) -> None:
    """Merge a successfully rendered weight into the original, unexpanded profile."""
    with _profile_lock:
        path = _profiles_path().resolve()
        original = path.read_bytes()
        config = json.loads(original)
        entries = config["profiles"]
        if not isinstance(entries, list) or not all(isinstance(p, dict) for p in entries):
            raise ValueError("Tela profiles 格式错误")
        matches = [p for p in entries if p.get("id") == profile["id"]]
        if len(matches) != 1 or endpoint_url(matches[0].get("endpoint")) != profile["endpoint"]:
            raise ValueError("Tela 配置已变更")
        names = matches[0].setdefault("latent_upscalers", [])
        if not isinstance(names, list):
            raise ValueError("latent_upscalers 应为文件名列表")
        if name in names:
            return
        names.append(name)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temp = Path(directory) / path.name
            temp.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temp.chmod(path.stat().st_mode & 0o777)
            if path.read_bytes() != original:
                raise ValueError("Tela 配置已变更")
            os.replace(temp, path)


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
