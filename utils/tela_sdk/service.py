from __future__ import annotations

import atexit
import hashlib
import json
import os
import platform
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Iterator, Sequence
from urllib.parse import SplitResult, urlsplit

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from .client import VERSIONS, Client, HTTPError, TelaError, log


@dataclass
class Service:
    process: subprocess.Popen
    owner: int
    signature: str
    lease: object
    profile: dict


_owned = {}
_active = {}
_guard = threading.Lock()


def _lock(file: BinaryIO) -> None:
    if os.name == "nt":
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def _startup_lock(endpoint: str, deadline: float, interrupt: Callable[[], None]) -> Iterator[Path]:
    root = Path.home() / ".cache" / "tela-adapter"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    base = root / hashlib.sha256(endpoint.encode()).hexdigest()
    with base.with_suffix(".lock").open("a+b") as file:
        while True:
            interrupt()
            try:
                _lock(file)
                break
            except BlockingIOError:
                pass
            except PermissionError:
                if os.name != "nt":
                    raise
            if time.monotonic() >= deadline:
                raise TelaError("等待 Tela 启动锁超时")
            time.sleep(0.1)
        yield base


def _available(url: SplitResult) -> bool:
    family = socket.AF_INET6 if ":" in url.hostname else socket.AF_INET
    with socket.socket(family) as sock:
        if os.name == "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((url.hostname, url.port or 80))
        except OSError:
            return False
        return True


def _launch(client: Client, deadline: float) -> subprocess.Popen:
    p = client.profile
    exe, models = Path(p.get("executable", "")), Path(p.get("models_dir", ""))
    if platform.system() not in ("Windows", "Linux"):
        raise TelaError("本机托管需要支持 Tela 的 NVIDIA 主机，请改用外部服务")
    if not exe.is_absolute() or not exe.is_file() or not os.access(exe, os.X_OK):
        raise TelaError("请检查 Tela executable 绝对路径和执行权限")
    url = urlsplit(client.endpoint)
    listen = url.netloc if url.port else url.netloc + ":80"
    args = [str(exe), "serve", "--offline", "--listen", listen, "--models", str(models)]
    if p["residency"] != "server":
        args += ["--residency", p["residency"]]
    env = os.environ.copy()
    env.pop("TELA_API_KEY", None)
    if client.key:
        env["TELA_API_KEY"] = client.key
    try:
        version = subprocess.run(
            [str(exe), "--version"],
            capture_output=True,
            env=env,
            timeout=min(10, max(0.01, deadline - time.monotonic())),
        )
        if version.returncode or not any(
            version.stdout.startswith(f"sfumato tela {v} ".encode()) for v in VERSIONS
        ):
            raise TelaError(f"本机托管需要 Tela {' / '.join(VERSIONS)}")
        return subprocess.Popen(
            args,
            shell=False,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise TelaError(f"Tela 启动失败，请检查程序和驱动 ({type(exc).__name__})") from None


def _terminate(child: subprocess.Popen) -> None:
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)


def _wait_ready(
    client: Client, child: subprocess.Popen, deadline: float, interrupt: Callable[[], None]
) -> dict:
    while time.monotonic() < deadline:
        interrupt()
        if child.poll() is not None:
            raise TelaError(f"Tela 启动提前退出 (exit={child.returncode})，请检查模型、端口及驱动")
        try:
            health = client.check(min(2, max(0.01, deadline - time.monotonic())))
        except HTTPError as exc:
            if exc.status != 503:
                raise
        except TelaError:
            pass
        else:
            if child.poll() is None:
                return health
        time.sleep(0.1)
    raise TelaError("Tela 启动超时，请检查服务及 startup_timeout_s")


def _check_files(p: dict, assets: Sequence[tuple[str, str]]) -> None:
    root = Path(p.get("models_dir", ""))
    if not root.is_absolute() or not root.is_dir():
        raise TelaError("请检查 Tela models_dir 绝对路径")
    for folder, name in assets:
        if not (root / folder / name).is_file():
            raise TelaError(f"Tela 本机模型目录缺少 {folder}/{name}，请核对权重映射")


def _managed(
    client: Client, interrupt: Callable[[], None], assets: Sequence[tuple[str, str]]
) -> tuple[dict, bool]:
    p, endpoint = client.profile, client.endpoint
    deadline = time.monotonic() + p["startup_timeout_s"]
    signature = hashlib.sha256(
        json.dumps([p.get(k) for k in ("executable", "models_dir", "residency", "api_key_env")]).encode()
    ).hexdigest()
    with _startup_lock(endpoint, deadline, interrupt) as base:
        service = _owned.get(endpoint)
        if service and (service.owner != os.getpid() or service.process.poll() is not None):
            _owned.pop(endpoint).lease.close()
            service = None
        if service:
            _check_files(service.profile, assets)
            return client.check(), service.signature != signature
        _check_files(p, assets)
        # A held lease identifies a cooperating owner. A stale file or PID alone proves nothing.
        lease = base.with_suffix(".lease").open("a+b")
        state = base.with_suffix(".json")
        try:
            _lock(lease)
        except (BlockingIOError, PermissionError):
            lease.close()
            if not state.exists() or state.read_text() != signature:
                raise TelaError("其他宿主的 Tela 配置不一致，请检查目录、常驻策略或改用外部服务")
            health = client.check()
            base.with_suffix(".shared").touch()
            return health, False
        try:
            if not _available(urlsplit(endpoint)):
                raise TelaError(f"{endpoint} 端口已占用，无法核实服务配置，请检查端口或改用外部服务")
            child = _launch(client, deadline)
            try:
                health = _wait_ready(client, child, deadline, interrupt)
                state.write_text(signature)
                base.with_suffix(".shared").unlink(missing_ok=True)
                _owned[endpoint] = Service(child, os.getpid(), signature, lease, p.copy())
            except BaseException:
                _terminate(child)
                raise
        except BaseException:
            lease.close()
            raise
        return health, False


def ensure_ready(
    client: Client, model: str, interrupt: Callable[[], None], assets: Sequence[tuple[str, str]] = ()
) -> bool:
    p = client.profile
    interrupt()
    if p["mode"] == "managed":
        health, pending = _managed(client, interrupt, assets)
    else:
        health, pending = client.check(), False
    interrupt()
    catalog = client.get("/v1/models")
    if not any(entry.get("id") == model for entry in catalog.get("data", [])):
        raise TelaError(f"Tela {p['id']} 未列出 {model}，请检查模型映射或指定模型")
    measured = health.get("residency", {})
    log.info(
        "Tela %s 预期常驻=%s 待重启=%s 实测 vram_free_mb=%s aux_resident=%s heap_parks=%s 降级=%s",
        p["id"],
        p["residency"],
        pending,
        health.get("vram_free_mb"),
        measured.get("aux_resident"),
        measured.get("heap_parks"),
        bool(measured.get("degraded_reason")),
    )
    return pending


@contextmanager
def active_job(endpoint: str) -> Iterator[None]:
    with _guard:
        _active[endpoint] = _active.get(endpoint, 0) + 1
    try:
        yield
    finally:
        with _guard:
            _active[endpoint] -= 1
            if not _active[endpoint]:
                del _active[endpoint]


def stop(profile: dict) -> None:
    endpoint = profile["endpoint"]
    with _startup_lock(endpoint, time.monotonic() + 5, lambda: None) as base, _guard:
        service = _owned.get(endpoint)
        if (
            profile["mode"] != "managed"
            or not service
            or service.owner != os.getpid()
            or service.process.poll() is not None
            or base.with_suffix(".shared").exists()
        ):
            raise TelaError("只能停止当前宿主独占的 Tela 子程序")
        if _active.get(endpoint):
            raise TelaError("Tela 正忙，请等待任务结束")
        health = Client(profile).check()
        if health.get("jobs_in_progress") != 0 or health.get("jobs_queued") != 0:
            raise TelaError("Tela 正忙或无法确认空闲")
        _terminate(service.process)
        _owned.pop(endpoint).lease.close()


@atexit.register
def _stop_idle_services() -> None:
    for service in list(_owned.values()):
        if service.owner == os.getpid():
            try:
                stop(service.profile)
            except (TelaError, OSError, ValueError) as exc:
                log.warning("保留 Tela 服务 %s (%s)", service.profile["id"], exc)
