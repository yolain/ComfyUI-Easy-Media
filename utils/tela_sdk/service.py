from __future__ import annotations

import atexit
import hashlib
import json
import os
import platform
import socket
import subprocess
import tempfile
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO, Callable, Iterator, Sequence
from urllib.parse import SplitResult, urlsplit

import psutil

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from .cuda_runtime import process_env
from .client import MIN_VERSION, Client, HTTPError, TelaError, log, supports_version
from .profiles import normalize_vram_budget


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


def _serve_args(p: dict, endpoint: str) -> list[str]:
    url = urlsplit(endpoint)
    listen = url.netloc if url.port else url.netloc + ":80"
    args = [str(Path(p["executable"])), "serve", "--offline", "--listen", listen, "--models", str(Path(p["models_dir"]))]
    if p["residency"] != "server":
        args += ["--residency", p["residency"]]
    vram_budget = normalize_vram_budget(p.get("vram_budget"))
    if vram_budget != "auto":
        args += ["--vram-budget", vram_budget]
    paths = p.get("component_paths", {})
    for name, flag in (("diffusion_model", "--checkpoint"), ("text_encoder", "--text-encoder"),
                       ("video_vae", "--video-vae"), ("video_vae", "--video-vae-decode"),
                       ("audio_vae", "--audio-vae"), ("turbo_vae", "--turbo-vae"),
                       ("tokenizer", "--tokenizer"), ("audio_latent_stats", "--audio-latent-stats")):
        if flag == "--video-vae-decode" and "turbo_vae" in paths:
            continue
        if name in paths:
            args.extend([flag, paths[name]])
    return args


def _temp_root() -> Path:
    from folder_paths import get_temp_directory

    temp_dir = get_temp_directory()
    if not temp_dir or not str(temp_dir).strip():
        raise TelaError("ComfyUI temp 目录未设置，无法启动 Tela")
    return Path(temp_dir).resolve()


def _binary_version(exe: Path, timeout: float) -> str:
    env = process_env(exe)
    version = subprocess.run(
        [str(exe), "--version"], capture_output=True, env=env, timeout=timeout,
        stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    fields = version.stdout.decode("utf-8", errors="replace").split()
    if version.returncode or len(fields) < 3 or fields[:2] != ["sfumato", "tela"]:
        return ""
    return fields[2]


@lru_cache(maxsize=8)
def _cached_version(exe: Path, modified_ns: int, size: int) -> str:
    try:
        return _binary_version(exe, 5)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.debug("Tela 无法读取本机版本：%s", exc)
        return ""


def installed_version(exe: Path) -> str:
    if not exe.is_absolute() or exe.name.lower() not in ("tela", "tela.exe") or not os.access(exe, os.X_OK):
        return ""
    try:
        stat = exe.stat()
    except OSError as exc:
        log.debug("Tela 无法检查本机程序：%s", exc)
        return ""
    return _cached_version(exe, stat.st_mtime_ns, stat.st_size)


def _launch(client: Client, deadline: float) -> subprocess.Popen:
    p = client.profile
    exe, models = Path(p.get("executable", "")), Path(p.get("models_dir", ""))
    if platform.system() not in ("Windows", "Linux"):
        raise TelaError("本机托管需要支持 Tela 的 NVIDIA 主机，请改用外部服务")
    if not exe.is_absolute() or not exe.is_file() or not os.access(exe, os.X_OK):
        raise TelaError("请将 Tela executable 设为安装目录、bin 目录或可执行文件的绝对路径，并检查执行权限")
    args = _serve_args(p, client.endpoint)
    listen = urlsplit(client.endpoint).netloc
    env = process_env(exe)
    if client.key:
        env["TELA_API_KEY"] = client.key
    try:
        if not supports_version(_binary_version(exe, min(10, max(0.01, deadline - time.monotonic())))):
            raise TelaError(f"本机托管需要 Tela >= {MIN_VERSION}")
        root = _temp_root()
        try:
            root.mkdir(parents=True, exist_ok=True)
            work_dir = tempfile.mkdtemp(prefix="tela_serve_", dir=root)
        except OSError as exc:
            raise TelaError(f"无法在 ComfyUI temp 目录 {root} 创建 Tela 工作目录，请检查写入权限") from exc
        args.extend(["--work-dir", work_dir])
        env.update(TELA_WORK_DIR=work_dir, TMPDIR=work_dir, TEMP=work_dir, TMP=work_dir)
        cwd = None
        if "turbo_vae" in p.get("component_paths", {}):
            # Tela's MAGI-2 pipeline opens job LoRA names relative to the server process.
            loras = models / "loras"
            if loras.is_dir():
                cwd = loras
        log.info(
            "Tela %s 启动 %s 监听=%s 模型目录=%s 工作目录=%s 常驻=%s",
            p["id"], exe, listen, models, work_dir, p["residency"],
        )
        return subprocess.Popen(
            args,
            shell=False,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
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
    started = time.monotonic()
    ready = threading.Event()
    tail: deque[str] = deque(maxlen=6)

    def drain() -> None:
        # Keep draining after startup so a verbose server cannot block on a full pipe.
        assert child.stdout is not None
        with child.stdout as stream:
            for raw in iter(lambda: stream.readline(8192), b""):
                if ready.is_set():
                    continue
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    if client.key:
                        line = line.replace(client.key, "***")
                    tail.append(line[-512:])
                    log.info("Tela [PID=%s] %s", child.pid, line)

    reader = threading.Thread(target=drain, name=f"tela-log-{child.pid}", daemon=True)
    reader.start()
    while time.monotonic() < deadline:
        interrupt()
        if child.poll() is not None:
            reader.join(timeout=1)
            detail = "\n".join(tail.copy()) or "请检查模型、端口及驱动"
            raise TelaError(f"Tela 启动提前退出 (exit={child.returncode})\n{detail}")
        try:
            health = client.check(min(2, max(0.01, deadline - time.monotonic())))
        except HTTPError as exc:
            if exc.status != 503:
                raise
        except TelaError:
            pass
        else:
            if child.poll() is None:
                ready.set()
                log.info("Tela 已就绪 %s PID=%s 耗时 %.2fs", client.endpoint, child.pid, time.monotonic() - started)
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


def _signature(p: dict, *, legacy: bool = False) -> str:
    keys = ("executable", "models_dir", "residency", "api_key_env")
    values = [p.get(k) for k in keys]
    if p.get("component_paths"):
        values.append(sorted(p["component_paths"].items()))
    vram_budget = normalize_vram_budget(p.get("vram_budget"))
    if vram_budget != "auto":
        values.append(vram_budget)
    if legacy:
        # Previous managed servers launched with an explicit empty LoRA stack.
        values.extend([None, ["none"]])
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def _require_idle(health: dict) -> None:
    if health.get("jobs_in_progress") != 0 or health.get("jobs_queued") != 0:
        raise TelaError("Tela 正忙或无法确认空闲，请等待任务结束")


def _listener_pids(url: SplitResult) -> set[int | None]:
    return {
        c.pid for c in psutil.net_connections(kind="tcp")
        if c.status == psutil.CONN_LISTEN and c.laddr == (url.hostname, url.port or 80)
    }


def _recover_orphan(client: Client, base: Path) -> None:
    # Called only under both locks. ComfyUI can delete the previous work directory
    # on exit, and the old stdout pipe has lost its reader, so start a fresh server.
    endpoint, p = client.endpoint, client.profile
    url = urlsplit(endpoint)
    state = base.with_suffix(".json")
    conflict = f"{endpoint} 端口已占用，无法确认是已退出宿主的 Tela，未停止任何进程"
    if not state.is_file() or base.with_suffix(".shared").exists():
        raise TelaError(conflict)
    saved = state.read_text()
    stage = "查询监听进程"
    pid = None
    try:
        listeners = _listener_pids(url)
        if len(listeners) != 1 or None in listeners:
            raise TelaError(conflict)
        pid = listeners.pop()
        stage = "检查进程和父进程"
        proc = psutil.Process(pid)
        parent = proc.parent()
        if parent is not None and (os.name == "nt" or parent.pid != 1):
            raise TelaError(f"{conflict}，父进程 PID={parent.pid} 仍在运行")
        stage = "检查进程用户"
        if proc.username() != psutil.Process().username():
            raise TelaError(conflict)
        stage = "读取启动参数"
        argv = proc.cmdline()
        # A profile edit can change the next launch. Authenticate the previous
        # launch against its saved digest and verify the entire command below.
        stage = "检查可执行文件"
        if len(argv) < 9 or Path(proc.exe()) != Path(argv[0]):
            raise TelaError(conflict)
        residency = argv[8] if argv[7] == "--residency" else "server"
        if residency not in ("server", "keep", "park"):
            raise TelaError(conflict)
        previous = dict(p, executable=argv[0], models_dir=argv[6], residency=residency)
        if "--vram-budget" in argv:
            index = argv.index("--vram-budget")
            previous["vram_budget"] = argv[index + 1] if index + 1 < len(argv) else ""
        else:
            previous.pop("vram_budget", None)
        legacy = argv[-4:-2] == ["--lora", "none"]
        if saved == _signature(p, legacy=legacy):
            previous = p
        elif saved != _signature(previous, legacy=legacy):
            raise TelaError(f"{conflict}，旧进程启动参数与托管记录不匹配")
        expected = _serve_args(previous, endpoint)
        if legacy:
            expected.extend(["--lora", "none"])
        if argv[:-1] != [*expected, "--work-dir"]:
            raise TelaError(conflict)
        work = Path(argv[-1])
        if work.parent != _temp_root() or not work.name.startswith("tela_serve_"):
            raise TelaError(conflict)
        # An older server may still own the port during an upgrade. Only probe
        # its idle state here. New launches and all renders check MIN_VERSION.
        stage = "检查服务状态"
        health = client.get("/health")
        if health.get("ready") is not True or not health.get("version"):
            raise TelaError(conflict)
        _require_idle(health)
        if not proc.is_running():
            return
        log.info("Tela 回收已退出宿主的空闲服务 %s PID=%s", endpoint, proc.pid)
        stage = "终止旧进程"
        proc.terminate()
        stage = "等待旧进程退出"
        try:
            proc.wait(timeout=5)
        except psutil.TimeoutExpired:
            if _available(url):
                return
            stage = "再次确认旧进程空闲"
            if _listener_pids(url) != {pid} or not proc.is_running():
                raise TelaError(f"{endpoint} 监听进程已变化，取消强制终止")
            current = client.get("/health")
            if current.get("ready") is not True or current.get("version") != health["version"]:
                raise TelaError(f"{endpoint} 无法确认旧服务状态，取消强制终止")
            _require_idle(current)
            stage = "强制终止旧进程"
            proc.kill()
            stage = "等待强制终止完成"
            proc.wait(timeout=5)
    except psutil.NoSuchProcess:
        # The caller rechecks port availability before launching.
        log.info("Tela %s 进程 PID=%s 已退出", endpoint, pid)
    except (psutil.Error, OSError) as exc:
        if _available(url):
            log.info("Tela %s 端口已释放，%s 时发生 %s", endpoint, stage, type(exc).__name__)
            return
        hint = "，请检查 ComfyUI 与 Tela 的用户和权限" if isinstance(
            exc, (psutil.AccessDenied, PermissionError)
        ) else ""
        log.exception("Tela %s %s失败 PID=%s", endpoint, stage, pid)
        raise TelaError(f"{endpoint} {stage}失败，{type(exc).__name__}，PID={pid}{hint}") from exc


def _managed(
    client: Client, interrupt: Callable[[], None], assets: Sequence[tuple[str, str]]
) -> tuple[dict, bool]:
    p, endpoint = client.profile, client.endpoint
    deadline = time.monotonic() + p["startup_timeout_s"]
    signature = _signature(p)
    with _startup_lock(endpoint, deadline, interrupt) as base:
        service = _owned.get(endpoint)
        if service and (service.owner != os.getpid() or service.process.poll() is not None):
            _owned.pop(endpoint).lease.close()
            service = None
        if service:
            _check_files(service.profile, assets)
            if service.signature != signature and (p.get("component_paths") or service.profile.get("component_paths")):
                raise TelaError("Tela 权重或引擎已变更，请先停止进程再启动")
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
                raise TelaError("其他宿主的 Tela 配置不一致，请检查目录和常驻策略")
            health = client.check()
            base.with_suffix(".shared").touch()
            return health, False
        try:
            if not _available(urlsplit(endpoint)):
                _recover_orphan(client, base)
                interrupt()
                if not _available(urlsplit(endpoint)):
                    raise TelaError(f"{endpoint} 旧 Tela 已退出，端口尚未释放，请稍后重试")
            child = _launch(client, deadline)
            try:
                health = _wait_ready(client, child, deadline, interrupt)
                state.write_text(signature)
                base.with_suffix(".shared").unlink(missing_ok=True)
                _owned[endpoint] = Service(child, os.getpid(), signature, lease, p.copy())
            except BaseException:
                _terminate(child)
                raise
        except BaseException as exc:
            if isinstance(exc, TelaError):
                log.error("Tela %s 启动失败 %s", p["id"], exc)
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
            or service.profile["id"] != profile["id"]
            or service.process.poll() is not None
            or base.with_suffix(".shared").exists()
        ):
            raise TelaError("只能停止当前宿主独占的 Tela 子程序")
        if _active.get(endpoint):
            raise TelaError("Tela 正忙，请等待任务结束")
        _require_idle(Client(profile).check())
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


def managed_status(p: dict) -> dict:
    """Report only our own process, never adopt an unrelated listener on this port."""
    endpoint = p["endpoint"]
    service = _owned.get(endpoint)
    if (not service or service.owner != os.getpid() or service.profile["id"] != p["id"]
            or service.process.poll() is not None):
        return {"state": "stopped"}
    status = {"pid": service.process.pid, "state": "unavailable"}
    try:
        health = Client(p).get("/health", timeout=1)
    except TelaError as exc:
        log.debug("Tela health unavailable: %s", exc)
        return status
    busy = _active.get(endpoint) or health.get("jobs_in_progress") or health.get("jobs_queued")
    status.update(state="busy" if busy else "ready" if health.get("ready") else "starting",
                  version=health.get("version"), free=health.get("vram_free_mb"), total=health.get("vram_total_mb"))
    return status


def free_vram(p: dict) -> None:
    endpoint = p["endpoint"]
    with _startup_lock(endpoint, time.monotonic() + 5, lambda: None) as base, _guard:
        if managed_status(p)["state"] != "ready" or base.with_suffix(".shared").exists():
            raise TelaError("请等待当前宿主独占的 Tela 进程空闲")
        client = Client(p)
        _require_idle(client.check())
        with client.stream("POST", "/free") as response:
            response.read(8192)
