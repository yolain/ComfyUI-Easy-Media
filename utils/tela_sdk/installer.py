"""Install a verified, versioned Tela distribution outside the node tree."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import platform
import re
import secrets
import shutil
import tarfile
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from packaging.version import Version

from . import cuda_runtime
from .client import PREVIEW_VERSION, TelaError, log, supports_version
from .loader import configure
from .profiles import profiles, resolve_install_dir

MIRRORS = {"github": "", "gh-proxy": "https://gh-proxy.com/"}
REPO = "sfumato-ai/tela"


class InstallCancelled(Exception):
    """The active download was stopped before publishing the new version."""


def release_filenames() -> dict[str, str]:
    system = platform.system()
    if system not in ("Windows", "Linux") or platform.machine().lower() not in ("x86_64", "amd64"):
        return {}
    suffix = "zip" if system == "Windows" else "tar.gz"
    return {cuda: f"tela-{system.lower()}-x86_64-{cuda}.{suffix}" for cuda in ("cu128", "cu134")}


REPOS = {"upstream": REPO, "slim": "yolain/tela-slim-ci"}
_SLIM_CATALOG_URLS = (
    "https://cdn.jsdelivr.net/gh/yolain/tela-slim-ci@catalog/releases.json",
    "https://raw.githubusercontent.com/yolain/tela-slim-ci/catalog/releases.json",
)
_VERSION = re.compile(r"v\d+\.\d+\.\d+")
_SNAPSHOT = re.compile(r"(?:\d{4}-\d{2}-\d{2}(?:-\d{6})?|build-(?:[0-9a-f]{7}|\d{8}-\d{6}))")


# Cache only release metadata. Host compatibility is recomputed on each request.
_catalogs: dict[str, tuple[float, list[dict]]] = {}
_locks = {source: threading.Lock() for source in REPOS}
_retry_after: dict[str, tuple[float, int]] = {}
_CACHE_TTL = 300
_MAX_STALE = 86400


def _github(source: str, endpoint: str) -> dict | list:
    until, code = _retry_after.get(source, (0, 0))
    if until > time.time():
        raise TelaError(f"GitHub API HTTP {code}，请在 {int(until - time.time()) + 1} 秒后重试")
    request = Request(f"https://api.github.com/repos/{REPOS[source]}/releases{endpoint}",
                      headers={"User-Agent": "EasyMedia"})
    token = os.environ.get("EASY_MEDIA_TELA_GITHUB_TOKEN", "").strip()
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with urlopen(request, timeout=20) as response:
            return json.loads(response.read(12_000_000))
    except HTTPError as exc:
        if exc.code not in (403, 429):
            raise
        now = time.time()
        headers = exc.headers or {}
        retry = headers.get("Retry-After", "")
        reset = headers.get("X-RateLimit-Reset", "")
        until = now + (int(retry) if retry.isdigit() else 60)
        if headers.get("X-RateLimit-Remaining") == "0" and reset.isdigit():
            until = max(until, int(reset))
        _retry_after[source] = until, exc.code
        raise TelaError(f"GitHub API HTTP {exc.code}，请在 {int(until - now)} 秒后重试") from exc


def _fetch_catalog(source: str) -> list[dict]:
    if source == "slim":
        for url in _SLIM_CATALOG_URLS:
            try:
                # Never forward GitHub credentials to public catalog hosts.
                request = Request(url, headers={"User-Agent": "EasyMedia", "Cache-Control": "no-cache"})
                with urlopen(request, timeout=12) as response:
                    rows = json.loads(response.read(12_000_000))
                if not isinstance(rows, list) or not rows:
                    raise ValueError("empty or invalid catalog")
                for row in rows:
                    packages = _packages(source, row)
                    if not packages or not isinstance(row.get("published_at", ""), str):
                        raise ValueError("invalid release metadata")
                return rows
            except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, AttributeError) as exc:
                log.warning("Tela 无法读取 %s，尝试下一发布源 (%s)", url, exc)
    data = _github(source, "?per_page=30")
    if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
        raise TelaError("GitHub 发布列表格式无效")
    return data


def _catalog(source: str, refresh: bool) -> tuple[list[dict], bool]:
    with _locks[source]:
        timestamp, cached = _catalogs.get(source, (0, []))
        age = time.monotonic() - timestamp
        if cached and not refresh and age < _CACHE_TTL:
            return cached, False
        try:
            data = _fetch_catalog(source)
        except (OSError, http.client.HTTPException, ValueError, TelaError) as exc:
            if not cached or age >= _MAX_STALE:
                raise
            log.warning("Tela %s 使用缓存的发布列表 (%s)", source, exc)
            return cached, True
        _catalogs[source] = time.monotonic(), data
        return data, False


def _packages(source: str, release: dict) -> list[dict]:
    tag = release["tag_name"]
    stable = bool(_VERSION.fullmatch(tag))
    if release.get("draft") or release.get("prerelease"):
        return []
    if stable:
        if Version(tag) < PREVIEW_VERSION:
            return []
    elif source != "slim" or not _SNAPSHOT.fullmatch(tag):
        return []
    prefix = re.escape(tag) + "-" if stable else ""
    pattern = (rf"tela-slim-{prefix}(?:\d{{8}}-\d{{6}}|[0-9a-f]{{7}})-(cu128|cu134)-(sm\d+)\.(?:tar\.xz|zip)"
               if source == "slim" else r"tela-(windows|linux)-x86_64-(cu128|cu134)\.(zip|tar\.gz)")
    packages = []
    for item in release["assets"]:
        name = item["name"]
        match = re.fullmatch(pattern, name)
        if (not match or type(item.get("size")) is not int or item["size"] <= 0
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", item.get("digest") or "")):
            continue
        if source == "slim":
            cuda, sm = match.groups()
            system = "windows"
        else:
            system, cuda, _ = match.groups()
            sm = ""
        packages.append(dict(name=name, cuda=cuda, sm=sm, system=system, size=item["size"],
                             digest=item["digest"], repo=REPOS[source],
                             url=f"https://github.com/{REPOS[source]}/releases/download/{tag}/{name}"))
    return packages


def _compatible(source: str, previous: str) -> tuple[str, int, list[str]]:
    sm, driver = cuda_runtime.hardware()
    choices = []
    if release_filenames() and sm:
        for cuda, minimum in (("cu134", 13000), ("cu128", 12080)):
            if driver < minimum:
                continue
            if source == "slim":
                if platform.system() != "Windows" or len(cuda_runtime.runtime_files(cuda, previous)) != 2:
                    continue
            elif sm not in ("sm86", "sm89", "sm120", "sm121"):
                continue
            choices.append(cuda)
    return sm, driver, choices


def _recommended(packages: list[dict], hardware: tuple[str, int, list[str]]) -> str:
    sm, _, choices = hardware
    return next((p["name"] for cuda in choices for p in packages if p["cuda"] == cuda
                 and p["system"] == platform.system().lower() and p["sm"] in ("", sm)), "")


def releases(source: str, previous: str, *, refresh: bool = False) -> dict:
    if source not in REPOS:
        raise ValueError("未知 Tela 发布源")
    hardware = _compatible(source, previous)
    rows = []
    catalog, stale = _catalog(source, refresh)
    for release in catalog:
        packages = _packages(source, release)
        if packages:
            tag = release["tag_name"]
            rows.append(dict(tag=tag, stable=bool(_VERSION.fullmatch(tag)), packages=packages,
                             recommended=_recommended(packages, hardware), date=release.get("published_at", "")[:10]))
    sm, driver, _ = hardware
    return dict(releases=rows, stale=stale, sm=sm, driver=f"{driver // 1000}.{driver % 1000 // 10}" if driver else "")


def selected_asset(source: str, tag: str, filename: str, previous: str) -> dict:
    if source not in REPOS or not (_VERSION.fullmatch(tag) or _SNAPSHOT.fullmatch(tag)):
        raise ValueError("无效的 Tela 发布版本")
    timestamp, cached = _catalogs.get(source, (0, []))
    if time.monotonic() - timestamp >= _MAX_STALE:
        cached = []
    if source == "slim" and not cached:
        cached, _ = _catalog(source, refresh=False)
    release = next((row for row in cached if row["tag_name"] == tag), None)
    if release is None:
        if source == "slim":
            raise TelaError("Tela 瘦身版列表中没有该版本，请刷新列表")
        release = _github(source, "/tags/" + tag)
    packages = _packages(source, release)
    if release["tag_name"] != tag or not filename or filename != _recommended(packages, _compatible(source, previous)):
        raise TelaError("Tela 安装包已变更或与本机 GPU、CUDA 运行库不匹配，请刷新列表")
    return next(p for p in packages if p["name"] == filename)


def release_asset(cuda: str) -> tuple[str, dict]:
    filenames = release_filenames()
    if not filenames:
        raise TelaError("Tela 本机引擎需要 Windows 或 Linux x86-64 与 NVIDIA GPU")
    if cuda not in filenames:
        raise ValueError("无效的 CUDA 版本")
    filename = filenames[cuda]
    # Never trust a download mirror for the checksum or release identity.
    data = _github("upstream", "/latest")
    tag = data["tag_name"]
    if not re.fullmatch(r"v\d+\.\d+\.\d+", tag) or Version(tag) < PREVIEW_VERSION:
        raise TelaError("Tela 发布版本无效")
    for item in data["assets"]:
        if item["name"] == filename and re.fullmatch(r"sha256:[0-9a-f]{64}", item.get("digest") or ""):
            return tag, item
    raise TelaError(f"GitHub 缺少 {filename} 或 SHA-256 校验值")


def unpack(archive: Path, stage: Path) -> Path:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as package:
            for member in package.infolist():
                if not (stage / member.filename).resolve().is_relative_to(stage.resolve()):
                    raise TelaError("Tela 压缩包路径无效")
            package.extractall(stage)
        binary = stage / "bin" / "tela.exe"
    else:
        with tarfile.open(archive, "r:*") as package:
            package.extractall(stage, filter="data")
        binary = stage / "bin" / ("tela.exe" if archive.suffix == ".xz" else "tela")
    if not binary.is_file() or (binary.suffix != ".exe" and not os.access(binary, os.X_OK)):
        raise TelaError("Tela 安装包缺少可执行文件")
    return binary


_ATTEMPTS = 3


class _InvalidRange(http.client.HTTPException):
    """A fresh request is needed before more data can be written."""


def _receive(url: str, archive: Path, offset: int, expected: int, progress: Callable[[int], None]) -> int:
    request = Request(url, headers={"Range": f"bytes={offset}-"}) if offset else url
    with urlopen(request, timeout=45) as response:
        status = getattr(response, "status", 200)
        if status == 206:
            header = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", header, re.I)
            if not match or tuple(map(int, match.groups())) != (offset, expected - 1, expected):
                raise _InvalidRange("续传范围与安装包不符")
        elif status == 200:
            # Servers may ignore Range and send the entire archive.
            offset = 0
        else:
            raise http.client.HTTPException(f"HTTP {status}")
        with archive.open("ab" if offset else "wb") as file:
            read = getattr(response, "read1", response.read)
            while chunk := read(256 * 1024):
                offset += len(chunk)
                if offset > expected:
                    break
                file.write(chunk)
                progress(offset * 99 // expected)
    return offset


def _verified(archive: Path, digest: str, progress: Callable[[int], None]) -> bool:
    checksum = hashlib.sha256()
    with archive.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            checksum.update(chunk)
            progress(99)
    return "sha256:" + checksum.hexdigest() == digest


def _download(archive: Path, tag: str, item: dict, mirror: str, progress: Callable[[int], None]) -> None:
    sources = [mirror, *(key for key in MIRRORS if key != mirror)]
    failures = []
    expected = item["size"]
    if type(expected) is not int or expected <= 0:
        raise TelaError("GitHub 返回的安装包大小无效")
    for source in sources:
        url = f"{MIRRORS[source]}https://github.com/{item.get('repo', REPO)}/releases/download/{tag}/{archive.name}"
        for attempt in range(_ATTEMPTS):
            offset = archive.stat().st_size if archive.exists() else 0
            progress(offset * 99 // expected)
            retry = True
            try:
                size = _receive(url, archive, offset, expected, progress)
            except (URLError, http.client.HTTPException, ConnectionError, TimeoutError) as exc:
                size = archive.stat().st_size if archive.exists() else 0
                reason = f"下载中断（{exc}）"
                if isinstance(exc, _InvalidRange) or (isinstance(exc, HTTPError) and exc.code == 416):
                    archive.unlink(missing_ok=True)
                elif isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in (408, 429):
                    retry = False
            else:
                reason = "大小不符"
                if size > expected:
                    archive.unlink()
                    retry = False
                elif size == expected:
                    if _verified(archive, item["digest"], progress):
                        return
                    archive.unlink()
                    reason = "SHA-256 校验失败"
                    # A resumed file may contain bad bytes from the previous source.
                    retry = bool(offset)
            failure = f"{source}：{reason}，已接收 {size} 字节，预期 {expected} 字节"
            log.warning("Tela %s %s", tag, failure)
            if not retry:
                break
            if attempt + 1 < _ATTEMPTS:
                time.sleep(2 ** attempt)
        failures.append(failure)
    progress(0)
    raise TelaError("Tela 所有下载源均失败：" + "；".join(failures))


# Both current and pre-slim releases use these versioned subdirectories.
_INSTALL_NAME = re.compile(
    rf"(?:{_VERSION.pattern}-cu(?:128|134)|slim-(?:{_VERSION.pattern}|{_SNAPSHOT.pattern})-cu(?:128|134)-sm\d+)"
    r"(?:-[0-9a-f]{12})?"
)


def _remove_previous(previous: str, previous_root: str, destination: Path) -> None:
    # Only the installer records install_dir. A manually selected executable
    # may live in a shared bin directory and must never authorize deletion.
    if not previous or not previous_root:
        return
    exe = Path(previous)
    old = exe.parent.parent
    if exe.name not in ("tela", "tela.exe") or exe.parent.name != "bin" or not _INSTALL_NAME.fullmatch(old.name):
        return
    try:
        if (old.parent != resolve_install_dir(previous_root) or not exe.is_file()
                or exe.resolve() != exe or old.is_mount() or (old / ".installing").exists()
                or destination.resolve().is_relative_to(old)):
            return
        # Another profile may still run this installation or store models here.
        for entry in profiles().values():
            for key in ("executable", "models_dir"):
                path = entry.get(key)
                if path and Path(path).resolve().is_relative_to(old):
                    return
        shutil.rmtree(old)
        log.info("Tela 已移除旧版本目录 %s", old)
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        log.warning("Tela 已切换到新版本，清理旧目录 %s 失败：%s", old, exc)


def install(
    cuda: str, mirror: str, progress: Callable[[int], None],
    current_version: str | None, install_dir: object, confirmation: object = None,
    *, source: str = "upstream", tag: str = "", filename: str = "", previous: str = "", previous_root: str = "",
) -> dict | None:
    if mirror not in MIRRORS:
        raise ValueError("无效的 GitHub 下载源")
    root = resolve_install_dir(install_dir)
    progress(0)
    if tag or filename or source != "upstream":
        item = selected_asset(source, tag, filename, previous)
        cuda = item["cuda"]
    else:
        tag, item = release_asset(cuda)
    progress(0)
    label = f"slim-{tag}-{cuda}-{item['sm']}" if source == "slim" else f"{tag}-{cuda}"
    destination = root / label
    if (destination / ".installing").exists():
        raise TelaError(f"Tela 正在安装或上次安装中断，请确认没有安装任务后移走残留目录：{destination}")
    current = Version(current_version) if current_version and not _SNAPSHOT.fullmatch(current_version) else None
    latest = Version(tag) if _VERSION.fullmatch(tag) else None
    if current is not None and latest is not None and current >= latest:
        # Recheck both versions after the dialog so a stale confirmation cannot authorize another release.
        prompt = dict(current=current_version, latest=tag, downgrade=current > latest)
        if confirmation != prompt:
            return prompt
    elif confirmation is not None:
        raise TelaError("Tela 版本已变更，请重新检查更新")
    root.mkdir(parents=True, exist_ok=True)
    # Never adopt or overwrite files that already exist in a user-selected folder.
    if destination.exists() or destination.is_symlink():
        destination = root / f"{label}-{secrets.token_hex(6)}"
    with tempfile.TemporaryDirectory(dir=root) as directory:
        archive = Path(directory) / item["name"]
        # Keep incomplete transfers across install attempts, keyed by the trusted release digest.
        partial = root / f".tela-{item['digest'].split(':')[1]}.part"
        if not partial.is_symlink() and partial.is_file():
            info = partial.stat()
            if info.st_nlink == 1 and 0 < info.st_size < item["size"]:
                partial.rename(archive)
        try:
            _download(archive, tag, item, mirror, progress)
        except TelaError:
            if archive.exists() and 0 < archive.stat().st_size < item["size"]:
                if not partial.exists() and not partial.is_symlink():
                    archive.rename(partial)
            raise
        progress(99)
        # On Windows scanners can hold open files in the extracted tree, which
        # prevents renaming its parent. Publish the profile only after extraction.
        direct = archive.suffix in (".zip", ".xz")
        stage = destination if direct else Path(directory) / "stage"
        stage.mkdir()
        marker = stage / ".installing"
        complete = False
        try:
            if direct:
                marker.touch(exist_ok=False)
            binary = unpack(archive, stage)
            if filename or os.name == "nt":
                cuda_runtime.complete_runtime(binary, cuda, previous)
            if filename and binary.suffix == ".exe":
                from .service import installed_version

                actual = installed_version(binary)
                if not supports_version(actual):
                    raise TelaError("Tela 启动检查失败，请检查 CUDA 运行库或选择上游完整包")
                if latest is not None and Version(actual) != latest:
                    raise TelaError(f"Tela 安装包版本 {actual} 与所选版本 {tag} 不一致")
            progress(100)
            if direct:
                marker.unlink()
            else:
                stage.rename(destination)
            complete = True
        except (tarfile.TarError, zipfile.BadZipFile) as exc:
            raise TelaError("Tela 解压失败，请检查安装包") from exc
        finally:
            if direct and not complete:
                try:
                    shutil.rmtree(stage)
                except OSError as cleanup:
                    raise TelaError(f"Tela 安装失败，无法清理残留目录 {stage}：{cleanup}") from cleanup
        configure(destination / binary.relative_to(stage), tag, install_dir=root)
    _remove_previous(previous, previous_root, destination)
