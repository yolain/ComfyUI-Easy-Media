"""Install a verified, versioned upstream distribution outside the node tree."""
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
import time
import zipfile
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from packaging.version import Version

from .client import PREVIEW_VERSION, TelaError, log
from .loader import configure
from .profiles import resolve_install_dir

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


def release_asset(cuda: str) -> tuple[str, dict]:
    filenames = release_filenames()
    if not filenames:
        raise TelaError("Tela 本机引擎需要 Windows 或 Linux x86-64 与 NVIDIA GPU")
    if cuda not in filenames:
        raise ValueError("无效的 CUDA 版本")
    filename = filenames[cuda]
    # Never trust a download mirror for the checksum or release identity.
    request = Request(f"https://api.github.com/repos/{REPO}/releases/latest", headers={"User-Agent": "EasyMedia"})
    with urlopen(request, timeout=20) as response:
        data = json.loads(response.read(2_000_000))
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
        with tarfile.open(archive, "r:gz") as package:
            package.extractall(stage, filter="data")
        binary = stage / "bin" / "tela"
    if not binary.is_file() or (archive.suffix != ".zip" and not os.access(binary, os.X_OK)):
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
        url = f"{MIRRORS[source]}https://github.com/{REPO}/releases/download/{tag}/{archive.name}"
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


def install(
    cuda: str, mirror: str, progress: Callable[[int], None],
    current_version: str | None, install_dir: object, confirmation: object = None,
) -> dict | None:
    if mirror not in MIRRORS:
        raise ValueError("无效的 GitHub 下载源")
    root = resolve_install_dir(install_dir)
    progress(0)
    tag, item = release_asset(cuda)
    progress(0)
    destination = root / f"{tag}-{cuda}"
    if (destination / ".installing").exists():
        raise TelaError(f"Tela 正在安装或上次安装中断，请确认没有安装任务后移走残留目录：{destination}")
    current = Version(current_version) if current_version else None
    latest = Version(tag)
    if current is not None and current >= latest:
        # Recheck both versions after the dialog so a stale confirmation cannot authorize another release.
        prompt = dict(current=current_version, latest=tag, downgrade=current > latest)
        if confirmation != prompt:
            return prompt
    elif confirmation is not None:
        raise TelaError("Tela 版本已变更，请重新检查更新")
    root.mkdir(parents=True, exist_ok=True)
    # Never adopt or overwrite files that already exist in a user-selected folder.
    if destination.exists() or destination.is_symlink():
        destination = root / f"{tag}-{cuda}-{secrets.token_hex(6)}"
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
        direct = archive.suffix == ".zip"
        stage = destination if direct else Path(directory) / "stage"
        stage.mkdir()
        marker = stage / ".installing"
        complete = False
        try:
            if direct:
                marker.touch(exist_ok=False)
            binary = unpack(archive, stage)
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
