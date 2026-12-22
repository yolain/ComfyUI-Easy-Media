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
import zipfile
from pathlib import Path
from typing import Callable
from urllib.error import URLError
from urllib.request import Request, urlopen

from packaging.version import Version

from .client import PREVIEW_VERSION, TelaError, log
from .loader import configure

MIRRORS = {"github": "", "ghfast": "https://ghfast.top/", "gh-proxy": "https://gh-proxy.com/"}
REPO = "sfumato-ai/tela"


class InstallCancelled(Exception):
    """The active download was stopped before publishing the new version."""


def release_asset(cuda: str) -> tuple[str, dict]:
    system = platform.system()
    if system not in ("Windows", "Linux") or platform.machine().lower() not in ("x86_64", "amd64"):
        raise TelaError("Tela 本机引擎需要 Windows 或 Linux x86-64 与 NVIDIA GPU")
    if cuda not in ("cu128", "cu134"):
        raise ValueError("无效的 CUDA 版本")
    suffix = "zip" if system == "Windows" else "tar.gz"
    filename = f"tela-{system.lower()}-x86_64-{cuda}.{suffix}"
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


def _download(archive: Path, tag: str, item: dict, mirror: str, progress: Callable[[int], None]) -> None:
    sources = [mirror, *(key for key in MIRRORS if key != mirror)]
    failures = []
    expected = item["size"]
    if type(expected) is not int or expected <= 0:
        raise TelaError("GitHub 返回的安装包大小无效")
    for source in sources:
        progress(0)
        url = f"{MIRRORS[source]}https://github.com/{REPO}/releases/download/{tag}/{archive.name}"
        digest = hashlib.sha256()
        size = 0
        try:
            with urlopen(url, timeout=45) as response, archive.open("xb") as file:
                read = getattr(response, "read1", response.read)
                while chunk := read(256 * 1024):
                    size += len(chunk)
                    if size > expected:
                        break
                    file.write(chunk)
                    digest.update(chunk)
                    progress(size * 99 // expected)
            if size != expected:
                reason = f"大小不符，已接收 {size} 字节，预期 {expected} 字节"
            elif "sha256:" + digest.hexdigest() != item["digest"]:
                reason = f"SHA-256 校验失败，已接收 {size} 字节，预期 {expected} 字节"
            else:
                return
        except (URLError, http.client.HTTPException, ConnectionError, TimeoutError) as exc:
            reason = f"下载中断，已接收 {size} 字节，预期 {expected} 字节（{exc}）"
        archive.unlink(missing_ok=True)
        failures.append(f"{source}：{reason}")
        log.warning("Tela %s %s", tag, failures[-1])
    progress(0)
    raise TelaError("Tela 所有下载源均失败：" + "；".join(failures))


def install(
    cuda: str, mirror: str, progress: Callable[[int], None],
    current_version: str | None, confirmation: object = None,
) -> dict | None:
    if mirror not in MIRRORS:
        raise ValueError("无效的 GitHub 下载源")
    progress(0)
    tag, item = release_asset(cuda)
    progress(0)
    root = Path.home() / ".local" / "share" / "easy-media" / "tela"
    root.mkdir(parents=True, exist_ok=True)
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
        # Keep the old executable intact, even if Windows has its DLLs open.
        if destination.exists():
            destination = root / f"{tag}-{cuda}-{secrets.token_hex(6)}"
    elif confirmation is not None:
        raise TelaError("Tela 版本已变更，请重新检查更新")
    if destination.is_dir():
        binary = destination / "bin" / ("tela.exe" if item["name"].endswith(".zip") else "tela")
        if not binary.is_file():
            raise TelaError("本地 Tela 安装不完整")
        progress(100)
        configure(binary, tag)
        return
    with tempfile.TemporaryDirectory(dir=root) as directory:
        archive = Path(directory) / item["name"]
        _download(archive, tag, item, mirror, progress)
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
        configure(destination / binary.relative_to(stage), tag)
