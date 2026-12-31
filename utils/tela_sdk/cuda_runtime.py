"""Match the first visible GPU and locate Windows CUDA runtime dependencies."""
from __future__ import annotations

import ctypes
import os
import shutil
import sys
from pathlib import Path

from .client import TelaError, log

VERSIONS = {"cu134": "13.4", "cu128": "12.8"}


def hardware() -> tuple[str, int]:
    try:
        import torch

        if not torch.cuda.is_available():
            return "", 0
        major, minor = torch.cuda.get_device_capability(0)
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800) if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        version = ctypes.c_int()
        if driver.cuDriverGetVersion(ctypes.byref(version)) != 0:
            raise RuntimeError("cuDriverGetVersion failed")
        return f"sm{major}{minor}", version.value
    except (ImportError, OSError, RuntimeError, AssertionError, AttributeError) as exc:
        log.warning("Tela GPU 检测失败 (%s)", exc)
        return "", 0


def runtime_files(cuda: str, previous: str = "") -> dict[str, Path]:
    version = VERSIONS[cuda]
    major = version.split(".")[0]
    toolkit = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit/CUDA"
    roots = [toolkit / f"v{version}"]
    for key in ("CUDA_PATH_V" + version.replace(".", "_"), "CUDA_PATH"):
        if os.environ.get(key):
            roots.append(Path(os.environ[key]))
    folders = [root / sub for root in roots for sub in ("bin/x64", "bin")]
    if previous:
        folders.append(Path(previous).parent)
    if "torch" in sys.modules and getattr(sys.modules["torch"], "__file__", None):
        folders.append(Path(sys.modules["torch"].__file__).parent / "lib")
    folders.append(Path(sys.prefix) / "Library/bin")
    found = {}
    for name in (f"cudart64_{major}.dll", f"cublasLt64_{major}.dll"):
        for folder in folders:
            if folder.is_absolute() and (folder / name).is_file():
                found[name] = folder / name
                break
    return found


def complete_runtime(binary: Path, cuda: str, previous: str) -> None:
    if binary.suffix.lower() != ".exe":
        return
    major = VERSIONS[cuda].split(".")[0]
    sources = runtime_files(cuda, previous)
    for name in (f"cudart64_{major}.dll", f"cublasLt64_{major}.dll"):
        target = binary.parent / name
        if target.is_file():
            continue
        if name not in sources:
            raise TelaError(f"Tela 缺少 {name}，请安装 CUDA Toolkit {VERSIONS[cuda]} 或选择上游完整包")
        shutil.copy2(sources[name], target)


def process_env(executable: Path) -> dict[str, str]:
    """Expose dependencies of manually extracted slim builds to Tela only."""
    env = os.environ.copy()
    env.pop("TELA_API_KEY", None)
    env.pop("EASY_MEDIA_TELA_GITHUB_TOKEN", None)
    info = executable.parent.parent / "BUILD_INFO.txt"
    if executable.suffix.lower() != ".exe" or not info.is_file():
        return env
    try:
        with info.open(encoding="utf-8-sig") as stream:
            fields = dict(line.split("=", 1) for line in stream.read(4096).splitlines() if "=" in line)
    except (OSError, UnicodeError) as exc:
        log.warning("Tela 无法读取 %s (%s)", info, exc)
        return env
    cuda = fields.get("CUDA")
    if cuda in VERSIONS:
        dirs = dict.fromkeys(str(path.parent) for name, path in runtime_files(cuda).items()
                             if not (executable.parent / name).is_file())
        if dirs:
            env["PATH"] = os.pathsep.join([*dirs, env.get("PATH", "")])
    return env
