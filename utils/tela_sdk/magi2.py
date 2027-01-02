"""MAGI-2 companion weights and local EAR VAE conversion for Tela."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import tempfile
from pathlib import Path

from .client import TelaError, log
from .shards import shard_map

_DEFAULTS = {
    "text_encoder": ("text_encoders/qwen3.5_27b_w4a8_int.safetensors",),
    "video_vae": ("vae/wan2.2_vae.safetensors",),
    "audio_vae": tuple(f"vae/{stem}.{ext}" for ext in ("safetensors", "pyt")
                       for stem in ("ear_vae", "ear_vae_44k")),
    "turbo_vae": ("vae/turbo_vae/model.safetensors", "vae/turbo-vaed/model.safetensors",
                  "vae/turbovaed.safetensors", "vae/turbo_vae.safetensors",
                  "vae/magi2_video_vae.safetensors"),
    "audio_latent_stats": ("vae/audio_latent_stats.safetensors",),
    "tokenizer": ("tokenizer/qwen3.5_27b/tokenizer.json", "tokenizer/qwen3.5-27b/tokenizer.json"),
}


_SIGNATURE = {"block.layers.0.mhc_attn.proj.weight", "block.layers.0.attention.sinks",
              "pre_adapter.video_embedder.weight", "post_adapter.final_linear_audio.weight"}
_QWEN = re.compile(r"qwen[-_ ]?3[._]?5[-_ ]?27b", re.I)


def is_magi2(name: str) -> bool:
    return bool(re.search(r"magi[-_. ]?2(?!\d)|(?:^|[/\\])(?:qtip_|entropack_|w4a8_sharded)", name, re.I))


def has_signature(path: Path, index: dict | None) -> bool:
    if index is not None:
        return _SIGNATURE <= index.keys()
    try:
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= 100_000_000:
                return False
            header = json.loads(stream.read(size))
            return isinstance(header, dict) and _SIGNATURE <= header.keys()
    except (OSError, ValueError) as exc:
        log.debug("Tela 无法检测模型类型 %s (%s)", path, exc)
        return False


def roots(root: Path, folder: str) -> list[Path]:
    import folder_paths

    paths = []
    if hasattr(folder_paths, "get_folder_paths"):
        try:
            paths.extend(Path(p) for p in folder_paths.get_folder_paths(folder))
        except KeyError:
            # These optional folders may be unregistered.
            if folder not in ("tokenizer", "audio_vae"):
                raise
    paths.append(root / folder)
    if folder == "tokenizer":
        paths.extend(p.parent / "tokenizer" for p in roots(root, "text_encoders"))
    return list(dict.fromkeys(paths))


def weight_roots(root: Path, key: str) -> list[Path]:
    folders = roots(root, "text_encoders" if key == "text_encoder" else "vae")
    if key == "audio_latent_stats":
        folders += roots(root, "diffusion_models")
    if key in ("audio_vae", "audio_latent_stats"):
        folders += roots(root, "audio_vae")
    return list(dict.fromkeys(folders))


def extra_files(root: Path, key: str) -> dict[str, Path]:
    suffix = {"audio_vae": ".pyt", "video_vae": ".pth", "text_encoder": ".gguf"}.get(key)
    files = {}
    if suffix:
        for base in weight_roots(root, key):
            for path in base.rglob("*" + suffix):
                if path.is_file() and (key != "text_encoder" or _QWEN.search(path.name)):
                    files.setdefault(str(path.relative_to(base)), path)
    if key == "audio_vae":
        for base in roots(root, "audio_vae"):
            for path in base.rglob("*.safetensors"):
                if path.is_file() and re.sub(r"[-_. ]", "", path.stem.lower()) != "audiolatentstats":
                    files.setdefault(str(path.relative_to(base)), path)
    return files


def is_video_decoder(path: Path) -> bool:
    return re.fullmatch(r"magi[-_. ]?2[-_. ]?video[-_. ]?vae\.safetensors", path.name, re.I) is not None


def find_weight(root: Path, key: str, paths: dict[str, str] | None = None) -> Path | None:
    paths = paths or {}
    if key == "tokenizer":
        if paths.get("text_encoder"):
            encoder = Path(paths["text_encoder"])
            directory = encoder if encoder.is_dir() else encoder.parent
            if (directory / "tokenizer.json").is_file():
                return directory / "tokenizer.json"
            for child in (encoder.stem, "Qwen3.5-27B", "qwen3.5_27b"):
                candidate = directory / child / "tokenizer.json"
                if candidate.is_file():
                    return candidate
        for base in roots(root, "tokenizer") + roots(root, "text_encoders"):
            for path in sorted(base.rglob("tokenizer.json")):
                if path.is_file() and (path.parent.name.casefold() == "qwen35_tokenizer" or _QWEN.search(str(path))):
                    return path
        return None

    if key == "audio_latent_stats" and paths.get("diffusion_model"):
        model = Path(paths["diffusion_model"])
        for base in (model, model.parent):
            stats = base / "audio_latent_stats.safetensors"
            if stats.is_file():
                return stats

    for base in weight_roots(root, key):
        for default in _DEFAULTS[key]:
            path = base / default.split("/", 1)[1]
            if path.is_file():
                return path
        matches = []
        for path in base.rglob("*"):
            stem = re.sub(r"[-_. ]", "", path.stem.lower())
            suffix = path.suffix.lower()
            if key == "text_encoder":
                if _QWEN.search(path.name) and path.is_dir() and shard_map(path):
                    matches.append(path)
                    continue
                match = (_QWEN.search(path.name) and suffix in (".safetensors", ".gguf")
                         and not re.search(r"-\d+-of-\d+", path.name))
            elif key == "video_vae":
                match = "wan22" in stem and "vae" in stem and suffix in (".safetensors", ".pth")
            elif key == "audio_vae":
                match = "earvae" in stem and suffix in (".safetensors", ".pyt")
            elif key == "turbo_vae":
                match = suffix == ".safetensors" and (is_video_decoder(path) or "turbovae" in stem or (
                    stem == "model" and re.search(r"turbo[-_ ]?vae", path.parent.name, re.I)))
            else:
                match = stem == "audiolatentstats" and suffix == ".safetensors"
            if match and path.is_file():
                matches.append(path)
        if matches:
            return min(matches, key=lambda p: (p.suffix != ".safetensors", len(p.parts), str(p)))
    return None


def require_weight(root: Path, key: str, paths: dict[str, str]) -> str:
    path = find_weight(root, key, paths)
    if path is None:
        raise ValueError(f"Tela MAGI-2 缺少 {key}，请检查模型目录，例如 {root / _DEFAULTS[key][0]}")
    return str(path)


def convert_vae(path: Path) -> str:
    """Tela rejects PyTorch archives. Keep the shared source read-only."""
    if path.suffix.lower() not in (".pyt", ".pth"):
        return str(path)
    import torch
    from packaging.version import Version
    from safetensors.torch import save_file
    from .service import _temp_root

    if Version(torch.__version__.split("+")[0]) < Version("2.6"):
        raise TelaError("请使用 PyTorch 2.6+ 安全转换 PyTorch 权重，或选择 VAE safetensors")
    info = path.stat()
    identity = f"{path.resolve()}:{info.st_size}:{info.st_mtime_ns}"
    cache = _temp_root() / "easy_media" / "tela"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"vae-{hashlib.sha256(identity.encode()).hexdigest()}.safetensors"
    if target.is_file():
        return str(target)
    try:
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(weights, dict):
            weights = weights.get("state_dict", weights)
        if not isinstance(weights, dict) or not weights or not all(torch.is_tensor(t) for t in weights.values()):
            raise ValueError("无效的 VAE 权重")
        # EAR uses aliases for activation parameters. Retain all names without
        # duplicating the much larger independent Wan weights in memory.
        seen = set()
        tensors = {}
        for name, tensor in weights.items():
            storage = tensor.untyped_storage().data_ptr()
            tensors[name] = tensor.clone(memory_format=torch.contiguous_format) if storage in seen else tensor.contiguous()
            seen.add(storage)
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            temp = Path(directory) / target.name
            save_file(tensors, str(temp))
            os.replace(temp, target)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as exc:
        raise TelaError(f"Tela 无法转换 {path.name}：{exc}") from exc
    return str(target)
