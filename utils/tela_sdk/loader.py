"""Native ComfyUI loaders for the shared Tela v1 descriptor."""
from __future__ import annotations

import os
import re
import shutil
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from . import magi2
from .client import TelaError, log
from .shards import shard_map
from .profiles import edit_profile, normalize_vram_budget, profile, profiles, register_comfy_models_dir
from .request import asset, number

PROFILE = "easy-media"
AUTO = "auto"
VRAM_LIMIT_MIN = -1
VRAM_LIMIT_MAX = 256
COMPONENTS = {"diffusion_model": "diffusion_models", "text_encoder": "text_encoders",
              "video_vae": "vae", "audio_vae": "vae"}


# Tela H3 v0.5.26 resolves these basenames under --models in offline mode.
# The INT8 video decoder also contains the encoder if the FP16 file is absent.
_DEFAULT_WEIGHTS = {
    "text_encoder": tuple(f"qwen3vl_32b_minimax_h3_{suffix}.safetensors"
                          for suffix in ("nvfp4_awq", "nvfp4", "int4", "int8_convrot", "bf16")),
    "video_vae": ("minimax_h3_video_vae_int8_convrot.safetensors",),
    "audio_vae": ("minimax_h3_audio_vae_fp32.safetensors",),
}


def _has_default(key: str, root: Path) -> bool:
    directory = root / COMPONENTS[key]
    for filename in _DEFAULT_WEIGHTS[key]:
        if (directory / filename).is_file():
            return True
        # Tela searches one level deeper for VAEs only.
        if COMPONENTS[key] == "vae" and any(path.is_file() for path in directory.glob(f"*/{filename}")):
            return True
    return False


def _supports_fp4() -> bool:
    import torch

    try:
        return torch.cuda.is_available() and torch.cuda.get_device_capability(0) in ((12, 0), (12, 1))
    except (RuntimeError, AssertionError) as exc:
        log.warning("Tela 无法检测 NVFP4 支持 (%s)", exc)
        return False


def _default_diffusion(root: Path, names: list[str]) -> str | None:
    # Match Tela v0.5.26 find_default_checkpoint, including filename tie-breaking.
    nvfp4, int4, others = [], [], []
    for name in sorted(names):
        lower = name.lower()
        if Path(name).name != name or "minimax" not in lower or "h3" not in lower or not (root / "diffusion_models" / name).is_file():
            continue
        if "int8" in lower:
            return name
        if "nvfp4" in lower:
            nvfp4.append(name)
        elif "int4" in lower or "w4a4" in lower:
            int4.append(name)
        else:
            others.append(name)
    if nvfp4 and _supports_fp4():
        return nvfp4[0]
    return next(iter(int4 or others), None)


def component_options() -> dict[str, list[str]]:
    import folder_paths

    try:
        configured = profiles().get(PROFILE, {}).get("models_dir")
        root = Path(configured or folder_paths.models_dir)
    except (OSError, ValueError, TypeError) as exc:
        log.warning("Tela 无法检查默认权重 (%s)", exc)
        root = None
    names = model_names("diffusion_models", root)
    first = AUTO if root and _default_diffusion(root, names) else "Select…"
    options = {"diffusion_model": [first, *names]}
    vaes = model_names("vae", root)
    for key in _DEFAULT_WEIGHTS:
        available = root and (_has_default(key, root) or magi2.find_weight(root, key))
        if root and key == "video_vae" and not available:
            available = magi2.find_weight(root, "turbo_vae")
        choices = vaes if COMPONENTS[key] == "vae" else model_names(COMPONENTS[key], root)
        if root:
            choices = sorted(set(choices).union(magi2.extra_files(root, key)))
        options[key] = [AUTO if available else "Select…", *choices]
    return options


# Tela accepts native, diffusers and flattened H3 module names. Only mark
# weights model_only after checking every key, as FastUse does for v1.
_H3_MODULE = re.compile(
    r"^(?:(?:base_model|model|diffusion_model|transformer|unet)\.)*"
    r"(?:(?:lora_unet|lora_transformer|lycoris)_)?"
    r"(?:blocks|transformer_blocks|token_refiner|final_layer|video_patch_proj|audio_patch_proj|"
    r"condition_proj|norm_out|proj_out|audio_proj_out|proj_in|audio_proj_in|context_embedder)[._]"
)


def configure(
    executable: Path, version: str = "", *, only_if_missing: bool = False, install_dir: Path | None = None,
) -> None:
    with edit_profile(PROFILE, create=True) as entry:
        if only_if_missing and len(entry) > 1:
            return  # A concurrent manual configuration takes precedence.
        if len(entry) == 1:
            entry.update(mode="managed", endpoint="http://127.0.0.1:8766", residency="park")
        if entry.get("mode") != "managed":
            raise TelaError("easy-media 配置已被外部服务占用")
        entry.update(executable=str(executable), installed_version=version)
        if install_dir is not None:
            entry["install_dir"] = str(install_dir)
        else:
            entry.pop("install_dir", None)


@lru_cache(maxsize=1)
def _find_tela(search_path: str | None) -> str | None:
    return shutil.which("tela", path=search_path)


def discover_profile(*, refresh: bool = False) -> dict | None:
    existing = profiles().get(PROFILE)
    if existing is not None:
        return existing
    # Polling must not repeatedly scan PATH when Tela is absent.
    if refresh:
        _find_tela.cache_clear()
    executable = os.environ.get("EASY_MEDIA_TELA_EXECUTABLE") or _find_tela(os.environ.get("PATH"))
    if not executable:
        return None
    path = Path(executable)
    if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
        return None
    configure(path, only_if_missing=True)
    return profile(PROFILE)


def service_profile() -> dict | None:
    import folder_paths

    register_comfy_models_dir(folder_paths.models_dir)
    p = discover_profile(refresh=True)
    if p is None:
        return None
    if p["mode"] != "managed":
        raise TelaError("easy-media 需要本机托管配置")
    return p if Path(p.get("executable") or "").is_file() else None


def local_profile() -> dict:
    p = service_profile()
    if p is None:
        raise TelaError("请先在 Tela 节点配置有效的可执行文件路径或下载引擎")
    return p


_SHARDED_FOLDERS = {"diffusion_models", "text_encoders"}
_SHARD = re.compile(r"-\d+-of-\d+\.safetensors$", re.I)


def _single_files(folder: str) -> list[str]:
    import folder_paths

    return [name for name in folder_paths.get_filename_list(folder)
            if name.lower().endswith(".safetensors")
            and (folder != "loras" or Path(name).name == name)
            and (folder not in _SHARDED_FOLDERS or not _SHARD.search(name))]


def model_names(folder: str, root: Path | None = None) -> list[str]:
    import folder_paths

    if folder == "loras":
        return _single_files(folder)
    files = []
    directories = set()
    shards = set()
    for base in magi2.roots(root or Path(folder_paths.models_dir), folder):
        indexes = set()
        for directory, _, filenames in os.walk(base):
            for filename in filenames:
                if filename.lower().endswith(".safetensors") and not _SHARD.search(filename):
                    files.append(str((Path(directory) / filename).relative_to(base)))
                elif folder in _SHARDED_FOLDERS and filename.lower().endswith(".safetensors.index.json"):
                    indexes.add(Path(directory))
        for path in indexes:
            if path == base or path.name in (AUTO, "Select…"):
                continue
            try:
                asset(path.name)
            except ValueError:
                continue
            weights = shard_map(path)
            if weights:
                relative = path.relative_to(base)
                directories.add(str(relative))
                shards.update(str(relative / name) for name in set(weights.values()))
    if folder == "vae":
        files = [name for name in files if not re.search(r"turbo[-_ ]?vae", name, re.I)]
    if folder in ("diffusion_models", "vae"):
        files = [name for name in files if Path(name).name.lower() != "audio_latent_stats.safetensors"]
    return sorted(directories | (set(files) - shards))


def resolve_components(p: dict, components: dict) -> dict:
    if not isinstance(components, dict):
        raise TelaError("Tela 本机模型配置无效")
    if components.get("diffusion_model") != AUTO:
        return components
    name = _default_diffusion(Path(p["models_dir"]), _single_files("diffusion_models"))
    if not name:
        raise ValueError("Tela 未找到 diffusion_model 默认权重，请手动选择文件")
    return dict(components, diffusion_model=name)


def _selected_path(root: Path, key: str, name: str) -> Path:
    folder = COMPONENTS[key]
    if not name or Path(name).anchor or ".." in Path(name).parts or name in (AUTO, "Select…") or ":" in name:
        raise ValueError(f"Tela 请重新选择 {key}")
    if key == "diffusion_model":
        asset(Path(name).name)
    if name.lower().endswith((".pyt", ".pth", ".gguf")):
        path = magi2.extra_files(root, key).get(name)
        if path:
            return path
    bases = magi2.weight_roots(root, key) if key == "audio_vae" else magi2.roots(root, folder)
    for base in bases:
        path = base / name
        if folder in _SHARDED_FOLDERS and path.is_dir():
            if not shard_map(path):
                raise ValueError(f"Tela {key} 分片索引无效或分片缺失，请重新选择")
            return path
        if (name.lower().endswith(".safetensors") and path.is_file()
                and not (folder in _SHARDED_FOLDERS and _SHARD.search(name))):
            return path
    raise ValueError(f"Tela 请重新选择 {key}")


def bind_components(p: dict, components: dict) -> dict:
    if p["id"] != PROFILE or p["mode"] != "managed" or not isinstance(components, dict):
        raise TelaError("Tela 本机模型配置无效")
    paths = {}
    root = Path(p["models_dir"])
    magi = False
    for key in COMPONENTS:
        name = components.get(key)
        if not isinstance(name, str):
            raise ValueError(f"Tela 请重新选择 {key}")
        if key != "diffusion_model" and name == AUTO:
            if magi and key != "video_vae":
                paths[key] = magi2.require_weight(root, key, paths)
            elif not magi and not _has_default(key, root):
                raise ValueError(f"Tela 未找到 {key} 默认权重，请手动选择文件")
            continue
        path = _selected_path(root, key, name)
        if key == "diffusion_model":
            magi = magi2.is_magi2(name) or magi2.has_signature(path, shard_map(path) if path.is_dir() else None)
        elif magi and key == "video_vae" and magi2.is_video_decoder(path):
            paths["turbo_vae"] = str(path)
            continue
        elif not magi and path.suffix.lower() in (".pyt", ".pth", ".gguf"):
            raise ValueError(f"Tela {key} 仅 MAGI-2 支持此格式")
        paths[key] = str(path)
    if magi:
        for key in ("turbo_vae", "tokenizer", "audio_latent_stats"):
            if key not in paths:
                paths[key] = magi2.require_weight(root, key, paths)
        # Text-only generation needs only TurboVAED. Wan encodes visual inputs.
        encoder = Path(paths["video_vae"]) if "video_vae" in paths else magi2.find_weight(root, "video_vae")
        if encoder:
            paths["video_vae"] = magi2.convert_vae(encoder)
        paths["audio_vae"] = magi2.convert_vae(Path(paths["audio_vae"]))
    return dict(p, component_paths=paths)


def describe(
    components: dict, spark: str, spectral: str, vram_limit: int = -1, *, service_only: bool
) -> tuple[dict, dict | None]:
    if type(vram_limit) is not int or not VRAM_LIMIT_MIN <= vram_limit <= VRAM_LIMIT_MAX:
        raise ValueError(f"Tela vram_limit 必须为 {VRAM_LIMIT_MIN} 到 {VRAM_LIMIT_MAX} 之间的整数")
    vram_budget = "auto" if vram_limit == -1 else "0" if vram_limit == 0 else f"{vram_limit}gb"
    if spark not in ("off", "on") or spectral not in ("off", "on", "speed"):
        raise ValueError("Tela Spark 或 Spectral 模式无效")
    p = service_profile() if service_only else local_profile()
    if p is None:
        return dict(type="FAST_TELA_CONFIG", version=1, enabled=False), None
    # FastUse chooses the checkpoint. Its v1 descriptor only forwards Spectral,
    # so the render node also receives the service settings via a direct link.
    config = dict(type="FAST_TELA_CONFIG", version=1, enabled=True, mode=p["mode"], profile=p["id"],
                  model_override="", two_stage_policy="tela_shared", spectral=spectral,
                  vram_budget=vram_budget,
                  components={k: v for k, v in components.items() if k != "diffusion_model"})
    if spark == "on":
        config["attention"] = dict(method="spark-attn", keep_percent=20.0, start_percent=0.2, end_percent=1.0)
    if service_only:
        return config, None
    components = resolve_components(p, components)
    bound = bind_components(p, components)
    engine = dict(kind="tela", version=1, profile=PROFILE, model_id=Path(components["diffusion_model"]).name,
                  components=components, two_stage_policy="tela_shared", spectral=spectral,
                  vram_budget=vram_budget, loras=[], warnings=[])
    if "turbo_vae" in bound.get("component_paths", {}):
        engine["family"] = "magi"
    if "attention" in config:
        engine["attention"] = config["attention"].copy()
    return config, {"engine": engine}


def apply_service_config(engine: dict, config: dict) -> dict:
    if engine["profile"] != PROFILE or config.get("profile") != PROFILE:
        raise TelaError("Tela 服务配置与 H3 模型加载器不匹配")
    result = dict(engine, components=dict(config["components"], diffusion_model=engine["model_id"]))
    if "vram_budget" in config:
        result["vram_budget"] = normalize_vram_budget(config["vram_budget"])
    if "attention" in config:
        result.setdefault("attention", config["attention"])
    return result


def _keys(path: Path) -> list[str]:
    from safetensors import SafetensorError, safe_open

    if path.is_dir():
        weights = shard_map(path)
        if not weights:
            raise ValueError(f"Tela {path.name} 分片索引无效或分片缺失")
        return list(weights)
    try:
        with safe_open(str(path), framework="pt", device="cpu") as weights:
            return weights.keys()
    except (OSError, SafetensorError) as exc:
        raise ValueError(f"Tela 无法读取权重 {path.name}") from exc


def _register_lora(p: dict, model: str, name: str, *, magi: bool = False) -> dict:
    import folder_paths

    root = Path(p.get("models_dir") or folder_paths.models_dir)
    path = root / "loras" / asset(name)
    if not name.lower().endswith(".safetensors") or not path.is_file():
        raise ValueError("Tela LoRA 须位于 models/loras 根目录")
    keys = _keys(path)
    if magi:
        pattern = re.compile(r"^(?:block\.)?layers\.\d+\..+\.(?:lora_(?:A|B|up|down)(?:\.weight)?|alpha)$")
        if not keys or not all(pattern.fullmatch(key) for key in keys):
            raise ValueError("Tela 请使用 MAGI-2 模型 LoRA。")
    elif not keys or not all(_H3_MODULE.match(key) for key in keys):
        raise ValueError("Tela 仅支持 H3 模型 LoRA，检测到文本编码器或无法识别的权重")
    checkpoint = root / "diffusion_models" / asset(model)
    quantized = magi or re.search(r"int4|w4a[48]|fp4|4bit", model, re.I) or any(
        k.endswith((".attn.qkv_proj.q_weight", ".attn.qkv_proj.weight_scale_2"))
        for k in _keys(checkpoint)
    )
    mapping = dict(name=name, mode="branch" if quantized else "fold", model_only=True, auto=True)
    with edit_profile(p["id"]) as target:
        if target.get("mode") != "managed":
            raise ValueError("Tela 配置已变更")
        target.setdefault("loras", {}).setdefault(model, {})[name] = mapping
    return mapping


def with_lora(loader: dict, name: str, strength: float) -> dict:
    from ..h3_tela import tela_engine

    result = deepcopy(loader)
    engine = tela_engine(result)
    if strength == 0:
        return result
    if not number(strength):
        raise ValueError("Tela LoRA 强度无效")
    p = profile(engine["profile"])
    model = engine["model_id"]
    entry = p.get("loras", {}).get(model, {}).get(name)
    if p["mode"] == "managed" and (not entry or entry.get("auto") is True):
        entry = _register_lora(p, model, name, magi=engine.get("family") == "magi")
    if not entry or entry.get("model_only") is not True or entry.get("mode") not in ("branch", "fold"):
        raise ValueError(f"Tela 请先登记 {name} 的模型 LoRA 映射")
    remote = asset(entry["name"])
    if any(item["name"] == remote for item in engine["loras"]):
        raise ValueError(f"Tela LoRA 重复加载 {remote}")
    engine["loras"].append(dict(name=remote, strength=strength, mode=entry["mode"]))
    return result
