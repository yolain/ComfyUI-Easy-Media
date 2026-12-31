"""Native ComfyUI loaders for the shared Tela v1 descriptor."""
from __future__ import annotations

import json
import os
import re
import shutil
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from .client import TelaError, log
from .profiles import edit_profile, profile, profiles, register_comfy_models_dir
from .request import asset, number

PROFILE = "easy-media"
AUTO = "auto"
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
        if "minimax" not in lower or "h3" not in lower or not (root / "diffusion_models" / name).is_file():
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
    for key in _DEFAULT_WEIGHTS:
        first = AUTO if root and _has_default(key, root) else "Select…"
        options[key] = [first, *model_names(COMPONENTS[key], root)]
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


def _shard_map(directory: Path) -> dict[str, str] | None:
    # Match Tela's index priority. Never treat an arbitrary folder of weights as a model.
    try:
        indexes = {p.name: p for p in directory.iterdir()
                   if p.name.lower().endswith(".safetensors.index.json") and p.is_file()}
        index = (indexes.get("diffusion_pytorch_model.safetensors.index.json")
                 or indexes.get("model.safetensors.index.json"))
        if index is None:
            if len(indexes) != 1:
                return None
            index = next(iter(indexes.values()))
        data = json.loads(index.read_text(encoding="utf-8"))
        weights = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weights, dict) or not weights:
            return None
        if not all(isinstance(name, str) and name.endswith(".safetensors") for name in weights.values()):
            return None
        for name in set(weights.values()):
            if (re.search(r"[:\\\x00]", name) or Path(name).is_absolute() or ".." in Path(name).parts
                    or not (directory / name).is_file()):
                return None
        return weights
    except (OSError, ValueError, RecursionError) as exc:
        log.warning("Tela 无法读取分片索引 %s (%s)", directory, exc)
        return None


def _single_files(folder: str) -> list[str]:
    import folder_paths

    return [name for name in folder_paths.get_filename_list(folder)
            if name.lower().endswith(".safetensors")
            and (folder not in ("diffusion_models", "loras") or Path(name).name == name)
            and (folder not in _SHARDED_FOLDERS or not _SHARD.search(name))]


def model_names(folder: str, root: Path | None = None) -> list[str]:
    import folder_paths

    files = _single_files(folder)
    if folder not in _SHARDED_FOLDERS:
        return files
    base = (root or Path(folder_paths.models_dir)) / folder
    directories = set()
    shards = set()
    for path in base.glob("*"):
        if not path.is_dir() or path.name in (AUTO, "Select…"):
            continue
        try:
            asset(path.name)
        except ValueError:
            continue  # Tela's HTTP API only accepts bare model IDs.
        weights = _shard_map(path)
        if weights:
            directories.add(path.name)
            shards.update(str(Path(path.name) / name) for name in set(weights.values()))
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


def bind_components(p: dict, components: dict) -> dict:
    import folder_paths

    if p["id"] != PROFILE or p["mode"] != "managed" or not isinstance(components, dict):
        raise TelaError("Tela 本机模型配置无效")
    paths = {}
    for key, folder in COMPONENTS.items():
        name = components.get(key)
        if key != "diffusion_model" and name == AUTO:
            if not _has_default(key, Path(p["models_dir"])):
                raise ValueError(f"Tela 未找到 {key} 默认权重，请手动选择文件")
            continue
        if isinstance(name, str) and folder in _SHARDED_FOLDERS and Path(name).name == name and name:
            directory = Path(p["models_dir"]) / folder / name
            if directory.is_dir():
                asset(name)
                if name in (AUTO, "Select…") or not _shard_map(directory):
                    raise ValueError(f"Tela {key} 分片索引无效或分片缺失，请重新选择")
                paths[key] = str(directory)
                continue
        if not isinstance(name, str) or name not in _single_files(folder):
            raise ValueError(f"Tela 请重新选择 {key}")
        path = Path(folder_paths.get_full_path_or_raise(folder, name)).resolve()
        if key == "diffusion_model":
            if path != (Path(p["models_dir"]) / folder / asset(name)).resolve():
                raise ValueError("Tela 底模须位于 models/diffusion_models 根目录")
        paths[key] = str(path)
    return dict(p, component_paths=paths)


def describe(components: dict, spark: str, spectral: str, *, service_only: bool) -> tuple[dict, dict | None]:
    if spark not in ("off", "on") or spectral not in ("off", "on", "speed"):
        raise ValueError("Tela Spark 或 Spectral 模式无效")
    p = service_profile() if service_only else local_profile()
    if p is None:
        return dict(type="FAST_TELA_CONFIG", version=1, enabled=False), None
    # FastUse chooses the checkpoint. Its v1 descriptor only forwards Spectral,
    # so the render node also receives the service settings via a direct link.
    config = dict(type="FAST_TELA_CONFIG", version=1, enabled=True, mode=p["mode"], profile=p["id"],
                  model_override="", two_stage_policy="tela_shared", spectral=spectral,
                  components={k: v for k, v in components.items() if k != "diffusion_model"})
    if spark == "on":
        config["attention"] = dict(method="spark-attn", keep_percent=20.0, start_percent=0.2, end_percent=1.0)
    if service_only:
        return config, None
    components = resolve_components(p, components)
    bind_components(p, components)
    engine = dict(kind="tela", version=1, profile=PROFILE, model_id=components["diffusion_model"],
                  components=components, two_stage_policy="tela_shared", spectral=spectral, loras=[], warnings=[])
    if "attention" in config:
        engine["attention"] = config["attention"].copy()
    return config, {"engine": engine}


def apply_service_config(engine: dict, config: dict) -> dict:
    if engine["profile"] != PROFILE or config.get("profile") != PROFILE:
        raise TelaError("Tela 服务配置与 H3 模型加载器不匹配")
    result = dict(engine, components=dict(config["components"], diffusion_model=engine["model_id"]))
    if "attention" in config:
        result.setdefault("attention", config["attention"])
    return result


def _keys(path: Path) -> list[str]:
    from safetensors import SafetensorError, safe_open

    if path.is_dir():
        weights = _shard_map(path)
        if not weights:
            raise ValueError(f"Tela {path.name} 分片索引无效或分片缺失")
        return list(weights)
    try:
        with safe_open(str(path), framework="pt", device="cpu") as weights:
            return weights.keys()
    except (OSError, SafetensorError) as exc:
        raise ValueError(f"Tela 无法读取权重 {path.name}") from exc


def _register_lora(p: dict, model: str, name: str) -> dict:
    import folder_paths

    root = Path(p.get("models_dir") or folder_paths.models_dir)
    path = root / "loras" / asset(name)
    if not name.lower().endswith(".safetensors") or not path.is_file():
        raise ValueError("Tela LoRA 须位于 models/loras 根目录")
    keys = _keys(path)
    if not keys or not all(_H3_MODULE.match(key) for key in keys):
        raise ValueError("Tela 仅支持 H3 模型 LoRA，检测到文本编码器或无法识别的权重")
    checkpoint = root / "diffusion_models" / asset(model)
    quantized = re.search(r"int4|w4a[48]|fp4|4bit", model, re.I) or any(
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
        entry = _register_lora(p, model, name)
    if not entry or entry.get("model_only") is not True or entry.get("mode") not in ("branch", "fold"):
        raise ValueError(f"Tela 请先登记 {name} 的模型 LoRA 映射")
    remote = asset(entry["name"])
    if any(item["name"] == remote for item in engine["loras"]):
        raise ValueError(f"Tela LoRA 重复加载 {remote}")
    engine["loras"].append(dict(name=remote, strength=strength, mode=entry["mode"]))
    return result
