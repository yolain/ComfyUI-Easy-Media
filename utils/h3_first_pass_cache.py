"""One temporary disk checkpoint for retuning the latest Dual sample."""
from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file


LOGGER = logging.getLogger(__name__)


def h3_first_pass_cache_key(execution: Any, node_id: str | None) -> str | None:
    """Use the scheduler's full upstream signature, including linked inputs."""
    if execution is None or node_id is None:
        return None
    try:
        from comfy_execution.cache_provider import _contains_self_unequal, _serialize_cache_key

        cache = execution.output_cache
        if hasattr(cache, "_get_cache_for"):
            cache = cache._get_cache_for(node_id)
        keys = getattr(cache, "cache_key_set", None)
        key = keys.get_data_key(node_id) if keys is not None else None
        if key is not None and not _contains_self_unequal(key):
            return _serialize_cache_key(key)
    except (AttributeError, ImportError) as error:
        LOGGER.debug("H3 first-pass disk cache signatures unavailable: %s", error)
    return None


def _checkpoint_path() -> Path:
    import folder_paths

    return Path(folder_paths.get_temp_directory()) / "easy_media" / "h3-dual-first-pass.safetensors"


def save_h3_first_pass(key: str, latent: dict[str, Any]) -> None:
    path = _checkpoint_path()
    tensors = {}
    scalars = {}
    nested = {}
    temporary = None
    try:
        for name, value in latent.items():
            if getattr(value, "is_nested", False):
                parts = tuple(value.unbind())
                nested[name] = len(parts)
                tensors.update({f"{name}.{i}": part for i, part in enumerate(parts)})
            elif isinstance(value, torch.Tensor):
                tensors[name] = value
            else:
                scalars[name] = value
        metadata = {
            "key": key,
            "nested": json.dumps(nested),
            "scalars": json.dumps(scalars, allow_nan=False),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", delete=False) as file:
            temporary = Path(file.name)
        save_file({name: value.detach().cpu().contiguous() for name, value in tensors.items()}, temporary, metadata)
        temporary.replace(path)
    except (OSError, RuntimeError, TypeError, ValueError, SafetensorError) as error:
        LOGGER.warning("Unable to store H3 first-pass checkpoint: %s", error)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                LOGGER.exception("Unable to remove temporary H3 first-pass file %s", temporary)


def load_h3_first_pass(key: str) -> dict[str, Any] | None:
    from comfy.nested_tensor import NestedTensor

    try:
        with safe_open(_checkpoint_path(), framework="pt", device="cpu") as file:
            metadata = file.metadata() or {}
            if metadata.get("key") != key:
                return None
            latent = json.loads(metadata["scalars"])
            tensors = {name: file.get_tensor(name) for name in file.keys()}
            for name, size in json.loads(metadata["nested"]).items():
                latent[name] = NestedTensor(tuple(tensors.pop(f"{name}.{i}") for i in range(size)))
            return {**latent, **tensors}
    except FileNotFoundError:
        return None
    except (OSError, RuntimeError, TypeError, KeyError, ValueError, SafetensorError) as error:
        LOGGER.warning("Unable to load H3 first-pass checkpoint: %s", error)
        return None
