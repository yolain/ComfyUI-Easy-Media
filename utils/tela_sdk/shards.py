"""Resolve and validate Tela safetensors indexes."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .client import log


def shard_map(directory: Path) -> dict[str, str] | None:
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
