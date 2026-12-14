"""Shared Ref2VA options for H3 project expansion and standalone encoding."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from comfy_api.latest import io

from .h3_codecopsd import codec_reader

REFERENCE_BRIDGE_NODE_ID = "easy MiniMaxH3ReferenceToVideoBridge"
CODEC_NODE_ID = "easy codecOPSDRef2VAEncode"


def ref2va_input() -> io.DynamicCombo.Input:
    return io.DynamicCombo.Input(
        "ref2va_mode", optional=True,
        options=[
            io.DynamicCombo.Option("auto", []),
            io.DynamicCombo.Option("native", []),
            io.DynamicCombo.Option("custom", [
                io.Boolean.Input("enable_codecopsd", default=True, tooltip="Requires codecopsd-codec and FFmpeg with libx264."),
                io.Boolean.Input("vlm_bf16", default=True, tooltip="Run Qwen3-VL in BF16 on supported devices."),
                io.Boolean.Input("disable_ref_cache", default=False, tooltip="Re-encode references on each run for timing comparisons."),
            ]),
        ],
        tooltip=(
            "Auto uses CodecOPSD only for segments with reference video when codecopsd-codec is available. "
            "Native always uses standard H3. Custom lets you choose reference encoding options."
        ),
    )


def _single(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


@dataclass(frozen=True)
class Ref2VAOptions:
    mode: str = "auto"
    enable_codecopsd: bool = False
    vlm_bf16: bool = False
    disable_ref_cache: bool = False

    @classmethod
    def parse(cls, value: Any) -> Ref2VAOptions:
        # DynamicCombo children are individually wrapped for is_input_list nodes.
        config = _single(value)
        if config is None:
            return cls()
        if isinstance(config, str):
            config = {"ref2va_mode": config}
        if not isinstance(config, dict):
            raise TypeError("ref2va_mode must be a DynamicCombo configuration")
        mode = _single(config.get("ref2va_mode", "auto"))
        if mode in ("auto", "native"):
            return cls(mode)
        if mode != "custom":
            raise ValueError("ref2va_mode must be auto, native or custom")

        def flag(name: str, default: bool) -> bool:
            result = _single(config.get(name, default))
            if not isinstance(result, bool):
                raise TypeError(f"{name} must be a boolean")
            return result

        return cls(mode, flag("enable_codecopsd", True), flag("vlm_bf16", True), flag("disable_ref_cache", False))

    def encoder_for(self, *, has_video: bool) -> str:
        enabled = self.enable_codecopsd
        if self.mode == "auto":
            enabled = has_video and codec_reader() is not None
        return CODEC_NODE_ID if enabled else REFERENCE_BRIDGE_NODE_ID

    @property
    def signature(self) -> str:
        # All segments share a cache pool. Identify the policy before media is loaded.
        encoder = self.encoder_for(has_video=True)
        if self.mode == "auto" and encoder == CODEC_NODE_ID:
            return encoder + "/video-only"
        return encoder + ("/bf16" if self.vlm_bf16 else "")

    def graph_inputs(self) -> dict[str, str | bool]:
        if self.mode != "custom":
            return {"ref2va_mode": self.mode}
        return {
            "ref2va_mode": self.mode,
            "ref2va_mode.enable_codecopsd": self.enable_codecopsd,
            "ref2va_mode.vlm_bf16": self.vlm_bf16,
            "ref2va_mode.disable_ref_cache": self.disable_ref_cache,
        }
