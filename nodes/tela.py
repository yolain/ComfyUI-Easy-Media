from __future__ import annotations

from typing import Any

from comfy_api.latest import io

from ..utils.tela_sdk.loader import (
    AUTO, VRAM_LIMIT_MAX, VRAM_LIMIT_MIN, component_options, describe, model_names, with_lora,
)

_CONFIG = io.Custom(io_type="FAST_TELA_CONFIG")
_LOADER = io.Custom(io_type="FAST_MODEL_LOADER")


class EasyTelaLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        options = component_options()
        return io.Schema(
            node_id="easy telaLoader", display_name="Tela Loader", category="EasyUse/Loaders",
            description=(
                "Connect model_loader to MultiTrack Project, or Tela service config to FastUse H3’s "
                "开始加载 input. FastUse selects the diffusion model in the latter case. "
                "Stop the engine before switching weights."
            ),
            inputs=[
                io.Custom(io_type="EASY_TELA_ENGINE").Input("engine"),
                io.Combo.Input("diffusion_model", options=options["diffusion_model"]),
                io.Combo.Input("text_encoder", options=options["text_encoder"]),
                io.Combo.Input("video_vae", options=options["video_vae"]),
                io.Combo.Input("audio_vae", options=options["audio_vae"]),
                io.Combo.Input("spark", options=["off", "on"], default="off"),
                io.Combo.Input("spectral", options=["off", "on", "speed"]),
                io.Int.Input(
                    "vram_limit", default=-1, min=VRAM_LIMIT_MIN, max=VRAM_LIMIT_MAX, step=1,
                    tooltip=(
                        "Tela --vram-budget in GiB: -1 = auto, 0 = no resident weights, 1..256 = limit. "
                        "Restart the engine after changing it."
                    ),
                ),
            ],
            outputs=[
                _CONFIG.Output(
                    "tela_config", display_name="Tela service config",
                    tooltip="Connect to FastUse H3’s 开始加载 input. H3 selects the checkpoint and MultiTrack Project starts Tela.",
                ),
                _LOADER.Output("model_loader"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs: Any) -> float:
        # Output usage and the managed profile may change between queues.
        return float("nan")

    @classmethod
    def execute(cls, diffusion_model: str, text_encoder: str = AUTO, video_vae: str = AUTO,
                audio_vae: str = AUTO, spark: str = "off", spectral: str = "off",
                vram_limit: int = -1, engine: str = "") -> io.NodeOutput:
        components = dict(diffusion_model=diffusion_model, text_encoder=text_encoder,
                          video_vae=video_vae, audio_vae=audio_vae)
        hidden = getattr(cls, "hidden", None)
        prompt = getattr(hidden, "prompt", None) or {}
        uid = str(getattr(hidden, "unique_id", ""))
        used = {
            value[1]
            for node in prompt.values()
            for value in node.get("inputs", {}).values()
            if isinstance(value, (list, tuple)) and len(value) == 2
            and isinstance(value[1], int) and str(value[0]) == uid
        }
        return io.NodeOutput(*describe(components, spark, spectral, vram_limit, service_only=used == {0}))


class EasyTelaLoraLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy telaLoraLoader", display_name="Tela LoRA Loader", category="EasyUse/Loaders",
            description="Append a model-only LoRA to a Tela loader. Chain multiple nodes to combine LoRAs.",
            inputs=[
                _LOADER.Input("model_loader"),
                io.Combo.Input("lora_name", options=model_names("loras") or ["None"]),
                io.Float.Input("strength", default=1.0, min=-20.0, max=20.0, step=0.01),
            ],
            outputs=[_LOADER.Output("model_loader")],
        )

    @classmethod
    def execute(cls, model_loader: dict, lora_name: str, strength: float = 1.0) -> io.NodeOutput:
        return io.NodeOutput(with_lora(model_loader, lora_name, strength))
