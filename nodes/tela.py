from __future__ import annotations

from comfy_api.latest import io

from ..utils.tela_sdk.loader import AUTO, component_options, describe, model_names, with_lora

_LOADER = io.Custom(io_type="FAST_MODEL_LOADER")


class EasyTelaLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        options = component_options()
        return io.Schema(
            node_id="easy telaLoader", display_name="Tela Loader", category="EasyUse/Loaders",
            description="Manage a local Tela engine and select MiniMax H3 weights for MultiTrack Project. Stop and restart after changing weights.",
            inputs=[
                io.Custom(io_type="EASY_TELA_ENGINE").Input("engine"),
                io.Combo.Input("diffusion_model", options=model_names("diffusion_models") or ["None"]),
                io.Combo.Input("text_encoder", options=options["text_encoder"]),
                io.Combo.Input("video_vae", options=options["video_vae"]),
                io.Combo.Input("audio_vae", options=options["audio_vae"]),
                io.Combo.Input("spark", options=["off", "on"], default="off"),
                io.Combo.Input("spectral", options=["off", "on", "speed"]),
            ],
            outputs=[_LOADER.Output("model_loader")],
        )

    @classmethod
    def execute(cls, diffusion_model: str, text_encoder: str = AUTO, video_vae: str = AUTO,
                audio_vae: str = AUTO, spark: str = "off", spectral: str = "off",
                engine: str = "") -> io.NodeOutput:
        components = dict(diffusion_model=diffusion_model, text_encoder=text_encoder,
                          video_vae=video_vae, audio_vae=audio_vae)
        return io.NodeOutput(describe(components, spark, spectral))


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
