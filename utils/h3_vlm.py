"""Per-encode instrumentation and precision selection for MiniMax H3."""
from __future__ import annotations

import threading
from contextlib import ExitStack, contextmanager
from time import perf_counter
from typing import TYPE_CHECKING, Any, Iterator

import torch

from .log import log_node_info, synchronize_execution_device

if TYPE_CHECKING:
    from .h3_codecopsd import CodecReferences


def _bf16(tensor: torch.Tensor) -> torch.Tensor:
    from comfy import model_management

    if not model_management.should_use_bf16(device=tensor.device):
        raise RuntimeError(
            f"Ref2VA VLM BF16 is unavailable on {tensor.device} with the current ComfyUI settings. "
            "Turn off vlm_bf16 or use a BF16-capable GPU."
        )
    return tensor.to(dtype=torch.bfloat16)


@contextmanager
def _qwen_hooks(clip: Any, bf16: bool, stats: dict[str, int]) -> Iterator[None]:
    """Limit casts to this call's Qwen activations. Never recast shared weights."""
    qwen = getattr(getattr(clip, "cond_stage_model", None), "qwen3vl_32b", None)
    transformer = getattr(qwen, "transformer", None)
    model = getattr(transformer, "model", None)
    if not isinstance(model, torch.nn.Module):
        if bf16:
            raise ValueError("Ref2VA VLM BF16 requires MiniMax H3 Qwen3-VL 32B CLIP")
        yield
        return

    owner = threading.get_ident()
    invoked = False

    def vision(_module: Any, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
        if threading.get_ident() == owner:
            return (_bf16(args[0]), *args[1:])
        return None

    def language(_module: Any, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        nonlocal invoked
        if threading.get_ident() != owner:
            return
        if bf16:
            kwargs["embeds"] = _bf16(kwargs["embeds"])
            kwargs["dtype"] = torch.bfloat16
            if kwargs.get("deepstack_embeds") is not None:
                kwargs["deepstack_embeds"] = [layer.bfloat16() for layer in kwargs["deepstack_embeds"]]
            invoked = True
        # Registered after the optional pruning hook. embeds_info retains original sizes.
        deepstack = kwargs.get("deepstack_embeds")
        if deepstack:
            # One DeepStack row per kept visual token. Shape avoids a GPU reduction.
            stats["kept"] = deepstack[0].shape[0]
            stats["total"] = sum(
                item.get("size", 0) for item in kwargs.get("embeds_info", ()) if item.get("type") == "image"
            )

    with ExitStack() as hooks:
        if bf16:
            visual = getattr(transformer, "visual", None)
            if not getattr(visual, "blocks", None):
                raise ValueError("Ref2VA VLM BF16 requires the Qwen3-VL vision blocks")
            hooks.enter_context(visual.register_forward_pre_hook(vision))
            # Adding FP32 position embeddings can promote patch embeddings back to FP32.
            hooks.enter_context(visual.blocks[0].register_forward_pre_hook(vision))
        hooks.enter_context(model.register_forward_pre_hook(language, with_kwargs=True))
        yield
    if bf16 and not invoked:
        raise RuntimeError("Ref2VA VLM BF16 did not reach the Qwen language model")


class _TimedEncoder:
    """Delegate native CLIP/VAE calls without modifying the loaded objects."""

    def __init__(self, encoder: Any, run: ReferenceRun) -> None:
        self.encoder = encoder
        self.run = run

    def __getattr__(self, name: str) -> Any:
        return getattr(self.encoder, name)

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        with self.run.stage("VAE"):
            return self.encoder.encode(*args, **kwargs)

    def encode_from_tokens_scheduled(self, *args: Any, **kwargs: Any) -> Any:
        with self.run.stage("VLM"), _qwen_hooks(self.encoder, self.run.bf16, self.run.vision):
            return self.encoder.encode_from_tokens_scheduled(*args, **kwargs)


class ReferenceRun:
    def __init__(self, bf16: bool, bypass: bool) -> None:
        self.bf16 = bf16
        self.bypass = bypass
        self.seconds = {"VAE": 0.0, "VLM": 0.0}
        self.vision: dict[str, int] = {}
        synchronize_execution_device()
        self.start = perf_counter()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        synchronize_execution_device()
        start = perf_counter()
        yield
        synchronize_execution_device()
        self.seconds[name] += perf_counter() - start

    def encoders(self, clip: Any, vae: Any, audio_vae: Any) -> dict[str, Any]:
        return {
            "clip": _TimedEncoder(clip, self),
            "vae": _TimedEncoder(vae, self) if vae is not None else None,
            "audio_vae": _TimedEncoder(audio_vae, self) if audio_vae is not None else None,
        }

    def report(self, codec: CodecReferences | None = None) -> None:
        synchronize_execution_device()
        total = perf_counter() - self.start
        wait = codec.wait_seconds if codec else 0.0
        other = total - sum(self.seconds.values()) - wait
        fields = [
            f"CodecOPSD={'ON' if codec else 'OFF'}", f"VLM BF16={'ON' if self.bf16 else 'OFF'}",
            f"Ref cache={'BYPASS' if self.bypass else 'MISS'}", f"Prepare/other={other:.3f}s",
            *(f"{name}={seconds:.3f}s" for name, seconds in self.seconds.items()),
        ]
        if codec:
            fields.extend([f"Codec worker sum={codec.worker_seconds:.3f}s", f"Codec wait={wait:.3f}s"])
        for label, stats in (("Vision", self.vision), ("Ref mask", codec.stats if codec else {})):
            if stats.get("total"):
                kept, count = stats["kept"], stats["total"]
                fields.append(f"{label}={kept}/{count} ({1 - kept / count:.1%} dropped)")
        log_node_info("Ref2VA", " | ".join([*fields, f"Total={total:.3f}s"]))
