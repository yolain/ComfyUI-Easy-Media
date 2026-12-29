from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.motion_context import core
from modules.motion_context import detail
from modules.motion_context import drift_control_av


@pytest.fixture(autouse=True)
def isolate_comfy_layout(monkeypatch):
    """These tensor tests do not import the installed ComfyUI model."""
    monkeypatch.setattr(core, "_ensure_native_layout", lambda: None)


@pytest.mark.parametrize("audio_position", [float, int])
def test_native_layout_checks_fractional_audio_positions(audio_position):
    class Layout:
        def __init__(self, *args, keyframes, refs):
            origin = 15.0 if refs else 7.0
            offsets = [keyframe["resolved_frame_index"] for keyframe in keyframes]
            audio_start = origin + core.FRAME_RESCALE * audio_position(offsets[2])
            audio_positions = torch.arange(40, dtype=torch.float64) + audio_start
            positions = [origin + index * core.FRAME_RESCALE for index in offsets[:2]]
            self.position_ids = torch.tensor(
                positions + audio_positions.tolist() * 2 + [origin], dtype=torch.float64
            ).unsqueeze(1)
            self.segments = [(0, 1, "cond"), (1, 2, "cond"), (2, 82, "cond_audio"), (82, 83, "video")]

    if audio_position is int:
        with pytest.raises(RuntimeError, match="fractional negative audio keyframe"):
            core._check_native_layout(Layout)
    else:
        core._check_native_layout(Layout)


class _NestedTensor:
    is_nested = True

    def __init__(self, tensors):
        self.tensors = tuple(tensors)

    def unbind(self):
        return self.tensors


@pytest.fixture
def nested_tensor_module(monkeypatch):
    comfy = sys.modules.get("comfy", types.ModuleType("comfy"))
    nested_tensor = types.ModuleType("comfy.nested_tensor")
    nested_tensor.NestedTensor = _NestedTensor
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.nested_tensor", nested_tensor)
    monkeypatch.setattr(comfy, "nested_tensor", nested_tensor, raising=False)


def _av_latent(
    *,
    video_steps: int = 7,
    height: int = 2,
    width: int = 2,
) -> dict:
    video = torch.arange(
        24 * video_steps * height * width,
        dtype=torch.float32,
    ).reshape(1, 24, video_steps, height, width)
    audio_steps = round(core._pixel_frames(video_steps) * core.FRAME_RESCALE)
    audio = torch.arange(
        32 * 2 * audio_steps,
        dtype=torch.float32,
    ).reshape(1, 32, 2, audio_steps)
    return {"samples": [video, audio]}


def _video_latent(
    *,
    video_steps: int = 2,
    height: int = 2,
    width: int = 2,
) -> dict:
    video = torch.arange(
        24 * video_steps * height * width,
        dtype=torch.float32,
    ).reshape(1, 24, video_steps, height, width)
    return {"samples": video}


def test_shot_anchor_keeps_existing_guides_and_references():
    root = _av_latent()
    anchor = detail.first_h3_video_token(root)
    guide = {"resolved_frame_index": 1, "latent": root["samples"][0][:, :, 1:2]}
    refs = [{"kind": "audio"}]
    condition = [[torch.ones(1), {"minimax_keyframes": [guide], "minimax_refs": refs}]]

    output = detail.add_h3_shot_anchor(condition, _av_latent(), anchor, -153)

    assert output[0][1]["minimax_refs"] is refs
    assert output[0][1]["minimax_keyframes"][0] is guide
    assert condition[0][1]["minimax_keyframes"] == [guide]
    added = output[0][1]["minimax_keyframes"][1]
    assert added["resolved_frame_index"] == -153
    assert torch.equal(added["latent"], root["samples"][0][:, :, :1])
    assert added["latent"].untyped_storage().nbytes() == added["latent"].nbytes


@pytest.mark.parametrize("masked_hold", [False, True])
def test_context_tail_noise_is_seeded_tapered_and_used_only_in_forward(monkeypatch, masked_hold):
    patcher = types.ModuleType("comfy.patcher_extension")
    patcher.WrappersMP = types.SimpleNamespace(DIFFUSION_MODEL="diffusion_model")
    monkeypatch.setitem(sys.modules, patcher.__name__, patcher)

    class Model:
        wrapper = None

        def clone(self):
            return Model()

        def add_wrapper_with_key(self, kind, key, wrapper):
            assert kind == "diffusion_model"
            self.wrapper = wrapper

    model = Model()
    latent = _av_latent(video_steps=12)
    video, audio = latent["samples"]
    start = 0 if masked_hold else 5
    mask = torch.ones_like(video[:, :1])
    mask[:, :, start:7] = 0
    audio_mask = torch.zeros_like(audio[:, :1])
    before_video, before_mask = video.clone(), mask.clone()

    def recorder(x, *args, denoise_mask, audio_denoise_mask, **kwargs):
        assert x[1] is audio
        assert audio_denoise_mask is audio_mask
        return x[0], denoise_mask

    def forward(seed, timestep):
        patched = detail.patch_h3_context_tail_noise(
            model, latent, 22, masked_hold=masked_hold, strength=0.02, seed=seed,
        )
        return patched.wrapper(
            recorder, [video, audio], torch.tensor([timestep]), None, {},
            denoise_mask=mask, audio_denoise_mask=audio_mask,
        )

    result, revised_mask = forward(77, 500.0)
    assert torch.equal(result, forward(77, 500.0)[0])
    assert not torch.equal(result, forward(78, 500.0)[0])
    assert model.wrapper is None
    assert torch.equal(video, before_video)
    assert torch.equal(mask, before_mask)
    assert torch.equal(result[:, :, :start], video[:, :, :start])
    assert torch.equal(result[:, :, 7:], video[:, :, 7:])
    assert revised_mask[0, 0, start, 0, 0] == pytest.approx(0.036 / 0.5)
    assert revised_mask[0, 0, 6, 0, 0] == pytest.approx(0.004 / 0.5)
    assert float(forward(77, 1.0)[1][:, :, start:7].max()) <= 1.0


@pytest.mark.parametrize("masked_hold", [False, True])
def test_context_hf_damping_damps_only_frozen_prefix_and_chains_existing_patch(masked_hold):
    class Model:
        def __init__(self, options=None):
            self.model_options = options if options is not None else {}

        def clone(self):
            dit = dict(((self.model_options.get("transformer_options") or {}).get("patches_replace") or {}).get("dit") or {})
            return Model({"transformer_options": {"patches_replace": {"dit": dit}}} if dit else {})

        def set_model_patch_replace(self, patch, name, block_name, number):
            topts = self.model_options.setdefault("transformer_options", {})
            dit = topts.setdefault("patches_replace", {}).setdefault(name, {})
            dit[(block_name, number)] = patch

    calls = []

    def third_party(args, extra_args):
        calls.append("third_party")
        return extra_args["original_block"](args)

    base = Model()
    base.set_model_patch_replace(third_party, "dit", "double_block", 26)
    latent = _av_latent(video_steps=12, height=6, width=6)

    assert detail.patch_h3_context_hf_damping(base, latent, 22, masked_hold=masked_hold, strength=0.0) is base
    with pytest.raises(ValueError, match="HF damping"):
        detail.patch_h3_context_hf_damping(base, latent, 22, masked_hold=masked_hold, strength=1.5)

    patched = detail.patch_h3_context_hf_damping(base, latent, 22, masked_hold=masked_hold, strength=0.55)
    patched = detail.patch_h3_context_hf_damping(patched, latent, 22, masked_hold=masked_hold, strength=0.55)
    dit_patches = patched.model_options["transformer_options"]["patches_replace"]["dit"]
    assert set(dit_patches) == {("double_block", i) for i in detail.H3_CONTEXT_HF_DAMPING_BLOCKS}
    assert dit_patches[("double_block", 26)]._previous is third_party

    hp = wp = 3
    frame_tokens = hp * wp
    va = 10
    video_tokens = 12 * frame_tokens
    layout = types.SimpleNamespace(
        signature=(6, 12, 6, 6, 4),
        segments=[(0, 6, "text"), (6, 10, "audio"), (va, va + video_tokens, "video")],
    )
    h = torch.zeros(va + video_tokens, 4, dtype=torch.float32)
    h[:va] = 3.0
    checker = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]).unsqueeze(-1)
    for step in range(12):
        step_slice = slice(va + step * frame_tokens, va + (step + 1) * frame_tokens)
        h[step_slice, :2] = checker
        h[step_slice, 2:] = 2.0  # spatially flat DC channels
    original = h.clone()

    # Non-zero context window should skip damping cleanly.
    skipped = h.clone()
    dit_patches[("double_block", 26)](
        {"img": skipped, "layout": layout, "transformer_options": {"context_window": types.SimpleNamespace(index_list=[4, 5])}},
        {"original_block": lambda a: {"img": a["img"]}},
    )
    assert torch.equal(skipped, original)

    calls.clear()
    out = dit_patches[("double_block", 26)](
        {"img": h, "layout": layout, "transformer_options": {}},
        {"original_block": lambda a: {"img": a["img"]}},
    )["img"]
    assert calls == ["third_party"]

    start = 0 if masked_hold else 5
    s0, s1 = va + start * frame_tokens, va + 7 * frame_tokens
    assert torch.equal(out[:s0], original[:s0])
    assert torch.equal(out[s1:], original[s1:])
    assert torch.allclose(out[s0:s1, 2:], original[s0:s1, 2:], atol=1e-6)
    first_hf = (out[s0 : s0 + frame_tokens, :2] - original[s0 : s0 + frame_tokens, :2]).abs().mean()
    last_hf = (out[s1 - frame_tokens : s1, :2] - original[s1 - frame_tokens : s1, :2]).abs().mean()
    assert first_hf > last_hf > 0.0
    assert out[s0 : s0 + frame_tokens, :2].abs().mean() < original[s0 : s0 + frame_tokens, :2].abs().mean()


def test_h3_motion_context_latent_path_uses_native_keyframes_and_keeps_refs():
    target = _av_latent()
    context = _av_latent()
    references = [{"kind": "image", "marker": "unchanged"}]

    output, trim_frames = core.apply_motion_context(
        conditioning=[[torch.tensor([1.0]), {"minimax_refs": references}]],
        vae=object(),
        latent=target,
        context_length="5",
        audio_context_length=3,
        context_latent=context,
    )

    metadata = output[0][1]
    assert trim_frames == 5
    assert len(metadata["minimax_keyframes"]) == 3
    video_keyframes = [
        keyframe
        for keyframe in metadata["minimax_keyframes"]
        if keyframe.get("latent") is not None
    ]
    audio_keyframes = [
        keyframe
        for keyframe in metadata["minimax_keyframes"]
        if keyframe.get("audio_latent") is not None
    ]
    assert [
        keyframe["resolved_frame_index"] for keyframe in video_keyframes
    ] == [0, 1]
    assert len(audio_keyframes) == 1
    assert audio_keyframes[0]["resolved_frame_index"] == pytest.approx(2.4)
    assert audio_keyframes[0]["audio_latent"].shape[-1] == 5
    assert metadata["minimax_refs"] is references
    assert "minimax_frame_count" not in metadata


def test_h3_motion_context_rejects_latent_resolution_change():
    with pytest.raises(ValueError, match="does not match target"):
        core.apply_motion_context(
            conditioning=[[torch.tensor([1.0]), {}]],
            vae=object(),
            latent=_av_latent(width=2),
            context_length="5",
            context_latent=_av_latent(width=3),
        )


def test_masked_hold_copies_av_and_preserves_locked_values_and_later_guides(nested_tensor_module):
    previous = _av_latent(video_steps=12)
    target = _av_latent(video_steps=17)
    video, audio = target["samples"]
    video_mask = torch.ones_like(video[:, :1])
    audio_mask = torch.ones_like(audio[:, :1])
    video_mask[:, :, 1, 0, 0] = 0
    audio_mask[..., 3] = 0
    audio_mask[..., -1] = 0
    target["noise_mask"] = _NestedTensor((video_mask, audio_mask))
    before_video, before_audio = video.clone(), audio.clone()
    previous_video, previous_audio = previous["samples"]

    head_guide = {"resolved_frame_index": 0, "latent": video[:, :, :1]}
    later_video = {"resolved_frame_index": 22, "latent": video[:, :, :1]}
    later_audio = {"resolved_frame_index": 25, "audio_latent": audio[..., :5]}
    references = [{"kind": "audio"}]
    metadata = {"minimax_keyframes": [head_guide, later_video, later_audio], "minimax_refs": references}

    conditioned, trim_frames, output = core.apply_masked_motion_context(
        [[None, metadata]], target, previous
    )

    actual_video, actual_audio = output["samples"].unbind()
    expected_video = video.clone()
    expected_video[:, :, :7] = previous_video[:, :, -7:]
    expected_video[:, :, 1, 0, 0] = video[:, :, 1, 0, 0]
    expected_audio = audio.clone()
    expected_audio[..., :37] = previous_audio[..., -37:]
    expected_audio[..., 3] = audio[..., 3]
    torch.testing.assert_close(actual_video, expected_video)
    torch.testing.assert_close(actual_audio, expected_audio)
    torch.testing.assert_close(video, before_video)
    torch.testing.assert_close(audio, before_audio)
    out_video_mask, out_audio_mask = output["noise_mask"].unbind()
    assert torch.all(out_video_mask[:, :, :7] == 0)
    assert torch.all(out_video_mask[:, :, 7:] == 1)
    assert torch.all(out_audio_mask[..., :37] == 0)
    assert torch.all(out_audio_mask[..., 37:-1] == 1)
    assert torch.all(out_audio_mask[..., -1] == 0)
    assert trim_frames == 22
    assert conditioned[0][1]["minimax_refs"] is references
    assert conditioned[0][1]["minimax_keyframes"] == [later_video, later_audio]
    assert metadata["minimax_keyframes"] == [head_guide, later_video, later_audio]


def test_masked_hold_rejects_audio_shorter_than_the_video_context(nested_tensor_module):
    previous = _av_latent(video_steps=7)
    video, audio = previous["samples"]
    previous["samples"] = [video, audio[..., :-1]]
    with pytest.raises(ValueError, match="previous audio cannot fill"):
        core.apply_masked_motion_context([[None, {}]], _av_latent(video_steps=12), previous)


def test_masked_hold_accepts_saved_five_frame_context(nested_tensor_module):
    previous = _av_latent(video_steps=2)
    target = _av_latent(video_steps=12)

    _, trim_frames, output = core.apply_masked_motion_context([[None, {}]], target, previous)

    assert trim_frames == 5
    video_mask, audio_mask = output["noise_mask"].unbind()
    assert torch.count_nonzero(video_mask[:, :, :2]) == 0
    assert torch.count_nonzero(audio_mask[..., :8]) == 0
    assert torch.all(video_mask[:, :, 2:] == 1)
    assert torch.all(audio_mask[..., 8:] == 1)


@pytest.mark.parametrize("target_steps, held_steps", [(17, 57), (8, 42)])
def test_geiru_hold_releases_only_after_the_join(nested_tensor_module, target_steps, held_steps):
    previous = _av_latent(video_steps=7)
    raw = _av_latent(video_steps=52)
    raw_audio = raw["samples"][1]
    join = round(146 * core.FRAME_RESCALE)
    # Older project files stored a fixed 28-step audio tail without metadata.
    previous["geiru_audio"] = raw_audio[..., join - 37 : join + 28].clone()

    target = _av_latent(video_steps=target_steps)
    _, trim_frames, output = core.apply_masked_motion_context([[None, {}]], target, previous, geiru_drop=True)
    video, audio = output["samples"].unbind()
    video_mask, audio_mask = output["noise_mask"].unbind()
    assert trim_frames == 22
    torch.testing.assert_close(video[:, :, :7], previous["samples"][0])
    torch.testing.assert_close(audio[..., :37], previous["samples"][1])
    torch.testing.assert_close(audio[..., 37:held_steps], raw_audio[..., join : join + held_steps - 37])
    torch.testing.assert_close(audio[..., held_steps:], target["samples"][1][..., held_steps:])
    assert torch.all(video_mask[:, :, :7] == 0)
    release = min(12, held_steps - 37)
    assert torch.all(audio_mask[..., :held_steps - release] == 0)
    torch.testing.assert_close(
        audio_mask[0, 0, 0, held_steps - release : held_steps],
        torch.arange(1, release + 1) / (release + 1),
    )
    assert torch.all(audio_mask[..., held_steps:] == 1)


def test_geiru_accepts_context_saved_without_an_audio_handoff(nested_tensor_module):
    previous = _av_latent(video_steps=7)
    target = _av_latent(video_steps=17)
    _, _, output = core.apply_masked_motion_context([[None, {}]], target, previous, geiru_drop=True)
    _, audio_mask = output["noise_mask"].unbind()
    assert torch.all(audio_mask[..., :37] == 0)
    assert torch.all(audio_mask[..., 37:] == 1)


def test_geiru_adds_tail_audio_to_the_normal_context(nested_tensor_module):
    raw = _av_latent(video_steps=47)  # 158 sampled frames
    previous = _av_latent(video_steps=7)
    previous.update(core.capture_geiru_audio(raw, 22 + 124))
    assert previous["geiru_audio"].untyped_storage().data_ptr() != raw["samples"][1].untyped_storage().data_ptr()
    context = core.trim_motion_context_latent(previous)
    assert context["geiru_audio_tail_steps"].item() == 20
    assert context["geiru_audio"].shape[-1] == 20

    _, baseline_trim, baseline = core.apply_masked_motion_context([[None, {}]], raw, context)
    _, geiru_trim, output = core.apply_masked_motion_context([[None, {}]], raw, context, geiru_drop=True)

    video, audio = output["samples"].unbind()
    video_mask, audio_mask = output["noise_mask"].unbind()
    baseline_video, baseline_audio = baseline["samples"].unbind()
    join = round((22 + 124) * core.FRAME_RESCALE)
    assert baseline_trim == geiru_trim == 22
    torch.testing.assert_close(video, baseline_video)
    torch.testing.assert_close(video_mask, baseline["noise_mask"].unbind()[0])
    torch.testing.assert_close(audio[..., :37], baseline_audio[..., :37])
    torch.testing.assert_close(audio[..., 37:57], raw["samples"][1][..., join : join + 20])
    assert torch.all(audio_mask[..., :45] == 0)
    torch.testing.assert_close(audio_mask[0, 0, 0, 45:57], torch.arange(1, 13) / 13)
    assert torch.all(audio_mask[..., 57:] == 1)


def test_h3_hard_context_copies_matching_video_and_audio_windows(
    nested_tensor_module,
):
    target = _av_latent()
    context = _av_latent()

    output = core._hard_av_latent(
        target,
        context,
        video_frames=5,
        video_transition_steps=1,
        audio_transition_steps=2,
    )

    output_video, output_audio = output["samples"].tensors
    context_video, context_audio = context["samples"]
    video_mask, audio_mask = output["noise_mask"].tensors
    assert isinstance(output["samples"], _NestedTensor)
    assert isinstance(output["noise_mask"], _NestedTensor)
    assert torch.equal(output_video[:, :, :2], context_video[:, :, -2:])
    assert torch.equal(output_audio[..., :8], context_audio[..., -8:])
    assert torch.all(video_mask[:, :, 0] == 0)
    assert torch.allclose(
        video_mask[:, :, 1],
        torch.full_like(video_mask[:, :, 1], 0.5),
    )
    assert torch.all(audio_mask[..., :6] == 0)
    assert torch.all(audio_mask[..., 8:] == 1)


def test_h3_hard_context_merges_existing_masks_into_official_nested_tensor(
    nested_tensor_module,
):
    target = _av_latent()
    target_video, target_audio = target["samples"]
    target["noise_mask"] = [
        torch.full_like(target_video, 0.25),
        torch.full_like(target_audio, 0.4),
    ]

    output = core._hard_av_latent(
        target,
        _av_latent(),
        video_frames=5,
        video_transition_steps=1,
        audio_transition_steps=2,
    )

    video_mask, audio_mask = output["noise_mask"].tensors
    assert isinstance(output["noise_mask"], _NestedTensor)
    assert torch.all(video_mask[:, :, 0] == 0)
    assert torch.all(video_mask[:, :, 1:] == 0.25)
    assert torch.all(audio_mask[..., :6] == 0)
    assert torch.allclose(
        audio_mask[..., 6],
        torch.full_like(audio_mask[..., 6], 1 / 3),
    )
    assert torch.all(audio_mask[..., 7:] == 0.4)


def test_h3_reencoded_anchor_only_locks_last_five_frames_of_soft_context(
    nested_tensor_module,
):
    target = _av_latent(video_steps=12)
    target_video, target_audio = target["samples"]
    anchor = _video_latent(video_steps=2)
    anchor["samples"] = anchor["samples"] + 10_000

    output = core._reencoded_anchor_av_latent(
        target,
        anchor,
        context_frames=22,
        anchor_frames=5,
    )

    output_video, output_audio = output["samples"].tensors
    video_mask, audio_mask = output["noise_mask"].tensors
    assert torch.equal(output_video[:, :, :5], target_video[:, :, :5])
    assert torch.equal(output_video[:, :, 5:7], anchor["samples"])
    assert torch.equal(output_video[:, :, 7:], target_video[:, :, 7:])
    assert torch.all(video_mask[:, :, :5] == 1)
    assert torch.all(video_mask[:, :, 5:7] == 0)
    assert torch.all(video_mask[:, :, 7:] == 1)
    assert torch.equal(output_audio, target_audio)
    assert torch.all(audio_mask == 1)


def test_h3_reencoded_anchor_keeps_long_native_motion_context(
    nested_tensor_module,
):
    context = _av_latent(video_steps=7)
    context["anchor_samples"] = _video_latent(video_steps=2)["samples"]
    conditioning, trim_frames, latent = core.apply_reencoded_anchor_motion_context(
        conditioning=[[torch.tensor([1.0]), {}]],
        vae=object(),
        latent=_av_latent(video_steps=12),
        context_latent=context,
    )

    assert trim_frames == 22
    assert len(conditioning[0][1]["minimax_keyframes"]) == 8
    video_mask, _ = latent["noise_mask"].tensors
    assert torch.all(video_mask[:, :, :5] == 1)
    assert torch.all(video_mask[:, :, 5:7] == 0)


def test_full_joint_video_prefix_skips_duplicate_guides_and_preserves_locked_audio(nested_tensor_module):
    context = _av_latent(video_steps=12)
    context["anchor_samples"] = _video_latent(video_steps=2)["samples"] + 10_000
    target = _av_latent(video_steps=12)
    target_video, target_audio = target["samples"]
    audio_mask = torch.zeros_like(target_audio[:, :1])
    audio_mask[..., :37] = 1
    target["noise_mask"] = [torch.ones_like(target_video[:, :1]), audio_mask]
    head_guide = {"resolved_frame_index": 0, "latent": target_video[:, :, :1]}
    later_guide = {"resolved_frame_index": 23, "latent": target_video[:, :, 7:8]}
    references = [{"kind": "image", "latent": target_video[:, :, :1]}]

    conditioning, trim_frames, output = core.apply_reencoded_anchor_motion_context(
        conditioning=[[torch.tensor([1.0]), {
            "minimax_keyframes": [head_guide, later_guide], "minimax_refs": references,
        }]],
        vae=object(), latent=target,
        context_latent=context, hold_full_video_prefix=True,
    )

    video, audio = output["samples"].tensors
    video_mask, output_audio_mask = output["noise_mask"].tensors
    assert trim_frames == 22
    assert torch.equal(video[:, :, :7], context["samples"][0][:, :, -7:])
    assert torch.equal(video[:, :, 7:], target_video[:, :, 7:])
    assert torch.all(video_mask[:, :, :7] == 0)
    assert torch.all(video_mask[:, :, 7:] == 1)
    assert audio is target_audio
    assert torch.equal(output_audio_mask, audio_mask)
    assert conditioning[0][1]["minimax_refs"] is references
    video_guide, audio_guide = conditioning[0][1]["minimax_keyframes"]
    assert video_guide["resolved_frame_index"] == 23
    assert video_guide["latent"] is later_guide["latent"]
    expected_audio, _, _ = core._audio_tail_from_latent(context, 22)
    assert torch.equal(audio_guide["audio_latent"], expected_audio)


def test_h3_hires_reencoded_anchor_freezes_audio_and_only_video_boundary(
    nested_tensor_module,
):
    context = _av_latent(video_steps=7)
    context["anchor_samples"] = _video_latent(video_steps=2)["samples"]
    output, trim_frames = core.apply_hires_anchor_continuity(
        current_hires_latent=_av_latent(video_steps=12),
        previous_hires_latent=context,
    )

    video_mask, audio_mask = output["noise_mask"].tensors
    assert trim_frames == 22
    assert torch.all(video_mask[:, :, :5] == 1)
    assert torch.all(video_mask[:, :, 5:7] == 0)
    assert torch.all(video_mask[:, :, 7:] == 1)
    assert torch.all(audio_mask == 0)


def test_h3_anchor_falls_back_to_last_two_context_video_tokens():
    context = _av_latent(video_steps=7)
    anchor = core._video_anchor_from_context_latent(context)

    assert torch.equal(anchor["samples"], context["samples"][0][:, :, -2:])


def test_context_swap_noise_is_disposable_deterministic_and_video_only(
    nested_tensor_module,
):
    context = _av_latent()
    original_video, original_audio = context["samples"]
    original_video = original_video.clone()
    original_audio = original_audio.clone()

    first = core.apply_context_swap_noise(context, context_length="5", seed=42)
    second = core.apply_context_swap_noise(context, context_length="5", seed=42)
    first_video, first_audio = first["samples"].tensors
    second_video, second_audio = second["samples"].tensors

    assert torch.equal(context["samples"][0], original_video)
    assert torch.equal(context["samples"][1], original_audio)
    assert torch.equal(first_video[:, :, :5], original_video[:, :, :5])
    assert not torch.equal(first_video[:, :, 5:], original_video[:, :, 5:])
    assert torch.equal(first_video, second_video)
    assert torch.equal(first_audio, original_audio)
    assert torch.equal(second_audio, original_audio)


def test_context_swap_dynamic_mask_tracks_selflift_stage_resolution():
    state = drift_control_av._DriftControlMaskState(
        (1, 24, 7, 8, 10),
        torch.tensor([1.0, 0.5, 0.0]),
        prefix_steps=2,
    )
    active_shapes = [(1, 24, 7, 4, 6), (1, 32, 2, 20)]
    active_model = types.SimpleNamespace(
        inner_model=types.SimpleNamespace(latent_shapes=active_shapes)
    )
    packed_size = 24 * 7 * 4 * 6 + 32 * 2 * 20
    packed_mask = torch.ones(1, 1, packed_size)

    output = state.denoise_mask_function(
        torch.tensor(1.0),
        packed_mask,
        {"model": active_model},
    )

    assert output.shape == packed_mask.shape
    assert state.current_video_mask is not None
    assert state.current_video_mask.shape == (1, 1, 7, 4, 6)


def test_drift_control_reports_original_and_current_pixel_resolution():
    context = _av_latent(video_steps=7, height=2, width=3)
    target = _av_latent(video_steps=12, height=4, width=5)

    with pytest.raises(ValueError) as error:
        drift_control_av.prepare_context_swap_latent(
            target,
            context,
            5,
            continue_audio=True,
            freeze_audio=False,
        )

    assert "original context 48x32 pixels" in str(error.value)
    assert "current target 80x64 pixels" in str(error.value)
    assert "(1, 24, 2, 2, 3)" in str(error.value)
    assert "(1, 24, 12, 4, 5)" in str(error.value)


def test_drift_control_rejects_video_channel_mismatch_with_shapes():
    context = _av_latent(video_steps=7)
    context["samples"][0] = context["samples"][0][:, :23]

    with pytest.raises(ValueError, match=r"shapes differ: .*23.*24"):
        drift_control_av.prepare_context_swap_latent(
            _av_latent(video_steps=12),
            context,
            5,
            continue_audio=True,
            freeze_audio=False,
        )


def test_h3_hard_context_requires_native_video_and_audio_keyframes(monkeypatch):
    monkeypatch.setattr(
        core,
        "apply_motion_context",
        lambda **_kwargs: ([[torch.tensor([1.0]), {"minimax_keyframes": []}]], 5),
    )

    with pytest.raises(RuntimeError, match=r"Motion Context 0\.4\.0\+"):
        core.apply_hard_motion_context(
            conditioning=[[torch.tensor([1.0]), {}]],
            vae=object(),
            latent=_av_latent(),
            context_latent=_av_latent(),
            context_length="5",
        )


def test_h3_hard_context_keeps_native_audio_and_uses_it_for_hard_lock(
    nested_tensor_module,
):
    references = [{"kind": "audio", "marker": "user-reference"}]
    context = _av_latent()

    conditioning, trim_frames, latent = core.apply_hard_motion_context(
        conditioning=[[torch.tensor([1.0]), {"minimax_refs": references}]],
        vae=object(),
        latent=_av_latent(),
        context_latent=context,
        context_length="5",
        video_transition_steps=1,
        audio_transition_steps=2,
    )

    metadata = conditioning[0][1]
    audio_keyframe = next(
        keyframe
        for keyframe in metadata["minimax_keyframes"]
        if keyframe.get("audio_latent") is not None
    )
    _, hard_audio = latent["samples"].tensors
    assert trim_frames == 5
    assert metadata["minimax_refs"] is references
    assert torch.equal(
        hard_audio[..., : audio_keyframe["audio_latent"].shape[-1]],
        audio_keyframe["audio_latent"],
    )


def test_h3_hires_continuity_uses_previous_video_and_freezes_current_audio(
    nested_tensor_module,
):
    current = _av_latent()
    previous = _av_latent()

    output, trim_frames = core.apply_hires_continuity(
        current,
        previous,
        context_length="5",
        video_transition_steps=1,
    )

    output_video, output_audio = output["samples"].tensors
    previous_video, _ = previous["samples"]
    _, current_audio = current["samples"]
    video_mask, audio_mask = output["noise_mask"].tensors
    assert trim_frames == 5
    assert torch.equal(output_video[:, :, :2], previous_video[:, :, -2:])
    assert torch.equal(output_audio, current_audio)
    assert torch.all(video_mask[:, :, 2:] == 1)
    assert torch.all(audio_mask == 0)


def test_h3_hires_continuity_reencodes_anchor_when_upscale_changes(monkeypatch, nested_tensor_module):
    previous = _av_latent()
    current = _av_latent(video_steps=12, height=3, width=4)
    original_video, _ = previous["samples"]
    _, current_audio = current["samples"]
    anchor = torch.full((1, 24, 2, 3, 4), 10.)

    def decode(samples):
        assert torch.equal(samples, original_video[:, :, -2:])
        return torch.zeros(5, 32, 32, 3)

    def encode(images):
        assert images.shape == (5, 48, 64, 3)
        return anchor

    monkeypatch.setattr(core, "_resize_frames", lambda images, width, height: images.new_zeros(
        (images.shape[0], height, width, 3),
    ))
    result, frames = core.apply_hires_anchor_continuity(
        current, previous, vae=types.SimpleNamespace(decode=decode, encode=encode),
    )
    video, audio = result["samples"].tensors
    assert frames == 22
    assert torch.equal(video[:, :, 5:7], anchor)
    assert torch.equal(audio, current_audio)


def test_trim_motion_context_latent_keeps_only_detached_cpu_av_tail(
    nested_tensor_module,
):
    latent = _av_latent(video_steps=12)
    source_video, source_audio = latent["samples"]
    anchor_samples = _video_latent()["samples"]
    latent["anchor_samples"] = anchor_samples

    output = core.trim_motion_context_latent(latent, context_length="22")

    video, audio = output["samples"].tensors
    assert video.shape[2] == 7
    assert audio.shape[-1] == 37
    assert torch.equal(video, source_video[:, :, -7:])
    assert torch.equal(audio, source_audio[..., -37:])
    assert video.device.type == "cpu"
    assert audio.device.type == "cpu"
    assert torch.equal(output["anchor_samples"], anchor_samples)
    assert output["anchor_samples"].untyped_storage().data_ptr() != (
        anchor_samples.untyped_storage().data_ptr()
    )
    assert video.untyped_storage().data_ptr() != source_video.untyped_storage().data_ptr()
    assert audio.untyped_storage().data_ptr() != source_audio.untyped_storage().data_ptr()
