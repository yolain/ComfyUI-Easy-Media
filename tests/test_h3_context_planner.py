"""Phase 2 tests: dynamic H3 Motion Context span planner, direct latent extraction, TAE proxy, and render_latent persistence."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import safetensors.torch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from modules.motion_context import core
from modules.motion_context.planner import (
    DEFAULT_OVERLAP_FRAMES,
    H3_SINGLE_WINDOW_MAX_FRAMES,
    SUPPORTED_OVERLAP_FRAMES,
    align_h3_context_chain,
    h3_audio_sample_range,
    h3_audio_tick_range,
    h3_context_extra_generation_frames,
    h3_is_grid_aligned_frames,
    h3_pixel_frames,
    h3_steps_for_frames,
    h3_video_step_bounds,
    plan_context_span,
)
from utils.sampling_preview import decode_proxy_video_frames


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


def _av_latent(video_steps: int, *, height: int = 2, width: int = 2) -> dict:
    video = torch.arange(
        24 * video_steps * height * width, dtype=torch.float32
    ).reshape(1, 24, video_steps, height, width)
    audio_steps = round(h3_pixel_frames(video_steps) * core.FRAME_RESCALE)
    audio = torch.arange(
        32 * 2 * audio_steps, dtype=torch.float32
    ).reshape(1, 32, 2, audio_steps)
    return {"samples": _NestedTensor((video, audio))}


def test_align_h3_context_chain_snaps_absolute_cuts_and_keeps_its_ending():
    assert align_h3_context_chain([10, 134, 258, 382, 506], [0, 22, 39, 22], geiru_drop=True) == [
        10, 134, 253, 389, 506,
    ]
    assert align_h3_context_chain([0, 124, 128], [0, 22], geiru_drop=True) == [0, 124, 128]
    assert align_h3_context_chain([0, 123, 124], [0, 22], geiru_drop=True) is None


def test_drift_chain_can_fill_the_window_without_a_geiru_tail():
    cuts = [0, 124, 464]
    assert align_h3_context_chain(cuts, [0, 22], geiru_drop=True) is None
    assert align_h3_context_chain(
        cuts, [0, 22], geiru_drop=True, continuity_modes=["shot", "context_drift"],
    ) == cuts


def test_align_h3_context_chain_snaps_free_ending_and_respects_upper_limit():
    boundaries = [0, 288, 360, 456, 576]
    overlaps = [0, 22, 22, 22]
    assert align_h3_context_chain(boundaries, overlaps, geiru_drop=True, terminal_end_limit=592) == [
        0, 294, 362, 464, 583,
    ]
    assert align_h3_context_chain(boundaries, overlaps, geiru_drop=True, terminal_end_limit=576) == [
        0, 294, 362, 464, 566,
    ]


def test_context_sample_span_uses_available_history_and_enforces_window_limit(monkeypatch):
    from test_minimax_node import _load_minimax_node

    _load_minimax_node(monkeypatch)
    node = sys.modules["easy_media.nodes.project"].EasyH3ContextSampleSpan
    history = _av_latent(7)
    assert node.execute(124, 56, history).values == (158, 22)
    with pytest.raises(ValueError, match="396 frames including context"):
        node.execute(362, 22, history)
    assert node.execute(362, 22, history, has_windows=True, preserve_source_timing=True).values == (396, 22)


# --- CTX-01 / CTX-02 / CTX-03: Dynamic Context Span Planner ---

@pytest.mark.parametrize(
    "overlap,expected_steps,expected_extra,expected_sampled",
    [
        (5, 2, 17, 141),
        (22, 7, 34, 158),
        (39, 12, 51, 175),
        (56, 17, 68, 192),
        (73, 22, 85, 209),
        (90, 27, 102, 226),
    ],
)
def test_planner_supports_all_h3_grid_overlaps_and_preserves_legacy_22_34(
    overlap, expected_steps, expected_extra, expected_sampled
):
    assert h3_context_extra_generation_frames(overlap) == expected_extra
    plan = plan_context_span(
        124,
        continuity_mode="context",
        requested_overlap_frames=overlap,
        geiru_drop=True,
    )
    assert plan.requested_overlap_frames == overlap
    assert plan.actual_overlap_frames == overlap
    assert plan.overlap_video_steps == expected_steps
    assert plan.sampled_frames == expected_sampled
    assert plan.valid_frame_start == overlap
    assert plan.valid_frame_end_exclusive == overlap + 124
    assert plan.tail_discard_frames == 12
    assert plan.geiru_drop is True
    assert plan.geiru_join_frame == overlap + 124
    assert plan.geiru_available_tail_ticks == 20
    # 22 + 124 = 146 (and overlap + 124) is NOT on 17k+5 -> must NOT claim aligned cut
    assert plan.video_cut_aligned is False
    assert plan.direct_latent_context_extractable is False
    assert plan.stitch_block_reason == f"non_grid_valid_end:{overlap + 124}"


def test_planner_verifies_146_non_boundary_video_step_bounds():
    # Token 42 covers [141, 145); token 43 covers [145, 149) -> 146 is strictly inside token 43!
    assert h3_steps_for_frames(145) == 43
    assert h3_steps_for_frames(146) is None
    assert h3_steps_for_frames(149) == 44
    assert h3_video_step_bounds(145) == (43, 145, 149)
    assert h3_video_step_bounds(146) == (43, 145, 149)


@pytest.mark.parametrize("valid_frames", [119, 136, 238])
@pytest.mark.parametrize("overlap", SUPPORTED_OVERLAP_FRAMES)
def test_planner_marks_17_multiple_middle_segments_exact_phase0_aligned(
    valid_frames, overlap
):
    plan_no_geiru = plan_context_span(
        valid_frames,
        continuity_mode="context",
        requested_overlap_frames=overlap,
        geiru_drop=False,
    )
    assert plan_no_geiru.valid_frame_end_exclusive == overlap + valid_frames
    assert h3_is_grid_aligned_frames(plan_no_geiru.valid_frame_end_exclusive)
    assert plan_no_geiru.sampled_frames == overlap + valid_frames
    assert plan_no_geiru.tail_discard_frames == 0
    assert plan_no_geiru.video_cut_aligned is True
    assert plan_no_geiru.direct_latent_context_extractable is True
    assert plan_no_geiru.stitch_eligible is True

    plan_geiru = plan_context_span(
        valid_frames,
        continuity_mode="context",
        requested_overlap_frames=overlap,
        geiru_drop=True,
    )
    assert plan_geiru.sampled_frames == overlap + valid_frames + 17
    assert plan_geiru.tail_discard_frames == 17
    assert plan_geiru.video_cut_aligned is True
    assert plan_geiru.direct_latent_context_extractable is True
    assert plan_geiru.geiru_available_tail_ticks == 20


@pytest.mark.parametrize("length", [124, 243, 362])
def test_planner_root_shot_segments_have_zero_overlap_and_aligned_cut(length):
    plan = plan_context_span(length, continuity_mode="shot")
    assert plan.uses_context is False
    assert plan.actual_overlap_frames == 0
    assert plan.sampled_frames == length
    assert plan.valid_frame_start == 0
    assert plan.valid_frame_end_exclusive == length
    assert plan.video_cut_aligned is True
    assert plan.direct_latent_context_extractable is True
    assert plan.exceeds_single_window_limit is False


@pytest.mark.parametrize(
    ("locked_audio_only", "has_windows", "fps", "frames", "direct"),
    [
        (True, False, 24, 153, True),
        (True, False, 24, 154, False),
        (True, True, 24, 153, False),
        (True, False, 30, 153, False),
        (False, False, 24, 153, False),
    ],
)
def test_planner_direct_context_respects_locked_media_timing(locked_audio_only, has_windows, fps, frames, direct):
    plan = plan_context_span(
        frames,
        continuity_mode="context",
        requested_overlap_frames=22,
        preserve_source_timing=True,
        locked_audio_only=locked_audio_only,
        has_windows=has_windows,
        fps_num=fps,
    )
    assert plan.target_valid_frames == frames
    assert plan.sampled_frames == 192
    assert plan.direct_latent_context_extractable is direct
    if direct:
        assert plan.stitch_block_reason == "locked_audio_anchor_prefix"


def test_planner_handles_short_history_snap_and_single_window_limit():
    plan = plan_context_span(
        124,
        continuity_mode="context",
        requested_overlap_frames=73,
        available_history_frames=45,
    )
    assert plan.requested_overlap_frames == 73
    assert plan.actual_overlap_frames == 39
    assert plan.snapped_from_history is True
    assert plan.sampled_frames == 175

    long_plan = plan_context_span(
        362,
        continuity_mode="context",
        requested_overlap_frames=39,
        max_window_frames=H3_SINGLE_WINDOW_MAX_FRAMES,
    )
    assert long_plan.sampled_frames == 362 + 51
    assert long_plan.exceeds_single_window_limit is True

    with pytest.raises(ValueError, match="context_overlap_frames"):
        plan_context_span(124, continuity_mode="context", requested_overlap_frames=30)


def test_rational_audio_timing_avoids_cumulative_rounding_drift():
    # 120 seconds at 24fps = 2880 frames -> exactly 4800 ticks (40Hz) and 3,840,000 samples (32kHz)
    ticks_start, ticks_end = h3_audio_tick_range(0, 2880)
    assert (ticks_start, ticks_end) == (0, 4800)

    # Partitioning 2880 frames into arbitrary non-grid segments via global boundaries sums cleanly
    boundaries = [0, 124, 248, 372, 615, 1440, 2880]
    total_samples = sum(
        h3_audio_sample_range(a, b, 32000)[1] - h3_audio_sample_range(a, b, 32000)[0]
        for a, b in zip(boundaries, boundaries[1:])
    )
    assert total_samples == 120 * 32000


# --- Direct Latent Context Extraction ---

def test_extract_direct_context_latent_slices_exact_phase0_tail_and_geiru(nested_tensor_module):
    # 158 sampled frames (47 steps), valid_end = 141 (42 steps = 5*8 + 2, 17k+5 aligned)
    full = _av_latent(47)
    full_video, full_audio = full["samples"].unbind()

    extracted = core.extract_direct_context_latent(
        full,
        valid_end_frames=141,
        context_length="39",
        geiru_drop=True,
    )
    ext_video, ext_audio = extracted["samples"].unbind()
    # 39 frames = 12 steps -> slice [42 - 12 : 42] = [30 : 42] (30 % 5 == 0!)
    assert ext_video.shape == (1, 24, 12, 2, 2)
    torch.testing.assert_close(ext_video, full_video[:, :, 30:42])
    # 141 frames * 5/3 = 235 ticks; 39 frames * 5/3 = 65 ticks -> [170:235]
    assert ext_audio.shape == (1, 32, 2, 65)
    torch.testing.assert_close(ext_audio, full_audio[..., 170:235])
    # Anchor samples = last 5 frames (2 tokens = [40:42], 40 % 5 == 0)
    torch.testing.assert_close(extracted["anchor_samples"], full_video[:, :, 40:42])
    # Geiru post-cut audio = [235 : 235 + 20]
    assert extracted["geiru_audio_tail_steps"].item() == 20
    torch.testing.assert_close(extracted["geiru_audio"], full_audio[..., 235:255])

    # Non-grid boundary 146 MUST be rejected for direct extraction
    with pytest.raises(ValueError, match="17k\\+5"):
        core.extract_direct_context_latent(full, valid_end_frames=146, context_length="22")


# --- LAT-02: TAE Proxy Video Decode (uint8 regression + fallback) ---

def test_decode_proxy_video_frames_preserves_uint8_scale_without_clipping_to_white():
    class _Uint8TinyVAE:
        def decode_video(self, video, frame_indices=None):
            # Return [1, T, H, W, 3] uint8 with mid-gray 128 values
            t = len(frame_indices) if frame_indices else 4
            return torch.full((1, t, 8, 8, 3), 128, dtype=torch.uint8)

    latent = _av_latent(7)  # 22 frames
    decoded = decode_proxy_video_frames(_Uint8TinyVAE(), latent, expected_frames=22)
    assert decoded is not None
    assert decoded.shape == (22, 8, 8, 3)
    assert decoded.dtype == torch.float32
    assert float(decoded.mean()) == pytest.approx(128.0 / 255.0, abs=1e-2)
    assert float(decoded.max()) < 0.6  # Must never saturate to 1.0 (white)


def test_joint_proxy_decode_node_falls_back_when_tae_missing_or_broken(monkeypatch):
    from test_minimax_node import _load_minimax_node

    module = _load_minimax_node(monkeypatch)
    latent = _av_latent(7)  # 22 frames

    vae_calls = []
    audio_calls = []

    class _OfficialVAE:
        def decode(self, video):
            vae_calls.append(video.shape)
            return torch.full((22, 16, 16, 3), 0.25, dtype=torch.float32)

    class _OfficialAudioVAE:
        output_sample_rate = 32000

        def decode(self, audio):
            audio_calls.append(audio.shape)
            return torch.zeros((1, 2, round(22 * 32000 / 24)), dtype=torch.float32)

    class _BrokenTAE:
        def decode_video(self, *_args, **_kwargs):
            raise RuntimeError("TAE checkpoint corrupt")

    # Broken TAE -> graceful fallback to official VAE without raising
    out = module.EasyH3JointProxyDecode.execute(
        latent=latent,
        vae=_OfficialVAE(),
        audio_vae=_OfficialAudioVAE(),
        preview_vae=_BrokenTAE(),
        trim_frames=5,
        output_frames=17,
        fps=24.0,
    )
    assert out.values[0].shape == (17, 16, 16, 3)
    assert out.values[2] == "vae_fallback"
    assert len(vae_calls) == 1
    assert len(audio_calls) == 1

    # Working TAE + locked audio -> skips BOTH official video VAE and audio VAE!
    vae_calls.clear()
    audio_calls.clear()

    class _GoodTAE:
        def decode_video(self, video, frame_indices=None):
            t = len(frame_indices) if frame_indices else 22
            return torch.full((1, t, 16, 16, 3), 64, dtype=torch.uint8)

    locked = {"waveform": torch.ones((1, 2, 1000)), "sample_rate": 32000}
    out_tae = module.EasyH3JointProxyDecode.execute(
        latent=latent,
        vae=_OfficialVAE(),
        audio_vae=_OfficialAudioVAE(),
        preview_vae=_GoodTAE(),
        trim_frames=5,
        output_frames=17,
        fps=24.0,
        has_locked_audio=True,
        locked_audio=locked,
    )
    assert out_tae.values[0].shape == (17, 16, 16, 3)
    assert out_tae.values[1] is locked
    assert out_tae.values[2] == "tae"
    assert vae_calls == []
    assert audio_calls == []


# --- LAT-01: Full render_latent persistence, VAE fingerprint, and project graph expansion ---

@pytest.mark.parametrize("changed_prefix", [False, True])
def test_project_artifact_persists_render_latent_lineage_and_extended_context_overlap(
    monkeypatch, tmp_path, changed_prefix,
):
    from test_minimax_node import _load_minimax_node

    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(
        sys.modules["comfy.utils"],
        "load_torch_file",
        lambda path, **_kwargs: safetensors.torch.load_file(path),
        raising=False,
    )

    import safetensors.torch

    monkeypatch.setattr(
        sys.modules["comfy.utils"],
        "save_torch_file",
        lambda tensors, path, **_kwargs: safetensors.torch.save_file(tensors, path),
        raising=False,
    )
    monkeypatch.setattr(
        sys.modules["comfy.utils"],
        "load_torch_file",
        lambda path, **_kwargs: safetensors.torch.load_file(path),
        raising=False,
    )

    project_dir = tmp_path / "easy_media" / "projects" / "joint-demo"
    project_dir.mkdir(parents=True)
    staged0 = project_dir / ".staging_video_0.mp4"
    staged0.write_bytes(b"mp4-seg0")
    staged1 = project_dir / ".staging_video_1.mp4"
    staged1.write_bytes(b"mp4-seg1")

    tracks_info = {
        "width": 1344,
        "height": 768,
        "frame_rate": 24,
        "tracks": [
            {
                "type": "task",
                "segments": [
                    {
                        "start_frame": 0,
                        "end_frame": 124,
                        "content": {"task_mode": "default", "joint_decode": True},
                    },
                    {
                        "start_frame": 124,
                        "end_frame": 243,
                        "content": {
                            "task_mode": "default",
                            "continuity_mode": "context",
                            "context_overlap_frames": 39,
                            "joint_decode": True,
                        },
                    },
                ],
            }
        ],
    }

    class _FakeVAE:
        clip_length = 17
        noncausal = False
        latents_mean = torch.zeros(24)
        latents_std = torch.ones(24)

    class _FakeAudioVAE:
        sample_rate = 32000
        hop_length = 800

        def state_dict(self):
            return {"weights": torch.ones(1)}

    render0 = _av_latent(37)  # 124 frames
    ctx0 = core.extract_direct_context_latent(render0, 124, context_length="39")
    module.EasyH3ProjectArtifact.execute(
        project_name="joint-demo",
        project_save="new",
        segment_index=0,
        context_latent=ctx0,
        video_path=str(staged0),
        tracks_info=tracks_info,
        continuity_mode="shot",
        sampling_pass="single",
        seed=42,
        render_latent=render0,
        context_length="39",
        joint_metadata=json.dumps(plan_context_span(124).to_metadata()),
        render_valid_frames=124,
        preview_decoder="tae",
        vae=_FakeVAE(),
        audio_vae=_FakeAudioVAE(),
    )

    # Verify saved context latent kept all 39 frames (12 steps), NOT truncated to 22!
    saved_ctx0 = safetensors.torch.load_file(project_dir / "context_latent_0_1.safetensors")
    assert saved_ctx0["samples.0"].shape[2] == 12
    # Verify full render_latent saved untouched (37 steps)
    saved_render0 = safetensors.torch.load_file(project_dir / "render_latent_0_1.safetensors")
    assert saved_render0["samples.0"].shape[2] == 37
    torch.testing.assert_close(saved_render0["samples.0"], render0["samples"].unbind()[0])

    # Segment 1 records parent_segment_index=0, parent_generation_id=1
    render1 = _av_latent(47)
    prior_video, prior_audio = ctx0["samples"].unbind()
    video, audio = render1["samples"].unbind()
    video[:, :, :prior_video.shape[2]].copy_(prior_video)
    audio[..., :prior_audio.shape[-1]].copy_(prior_audio)
    if changed_prefix:
        video[:, :, 0] += 1
    module.EasyH3ProjectArtifact.execute(
        project_name="joint-demo",
        project_save="new",
        segment_index=1,
        context_latent=ctx0,
        video_path=str(staged1),
        tracks_info=tracks_info,
        continuity_mode="context",
        sampling_pass="single",
        seed=43,
        render_latent=render1,
        context_length="22",
        joint_metadata=json.dumps(plan_context_span(
            119, continuity_mode="context", requested_overlap_frames=56,
        ).to_metadata(timeline_start_frame=124)),
        render_trim_frames=39,
        render_valid_frames=119,
        preview_decoder="tae",
        vae=_FakeVAE(),
        audio_vae=_FakeAudioVAE(),
    )
    manifest = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
    gen0 = manifest["segments"]["0"]["generations"]["1"]
    gen1 = manifest["segments"]["1"]["generations"]["1"]
    assert gen0["render_latent"] == "render_latent_0_1.safetensors"
    assert gen0["render_latent_hash"]
    assert gen0["preview_decoder"] == "tae"
    assert gen0["video_vae_id"]
    assert gen0["audio_vae_id"]
    assert gen1["parent_segment_index"] == 0
    assert gen1["parent_generation_id"] == 1
    assert gen1["requested_overlap_frames"] == 56
    assert gen1["actual_overlap_frames"] == 39
    assert gen1["valid_start_video_step"] == 12
    assert gen1["valid_frame_end_exclusive"] == 158
    assert gen1["snapped_from_history"] is True

    import easy_media.utils.h3_project as project

    monkeypatch.setattr(
        sys.modules["easy_media.utils.video"], "ffprobe_info",
        lambda path: {"has_video": True, "frame_count": 124 if "video_0" in path else 119},
        raising=False,
    )
    _, plan = project.plan_h3_project_joint_decode("joint-demo")
    assert not plan.errors
    if changed_prefix:
        assert "parent_render_latent_hash" not in gen1
        assert [group.mode for group in plan.groups] == ["formal_vae_halo", "formal_vae_halo"]
        assert plan.groups[1].break_reasons == ("unverified_overlap_prefix",)
    else:
        assert gen1["parent_render_latent_hash"] == gen0["render_latent_hash"]
        assert [group.mode for group in plan.groups] == ["joint_chain"]
        assert plan.groups[0].clips[1].video_stream_signature() == ((1, 24, 2, 2), "float32")


@pytest.mark.parametrize(("mode", "joint_decode"), [("single", True), ("dual", True), ("single", False), ("dual", False)])
@pytest.mark.parametrize("audio_locked", [False, True])
def test_multitrack_project_graph_copies_aligned_context_tails_with_or_without_joint_decode(
    monkeypatch, tmp_path, mode, joint_decode, audio_locked,
):
    from test_minimax_node import _Clip, _Vae, _h3_sampling_mode, _load_minimax_node

    class _H3Model:
        class _Config:
            unet_config = {"image_model": "minimax_h3"}

        class _Base:
            model_config = None

        def __init__(self):
            self.model = self._Base()
            self.model.model_config = type("MiniMaxH3", (), {"unet_config": {"image_model": "minimax_h3"}})()

    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(
        sys.modules["comfy.utils"],
        "load_torch_file",
        lambda path, **_kwargs: safetensors.torch.load_file(path),
        raising=False,
    )

    tracks_info = {
        "width": 1344,
        "height": 768,
        "frame_rate": 24,
        "format": "MiniMax",
        "tracks": [
            {
                "type": "task",
                "segments": [
                    {
                        "start_frame": 0,
                        "end_frame": 124,
                        "content": {"task_mode": "default", "joint_decode": joint_decode},
                    },
                    {
                        "start_frame": 124,
                        "end_frame": 243,
                        "content": {
                            "task_mode": "default",
                            "continuity_mode": "context",
                            "context_overlap_frames": 39,
                            "joint_decode": joint_decode,
                        },
                    },
                    {
                        "start_frame": 243,
                        "end_frame": 379,
                        "content": {
                            "task_mode": "default",
                            "continuity_mode": "context",
                            "joint_decode": joint_decode,
                        },
                    },
                ],
            }
        ],
    }
    if audio_locked:
        tracks_info["tracks"].append({
            "type": "audio",
            "audio_locked": True,
            "segments": [
                {"start_frame": 0, "end_frame": 379, "content": {"media_type": "audio"}},
            ],
        })

    output = module.EasyMultiTrackProject.execute(
        tracks_info=[tracks_info],
        model_loader=[{"model": _H3Model(), "clip": _Clip(), "vae": _Vae(), "audio_vae": _Vae(), "preview_vae": object()}],
        project_name=["joint-graph"],
        project_save=["new"],
        segment_start_number=[1],
        segment_count=[-1],
        seed=[42],
        sampling_plan=["light"],
        sampling_mode=_h3_sampling_mode(mode),
        upscale_by=[1],
    )
    expanded = output.expand
    by_id = {key.rsplit(".", 1)[-1]: value for key, value in expanded.items()}

    if not joint_decode:
        assert not any(name.startswith("joint_proxy_decode_") for name in by_id)
        for index, frames in enumerate((124, 119, 136)):
            assert by_id[f"decode_video_{index}"]["class_type"] == "VAEDecode"
            assert by_id[f"motion_context_trim_{index}"]["inputs"]["output_frames"] == frames
            assert f"hires_context_{index}_video_encode" not in by_id
            assert by_id[f"trim_hires_context_latent_{index}"]["inputs"]["direct_extract"] is True
            if mode == "dual":
                assert f"low_context_video_decode_{index}" not in by_id
                assert by_id[f"trim_low_context_latent_{index}"]["inputs"]["direct_extract"] is True
        return

    assert "joint_proxy_decode_0" in by_id
    assert "decode_video_0" not in by_id
    assert "joint_context_video_decode_0" not in by_id
    assert by_id["trim_hires_context_latent_0"]["inputs"]["direct_extract"] is True
    assert by_id["trim_hires_context_latent_0"]["inputs"]["context_length"] == "39"
    assert by_id["artifact_0"]["inputs"]["context_length"] == "39"
    assert "render_latent" in by_id["artifact_0"]["inputs"]

    node_types = {node["class_type"] for node in by_id.values()}
    assert not {"VAEDecode", "VAEDecodeAudio", "VAEEncode", "VAEEncodeAudio"} & node_types
    for index, start, frames, overlap in [(1, 124, 119, 39), (2, 243, 136, 22)]:
        span = by_id[f"context_length_{index}"]
        assert span["class_type"] == "easy h3ContextSampleSpan"
        assert span["inputs"]["requested_overlap"] == overlap
        assert span["inputs"]["valid_frames"] == frames

        artifact = by_id[f"artifact_{index}"]["inputs"]
        assert artifact["render_valid_frames"] == frames
        meta = json.loads(artifact["joint_metadata"])
        assert meta["timeline_end_frame_exclusive"] == start + frames
        assert meta["valid_frame_end_exclusive"] == overlap + frames
        proxy = by_id[f"joint_proxy_decode_{index}"]["inputs"]
        assert proxy["output_frames"] == frames
        assert proxy["latent"] == artifact["render_latent"]
        assert proxy["has_locked_audio"] is audio_locked
        if audio_locked:
            audio_lock = by_id[f"audio_lock_{index}"]["inputs"]
            assert audio_lock["audio"] == proxy["locked_audio"]
            assert expanded[audio_lock["prepend_frames"][0]] is span
            assert audio_lock["prepend_frames"][1] == 1
            assert meta["audio_source"] == "locked"
            assert "masked_hold" not in by_id[f"hard_motion_context_{index}"]["inputs"]
            preview_audio = by_id[f"save_video_{index}"]["inputs"]["input_mode.audio"]
            assert expanded[preview_audio[0]]["inputs"] is proxy
            assert preview_audio[1] == 1

        hires = expanded[artifact["context_latent"][0]]["inputs"]
        assert hires["latent"] == artifact["render_latent"]
        assert hires["direct_extract"] is True
        end = expanded[hires["valid_end_frames"][0]]["inputs"]
        assert end["values.a"] == frames
        assert end["values.b"] == proxy["trim_frames"]
        if audio_locked:
            assert "geiru_source" not in hires
        else:
            assert hires["geiru_join_frame"] == hires["valid_end_frames"]
            assert hires["geiru_source"] == artifact["render_latent"]

        motion = by_id[f"hard_motion_context_{index}"]["inputs"]
        parent = by_id[f"artifact_{index - 1}"]["inputs"]
        if mode == "dual":
            low = expanded[artifact["context_latent_low"][0]]["inputs"]
            assert low["latent"] != hires["latent"]
            assert low["direct_extract"] is True
            low_end = expanded[low["valid_end_frames"][0]]["inputs"]
            assert low_end["values.a"] == frames
            assert expanded[low_end["values.b"][0]]["class_type"] == "easy MiniMaxH3MotionContextHard"
            if audio_locked:
                assert "geiru_source" not in low
            else:
                assert low["geiru_source"] == artifact["render_latent"]
                assert low["geiru_join_frame"] == hires["valid_end_frames"]
            assert motion["context_latent"] == parent["context_latent_low"]
            assert by_id[f"hires_continuity_{index}"]["inputs"]["previous_hires_latent"] == parent["context_latent"]
        else:
            assert motion["context_latent"] == parent["context_latent"]


@pytest.mark.parametrize(("audio_locked", "joint_decode"), [(False, True), (False, False), (True, True)])
def test_multitrack_project_graph_snaps_free_ending_and_falls_back_for_locked_non_grid_cuts(
    monkeypatch, tmp_path, audio_locked, joint_decode,
):
    from test_minimax_node import _Clip, _Vae, _load_minimax_node

    class _H3Model:
        class _Base:
            model_config = None

        def __init__(self):
            self.model = self._Base()
            self.model.model_config = type("MiniMaxH3", (), {"unet_config": {"image_model": "minimax_h3"}})()

    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(
        sys.modules["comfy.utils"],
        "load_torch_file",
        lambda path, **_kwargs: safetensors.torch.load_file(path),
        raising=False,
    )

    # Seg0 (124) -> Seg1 (124, overlap=22 => valid_end=146 non-grid!) -> Seg2 (124, context)
    tracks_info = {
        "width": 1344,
        "height": 768,
        "frame_rate": 24,
        "format": "MiniMax",
        "tracks": [
            {
                "type": "task",
                "segments": [
                    {
                        "start_frame": 0,
                        "end_frame": 124,
                        "content": {"task_mode": "default", "joint_decode": True},
                    },
                    {
                        "start_frame": 124,
                        "end_frame": 248,
                        "content": {
                            "task_mode": "default",
                            "continuity_mode": "context",
                            "context_overlap_frames": 22,
                            "joint_decode": True,
                        },
                    },
                    {
                        "start_frame": 248,
                        "end_frame": 372,
                        "content": {
                            "task_mode": "default",
                            "continuity_mode": "context",
                            "context_overlap_frames": 22,
                            "joint_decode": True,
                        },
                    },
                ],
            }
        ],
    }

    if audio_locked:
        tracks_info["tracks"].append({
            "type": "audio",
            "audio_locked": True,
            "segments": [
                {"start_frame": 0, "end_frame": 372, "content": {"media_type": "audio"}},
            ],
        })
    for task in tracks_info["tracks"][0]["segments"]:
        task["content"]["joint_decode"] = joint_decode
    output = module.EasyMultiTrackProject.execute(
        tracks_info=[tracks_info],
        model_loader=[{"model": _H3Model(), "clip": _Clip(), "vae": _Vae(), "audio_vae": _Vae(), "preview_vae": object()}],
        project_name=["joint-nongrid"],
        project_save=["new"],
        segment_start_number=[1],
        segment_count=[-1],
        seed=[42],
        sampling_plan=["light"],
        sampling_mode=[{"sampling_mode": "single"}],
    )
    by_id = {key.rsplit(".", 1)[-1]: value for key, value in output.expand.items()}

    if not joint_decode:
        assert by_id["motion_context_trim_1"]["inputs"]["output_frames"] == 119
        assert by_id["motion_context_trim_2"]["inputs"]["output_frames"] == 136
        assert "hires_context_1_video_encode" not in by_id
        assert "hires_context_2_video_encode" not in by_id
        assert json.loads(by_id["artifact_2"]["inputs"]["joint_metadata"])["context_timeline_range"] == [243, 379]
        return

    # Seg0 is grid-aligned (124 % 17 == 5) -> direct latent extract, no official VAE decode
    assert "joint_context_video_decode_0" not in by_id
    assert by_id["trim_hires_context_latent_0"]["inputs"]["direct_extract"] is True

    if audio_locked:
        # Locked cuts stay at 124, 248 and 372.
        fallback_index, valid_end = 1, 146
    else:
        # Snap both the internal cut and the free ending.
        assert "joint_context_video_decode_1" not in by_id
        assert "joint_context_video_decode_2" not in by_id
        assert by_id["joint_proxy_decode_1"]["inputs"]["output_frames"] == 119
        assert by_id["joint_proxy_decode_2"]["inputs"]["output_frames"] == 136
        meta = json.loads(by_id["artifact_2"]["inputs"]["joint_metadata"])
        assert meta["video_cut_aligned"] is True
        assert meta["timeline_end_frame_exclusive"] == 379
        return
    assert by_id[f"joint_context_video_decode_{fallback_index}"]["class_type"] == "VAEDecode"
    meta = json.loads(by_id[f"artifact_{fallback_index}"]["inputs"]["joint_metadata"])
    assert meta["video_cut_aligned"] is False
    assert meta["valid_frame_end_exclusive"] == valid_end
    assert meta["timeline_end_frame_exclusive"] == 248


def test_multitrack_project_resume_rejects_insufficient_saved_context_frames(
    monkeypatch, tmp_path
):
    import safetensors.torch
    from test_minimax_node import _Clip, _Vae, _load_minimax_node

    class _H3Model:
        class _Base:
            model_config = None

        def __init__(self):
            self.model = self._Base()
            self.model.model_config = type("MiniMaxH3", (), {"unet_config": {"image_model": "minimax_h3"}})()

    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(
        sys.modules["comfy.utils"],
        "load_torch_file",
        lambda path, **_kwargs: safetensors.torch.load_file(path),
        raising=False,
    )

    project_dir = tmp_path / "easy_media" / "projects" / "resume-short-ctx"
    project_dir.mkdir(parents=True)
    # Save a 22-frame (7-step) context latent for segment 0
    ctx_path = project_dir / "context_latent_0_1.safetensors"
    safetensors.torch.save_file({"samples.0": torch.zeros((1, 24, 7, 4, 4))}, str(ctx_path))
    manifest = {
        "name": "resume-short-ctx",
        "segments": {
            "0": {
                "active_generation": 1,
                "generations": {
                    "1": {
                        "video": "video_0_1.mp4",
                        "context_latent": "context_latent_0_1.safetensors",
                        "context_timeline_range": [0, 124],
                    }
                },
            }
        },
    }
    (project_dir / "project.json").write_text(json.dumps(manifest), encoding="utf-8")

    tracks_info = {
        "width": 1344,
        "height": 768,
        "frame_rate": 24,
        "format": "MiniMax",
        "tracks": [
            {
                "type": "task",
                "segments": [
                    {"start_frame": 0, "end_frame": 124, "content": {"task_mode": "default"}},
                    {
                        "start_frame": 124,
                        "end_frame": 248,
                        "content": {
                            "task_mode": "default",
                            "continuity_mode": "context",
                            "context_overlap_frames": 56,
                        },
                    },
                ],
            }
        ],
    }

    with pytest.raises(ValueError, match="56-frame overlap.*only saved 22 context frames"):
        module.EasyMultiTrackProject.execute(
            tracks_info=[tracks_info],
            model_loader=[{"model": _H3Model(), "clip": _Clip(), "vae": _Vae(), "audio_vae": _Vae()}],
            project_name=["resume-short-ctx"],
            project_save=["override"],
            segment_start_number=[2],
            segment_count=[1],
            seed=[42],
            sampling_plan=["light"],
            sampling_mode=[{"sampling_mode": "single"}],
        )
