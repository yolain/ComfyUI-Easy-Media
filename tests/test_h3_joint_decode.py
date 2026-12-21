"""Phase 3 tests: Joint decode planner, phase-aware chain stitch, BigVGAN Halo, cache, and lazy Combine."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest
import safetensors.torch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from modules.motion_context.joint_decode import (
    MISSING_LOADER_ERROR,
    JointClipDescriptor,
    compute_upstream_loader_signature,
    decode_audio_latent_halo,
    encode_decoded_group_to_mp4,
    joint_cache_paths,
    lookup_joint_group_cache,
    plan_joint_decode_groups,
    save_joint_group_cache_metadata,
    stitch_joint_group_latents,
    validate_official_decoders,
)
from modules.motion_context.planner import h3_audio_sample_range, h3_steps_for_frames


def _clip(
    tmp_path: Path,
    idx: int,
    *,
    gen: int = 1,
    t_start: int = 0,
    duration: int = 124,
    joint: bool = True,
    continuity: str = "context",
    parent_seg: int | None = None,
    parent_gen: int | None = None,
    valid_start: int = 0,
    valid_end: int | None = None,
    overlap: int = 0,
    aligned: bool = True,
    audio_locked: bool = False,
    audio_source: str | None = None,
    has_windows: bool = False,
    video_vae_id: str = "vae-v1",
    audio_vae_id: str = "avae-v1",
    create_latent: bool = True,
    source_start: int = 0,
    source_end: int | None = None,
    stream_hw: tuple[int, int] = (4, 4),
    stream_dtype: str = "float32",
) -> JointClipDescriptor:
    latent_path: Path | None = None
    if create_latent:
        latent_path = tmp_path / f"render_latent_{idx}_{gen}.safetensors"
        latent_path.write_bytes(f"latent-{idx}-{gen}".encode("utf-8"))
    video_path = tmp_path / f"video_{idx}_{gen}.mp4"
    video_path.write_bytes(b"mp4")
    v_end = valid_end if valid_end is not None else (valid_start + duration)
    s_end = source_end if source_end is not None else duration
    return JointClipDescriptor(
        segment_index=idx,
        generation_id=gen,
        timeline_start_frame=t_start,
        timeline_end_frame=t_start + (s_end - source_start),
        source_start_frame=source_start,
        source_end_frame=s_end,
        source_frame_count=duration,
        video_path=video_path,
        locked_audio_path=(tmp_path / f"audio_{idx}_{gen}.wav") if audio_locked else None,
        audio_locked=audio_locked,
        joint_decode=joint,
        continuity_mode=continuity,
        has_windows=has_windows,
        render_latent_path=latent_path,
        render_latent_hash=f"hash-{idx}-{gen}" if create_latent else "",
        render_latent_streams=(
            {"shape": [1, 24, 37, stream_hw[0], stream_hw[1]], "dtype": stream_dtype},
        ),
        parent_segment_index=parent_seg,
        parent_generation_id=parent_gen,
        parent_render_latent_hash=f"hash-{parent_seg}-{parent_gen}" if parent_seg is not None else "",
        valid_frame_start=valid_start,
        valid_frame_end_exclusive=v_end,
        requested_overlap_frames=overlap,
        actual_overlap_frames=overlap,
        valid_start_video_step=h3_steps_for_frames(overlap) if overlap > 0 else 0,
        valid_end_video_step=h3_steps_for_frames(v_end) if aligned else 0,
        video_cut_aligned=aligned,
        audio_source=audio_source or ("locked" if audio_locked else "generated"),
        video_vae_id=video_vae_id,
        audio_vae_id=audio_vae_id,
        preview_decoder="tae" if joint else "official",
    )


def _make_av_latent(video_steps: int, audio_ticks: int, *, fill_offset: float = 0.0) -> dict:
    # Distinct per-step values so stitching slices are verified to exact token indices.
    v = torch.arange(video_steps, dtype=torch.float32).view(1, 1, video_steps, 1, 1)
    v = (v + fill_offset).expand(1, 24, video_steps, 2, 2).clone()
    a = torch.arange(audio_ticks, dtype=torch.float32).view(1, 1, 1, audio_ticks)
    a = (a + fill_offset).expand(1, 32, 2, audio_ticks).clone()
    return {"samples": (v, a)}


# --- DEC-01: Phase-aligned chain grouping & stitching ---


def test_sampling_detail_metadata_is_reported_without_changing_decode_cache(tmp_path):
    clip = _clip(tmp_path, 0)
    options = dict(width=64, height=64, fps=24.0)
    baseline = plan_joint_decode_groups("demo", [clip], **options)
    setting = {"first_segment_index": 0, "tail_noise": 0.02}
    experiment = plan_joint_decode_groups("demo", [replace(clip, context_detail=setting)], **options)
    assert baseline.groups[0].cache_key == experiment.groups[0].cache_key
    assert "context_detail" not in baseline.to_report()["groups"][0]
    assert experiment.to_report()["groups"][0]["context_detail"] == [{"segment_index": 0, **setting}]


@pytest.mark.parametrize(("overlap", "hold_full_prefix"), [(5, True), (22, False), (22, True)])
def test_locked_audio_chain_verifies_entire_video_prefix(tmp_path, overlap, hold_full_prefix):
    from utils.h3_project import h3_artifact_file_sha256, matching_h3_parent_render_hash

    parent = _clip(tmp_path, 0, duration=175, continuity="shot", audio_locked=True)
    child = _clip(
        tmp_path, 1, t_start=175, duration=153, valid_start=overlap, overlap=overlap,
        parent_seg=0, parent_gen=1, audio_locked=True,
    )
    parent_video = torch.arange(24 * 52 * 4 * 4, dtype=torch.float32).reshape(1, 24, 52, 4, 4)
    parent_audio = torch.zeros(1, 32, 2, 292)
    safetensors.torch.save_file({"samples.0": parent_video, "samples.1": parent_audio}, parent.render_latent_path)
    parent = replace(parent, render_latent_hash=h3_artifact_file_sha256(parent.render_latent_path))
    current_video = torch.zeros_like(parent_video)
    prefix_steps = child.valid_start_video_step
    copied_steps = prefix_steps if hold_full_prefix else 2
    current_video[:, :, prefix_steps - copied_steps:prefix_steps] = parent_video[:, :, -copied_steps:]
    current_audio = torch.ones_like(parent_audio)

    verified = matching_h3_parent_render_hash(
        tmp_path,
        {
            "joint_decode": True, "video_cut_aligned": True,
            "render_latent": parent.render_latent_path.name, "render_latent_hash": parent.render_latent_hash,
            "valid_end_video_step": parent.valid_end_video_step,
        },
        {"audio_source": "locked", "valid_start_video_step": prefix_steps},
        {"samples": (current_video, current_audio)},
    )
    assert bool(verified) is hold_full_prefix
    plan = plan_joint_decode_groups(
        "demo", [parent, replace(child, parent_render_latent_hash=verified or "")],
        width=64, height=64, fps=24.0,
    )
    if hold_full_prefix:
        assert [group.mode for group in plan.groups] == ["joint_chain"]
    else:
        assert [group.mode for group in plan.groups] == ["formal_vae_halo", "formal_vae_halo"]
        assert "unverified_overlap_prefix" in plan.groups[1].break_reasons


def test_dec01_two_segment_124_plus_124_stitches_into_one_chain(tmp_path):
    c0 = _clip(tmp_path, 0, t_start=0, duration=124, continuity="shot", valid_start=0, valid_end=124, aligned=True)
    c1 = _clip(
        tmp_path, 1, t_start=124, duration=124, continuity="context",
        parent_seg=0, parent_gen=1, valid_start=22, valid_end=146, overlap=22, aligned=False,
    )
    plan = plan_joint_decode_groups("demo", [c0, c1], width=1344, height=768, fps=24.0)
    assert plan.errors == ()
    assert len(plan.groups) == 1
    group = plan.groups[0]
    assert group.mode == "joint_chain"
    assert [c.segment_index for c in group.clips] == [0, 1]
    assert group.total_frames == 248

    # A: 37 tokens (124f); B: 47 tokens (158f, overlap 7 tokens + 40 new tokens) -> 37 + 40 = 77 tokens (260f)
    lat0 = _make_av_latent(37, 207, fill_offset=1000.0)
    lat1 = _make_av_latent(47, 264, fill_offset=2000.0)
    stitched = stitch_joint_group_latents(group, [lat0, lat1], fps_num=24, fps_den=1)
    assert stitched.video.shape == (1, 24, 77, 2, 2)
    assert stitched.crop_start_frame == 0
    assert stitched.crop_end_frame == 248
    assert stitched.total_valid_frames == 248
    # Token 36 came from A[36], token 37 came from B[7] (phase 2 preserved!)
    assert stitched.video[0, 0, 36, 0, 0].item() == 1036.0
    assert stitched.video[0, 0, 37, 0, 0].item() == 2007.0
    assert stitched.video[0, 0, 76, 0, 0].item() == 2046.0


def test_dec01_four_segment_aligned_chain_124_119_119_124_overlap39(tmp_path):
    # A(124) + B(119, ov=39 => valid=[39,158) aligned!) + C(119, ov=39) + D(124, ov=39 => valid=[39,163))
    c0 = _clip(tmp_path, 0, t_start=0, duration=124, continuity="shot", valid_start=0, valid_end=124, aligned=True)
    c1 = _clip(tmp_path, 1, t_start=124, duration=119, continuity="context", parent_seg=0, parent_gen=1, valid_start=39, valid_end=158, overlap=39, aligned=True)
    c2 = _clip(tmp_path, 2, t_start=243, duration=119, continuity="context", parent_seg=1, parent_gen=1, valid_start=39, valid_end=158, overlap=39, aligned=True)
    c3 = _clip(tmp_path, 3, t_start=362, duration=124, continuity="context", parent_seg=2, parent_gen=1, valid_start=39, valid_end=163, overlap=39, aligned=False)

    plan = plan_joint_decode_groups("demo", [c0, c1, c2, c3], width=1344, height=768, fps=24.0)
    assert plan.errors == ()
    assert len(plan.groups) == 1
    group = plan.groups[0]
    assert group.mode == "joint_chain"
    assert [c.segment_index for c in group.clips] == [0, 1, 2, 3]
    assert group.total_frames == 486

    # Video steps: A(37) + B(47-12=35) + C(47-12=35) + D(52-12=40) = 147 steps (498 frames)
    stitched = stitch_joint_group_latents(
        group,
        [
            _make_av_latent(37, 207, fill_offset=100.0),
            _make_av_latent(52, 292, fill_offset=200.0),
            _make_av_latent(52, 292, fill_offset=300.0),
            _make_av_latent(52, 292, fill_offset=400.0),
        ],
        fps_num=24,
        fps_den=1,
    )
    assert stitched.video.shape[2] == 147
    assert stitched.crop_start_frame == 0
    assert stitched.crop_end_frame == 486
    # Verify exact join tokens at indices 37, 72, 107 (all phase 2!)
    assert stitched.video[0, 0, 36, 0, 0].item() == 136.0
    assert stitched.video[0, 0, 37, 0, 0].item() == 212.0
    assert stitched.video[0, 0, 71, 0, 0].item() == 246.0
    assert stitched.video[0, 0, 72, 0, 0].item() == 312.0
    assert stitched.video[0, 0, 106, 0, 0].item() == 346.0
    assert stitched.video[0, 0, 107, 0, 0].item() == 412.0

    # AV-01: verify exact cumulative audio sample count matches 486 frames @ 24fps, 32kHz (648000 samples exact!)
    assert stitched.audio is not None
    assert stitched.audio_crop_start_sample == 0
    assert stitched.audio_crop_end_sample == 648000
    assert stitched.audio.shape[-1] * 800 >= stitched.audio_crop_end_sample
    # Interior ticks: A=207, B=405-207=198, C=603-405=198 -> boundary at 207, 405, 603
    assert stitched.audio[0, 0, 0, 206].item() == 100.0 + 206
    assert stitched.audio[0, 0, 0, 207].item() == 200.0 + 65  # 39 * 40 / 24 = 65 exact!
    assert stitched.audio[0, 0, 0, 405].item() == 300.0 + 65
    assert stitched.audio[0, 0, 0, 603].item() == 400.0 + 65


# --- DEC-02: Non-grid, shot, drift, lineage, trim, and missing render_latent boundaries ---


def test_dec02_non_grid_valid_end_146_breaks_chain_into_formal_vae_halo(tmp_path):
    # A(124) + B(124, ov=22 => valid_end=146 non-grid) -> C(124, ov=22)
    c0 = _clip(tmp_path, 0, t_start=0, duration=124, continuity="shot", valid_start=0, valid_end=124, aligned=True)
    c1 = _clip(tmp_path, 1, t_start=124, duration=124, continuity="context", parent_seg=0, parent_gen=1, valid_start=22, valid_end=146, overlap=22, aligned=False)
    c2 = _clip(tmp_path, 2, t_start=248, duration=124, continuity="context", parent_seg=1, parent_gen=1, valid_start=22, valid_end=146, overlap=22, aligned=False)

    plan = plan_joint_decode_groups("demo", [c0, c1, c2], width=1344, height=768, fps=24.0)
    assert plan.errors == ()
    assert len(plan.groups) == 2
    assert plan.groups[0].mode == "joint_chain"
    assert [c.segment_index for c in plan.groups[0].clips] == [0, 1]
    assert plan.groups[1].mode == "formal_vae_halo"
    assert [c.segment_index for c in plan.groups[1].clips] == [2]
    assert "non_grid_valid_end:146" in plan.groups[1].break_reasons

    # C decodes its own full latent [0..47) with [0,22) Halo and crops [22, 146)
    stitched_c = stitch_joint_group_latents(plan.groups[1], [_make_av_latent(47, 264)])
    assert stitched_c.video.shape[2] == 47
    assert stitched_c.crop_start_frame == 22
    assert stitched_c.crop_end_frame == 146
    assert stitched_c.total_valid_frames == 124


def test_unverified_prefix_uses_parent_history_without_replacing_the_child_prefix(tmp_path):
    parent = _clip(tmp_path, 0, t_start=0, duration=124, continuity="shot", audio_locked=True)
    child = replace(_clip(
        tmp_path, 1, t_start=124, duration=119, parent_seg=0, parent_gen=1,
        valid_start=22, overlap=22, audio_locked=True,
    ), parent_render_latent_hash="")
    plan = plan_joint_decode_groups("demo", [parent, child], width=64, height=64, fps=24)
    group = plan.groups[1]
    assert group.mode == "formal_vae_halo"
    assert group.break_reasons == ("unverified_overlap_prefix",)
    assert group.leading_video_context == parent
    assert group.leading_video_steps == 30

    parent_latent = _make_av_latent(37, 207)
    child_latent = _make_av_latent(42, 235, fill_offset=100)
    stitched = stitch_joint_group_latents(group, [child_latent], leading_video_latent=parent_latent)
    assert torch.equal(stitched.video[:, :, :30], parent_latent["samples"][0][:, :, :30])
    assert torch.equal(stitched.video[:, :, 30:], child_latent["samples"][0])
    assert (stitched.crop_start_frame, stitched.crop_end_frame) == (124, 243)
    assert stitched.audio is None

    other_parent = replace(parent, render_latent_hash="changed")
    updated = plan_joint_decode_groups("demo", [other_parent, child], width=64, height=64, fps=24)
    assert group.cache_key != updated.groups[1].cache_key


def test_dec02_breaks_on_shot_drift_lineage_trim_and_missing_render_latent(tmp_path):
    c0 = _clip(tmp_path, 0, t_start=0, duration=124, continuity="shot", valid_start=0, valid_end=124, aligned=True)
    c1_drift = _clip(tmp_path, 1, t_start=124, duration=119, continuity="context_drift", parent_seg=0, parent_gen=1, valid_start=22, valid_end=141, overlap=22, aligned=True)
    c2_lineage = _clip(tmp_path, 2, t_start=243, duration=119, continuity="context", parent_seg=1, parent_gen=99, valid_start=22, valid_end=141, overlap=22, aligned=True)
    c3_shot = _clip(tmp_path, 3, t_start=362, duration=124, continuity="shot", valid_start=0, valid_end=124, aligned=True)
    c4_trimmed = _clip(tmp_path, 4, t_start=486, duration=124, continuity="context", parent_seg=3, parent_gen=1, valid_start=22, valid_end=146, overlap=22, aligned=False, source_start=5)

    plan = plan_joint_decode_groups(
        "demo", [c0, c1_drift, c2_lineage, c3_shot, c4_trimmed], width=1344, height=768, fps=24.0
    )
    assert plan.errors == ()
    assert [g.mode for g in plan.groups] == ["formal_vae_halo"] * 5
    assert "continuity_mode:context_drift" in plan.groups[1].break_reasons
    assert "lineage_generation_mismatch:99!=1" in plan.groups[2].break_reasons
    assert "continuity_mode:shot" in plan.groups[3].break_reasons
    assert "trimmed_boundary" in plan.groups[4].break_reasons

    no_parent = replace(c4_trimmed, source_start_frame=0, parent_generation_id=None)
    no_parent_plan = plan_joint_decode_groups("demo", [c3_shot, no_parent], width=1344, height=768, fps=24.0)
    assert no_parent_plan.groups[1].break_reasons == ("missing_parent_generation",)

    # Missing render_latent MUST produce an explicit error — NEVER silently export TAE preview!
    c_missing = _clip(tmp_path, 5, joint=True, create_latent=False)
    err_plan = plan_joint_decode_groups("demo", [c_missing], width=1344, height=768, fps=24.0)
    assert len(err_plan.errors) == 1
    assert "render_latent" in err_plan.errors[0]


# --- DEC-03: BigVGAN Halo windowed decode matches full single-pass decode ---


def test_dec03_bigvgan_halo_matches_full_decode_without_boundary_discontinuity():
    # A local shift-invariant 1D conv + upsampler (receptive field = 3 ticks <= halo=4)
    # mirrors BigVGAN's causal/local convolutional structure.
    torch.manual_seed(0)
    conv = torch.nn.Conv1d(32, 8, kernel_size=3, padding=1, bias=True)
    conv.eval()

    class _LocalBigVGAN:
        def decode(self, z: torch.Tensor) -> torch.Tensor:
            # z: [B, 32, 2, T] -> [B, 2, T * 8]
            b, c, s, t = z.shape
            x = z.permute(0, 2, 1, 3).reshape(b * s, c, t)
            y = torch.tanh(conv(x))  # [b*s, 8, t]
            return y.permute(0, 2, 1).reshape(b, s, t * 8)

    audio_vae = _LocalBigVGAN()
    audio_latent = torch.randn((1, 32, 2, 30), dtype=torch.float32)

    full = audio_vae.decode(audio_latent)
    halo = decode_audio_latent_halo(
        audio_vae,
        audio_latent,
        core_ticks=8,
        halo_ticks=4,
        hop_length=8,
    )
    assert halo.shape == full.shape
    torch.testing.assert_close(halo, full, atol=1e-6, rtol=1e-6)

    # Also verify exact sample cropping works across window boundaries
    cropped = decode_audio_latent_halo(
        audio_vae,
        audio_latent,
        crop_start_sample=13,
        crop_end_sample=197,
        core_ticks=8,
        halo_ticks=4,
        hop_length=8,
    )
    assert cropped.shape == (1, 2, 184)
    torch.testing.assert_close(cropped, full[:, :, 13:197], atol=1e-6, rtol=1e-6)


# --- LOADER-01..04 & CACHE-01: Lazy Combine, official VAE validation, cache hit & invalidation ---


def _setup_joint_project_on_disk(
    tmp_path: Path,
    *,
    joint: bool = True,
    audio_locked: bool = False,
    video_vae_id: str = "vae-fp-1",
    audio_vae_id: str = "avae-fp-1",
) -> Path:
    project_dir = tmp_path / "easy_media" / "projects" / "joint-combine"
    project_dir.mkdir(parents=True, exist_ok=True)
    # Create tiny real MP4 stubs (ffprobe is monkeypatched in tests)
    for idx in (0, 1):
        (project_dir / f"video_{idx}_1.mp4").write_bytes(f"proxy-{idx}".encode("utf-8"))
        if audio_locked:
            (project_dir / f"audio_{idx}_1.wav").write_bytes(b"RIFF-wav")
        if joint:
            # Seg 0: 7 tokens (22 frames), Seg 1: 12 tokens (39 frames, overlap=5? Use 22f=7 steps for real grid!)
            # Seg 0 valid=[0, 22) (7 steps, aligned 22 % 17 == 5!), Seg 1 valid=[22, 44) (overlap=22 => 7 steps, total 17 steps = 56f)
            steps = 7 if idx == 0 else 17
            ticks = 37 if idx == 0 else 94
            v = torch.full((1, 24, steps, 2, 2), float(idx + 1), dtype=torch.float32)
            a = torch.full((1, 32, 2, ticks), float(idx + 1) * 0.1, dtype=torch.float32)
            safetensors.torch.save_file(
                {"samples.0": v, "samples.1": a},
                str(project_dir / f"render_latent_{idx}_1.safetensors"),
            )

    from utils.h3_project import h3_artifact_file_sha256

    gen0 = {
        "video": "video_0_1.mp4",
        "continuity_mode": "shot",
        "updated_at": 100.0,
        **({"locked_audio": "audio_0_1.wav"} if audio_locked else {}),
    }
    gen1 = {
        "video": "video_1_1.mp4",
        "continuity_mode": "context",
        "updated_at": 101.0,
        **({"locked_audio": "audio_1_1.wav"} if audio_locked else {}),
    }
    if joint:
        gen0.update({
            "joint_decode": True,
            "preview_decoder": "tae",
            "render_latent": "render_latent_0_1.safetensors",
            "render_latent_hash": h3_artifact_file_sha256(project_dir / "render_latent_0_1.safetensors"),
            "render_latent_summary": {"streams": [{"shape": [1, 24, 7, 2, 2], "dtype": "float32"}]},
            "valid_frame_start": 0,
            "valid_frame_end_exclusive": 22,
            "requested_overlap_frames": 0,
            "actual_overlap_frames": 0,
            "valid_start_video_step": 0,
            "valid_end_video_step": 7,
            "video_cut_aligned": True,
            "audio_source": "locked" if audio_locked else "generated",
            "video_vae_id": video_vae_id,
            "audio_vae_id": audio_vae_id,
        })
        gen1.update({
            "joint_decode": True,
            "preview_decoder": "tae",
            "render_latent": "render_latent_1_1.safetensors",
            "render_latent_hash": h3_artifact_file_sha256(project_dir / "render_latent_1_1.safetensors"),
            "render_latent_summary": {"streams": [{"shape": [1, 24, 17, 2, 2], "dtype": "float32"}]},
            "parent_segment_index": 0,
            "parent_generation_id": 1,
            "parent_render_latent_hash": gen0["render_latent_hash"],
            "valid_frame_start": 22,
            "valid_frame_end_exclusive": 44,
            "requested_overlap_frames": 22,
            "actual_overlap_frames": 22,
            "valid_start_video_step": 7,
            "valid_end_video_step": 14,
            "video_cut_aligned": False,
            "audio_source": "locked" if audio_locked else "generated",
            "video_vae_id": video_vae_id,
            "audio_vae_id": audio_vae_id,
        })

    manifest = {
        "name": "joint-combine",
        "width": 32,
        "height": 32 if False else 64,
        "fps": 24,
        "updated_at": 101.0,
        "task_segments": [
            {"index": 0, "start_frame": 0, "end_frame": 22, "audio_locked": audio_locked, **({"joint_decode": True} if joint else {})},
            {"index": 1, "start_frame": 22, "end_frame": 44, "audio_locked": audio_locked, **({"joint_decode": True} if joint else {})},
        ],
        "segments": {
            "0": {"active_generation": 1, "continuity_mode": "shot", "updated_at": 100.0, "generations": {"1": gen0}},
            "1": {"active_generation": 1, "continuity_mode": "context", "updated_at": 101.0, "generations": {"1": gen1}},
        },
    }
    (project_dir / "project.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return project_dir


def test_loader01_non_joint_project_never_requests_lazy_model_loader(monkeypatch, tmp_path):
    from test_minimax_node import _load_minimax_node

    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(
        sys.modules["easy_media.utils.video"],
        "ffprobe_info",
        lambda _path: {"has_video": True, "frame_count": 22, "fps": 24.0, "width": 32, "height": 64},
        raising=False,
    )
    _setup_joint_project_on_disk(tmp_path, joint=False)

    prompt = {
        "10": {"class_type": "easy fastModelLoader", "inputs": {"vae_name": "h3_vae.safetensors"}},
        "20": {"class_type": "easy multitrackProjectVideoCombine", "inputs": {"model_loader": ["10", 0]}},
    }
    module.EasyMultiTrackProjectVideoCombine.hidden = types.SimpleNamespace(
        unique_id="20", prompt=prompt, extra_pnginfo=None
    )

    # Even with model_loader connected, non-joint project returns [] (lazy skip!)
    needed = module.EasyMultiTrackProjectVideoCombine.check_lazy_status(
        "joint-combine", {"project_name": "joint-combine", "clips": []}, model_loader=None
    )
    assert needed == []


def _attach_render_conditioning(project_dir: Path) -> Path:
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text())
    conditioning = project_dir / "render_conditioning_0_1.safetensors"
    conditioning.write_bytes(b"conditioning")
    manifest["segments"]["0"]["generations"]["1"]["render_conditioning"] = conditioning.name
    manifest_path.write_text(json.dumps(manifest))
    return conditioning


def test_loader02_unconnected_joint_combine_returns_empty_lazy_and_raises_clean_error(monkeypatch, tmp_path):
    from test_minimax_node import _load_minimax_node

    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(
        sys.modules["easy_media.utils.video"],
        "ffprobe_info",
        lambda _path: {"has_video": True, "frame_count": 22, "fps": 24.0, "width": 32, "height": 64},
        raising=False,
    )
    conditioning = _attach_render_conditioning(_setup_joint_project_on_disk(tmp_path, joint=True))

    # Unconnected model_loader in prompt!
    prompt = {
        "20": {"class_type": "easy multitrackProjectVideoCombine", "inputs": {}},
    }
    module.EasyMultiTrackProjectVideoCombine.hidden = types.SimpleNamespace(
        unique_id="20", prompt=prompt, extra_pnginfo=None
    )

    # CRITICAL: check_lazy_status MUST return [] so ComfyUI's make_input_strong_link does NOT raise NodeInputError!
    assert (
        module.EasyMultiTrackProjectVideoCombine.check_lazy_status(
            "joint-combine", {"project_name": "joint-combine", "clips": []}, model_loader=None
        )
        == []
    )

    # execute() MUST raise the clean Chinese error instead of silently exporting TAE proxies!
    with pytest.raises(ValueError, match=MISSING_LOADER_ERROR):
        module.EasyMultiTrackProjectVideoCombine.execute(
            "joint-combine", {"project_name": "joint-combine", "clips": []}, model_loader=None
        )

    assert conditioning.is_file()

    # Also verify TAE/preview VAE is explicitly rejected as official decoder
    class _TinyTAE:
        is_preview_vae = True

        def decode(self, z):
            return z

    with pytest.raises(ValueError, match="禁止使用 TAE"):
        validate_official_decoders({"vae": _TinyTAE()}, needs_audio_vae=False)


@pytest.mark.parametrize("fast_loader", [False, True])
def test_loader03_and_cache01_lazy_decode_cache_hit_and_invalidation(monkeypatch, tmp_path, fast_loader):
    from test_minimax_node import _load_minimax_node

    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(
        sys.modules["comfy.utils"],
        "load_torch_file",
        lambda path, **_kwargs: safetensors.torch.load_file(path),
        raising=False,
    )
    monkeypatch.setattr(
        sys.modules["easy_media.utils.video"],
        "ffprobe_info",
        lambda _path: {"has_video": True, "frame_count": 22, "fps": 24.0, "width": 32, "height": 64},
        raising=False,
    )

    merged_calls: list[list[dict]] = []

    def _fake_merge(segments, total_length, fps, width, height, *, on_progress):
        on_progress(total_length)
        merged_calls.append(segments)
        out = tmp_path / f"merged_{len(merged_calls)}.mp4"
        out.write_bytes(b"merged-mp4")
        return str(out)

    monkeypatch.setattr(
        sys.modules["easy_media.utils.video"],
        "merge_video_track_with_ffmpeg",
        _fake_merge,
        raising=False,
    )

    # Stub encode_decoded_group_to_mp4 so test doesn't depend on system libx264 timing,
    # while still consuming the video/audio iterators to verify real decoding!
    encoded_frames_seen: list[int] = []
    encoded_audio_samples_seen: list[int] = []

    def _fake_encode(video_chunks, *, destination, fps, expected_frames, audio_chunks=None, **_kwargs):
        total_f = sum(chunk.shape[0] for chunk in video_chunks)
        encoded_frames_seen.append(total_f)
        if audio_chunks is not None:
            encoded_audio_samples_seen.append(sum(chunk.shape[-1] for chunk in audio_chunks))
        assert total_f == expected_frames
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(f"decoded-{total_f}".encode("utf-8"))
        return destination

    jd_mod = sys.modules["easy_media.modules.motion_context.joint_decode"]
    monkeypatch.setattr(jd_mod, "encode_decoded_group_to_mp4", _fake_encode)

    project_dir = _setup_joint_project_on_disk(tmp_path, joint=True, audio_locked=False)

    vae_calls = 0
    audio_calls = 0

    class _OfficialVideoVAE(torch.nn.Module):
        clip_length = 17
        noncausal = False

        def __init__(self, tag: str):
            super().__init__()
            self.register_buffer("decoder_weights", torch.full((24,), 1.0 if tag == "v1" else 2.0))
            self.latents_mean = torch.zeros(24)
            self.latents_std = torch.ones(24)

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            nonlocal vae_calls
            vae_calls += 1
            # Return [1, T_px, 64, 32, 3] in [0, 1] matching h3_pixel_frames(z.shape[2])
            t_px = ((z.shape[2] - 2) // 5) * 17 + 5
            return torch.full((1, t_px, 64, 32, 3), 0.5, dtype=torch.float32)

    class _OfficialAudioVAE(torch.nn.Module):
        sample_rate = 32000
        hop_length = 800

        def __init__(self):
            super().__init__()
            self.register_buffer("decoder_weights", torch.ones(1))

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            nonlocal audio_calls
            audio_calls += 1
            return torch.zeros((1, 2, z.shape[-1] * 800), dtype=torch.float32)

    vae_file = tmp_path / "h3_vae.safetensors"
    vae_file.write_bytes(b"v1")
    monkeypatch.setattr(module.folder_paths, "get_full_path", lambda _category, name: str(tmp_path / name), raising=False)
    prompt = {
        "9": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file.name}},
        "10": {"class_type": "easy modelLoaderPack", "inputs": {"vae": ["9", 0]}},
        "20": {"class_type": "easy multitrackProjectVideoCombine", "inputs": {"model_loader": ["10", 0]}},
    }
    if fast_loader:
        prompt["9"] = {"class_type": "fast h3Loader", "inputs": {"VAE": vae_file.name, "音频VAE": "None"}}
        prompt["11"] = {"class_type": "fast lorasLoader", "inputs": {"模型加载器": ["9", 0]}}
        prompt["12"] = {"class_type": "fast h3VRAMOptimization", "inputs": {"模型加载器": ["11", 0]}}
        prompt["10"] = {"class_type": "fast modelSparseAttention", "inputs": {"模型加载器": ["12", 0]}}
    module.EasyMultiTrackProjectVideoCombine.hidden = types.SimpleNamespace(
        unique_id="20", prompt=prompt, extra_pnginfo=None
    )

    conditioning = _attach_render_conditioning(project_dir)
    manifest_path = project_dir / "project.json"

    # 1) Cache MISS -> check_lazy_status requests ["model_loader"]
    assert module.EasyMultiTrackProjectVideoCombine.check_lazy_status(
        "joint-combine", {"project_name": "joint-combine", "clips": []}, model_loader=None
    ) == ["model_loader"]

    fp_v1 = module.EasyMultiTrackProjectVideoCombine.fingerprint_inputs(
        "joint-combine", {"project_name": "joint-combine", "clips": []}
    )

    # 2) Execute with model_loader -> decodes stitched chain once (44 frames!), writes cache + report
    loader_v1 = {"vae": _OfficialVideoVAE("v1"), "audio_vae": _OfficialAudioVAE()}
    module.EasyMultiTrackProjectVideoCombine.execute(
        "joint-combine", {"project_name": "joint-combine", "clips": []}, model_loader=loader_v1
    )
    assert vae_calls == 1
    assert audio_calls == 1
    assert not conditioning.exists()
    assert "render_conditioning" not in json.loads(manifest_path.read_text())["segments"]["0"]["generations"]["1"]
    assert encoded_frames_seen == [44]
    assert len(merged_calls[-1]) == 1  # single continuous joint chain MP4 passed to FFmpeg!
    report_path = project_dir / ".joint_decode_cache" / "joint_decode_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["groups"][0]["mode"] == "joint_chain"
    assert report["results"][0]["status"] == "decoded"

    # 3) Second Combine with SAME upstream prompt -> cache HIT -> check_lazy_status returns []!
    assert (
        module.EasyMultiTrackProjectVideoCombine.check_lazy_status(
            "joint-combine", {"project_name": "joint-combine", "clips": []}, model_loader=None
        )
        == []
    )
    # execute(model_loader=None) hits cache without calling VAE again!
    module.EasyMultiTrackProjectVideoCombine.execute(
        "joint-combine", {"project_name": "joint-combine", "clips": []}, model_loader=None
    )
    assert vae_calls == 1
    assert audio_calls == 1
    report2 = json.loads(report_path.read_text(encoding="utf-8"))
    assert report2["results"][0]["status"] == "cache_hit"

    if fast_loader:
        # The same verified files can be resolved elsewhere in the graph
        # before Combine sees them, with a different runtime fingerprint.
        module.EasyMultiTrackProjectVideoCombine.execute(
            "joint-combine", {"project_name": "joint-combine", "clips": []},
            model_loader={"vae": _OfficialVideoVAE("v2"), "audio_vae": _OfficialAudioVAE()},
        )
        assert vae_calls == audio_calls == 1

    # 4) Damaged nonempty cache files must miss, even with the same size.
    data = {"project_name": "joint-combine", "clips": []}
    cached = next((project_dir / ".joint_decode_cache").glob("*.mp4"))
    before_damage = module.EasyMultiTrackProjectVideoCombine.fingerprint_inputs("joint-combine", data)
    cached.write_bytes(b"x" * cached.stat().st_size)
    assert module.EasyMultiTrackProjectVideoCombine.check_lazy_status("joint-combine", data) == ["model_loader"]
    assert module.EasyMultiTrackProjectVideoCombine.fingerprint_inputs("joint-combine", data) != before_damage
    module.EasyMultiTrackProjectVideoCombine.execute("joint-combine", data, model_loader=loader_v1)
    assert vae_calls == audio_calls == 2

    # 5) Replacing same-named VAE contents and changing only the weight values invalidates the cache.
    vae_file.write_bytes(b"v2")
    fp_v2 = module.EasyMultiTrackProjectVideoCombine.fingerprint_inputs(
        "joint-combine", {"project_name": "joint-combine", "clips": []}
    )
    assert fp_v2 != fp_v1
    assert module.EasyMultiTrackProjectVideoCombine.check_lazy_status(
        "joint-combine", {"project_name": "joint-combine", "clips": []}, model_loader=None
    ) == ["model_loader"]

    loader_v2 = {"vae": _OfficialVideoVAE("v2"), "audio_vae": _OfficialAudioVAE()}
    module.EasyMultiTrackProjectVideoCombine.execute(
        "joint-combine", {"project_name": "joint-combine", "clips": []}, model_loader=loader_v2
    )
    assert vae_calls == audio_calls == 3
    assert len(list((project_dir / ".joint_decode_cache").glob("*.mp4"))) == 2



def test_loader04_locked_audio_joint_combine_does_not_require_audio_vae(monkeypatch, tmp_path):
    from test_minimax_node import _load_minimax_node

    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(
        sys.modules["comfy.utils"],
        "load_torch_file",
        lambda path, **_kwargs: safetensors.torch.load_file(path),
        raising=False,
    )
    monkeypatch.setattr(
        sys.modules["easy_media.utils.video"],
        "ffprobe_info",
        lambda _path: {"has_video": True, "frame_count": 22, "fps": 24.0, "width": 32, "height": 64},
        raising=False,
    )

    merged_segments_log: list[list[dict]] = []

    def _fake_merge(segments, total_length, fps, width, height, *, on_progress, video_copy_groups):
        on_progress(total_length)
        merged_segments_log.append(segments)
        assert video_copy_groups == [(Path(segments[0]["source"]), total_length)]
        out = tmp_path / "merged_locked.mp4"
        out.write_bytes(b"merged")
        return str(out)

    monkeypatch.setattr(
        sys.modules["easy_media.utils.video"],
        "merge_video_track_with_ffmpeg",
        _fake_merge,
        raising=False,
    )

    jd_mod = sys.modules["easy_media.modules.motion_context.joint_decode"]

    def _fake_encode(video_chunks, *, destination, fps, expected_frames, audio_chunks=None, **_kwargs):
        assert audio_chunks is None  # Locked audio MUST NOT trigger BigVGAN audio decode!
        total_f = sum(chunk.shape[0] for chunk in video_chunks)
        assert total_f == expected_frames
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"video-only-mp4")
        return destination

    monkeypatch.setattr(jd_mod, "encode_decoded_group_to_mp4", _fake_encode)
    _setup_joint_project_on_disk(tmp_path, joint=True, audio_locked=True)

    class _VideoOnlyVAE:
        clip_length = 17
        noncausal = False
        latents_mean = torch.zeros(24)
        latents_std = torch.ones(24)

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            t_px = ((z.shape[2] - 2) // 5) * 17 + 5
            return torch.full((1, t_px, 64, 32, 3), 0.25, dtype=torch.float32)

    # Succeeds cleanly with audio_vae=None!
    module.EasyMultiTrackProjectVideoCombine.hidden = types.SimpleNamespace(
        unique_id="20", prompt=None, extra_pnginfo=None
    )
    module.EasyMultiTrackProjectVideoCombine.execute(
        "joint-combine",
        {"project_name": "joint-combine", "clips": []},
        model_loader={"vae": _VideoOnlyVAE(), "audio_vae": None},
    )
    assert len(merged_segments_log) == 1
    segs = merged_segments_log[0]
    # Both clips reference the single stitched video MP4 with their own untouched locked audio WAVs!
    assert len(segs) == 2
    assert segs[0]["source"] == segs[1]["source"]
    assert segs[0]["source_start_frame"] == 0
    assert segs[1]["source_start_frame"] == 22
    assert segs[1]["audio_source_start_frame"] == 0
    assert segs[0]["audio_locked"] is True
    assert segs[0]["audio_source"].endswith("audio_0_1.wav")
    assert segs[1]["audio_source"].endswith("audio_1_1.wav")


@pytest.mark.parametrize("save_mode", ["new", "override"])
def test_replacement_video_takes_precedence_over_joint_render_latent(monkeypatch, tmp_path, save_mode):
    from test_minimax_node import _load_minimax_node

    module = _load_minimax_node(monkeypatch)
    monkeypatch.setenv("EASY_MEDIA_TEST_PROJECT_OUTPUT", str(tmp_path))
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(
        sys.modules["easy_media.utils.video"], "ffprobe_info",
        lambda _: {"has_video": True, "frame_count": 22, "fps": 24.0},
        raising=False,
    )
    project_dir = _setup_joint_project_on_disk(tmp_path)
    from easy_media.utils import h3_project, h3_project_video

    monkeypatch.setattr(
        h3_project_video, "_stage_replacement_video",
        lambda video, original, audio, staged: staged.write_bytes(video),
    )
    h3_project_video.save_h3_project_videos("joint-combine", 1, 1, [b"edited media"], project_save=save_mode)
    _, plan = h3_project.plan_h3_project_joint_decode("joint-combine")
    assert not plan.errors
    edited, remaining = plan.groups
    assert edited.mode == "passthrough_video"
    assert edited.clips[0].video_path.read_bytes() == b"edited media"
    assert remaining.mode == "formal_vae_halo"
    assert (project_dir / "render_latent_0_1.safetensors").is_file()


def test_upstream_loader_signature_tracks_nested_subgraph_changes():
    prompt_a = {
        "1": {"class_type": "VAELoader", "inputs": {"vae_name": "vae_a.safetensors"}},
        "2": {"class_type": "easy fastModelLoader", "inputs": {"vae": ["1", 0], "precision": "fp16"}},
        "3": {"class_type": "easy multitrackProjectVideoCombine", "inputs": {"model_loader": ["2", 0]}},
    }
    prompt_b = {
        "1": {"class_type": "VAELoader", "inputs": {"vae_name": "vae_b.safetensors"}},
        "2": {"class_type": "easy fastModelLoader", "inputs": {"vae": ["1", 0], "precision": "fp16"}},
        "3": {"class_type": "easy multitrackProjectVideoCombine", "inputs": {"model_loader": ["2", 0]}},
    }
    sig_a = compute_upstream_loader_signature(prompt_a, "3")
    sig_b = compute_upstream_loader_signature(prompt_b, "3")
    assert sig_a and sig_b
    assert sig_a != sig_b
    assert compute_upstream_loader_signature(prompt_a, "3") == sig_a
    assert compute_upstream_loader_signature({"3": {"class_type": "x", "inputs": {}}}, "3") == ""


def test_verified_fast_h3_signature_rejects_remote_loader_and_unknown_weights():
    prompt = {
        "1": {"class_type": "fast h3Loader", "inputs": {"VAE": "v.safetensors", "音频VAE": "a.safetensors"}},
        "2": {"class_type": "easy multitrackProjectVideoCombine", "inputs": {"model_loader": ["1", 0]}},
    }
    weights = {"v.safetensors": "v-checksum", "a.safetensors": "a-checksum"}
    signature = compute_upstream_loader_signature(prompt, "2", verify_vae_file=weights.get)
    assert signature
    weights["a.safetensors"] = "other-a-checksum"
    assert compute_upstream_loader_signature(prompt, "2", verify_vae_file=weights.get) != signature
    weights.pop("a.safetensors")
    assert not compute_upstream_loader_signature(prompt, "2", verify_vae_file=weights.get)
    prompt["1"]["inputs"].update({"开始加载": ["3", 0], "音频VAE": "None"})
    prompt["3"] = {"class_type": "fast telaConfig", "inputs": {}}
    assert not compute_upstream_loader_signature(prompt, "2", verify_vae_file=weights.get)


def test_encode_decoded_group_to_mp4_real_ffmpeg_streams_rgb_and_audio(tmp_path):
    from utils.video import ffprobe_info, get_ffmpeg_path

    ffmpeg = get_ffmpeg_path("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not installed in test environment")

    dest = tmp_path / "streamed_group.mp4"
    # Stream two small RGB24 chunks (6 + 6 = 12 frames) + two stereo audio chunks (16000 samples = 0.5s @ 32kHz)
    video_chunks = [
        torch.full((6, 32, 32, 3), 80, dtype=torch.uint8),
        torch.full((6, 32, 32, 3), 180, dtype=torch.uint8),
    ]
    audio_chunks = [
        torch.zeros((1, 2, 10000), dtype=torch.float32),
        torch.zeros((1, 2, 10000), dtype=torch.float32),
    ]
    start_s, end_s = h3_audio_sample_range(0, 12, fps_num=24, fps_den=1, sample_rate=32000)
    assert (start_s, end_s) == (0, 16000)

    out = encode_decoded_group_to_mp4(
        video_chunks,
        destination=dest,
        fps=24.0,
        expected_frames=12,
        audio_chunks=audio_chunks,
        audio_crop_start_sample=start_s,
        audio_crop_end_sample=end_s,
        sample_rate=32000,
    )
    assert out == dest
    assert dest.is_file()
    info = ffprobe_info(str(dest))
    assert info["has_video"] is True
    assert info["has_audio"] is True
    assert info["frame_count"] == 12
    assert info["width"] == 32
    assert info["height"] == 32
