import json
import os
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.h3_project import (  # noqa: E402
    choose_h3_generation,
    clear_h3_project_segments_from,
    compact_h3_task_segments,
    compose_h3_project_video,
    delete_h3_project,
    delete_h3_project_video,
    h3_generation_mode,
    h3_locked_audio_track,
    h3_locked_video_track,
    h3_second_pass_dimensions,
    has_h3_context_latent,
    has_h3_first_pass_checkpoint,
    h3_project_filename_prefix,
    h3_task_entries,
    h3_task_type,
    load_h3_latent,
    load_h3_project_data,
    select_h3_project_video,
    minimax_frame_count,
    initialize_h3_project,
    parse_tracks_info,
    prepare_multitrack_project_task_info,
    safe_h3_project_name,
    select_h3_task_entries,
)


def test_h3_latent_loader_requires_safetensors_extension(tmp_path):
    with pytest.raises(ValueError, match="must use .safetensors"):
        load_h3_latent(tmp_path / "context_latent_0_1.pt")


def _tracks_info():
    return {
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
                        "end_frame": 120,
                        "content": {
                            "task_mode": "default",
                            "images": [{"media_index": 0}],
                        },
                    },
                    {
                        "start_frame": 120,
                        "end_frame": 240,
                        "content": {
                            "task_mode": "ref",
                            "images": [],
                            "continuity_mode": "context",
                        },
                    },
                ],
            },
            {
                "type": "video",
                "segments": [
                    {"start_frame": 120, "end_frame": 240, "content": {}}
                ],
            },
        ],
    }


def test_parse_tracks_info_extracts_dimensions_and_fps():
    result = parse_tracks_info([_tracks_info()])

    assert (result["width"], result["height"]) == (1344, 768)
    assert result["frame_rate"] == 24.0
    assert len(h3_task_entries(result)) == 2


def test_h3_task_type_ignores_muted_reference_images():
    info = _tracks_info()
    entry = h3_task_entries(info)[0]
    entry["task"]["content"]["images"] = [{"muted": True}]

    assert h3_task_type(entry, info) == "t2v"


def test_parse_tracks_info_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="width and height"):
        parse_tracks_info({"width": 0, "height": 768, "tracks": []})


def test_prepare_project_task_info_attaches_preloaded_media_without_mutation():
    info = _tracks_info()
    image = object()
    audio = {"waveform": object(), "sample_rate": 1}
    video = object()

    result = prepare_multitrack_project_task_info(
        info,
        [image],
        [audio],
        [video],
    )

    assert "_preloaded_media" not in info
    assert result["_preloaded_media"] == {
        "images": [image],
        "audio": [audio],
        "video": [video],
    }


def test_select_h3_task_entries_clamps_count_to_remaining_tasks():
    entries = h3_task_entries(_tracks_info())

    assert [index for index, _ in select_h3_task_entries(entries, 1, 99)] == [1]
    assert select_h3_task_entries(entries, 9, -1) == []


def test_h3_task_entries_keep_the_exclusive_timeline_end_without_an_end_marker():
    info = _tracks_info()
    info["timeline_total_length"] = 240
    info["task_markers"] = [{"id": "split", "frame": 120}]

    entries = h3_task_entries(info)

    assert [
        (entry["start_frame"], entry["end_frame"])
        for entry in entries
    ] == [(0, 120), (120, 240)]


def test_task_type_and_generation_mode_follow_multitrack_semantics():
    info = _tracks_info()
    first, second = h3_task_entries(info)

    assert h3_task_type(first, info) == "i2v"
    assert h3_generation_mode("i2v") == "multi_frames"
    assert h3_task_type(second, info) == "rv2v"
    assert h3_generation_mode("rv2v") == "reference"
    assert h3_generation_mode("l2v") == "last_frame"


def test_compact_project_tasks_keep_only_modes_and_index():
    assert compact_h3_task_segments(_tracks_info()) == [
        {
            "index": 0,
            "continuity_mode": "shot",
            "task_mode": "default",
            "audio_locked": False,
        },
        {
            "index": 1,
            "continuity_mode": "context",
            "task_mode": "ref",
            "audio_locked": False,
        },
    ]
    assert h3_project_filename_prefix("demo") == (
        "easy_media/projects/demo/out/demo"
    )


@pytest.mark.parametrize("mode", ["context", "context_drift"])
def test_joint_context_enables_previous_generated_task_without_mutating_input(mode):
    info = _tracks_info()
    first, second = info["tracks"][0]["segments"]
    second["content"].update(continuity_mode=mode, joint_decode=True)
    assert all(item["joint_decode"] for item in compact_h3_task_segments(info))
    assert not first["content"].get("joint_decode")
    first["content"]["task_mode"] = "passthrough"
    assert "joint_decode" not in compact_h3_task_segments(info)[0]


def test_compact_project_tasks_migrate_context_swap_mode():
    info = _tracks_info()
    info["tracks"][0]["segments"][1]["content"]["continuity_mode"] = (
        "context_swap"
    )

    assert compact_h3_task_segments(info)[1]["continuity_mode"] == "context_drift"


def test_compact_project_tasks_migrate_context_test_to_context():
    info = _tracks_info()
    info["tracks"][0]["segments"][1]["content"]["continuity_mode"] = (
        "context_test"
    )

    assert compact_h3_task_segments(info)[1]["continuity_mode"] == "context"


def test_locked_audio_track_applies_when_it_overlaps_the_task_range():
    info = _tracks_info()
    info["tracks"].append({
        "id": "voice-track",
        "type": "audio",
        "audio_locked": True,
        "segments": [{
            "id": "voice",
            "start_frame": 0,
            "end_frame": 120,
            "content": {"media_type": "audio"},
        }],
    })
    first, second = h3_task_entries(info)

    assert h3_locked_audio_track(first, info)["id"] == "voice-track"
    assert h3_locked_audio_track(second, info) is None
    assert compact_h3_task_segments(info)[0]["audio_locked"] is True

    info["tracks"][-1]["segments"][0].update({"start_frame": 240, "end_frame": 300})
    assert h3_locked_audio_track(first, info) is None


def test_locked_video_track_audio_applies_when_it_overlaps_the_task_range():
    info = _tracks_info()
    video_track = next(track for track in info["tracks"] if track["type"] == "video")
    video_track["audio_locked"] = True
    video_track["segments"][0]["content"]["media_type"] = "video"
    first, second = h3_task_entries(info)

    assert h3_locked_audio_track(first, info) is None
    assert h3_locked_audio_track(second, info) is video_track


def test_muted_locked_video_keeps_timing_without_locking_audio():
    info = _tracks_info()
    video_track = next(track for track in info["tracks"] if track["type"] == "video")
    video_track["audio_locked"] = True
    video_track["muted"] = True
    video_track["segments"][0]["content"]["media_type"] = "video"
    _, second = h3_task_entries(info)

    assert h3_locked_audio_track(second, info) is None
    assert h3_locked_video_track(second, info) is video_track


def test_locked_audio_track_takes_priority_without_disabling_video_timing():
    info = _tracks_info()
    video_track = next(track for track in info["tracks"] if track["type"] == "video")
    video_track["audio_locked"] = True
    video_track["segments"][0]["content"]["media_type"] = "video"
    audio_track = {
        "id": "replacement-audio",
        "type": "audio",
        "audio_locked": True,
        "segments": [{
            "id": "replacement-audio-segment",
            "start_frame": 120,
            "end_frame": 240,
            "content": {"media_type": "audio"},
        }],
    }
    info["tracks"].append(audio_track)
    _, second = h3_task_entries(info)

    assert h3_locked_audio_track(second, info) is audio_track
    assert h3_locked_video_track(second, info) is video_track


def test_minimax_frame_count_matches_nearest_17k_plus_5_grid():
    assert minimax_frame_count(5) == 5
    assert minimax_frame_count(120) == 124
    assert minimax_frame_count(240) == 243


def test_second_pass_dimensions_scale_up_then_align_to_32():
    assert h3_second_pass_dimensions(1344, 768, True, 1.5) == (2016, 1152)
    assert h3_second_pass_dimensions(1344, 768, True, 1.250) == (1664, 960)
    assert h3_second_pass_dimensions(1344, 768, True, 1.2) == (1600, 928)
    assert h3_second_pass_dimensions(1216, 768, True, 1.250) == (1536, 960)
    assert h3_second_pass_dimensions(1344, 768, True, 1.234) == (1664, 960)
    assert h3_second_pass_dimensions(1344, 768, False, 1.5) == (1344, 768)
    assert h3_second_pass_dimensions(1344, 768, True, 1.0) == (1344, 768)
    assert h3_second_pass_dimensions(32, 32, True, 1.5) == (32, 32)


def test_safe_project_name_defaults_and_removes_path_separators():
    assert safe_h3_project_name("") == "default"
    assert safe_h3_project_name("../../demo/name") == "_.._demo_name"


def test_safe_project_name_handles_windows_reserved_names_and_long_names():
    assert safe_h3_project_name("CON") == "_CON"
    assert safe_h3_project_name("con.txt") == "_con.txt"
    assert safe_h3_project_name("LPT9") == "_LPT9"

    long_name = "多轨项目" * 100
    safe_name = safe_h3_project_name(long_name)
    assert len(safe_name.encode("utf-8")) <= 180
    assert safe_name == safe_h3_project_name(long_name)


def test_initialize_project_writes_manifest_before_segment_generation(tmp_path):
    project_dir = initialize_h3_project("demo", _tracks_info(), tmp_path)

    assert project_dir == tmp_path / "easy_media" / "projects" / "demo"
    manifest = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
    assert manifest["project_name"] == "demo"
    assert manifest["segments"] == {}


def test_first_pass_checkpoint_requires_marker_and_existing_context_latent(tmp_path):
    project_dir = initialize_h3_project("demo", _tracks_info(), tmp_path)
    context_latent = project_dir / "context_latent_0_1.safetensors"
    context_latent.write_bytes(b"checkpoint")
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["segments"] = {
        "0": {
            "active_generation": 1,
            "generations": {
                "1": {
                    "context_latent": context_latent.name,
                    "sampling_pass": "first",
                }
            },
        }
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert has_h3_first_pass_checkpoint("demo", 0, tmp_path) is True
    assert not has_h3_first_pass_checkpoint("demo", 0, tmp_path, require_full_span=True)
    manifest["segments"]["0"]["generations"]["1"]["first_pass_full_span"] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert has_h3_first_pass_checkpoint("demo", 0, tmp_path, require_full_span=True)
    window_settings = {"continuation_percent": 70, "context_overlap": 39}
    assert not has_h3_first_pass_checkpoint("demo", 0, tmp_path, window_settings=window_settings)
    manifest["segments"]["0"]["generations"]["1"]["window_settings"] = window_settings
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert has_h3_first_pass_checkpoint("demo", 0, tmp_path, window_settings=window_settings)
    assert not has_h3_first_pass_checkpoint(
        "demo", 0, tmp_path, window_settings={**window_settings, "continuation_percent": 0},
    )
    assert has_h3_first_pass_checkpoint("demo", 0, tmp_path, geiru_drop=True) is False
    manifest["segments"]["0"]["generations"]["1"]["geiru_drop"] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert has_h3_first_pass_checkpoint("demo", 0, tmp_path, geiru_drop=True) is True
    assert has_h3_first_pass_checkpoint(
        "demo", 0, tmp_path, geiru_drop=True, geiru_context_frames=5,
    ) is False
    manifest["segments"]["0"]["generations"]["1"]["geiru_context_frames"] = 5
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert has_h3_first_pass_checkpoint(
        "demo", 0, tmp_path, geiru_drop=True, geiru_context_frames=5,
    ) is True
    assert has_h3_first_pass_checkpoint(
        "demo", 0, tmp_path, geiru_drop=True, geiru_context_frames=22,
    ) is False
    manifest["segments"]["0"]["generations"]["1"]["geiru_context_frames"] = 22
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert has_h3_first_pass_checkpoint(
        "demo", 0, tmp_path, geiru_drop=True, geiru_context_frames=22,
    ) is True
    assert has_h3_first_pass_checkpoint("demo", 0, tmp_path) is False
    context_latent.unlink()
    assert has_h3_first_pass_checkpoint(
        "demo", 0, tmp_path, geiru_drop=True, geiru_context_frames=22,
    ) is False


def test_context_latent_availability_checks_active_high_and_exact_low(tmp_path):
    project_dir = initialize_h3_project("demo", _tracks_info(), tmp_path)
    high = project_dir / "context_latent_0_1.safetensors"
    low = project_dir / "context_latent_low_0_1.safetensors"
    high.write_bytes(b"high")
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["segments"] = {
        "0": {
            "active_generation": 1,
            "generations": {"1": {"context_latent": high.name}},
        }
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert has_h3_context_latent("demo", 0, output_directory=tmp_path)
    assert has_h3_context_latent(
        "demo", 0, resolution="low", output_directory=tmp_path
    )
    assert not has_h3_context_latent(
        "demo", 0, resolution="low", output_directory=tmp_path,
        allow_low_fallback=False,
    )

    low.write_bytes(b"low")
    manifest["segments"]["0"]["generations"]["1"]["context_latent_low"] = low.name
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert has_h3_context_latent(
        "demo", 0, resolution="low", output_directory=tmp_path,
        allow_low_fallback=False,
    )

    high.unlink()
    assert not has_h3_context_latent("demo", 0, output_directory=tmp_path)

    generation = manifest["segments"]["0"]["generations"]["1"]
    generation.update(sampling_pass="first", first_pass_full_span=True)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert has_h3_context_latent("demo", 0, output_directory=tmp_path)
    assert not has_h3_first_pass_checkpoint("demo", 0, tmp_path)
    high.write_bytes(b"checkpoint")
    low.unlink()
    assert not has_h3_context_latent("demo", 0, output_directory=tmp_path)
    assert has_h3_first_pass_checkpoint("demo", 0, tmp_path)


def test_delete_project_removes_the_entire_named_project_directory(tmp_path):
    project_dir = initialize_h3_project("demo", _tracks_info(), tmp_path)
    (project_dir / "context_latent_0_1.safetensors").write_bytes(b"latent")
    nested = project_dir / "nested"
    nested.mkdir()
    (nested / "metadata.json").write_text("{}", encoding="utf-8")

    assert delete_h3_project("demo", tmp_path) is True
    assert not project_dir.exists()
    assert delete_h3_project("demo", tmp_path) is False


def test_delete_default_project_clears_files_but_retains_directory(tmp_path):
    project_dir = initialize_h3_project("default", _tracks_info(), tmp_path)
    (project_dir / "context_latent_0_1.safetensors").write_bytes(b"latent")
    nested = project_dir / "nested"
    nested.mkdir()
    (nested / "metadata.json").write_text("{}", encoding="utf-8")

    assert delete_h3_project("default", tmp_path) is True
    assert project_dir.is_dir()
    assert list(project_dir.iterdir()) == []


def test_delete_project_rejects_symbolic_link_directory(tmp_path):
    projects_root = tmp_path / "easy_media" / "projects"
    projects_root.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "keep.json"
    marker.write_text("{}", encoding="utf-8")
    (projects_root / "demo").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="symbolic link"):
        delete_h3_project("demo", tmp_path)
    assert marker.is_file()


def test_clear_project_segments_from_removes_records_and_artifacts(tmp_path):
    project_dir = initialize_h3_project("demo", _tracks_info(), tmp_path)
    keep_video = project_dir / "video_0_1.mp4"
    removed_video = project_dir / "video_1_1.mp4"
    removed_audio = project_dir / "locked_audio_1_1.wav"
    removed_context = project_dir / "context_latent_2_1.safetensors"
    removed_low_context = project_dir / "context_latent_low_2_1.safetensors"
    removed_staging = project_dir / ".staging_video_3_00001_.mp4"
    unrelated = project_dir / "notes.txt"
    for path in (
        keep_video,
        removed_video,
        removed_audio,
        removed_context,
        removed_low_context,
        removed_staging,
        unrelated,
    ):
        path.write_bytes(b"data")
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["segments"] = {
        "0": {"generations": {"1": {"video": keep_video.name}}},
        "1": {"generations": {"1": {
            "video": removed_video.name,
            "locked_audio": removed_audio.name,
        }}},
        "2": {"generations": {"1": {
            "context_latent": removed_context.name,
            "context_latent_low": removed_low_context.name,
        }}},
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    removed = clear_h3_project_segments_from("demo", 1, tmp_path)

    updated = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(updated["segments"]) == {"0"}
    assert keep_video.is_file()
    assert unrelated.is_file()
    assert not removed_video.exists()
    assert not removed_audio.exists()
    assert not removed_context.exists()
    assert not removed_low_context.exists()
    assert not removed_staging.exists()
    assert {path.name for path in removed} == {
        removed_video.name,
        removed_audio.name,
        removed_context.name,
        removed_low_context.name,
        removed_staging.name,
    }


def test_generation_uses_free_slot_then_replaces_oldest_at_limit(tmp_path):
    assert choose_h3_generation(tmp_path, 2, False) == 1
    for generation in range(1, 11):
        path = tmp_path / f"context_latent_2_{generation}.safetensors"
        path.write_text("latent")
        modified = 1000 + generation
        os.utime(path, (modified, modified))

    assert choose_h3_generation(tmp_path, 2, False) == 1
    assert choose_h3_generation(tmp_path, 2, True) == 10


def test_override_generation_targets_latest_saved_video(tmp_path):
    (tmp_path / "video_2_1.mp4").write_text("older")
    (tmp_path / "video_2_2.mp4").write_text("newer")
    os.utime(tmp_path / "video_2_1.mp4", (1000, 1000))
    os.utime(tmp_path / "video_2_2.mp4", (2000, 2000))
    (tmp_path / "project.json").write_text(json.dumps({
        "segments": {
            "2": {
                "active_generation": 1,
                "generations": {
                    "1": {"video": "video_2_1.mp4"},
                    "2": {"video": "video_2_2.mp4"},
                },
            },
        },
    }))

    assert choose_h3_generation(tmp_path, 2, True) == 2


def _write_render_project(tmp_path: Path) -> Path:
    project_dir = tmp_path / "easy_media" / "projects" / "demo"
    project_dir.mkdir(parents=True)
    (project_dir / "video_0_1.mp4").write_bytes(b"video-0")
    (project_dir / "video_1_1.mp4").write_bytes(b"video-1")
    (project_dir / "locked_audio_0_1.wav").write_bytes(b"original-audio-0")
    (project_dir / "project.json").write_text(
        json.dumps({
            "project_name": "demo",
            "width": 1280,
            "height": 720,
            "fps": 24,
            "task_segments": [
                {"index": 0, "audio_locked": True},
                {"index": 1, "audio_locked": False},
            ],
            "segments": {
                "0": {
                    "active_generation": 1,
                    "continuity_mode": "shot",
                    "generations": {"1": {
                        "video": "video_0_1.mp4",
                        "locked_audio": "locked_audio_0_1.wav",
                    }},
                },
                "1": {
                    "active_generation": 1,
                    "continuity_mode": "context",
                    "generations": {"1": {"video": "video_1_1.mp4"}},
                },
            },
        }),
        encoding="utf-8",
    )
    return project_dir


def test_delete_video_saves_remaining_generation_and_preserves_other_segments(monkeypatch, tmp_path):
    project_dir = _write_render_project(tmp_path)
    monkeypatch.setattr("utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr("utils.video.ffprobe_info", lambda _path: {"frame_count": 120})
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["segments"]["0"]["generations"]["2"] = {"video": "video_0_2.mp4"}
    (project_dir / "video_0_2.mp4").write_bytes(b"remaining")
    manifest_path.write_text(json.dumps(manifest))

    result = delete_h3_project_video("demo", 0, "easy_media/projects/demo/video_0_1.mp4")

    saved = json.loads(manifest_path.read_text())
    assert saved["segments"]["0"]["active_generation"] == 2
    assert set(saved["segments"]["0"]["generations"]) == {"2"}
    assert saved["segments"]["1"] == manifest["segments"]["1"]
    assert not (project_dir / "video_0_1.mp4").exists()
    assert not (project_dir / "locked_audio_0_1.wav").exists()
    assert (project_dir / "video_0_2.mp4").read_bytes() == b"remaining"
    assert result["clips"][0]["file_name"] == "video_0_2.mp4"
    assert result == load_h3_project_data("demo")


def test_delete_window_video_prefers_a_generation_with_the_current_layout(monkeypatch, tmp_path):
    project_dir = _write_render_project(tmp_path)
    monkeypatch.setattr("utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr("utils.video.ffprobe_info", lambda _path: {"frame_count": 240})
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text())
    window_members = [["first", 0, 120], ["second", 120, 240]]
    manifest["task_segments"][0]["window_members"] = window_members
    versions = manifest["segments"]["0"]["generations"]
    versions["1"]["window_members"] = window_members
    versions["2"] = {"video": "video_0_2.mp4", "updated_at": 2}
    versions["3"] = {"video": "video_0_3.mp4", "updated_at": 1, "window_members": window_members}
    for version in (2, 3):
        (project_dir / f"video_0_{version}.mp4").write_bytes(b"older generation")
    manifest_path.write_text(json.dumps(manifest))

    result = delete_h3_project_video("demo", 0, "easy_media/projects/demo/video_0_1.mp4")

    assert json.loads(manifest_path.read_text())["segments"]["0"]["active_generation"] == 3
    assert result["clips"][0]["file_name"] == "video_0_3.mp4"


def test_select_video_makes_its_generation_supply_the_context_latent(
    monkeypatch, tmp_path
):
    project_dir = _write_render_project(tmp_path)
    monkeypatch.setattr(
        "utils.h3_project.folder_paths.get_output_directory",
        lambda: str(tmp_path),
    )
    monkeypatch.setattr("utils.video.ffprobe_info", lambda _path: {"frame_count": 120})
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["segments"]["0"]["generations"]["1"]["context_latent"] = (
        "context_latent_0_1.safetensors"
    )
    manifest["segments"]["0"]["generations"]["2"] = {
        "video": "video_0_2.mp4",
        "context_latent": "context_latent_0_2.safetensors",
        "continuity_mode": "context_swap",
        "updated_at": 2000,
    }
    manifest["segments"]["0"]["active_generation"] = 2
    manifest_path.write_text(json.dumps(manifest))
    (project_dir / "video_0_2.mp4").write_bytes(b"newer")
    (project_dir / "context_latent_0_1.safetensors").write_bytes(b"selected-latent")
    (project_dir / "context_latent_0_2.safetensors").write_bytes(b"newest-latent")

    result = select_h3_project_video(
        "demo", 0, "easy_media/projects/demo/video_0_1.mp4"
    )

    saved = json.loads(manifest_path.read_text())
    assert saved["segments"]["0"]["active_generation"] == 1
    assert result["clips"][0]["file_name"] == "video_0_1.mp4"
    assert saved["segments"]["0"]["generations"]["1"]["context_latent"] == (
        "context_latent_0_1.safetensors"
    )


def test_delete_last_video_removes_segment_and_keeps_shared_artifacts(monkeypatch, tmp_path):
    project_dir = _write_render_project(tmp_path)
    monkeypatch.setattr("utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr("utils.video.ffprobe_info", lambda _path: {"frame_count": 120})
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["segments"]["1"]["generations"]["1"]["locked_audio"] = "locked_audio_0_1.wav"
    manifest_path.write_text(json.dumps(manifest))

    result = delete_h3_project_video("demo", 0, "easy_media/projects/demo/video_0_1.mp4")

    assert [clip["index"] for clip in result["clips"]] == [1]
    assert "0" not in json.loads(manifest_path.read_text())["segments"]
    assert (project_dir / "locked_audio_0_1.wav").is_file()
    result = delete_h3_project_video("demo", 1, "easy_media/projects/demo/video_1_1.mp4")
    assert result["clips"] == []
    assert result["updated_at"] > 0


def test_delete_video_rolls_back_files_when_manifest_save_fails(monkeypatch, tmp_path):
    project_dir = _write_render_project(tmp_path)
    monkeypatch.setattr("utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr("utils.video.ffprobe_info", lambda _path: {"frame_count": 120})
    original_manifest = (project_dir / "project.json").read_bytes()
    original_replace = Path.replace

    def fail_manifest_replace(self, target):
        if Path(target) == project_dir / "project.json":
            raise OSError("disk full")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_manifest_replace)
    with pytest.raises(RuntimeError, match="disk full"):
        delete_h3_project_video("demo", 0, "easy_media/projects/demo/video_0_1.mp4")

    assert (project_dir / "project.json").read_bytes() == original_manifest
    assert (project_dir / "video_0_1.mp4").read_bytes() == b"video-0"
    assert (project_dir / "locked_audio_0_1.wav").is_file()
    assert not list(project_dir.glob(".delete-generation-*"))


def test_delete_video_rejects_unrelated_files_and_escaping_artifacts(monkeypatch, tmp_path):
    project_dir = _write_render_project(tmp_path)
    monkeypatch.setattr("utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path))
    with pytest.raises(ValueError, match="does not belong"):
        delete_h3_project_video("demo", 0, "easy_media/projects/demo/video_1_1.mp4")
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["segments"]["0"]["generations"]["1"]["context_latent"] = "../../../outside.safetensors"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="escaped"):
        delete_h3_project_video("demo", 0, "easy_media/projects/demo/video_0_1.mp4")
    assert (project_dir / "video_0_1.mp4").is_file()
    assert json.loads(manifest_path.read_text()) == manifest


def test_load_h3_project_data_marks_shot_and_context(monkeypatch, tmp_path):
    project_dir = _write_render_project(tmp_path)
    monkeypatch.setattr("utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(
        "utils.video.ffprobe_info",
        lambda path: {"frame_count": 120 if path.endswith("video_0_1.mp4") else 96},
    )

    data = load_h3_project_data("demo")

    assert data["project_name"] == "demo"
    assert [clip["continuity_mode"] for clip in data["clips"]] == ["shot", "context"]
    assert [clip["audio_locked"] for clip in data["clips"]] == [True, False]
    assert [clip["source_end_frame"] for clip in data["clips"]] == [120, 96]
    assert data["clips"][0]["file_path"] == str(
        (project_dir / "video_0_1.mp4").relative_to(tmp_path)
    )
    assert data["clips"][0]["media_revision"] == str(
        (project_dir / "video_0_1.mp4").stat().st_mtime_ns
    )
    assert data["clips"][0]["video_files"][0]["locked_audio_path"] == str(
        (project_dir / "locked_audio_0_1.wav").relative_to(tmp_path)
    )


def test_load_h3_project_data_migrates_context_swap(monkeypatch, tmp_path):
    project_dir = _write_render_project(tmp_path)
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["segments"]["1"]["continuity_mode"] = "context_swap"
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(
        "utils.h3_project.folder_paths.get_output_directory",
        lambda: str(tmp_path),
    )
    monkeypatch.setattr(
        "utils.video.ffprobe_info",
        lambda path: {
            "frame_count": 120 if path.endswith("video_0_1.mp4") else 96
        },
    )

    data = load_h3_project_data("demo")

    assert data["clips"][1]["continuity_mode"] == "context_drift"


def test_load_h3_project_data_lists_all_video_files_for_the_same_index(monkeypatch, tmp_path):
    project_dir = _write_render_project(tmp_path)
    alternate = project_dir / "video_0_2.mp4"
    alternate.write_bytes(b"video-0-alternate")
    alternate_audio = project_dir / "locked_audio_0_2.wav"
    alternate_audio.write_bytes(b"original-audio-0-alternate")
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["segments"]["0"]["generations"]["2"] = {
        "video": alternate.name,
        "locked_audio": alternate_audio.name,
        "continuity_mode": "context_swap",
        "seed": 123,
    }
    manifest["segments"]["0"]["generations"]["3"] = {"video": alternate.name}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr("utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(
        "utils.video.ffprobe_info",
        lambda path: {"frame_count": 96 if path.endswith("video_0_2.mp4") else 120},
    )

    data = load_h3_project_data("demo")

    assert [file["file_name"] for file in data["clips"][0]["video_files"]] == [
        "video_0_1.mp4",
        "video_0_2.mp4",
    ]
    assert [file["source_frame_count"] for file in data["clips"][0]["video_files"]] == [120, 96]
    assert [file["continuity_mode"] for file in data["clips"][0]["video_files"]] == [
        "shot",
        "context_drift",
    ]


def test_load_h3_project_data_uses_active_generation_continuity_mode(monkeypatch, tmp_path):
    project_dir = _write_render_project(tmp_path)
    alternate = project_dir / "video_0_2.mp4"
    alternate.write_bytes(b"video-0-alternate")
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["segments"]["0"]["generations"]["2"] = {
        "video": alternate.name,
        "continuity_mode": "context_swap",
        "seed": 456,
    }
    manifest["segments"]["0"]["active_generation"] = 2
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        "utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path)
    )
    monkeypatch.setattr(
        "utils.video.ffprobe_info", lambda _path: {"frame_count": 120}
    )

    data = load_h3_project_data("demo")

    assert data["clips"][0]["file_name"] == alternate.name
    assert data["clips"][0]["continuity_mode"] == "context_drift"
    assert data["clips"][0]["video_files"][0]["continuity_mode"] == "shot"
    assert data["clips"][0]["video_files"][1]["continuity_mode"] == "context_drift"


def test_compose_h3_project_video_uses_selected_file_for_same_index(monkeypatch, tmp_path):
    project_dir = _write_render_project(tmp_path)
    alternate = project_dir / "video_0_2.mp4"
    alternate.write_bytes(b"video-0-alternate")
    alternate_audio = project_dir / "locked_audio_0_2.wav"
    alternate_audio.write_bytes(b"original-audio-0-alternate")
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["segments"]["0"]["generations"]["2"] = {
        "video": alternate.name,
        "locked_audio": alternate_audio.name,
    }
    manifest["segments"]["0"]["updated_at"] = 100.0
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr("utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr("utils.video.ffprobe_info", lambda path: {"frame_count": 196 if Path(path) == alternate else 120})
    captured = {}

    def fake_merge(segments, total_length, frame_rate, width, height):
        captured["segments"] = segments
        return str(tmp_path / "combined.mp4")

    monkeypatch.setattr("utils.video.merge_video_track_with_ffmpeg", fake_merge)

    compose_h3_project_video("demo", {
        "clips": [{
            "index": 0,
            "file_path": str(alternate.relative_to(tmp_path)),
            "updated_at": 100.0,
            "source_start_frame": 0,
            "source_end_frame": 120,
            "source_frame_count": 120,
        }],
    })

    assert captured["segments"][0]["end_frame"] == 196
    assert captured["segments"][0]["source"] == str(alternate)
    assert captured["segments"][0]["audio_locked"] is True
    assert captured["segments"][0]["audio_source"] == str(alternate_audio)


def test_compose_h3_project_video_uses_generation_written_after_snapshot(
    monkeypatch,
    tmp_path,
):
    project_dir = _write_render_project(tmp_path)
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["segments"]["1"]["updated_at"] = 100.0
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        "utils.h3_project.folder_paths.get_output_directory",
        lambda: str(tmp_path),
    )
    monkeypatch.setattr(
        "utils.video.ffprobe_info",
        lambda _path: {"frame_count": 120},
    )
    snapshot = load_h3_project_data("demo")
    snapshot["clips"][1] = {
        **snapshot["clips"][1],
        "source_start_frame": 10,
        "source_end_frame": 70,
    }

    replacement = project_dir / "video_1_2.mp4"
    replacement.write_bytes(b"new-video-1")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["segments"]["1"]["generations"]["2"] = {
        "video": replacement.name,
        "updated_at": 200.0,
    }
    manifest["segments"]["1"]["active_generation"] = 2
    manifest["segments"]["1"]["updated_at"] = 200.0
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    captured = {}

    def fake_merge(segments, total_length, frame_rate, width, height):
        captured.update({"segments": segments, "total_length": total_length})
        return str(tmp_path / "combined.mp4")

    monkeypatch.setattr(
        "utils.video.merge_video_track_with_ffmpeg",
        fake_merge,
    )

    compose_h3_project_video("demo", snapshot)

    assert Path(captured["segments"][1]["source"]).name == replacement.name
    assert captured["segments"][1]["source_start_frame"] == 10
    assert captured["total_length"] == 180


def test_compose_h3_project_video_uses_trimmed_sequential_segments(monkeypatch, tmp_path):
    _write_render_project(tmp_path)
    monkeypatch.setattr("utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr("utils.video.ffprobe_info", lambda _path: {"frame_count": 120})
    captured = {}

    def fake_merge(segments, total_length, frame_rate, width, height):
        captured.update({
            "segments": segments,
            "total_length": total_length,
            "frame_rate": frame_rate,
            "width": width,
            "height": height,
        })
        output = tmp_path / "temporary.mp4"
        output.write_bytes(b"rendered")
        return str(output)

    monkeypatch.setattr("utils.video.merge_video_track_with_ffmpeg", fake_merge)

    output = compose_h3_project_video("demo", {
        "clips": [
            {"index": 1, "source_start_frame": 10, "source_end_frame": 70},
            {"index": 0, "source_start_frame": 5, "source_end_frame": 45},
        ]
    })

    assert output == tmp_path / "temporary.mp4"
    assert output.read_bytes() == b"rendered"
    assert captured["total_length"] == 100
    assert [(item["start_frame"], item["end_frame"], item["source_start_frame"]) for item in captured["segments"]] == [
        (0, 60, 10),
        (60, 100, 5),
    ]
    assert [item["audio_locked"] for item in captured["segments"]] == [False, True]
    assert "audio_source" not in captured["segments"][0]
    assert captured["segments"][1]["audio_source"] == str(
        tmp_path / "easy_media" / "projects" / "demo" / "locked_audio_0_1.wav"
    )


def test_compose_project_defaults_to_full_untrimmed_clip_lengths(monkeypatch, tmp_path):
    _write_render_project(tmp_path)
    monkeypatch.setattr("utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr("utils.video.ffprobe_info", lambda _path: {"frame_count": 120})
    captured = {}

    def fake_merge(segments, total_length, frame_rate, width, height):
        captured.update({"segments": segments, "total_length": total_length})
        return str(tmp_path / "combined.mp4")

    monkeypatch.setattr("utils.video.merge_video_track_with_ffmpeg", fake_merge)

    compose_h3_project_video("demo", {"project_name": "demo", "clips": []})

    assert captured["total_length"] == 240
    assert [segment["source_start_frame"] for segment in captured["segments"]] == [0, 0]


def test_compose_project_falls_back_to_embedded_audio_for_legacy_generation(
    monkeypatch,
    tmp_path,
):
    project_dir = _write_render_project(tmp_path)
    (project_dir / "locked_audio_0_1.wav").unlink()
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["segments"]["0"]["generations"]["1"]["locked_audio"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        "utils.h3_project.folder_paths.get_output_directory",
        lambda: str(tmp_path),
    )
    monkeypatch.setattr(
        "utils.video.ffprobe_info",
        lambda _path: {"frame_count": 120},
    )
    captured = {}

    def fake_merge(segments, total_length, frame_rate, width, height):
        captured["segments"] = segments
        return str(tmp_path / "combined.mp4")

    monkeypatch.setattr("utils.video.merge_video_track_with_ffmpeg", fake_merge)

    compose_h3_project_video("demo")

    assert captured["segments"][0]["audio_locked"] is True
    assert "audio_source" not in captured["segments"][0]


def test_compose_project_appends_segments_created_after_snapshot(monkeypatch, tmp_path):
    _write_render_project(tmp_path)
    monkeypatch.setattr("utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr("utils.video.ffprobe_info", lambda _path: {"frame_count": 120})
    captured = {}

    def fake_merge(segments, total_length, frame_rate, width, height):
        captured.update({"segments": segments, "total_length": total_length})
        return str(tmp_path / "combined.mp4")

    monkeypatch.setattr("utils.video.merge_video_track_with_ffmpeg", fake_merge)

    compose_h3_project_video("demo", {
        "project_name": "demo",
        "clips": [{
            "index": 0,
            "source_start_frame": 10,
            "source_end_frame": 70,
        }],
    })

    assert captured["total_length"] == 180
    assert [Path(segment["source"]).name for segment in captured["segments"]] == [
        "video_0_1.mp4",
        "video_1_1.mp4",
    ]
    assert [
        (segment["start_frame"], segment["end_frame"], segment["source_start_frame"])
        for segment in captured["segments"]
    ] == [
        (0, 60, 10),
        (60, 180, 0),
    ]


def test_compose_project_ignores_stale_clips_removed_by_reset(monkeypatch, tmp_path):
    project_dir = _write_render_project(tmp_path)
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["segments"].pop("1")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (project_dir / "video_1_1.mp4").unlink()
    monkeypatch.setattr("utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr("utils.video.ffprobe_info", lambda _path: {"frame_count": 120})
    captured = {}

    def fake_merge(segments, total_length, frame_rate, width, height):
        captured.update({"segments": segments, "total_length": total_length})
        return str(tmp_path / "combined.mp4")

    monkeypatch.setattr("utils.video.merge_video_track_with_ffmpeg", fake_merge)

    compose_h3_project_video("demo", {
        "clips": [
            {"index": 0, "source_start_frame": 0, "source_end_frame": 120},
            {"index": 1, "source_start_frame": 0, "source_end_frame": 120},
        ],
    })

    assert captured["total_length"] == 120
    assert [Path(segment["source"]).name for segment in captured["segments"]] == [
        "video_0_1.mp4"
    ]


def test_audio_only_project_combine_reports_unsupported_mode(monkeypatch, tmp_path):
    import utils.h3_project as module

    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    info = _tracks_info()
    info.update(width=32, height=32)
    project_dir = initialize_h3_project("audio-only", info, tmp_path)
    original_manifest = (project_dir / "project.json").read_bytes()

    with pytest.raises(ValueError, match="Disconnect the Video Combine node"):
        compose_h3_project_video("audio-only", {"clips": []})

    assert (project_dir / "project.json").read_bytes() == original_manifest
    assert not list(project_dir.glob("*.mp4"))


def test_h3_context_overlap_and_joint_decode_validation_and_snapshot():
    from utils.h3_project import (
        H3_CONTEXT_OVERLAP_OPTIONS,
        h3_context_overlap_frames,
        h3_joint_decode_enabled,
    )

    assert H3_CONTEXT_OVERLAP_OPTIONS == (5, 22, 39, 56, 73, 90)
    assert h3_context_overlap_frames(None) == 22
    assert h3_context_overlap_frames({}) == 22
    for value in H3_CONTEXT_OVERLAP_OPTIONS:
        assert h3_context_overlap_frames({"context_overlap_frames": value}) == value
    for invalid in (1, 21, 30, 107, True, "39", 22.0):
        with pytest.raises(ValueError, match="context_overlap_frames"):
            h3_context_overlap_frames({"context_overlap_frames": invalid})

    assert h3_joint_decode_enabled(None) is False
    assert h3_joint_decode_enabled({}) is False
    assert h3_joint_decode_enabled({"joint_decode": True}) is True
    with pytest.raises(ValueError, match="joint_decode"):
        h3_joint_decode_enabled({"joint_decode": "yes"})

    info = _tracks_info()
    # First segment (shot) keeps joint_decode as chain root but never applies context_overlap_frames
    info["tracks"][0]["segments"][0]["content"].update(
        context_overlap_frames=39,
        joint_decode=True,
    )
    info["tracks"][0]["segments"][1]["content"].update(
        context_overlap_frames=56,
        joint_decode=True,
    )
    compact = compact_h3_task_segments(info)
    assert "context_overlap_frames" not in compact[0]
    assert compact[0]["joint_decode"] is True
    assert compact[1]["context_overlap_frames"] == 56
    assert compact[1]["joint_decode"] is True


def test_merge_selected_longer_version_real_ffmpeg(monkeypatch, tmp_path):
    import shutil
    import subprocess

    from utils import video

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe required")
    directory = _write_render_project(tmp_path)
    monkeypatch.setattr("utils.h3_project.folder_paths.get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(video.folder_paths, "get_temp_directory", lambda: str(tmp_path), raising=False)
    manifest_path = directory / "project.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(width=64, height=64, task_segments=[])
    versions = manifest["segments"]["0"]["generations"]
    versions["1"].pop("locked_audio")
    versions["2"] = {"video": "video_0_2.mp4"}
    manifest_path.write_text(json.dumps(manifest))
    for name, count in (("video_0_1", 8), ("video_0_2", 31), ("video_1_1", 12)):
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=size=64x64:rate=24",
            "-frames:v", str(count), "-c:v", "mpeg4", str(directory / f"{name}.mp4"),
        ], check=True)
    data = load_h3_project_data("demo")
    clip = data["clips"][0]
    assert clip["source_end_frame"] == 8
    clip["file_path"] = (directory / "video_0_2.mp4").relative_to(tmp_path).as_posix()
    output = compose_h3_project_video("demo", data)
    assert video.ffprobe_info(str(output))["frame_count"] == 43
