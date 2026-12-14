from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SKILL_ROOT = ROOT / "skills" / "easy-media-multitrack-workflow"
SCRIPTS = SKILL_ROOT / "scripts"
TEMPLATE = SKILL_ROOT / "assets" / "templates" / "v1.4.0-blank-workflow.json"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def patch_workflow_module():
    module = _load_module("multitrack_patch_workflow_under_test", SCRIPTS / "patch_workflow.py")
    sys.modules["patch_workflow"] = module
    yield module
    sys.modules.pop("patch_workflow", None)


@pytest.fixture(scope="module")
def customize_template_module(patch_workflow_module):
    del patch_workflow_module
    return _load_module(
        "multitrack_customize_template_under_test",
        SCRIPTS / "customize_template.py",
    )


@pytest.fixture(scope="module")
def submit_workflow_module():
    return _load_module("multitrack_submit_workflow_under_test", SCRIPTS / "submit_workflow.py")


@pytest.mark.parametrize("content, expected", [
    (None, "http://127.0.0.1:8188"),
    ("", "http://127.0.0.1:8188"),
    ("WEB_VERSION: dev\n", "http://127.0.0.1:8188"),
    ("COMFYUI_URL:\n", "http://127.0.0.1:8188"),
    ('COMFYUI_URL: "  "\n', "http://127.0.0.1:8188"),
    ('COMFYUI_URL: "https://comfy.example/prefix/" # comment\n', "https://comfy.example/prefix"),
    ("COMFYUI_URL: localhost:9000\n", "http://localhost:9000"),
])
def test_submit_url_config_and_fallback(submit_workflow_module, tmp_path, content, expected):
    path = tmp_path / "config.yaml"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert submit_workflow_module.resolve_comfyui_url(None, path) == expected


def test_explicit_url_ignores_even_invalid_config(submit_workflow_module, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("COMFYUI_URL: [invalid", encoding="utf-8")
    assert submit_workflow_module.resolve_comfyui_url("localhost:9999/", path) == "http://localhost:9999"


@pytest.mark.parametrize("content", ["COMFYUI_URL: [invalid", "- value", "COMFYUI_URL: 42", "COMFYUI_URL: ftp://example.com", "COMFYUI_URL: http://localhost:99999"])
def test_invalid_config_does_not_silently_change_instance(submit_workflow_module, tmp_path, content):
    path = tmp_path / "config.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        submit_workflow_module.resolve_comfyui_url(None, path)


def test_config_location_for_bundled_and_copied_skill(submit_workflow_module, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert submit_workflow_module.default_config_path() == ROOT / "config.yaml"
    copied_script = tmp_path / "installed/skill/scripts/submit_workflow.py"
    monkeypatch.setattr(submit_workflow_module, "__file__", str(copied_script))
    assert submit_workflow_module.default_config_path() == tmp_path / "config.yaml"
    monkeypatch.chdir(SCRIPTS)
    assert submit_workflow_module.default_config_path() == ROOT / "config.yaml"


def _template_workflow() -> dict:
    return json.loads(TEMPLATE.read_text(encoding="utf-8"))


def _node(workflow: dict, node_id: int) -> dict:
    return next(node for node in workflow["nodes"] if node.get("id") == node_id)


def test_loader_replacement_updates_named_widget_values(customize_template_module):
    workflow = _template_workflow()

    customize_template_module.replace_hybrid_with_unet(
        workflow,
        node_id=43,
        unet_name="replacement.safetensors",
        weight_dtype="fp8_e4m3fn",
    )

    loader = _node(workflow, 43)
    assert loader["widgets_values"] == ["replacement.safetensors", "fp8_e4m3fn"]
    assert loader["widgets_values_named"] == {
        "unet_name": "replacement.safetensors",
        "weight_dtype": "fp8_e4m3fn",
    }


def test_attention_replacement_updates_or_removes_named_widget_values(
    customize_template_module,
):
    pathch_workflow = _template_workflow()
    customize_template_module.replace_attention_backend(
        pathch_workflow,
        node_id=37,
        backend="pathch-sage",
        sage_attention="sageattn_qk_int8_pv_fp16_cuda",
        allow_compile=True,
    )
    assert _node(pathch_workflow, 37)["widgets_values_named"] == {
        "sage_attention": "sageattn_qk_int8_pv_fp16_cuda",
        "allow_compile": True,
    }

    memory_workflow = _template_workflow()
    customize_template_module.replace_attention_backend(
        memory_workflow,
        node_id=37,
        backend="minimax-memory-efficient",
        sage_attention="auto",
        allow_compile=False,
    )
    assert "widgets_values_named" not in _node(memory_workflow, 37)
    for workflow in (memory_workflow, pathch_workflow):
        assert set(_node(workflow, 37)["outputs"][0]["links"]) == {84, 85}


def test_locked_audio_must_overlap_every_task_segment(patch_workflow_module):
    track_data = {
        "frame_rate": 24,
        "total_length": 240,
        "tracks": [
            {
                "id": "tasks",
                "type": "task",
                "segments": [
                    {
                        "id": "task-1",
                        "start_frame": 0,
                        "end_frame": 120,
                        "content": {"images": []},
                    },
                    {
                        "id": "task-2",
                        "start_frame": 120,
                        "end_frame": 240,
                        "content": {"images": []},
                    },
                ],
            },
            {
                "id": "master-audio",
                "type": "audio",
                "audio_locked": True,
                "segments": [
                    {
                        "id": "audio-1",
                        "start_frame": 0,
                        "end_frame": 120,
                        "content": {"media_type": "audio"},
                    }
                ],
            },
        ],
    }

    with pytest.raises(
        patch_workflow_module.WorkflowError,
        match=r"does not overlap task segments: \[\(120, 240\)\]",
    ):
        patch_workflow_module.validate_track_data(track_data, recalculate=False)


def test_audio_and_video_tracks_may_be_locked_together(patch_workflow_module):
    track_data = {
        "frame_rate": 24,
        "total_length": 120,
        "tracks": [
            {
                "id": "tasks",
                "type": "task",
                "segments": [{
                    "id": "task-1",
                    "start_frame": 0,
                    "end_frame": 120,
                    "content": {"images": []},
                }],
            },
            {
                "id": "locked-video",
                "type": "video",
                "audio_locked": True,
                "segments": [{
                    "id": "video-1",
                    "start_frame": 0,
                    "end_frame": 120,
                    "content": {"media_type": "video"},
                }],
            },
            {
                "id": "locked-audio",
                "type": "audio",
                "audio_locked": True,
                "segments": [{
                    "id": "audio-1",
                    "start_frame": 0,
                    "end_frame": 120,
                    "content": {"media_type": "audio"},
                }],
            },
        ],
    }

    patch_workflow_module.validate_track_data(track_data, recalculate=False)

    _result, report = patch_workflow_module.apply_plan(
        _template_workflow(),
        {
            "editor": {"track_data": track_data},
            "project": {"segment_start_number": 1, "segment_count": 1},
        },
    )
    assert report["project_changes"]["segment_count"] == {"from": -1, "to": 1}


def test_locked_video_accepts_context_swap_tasks(patch_workflow_module):
    track_data = {
        "frame_rate": 24,
        "total_length": 360,
        "tracks": [
            {
                "id": "tasks",
                "type": "task",
                "segments": [
                    {
                        "id": f"task-{index + 1}",
                        "start_frame": index * 240,
                        "end_frame": min((index + 1) * 240, 360),
                        "content": {
                            "images": [],
                            "continuity_mode": "context_swap",
                        },
                    }
                    for index in range(2)
                ],
            },
            {
                "id": "reference-video",
                "type": "video",
                "audio_locked": True,
                "segments": [{
                    "id": "video-1",
                    "start_frame": 0,
                    "end_frame": 360,
                    "content": {
                        "media_type": "video",
                        "source_type": "input",
                        "file_path": "reference.mp4",
                    },
                }],
            },
        ],
    }

    patch_workflow_module.validate_track_data(track_data, recalculate=False)


def test_rejects_unknown_task_continuity_mode(patch_workflow_module):
    track_data = {
        "frame_rate": 24,
        "total_length": 24,
        "tracks": [{
            "id": "tasks",
            "type": "task",
            "segments": [{
                "id": "task-1",
                "start_frame": 0,
                "end_frame": 24,
                "content": {"images": [], "continuity_mode": "swap"},
            }],
        }],
    }

    with pytest.raises(
        patch_workflow_module.WorkflowError,
        match="continuity_mode must be 'shot', 'context', 'context_drift', 'context_window', or 'context_swap'",
    ):
        patch_workflow_module.validate_track_data(track_data, recalculate=False)


def test_shared_media_accepts_task_images_audio_video_and_legacy_audio(
    patch_workflow_module,
):
    track_data = {
        "frame_rate": 24,
        "total_length": 24,
        "tracks": [
            {
                "id": "tasks",
                "type": "task",
                "segments": [{
                    "id": "task-1",
                    "start_frame": 0,
                    "end_frame": 24,
                    "content": {
                        "images": [{
                            "id": "shared-image",
                            "source_type": "input",
                            "file_path": "shared.png",
                            "shared_reference": True,
                        }],
                    },
                }],
            },
            {
                "id": "audio",
                "type": "audio",
                "segments": [{
                    "id": "audio-1",
                    "start_frame": 0,
                    "end_frame": 24,
                    "content": {
                        "media_type": "audio",
                        "source_type": "input",
                        "file_path": "voice.wav",
                        "speaker_reference": True,
                    },
                }],
            },
            {
                "id": "video",
                "type": "video",
                "segments": [{
                    "id": "video-1",
                    "start_frame": 0,
                    "end_frame": 24,
                    "content": {
                        "media_type": "video",
                        "source_type": "input",
                        "file_path": "reference.mp4",
                        "shared_reference": True,
                    },
                }],
            },
        ],
    }

    patch_workflow_module.validate_track_data(track_data, recalculate=False)
    video_summary = patch_workflow_module.summarize_track(track_data["tracks"][2])
    assert video_summary["media"][0]["shared_reference"] is True


def test_shared_media_rejects_multiple_references_on_one_media_track(
    patch_workflow_module,
):
    track_data = {
        "frame_rate": 24,
        "total_length": 48,
        "tracks": [{
            "id": "video",
            "type": "video",
            "segments": [
                {
                    "id": f"video-{index}",
                    "start_frame": index * 24,
                    "end_frame": (index + 1) * 24,
                    "content": {
                        "media_type": "video",
                        "shared_reference": True,
                    },
                }
                for index in range(2)
            ],
        }],
    }

    with pytest.raises(
        patch_workflow_module.WorkflowError,
        match="Each audio/video track may contain only one shared reference",
    ):
        patch_workflow_module.validate_track_data(track_data, recalculate=False)


def test_template_metadata_matches_documented_asset():
    workflow = _template_workflow()

    assert workflow["version"] == 0.4
    assert len(workflow["nodes"]) == 21
    assert len(workflow["links"]) == 26
    digest = hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()
    assert digest == "d037220508f647a8241875691f13119a79c17b588d38134d20d5258a5d51e3f2"
    for directory in (SKILL_ROOT, SKILL_ROOT.with_suffix(".en")):
        assert digest in (directory / "references/template-workflow.md").read_text(encoding="utf-8")
    editor = _node(workflow, 14)
    assert editor["widgets_values"][2] == 1
    assert editor["widgets_values"][4] == editor["widgets_values_named"]["track_data"]
    timeline = json.loads(editor["widgets_values"][4])
    assert [track["type"] for track in timeline["tracks"]] == ["task", "video"]
    assert all(not track["segments"] for track in timeline["tracks"])
    assert _node(workflow, 15)["widgets_values"][12:] == ["false", "auto", ""]
    assert [82, 43, 0, 37, 0, "MODEL"] in workflow["links"]
    assert [85, 37, 0, 46, 0, "MODEL"] in workflow["links"]


def test_project_start_number_updates_positional_and_named_widgets(
    patch_workflow_module,
):
    result, report = patch_workflow_module.apply_plan(
        _template_workflow(),
        {"project": {"segment_start_number": 2}},
    )

    project = _node(result, report["project_node_id"])
    assert project["widgets_values"][2] == 2
    assert project["widgets_values_named"]["segment_start_number"] == 2


def test_project_dynamic_widgets_round_trip(patch_workflow_module):
    original = _template_workflow()
    patch = {
        "sampling_mode": "selflift", "transition_ratio": 0.45,
        "enabled_tiling": "true", "tile_count": 4,
        "ref2va_mode": "custom", "vlm_bf16": False,
        "control_after_generate": "fixed",
    }
    result, _ = patch_workflow_module.apply_plan(original, {"project": patch})
    node = _node(result, 15)
    assert node["widgets_values"][7:] == [
        "selflift", 0.45, 0.6, False, False, 1.4, _node(original, 15)["widgets_values"][11],
        "true", 4, "custom", True, False, False, "",
    ]
    named = node["widgets_values_named"]
    assert named["control_after_generate"] == "fixed"
    assert named["sampling_mode.transition_ratio"] == 0.45
    assert named["enabled_tiling.tile_count"] == 4
    assert named["ref2va_mode.vlm_bf16"] is False
    summary = patch_workflow_module.inspect_workflow(result)["projects"][0]
    assert all(summary[key] == value for key, value in patch.items())
    updated, _ = patch_workflow_module.apply_plan(result, {"project": {"upscale_by": 1.75}})
    assert _node(updated, 15)["widgets_values"][12] == 1.75
    restored, _ = patch_workflow_module.apply_plan(updated, {"project": {
        "sampling_mode": "single", "enabled_tiling": "false", "ref2va_mode": "auto",
        "control_after_generate": "randomize", "upscale_by": 1.4,
    }})
    assert restored == original


def test_legacy_project_patch_preserves_layout_until_extended(patch_workflow_module):
    workflow = _template_workflow()
    node = _node(workflow, 15)
    del node["widgets_values"][12:]
    del node["widgets_values_named"]
    result, _ = patch_workflow_module.apply_plan(workflow, {"project": {"sampling_mode": "dual"}})
    assert len(_node(result, 15)["widgets_values"]) == 12
    updated, _ = patch_workflow_module.apply_plan(result, {"project": {"ref2va_mode": "native"}})
    assert _node(updated, 15)["widgets_values"][-2:] == ["false", "native"]
    assert "widgets_values_named" not in _node(updated, 15)


@pytest.mark.parametrize("patch", [
    {"tile_count": 4}, {"enabled_tiling": "true", "tile_count": 9},
    {"lowres_scale": 0.5}, {"sampling_mode": "selflift", "transition_ratio": 1},
    {"ref2va_mode": "native", "enable_codecopsd": True},
    {"ref2va_mode": "custom", "disable_ref_cache": "false"}, {"ref2va_mode": "unknown"},
])
def test_reject_invalid_dynamic_options(patch_workflow_module, patch):
    with pytest.raises(patch_workflow_module.WorkflowError):
        patch_workflow_module.apply_plan(_template_workflow(), {"project": patch})


EXAMPLES = sorted((ROOT / "example_workflows").glob("*.json"))


@pytest.mark.parametrize("path", [TEMPLATE, *EXAMPLES], ids=lambda p: p.stem)
def test_example_workflow_connections(path):
    workflow = json.loads(path.read_text(encoding="utf-8"))
    if path != TEMPLATE:
        assert path.with_suffix(".jpg").is_file()
    links = {link[0]: link for link in workflow["links"]}
    assert len(links) == len(workflow["links"])
    for link_id, source, out_slot, target, in_slot, _ in links.values():
        assert link_id in _node(workflow, source)["outputs"][out_slot]["links"]
        assert _node(workflow, target)["inputs"][in_slot]["link"] == link_id
    for node in workflow["nodes"]:
        for index, output in enumerate(node.get("outputs", [])):
            for link_id in output.get("links") or []:
                assert links[link_id][1:3] == [node["id"], index]
        for index, item in enumerate(node.get("inputs", [])):
            if item.get("link") is not None:
                assert links[item["link"]][3:5] == [node["id"], index]


@pytest.mark.parametrize("path", [p for p in EXAMPLES if "H3" in p.stem], ids=lambda p: p.stem)
def test_h3_examples_support_editor_patches(patch_workflow_module, path):
    workflow = json.loads(path.read_text(encoding="utf-8"))
    for node in workflow["nodes"]:
        if node["type"] == "easy minimaxH3ToVideo":
            assert node["widgets_values_named"]["ref2va_mode"] == node["widgets_values"][-1] == "auto"
        if node["type"] == "easy multitrackProject":
            assert node["widgets_values_named"]["upscale_by"] == node["widgets_values"][10] == 1.4
            assert node["widgets_values_named"]["ref2va_mode"] == node["widgets_values"][13] == "auto"
        if node["type"] == "easy multiTrackTaskOutput":
            assert [item["name"] for item in node["outputs"][-2:]] == ["LOCKED_AUDIO", "mods"]
            for item in node["inputs"]:
                if item.get("link") is not None and item["name"] == "task_index":
                    assert next(link[-1] for link in workflow["links"] if link[0] == item["link"]) == "INT"
    result, report = patch_workflow_module.apply_plan(workflow, {"editor": {
        "resolution": {"resolution": "width x height (custom)", "width": 32, "height": 32},
    }})
    assert report["changed_node_ids"] == [report["editor_node_id"]]
    assert result["links"] == workflow["links"]
    if report["project_node_id"] is None:
        with pytest.raises(patch_workflow_module.WorkflowError):
            patch_workflow_module.apply_plan(workflow, {"project": {"sampling_mode": "dual"}})


def test_project_preview_survives_dynamic_widget_changes(patch_workflow_module):
    source = _template_workflow()
    project = _node(source, 15)
    assert project["widgets_values_named"]["easy-media-sampling-preview"] == ""
    changed, _ = patch_workflow_module.apply_plan(source, {"project": {"ref2va_mode": "custom"}})
    assert _node(changed, 15)["widgets_values"][-5:] == ["custom", True, True, False, ""]
    assert patch_workflow_module.inspect_workflow(changed)["projects"][0]["ref2va_mode"] == "custom"
    restored, _ = patch_workflow_module.apply_plan(changed, {"project": {"ref2va_mode": "auto"}})
    assert restored == source


@pytest.mark.parametrize("path", [
    p for p in EXAMPLES if "H3" in p.stem and "Easy_Project" not in p.stem
], ids=lambda p: p.stem)
def test_h3_prompt_enhancement_uses_direct_enable_input(path):
    workflow = json.loads(path.read_text(encoding="utf-8"))
    nodes = workflow["nodes"]
    links = {link[0]: link for link in workflow["links"]}
    enhancer = next(n for n in nodes if n["type"] == "easy multiTrackPromptEnhancer")
    inputs = {port["name"]: port["link"] for port in enhancer["inputs"]}
    toggle = _node(workflow, links[inputs["enabled"]][1])
    assert toggle["type"] == "PrimitiveBoolean"
    assert toggle["widgets_values"] == [False]
    clip = _node(workflow, links[inputs["model.clip"]][1])
    assert clip["type"] == "CLIPLoader"
    assert clip["widgets_values"][0] == "qwen3.5-9b-w4a8.safetensors"
    assert enhancer["widgets_values_named"]["model"] == "custom_clip (local)"
    prompt_link, = enhancer["outputs"][0]["links"]
    assert _node(workflow, links[prompt_link][3])["type"] == "PreviewAny"
    assert not any(n["type"] == "MiniMaxH3HybridLoader" for n in nodes)
    assert any(
        n["type"] == "UNETLoader" and "b25-49" in n["widgets_values"][0]
        for n in nodes
    )
