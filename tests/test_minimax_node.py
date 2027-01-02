import importlib.util
from importlib import import_module
from io import BytesIO
import json
import math
import os
import sys
import types
from fractions import Fraction
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from PIL import Image


@pytest.fixture(autouse=True)
def _isolate_minimax_project_output(tmp_path, monkeypatch):
    monkeypatch.setenv("EASY_MEDIA_TEST_PROJECT_OUTPUT", str(tmp_path))


class _Port:
    def __init__(self, name=None, **kwargs):
        self.name = name
        self.kwargs = kwargs


class _PortType:
    @staticmethod
    def Input(name, **kwargs):
        return _Port(name, **kwargs)

    @staticmethod
    def Output(name=None, **kwargs):
        return _Port(name, **kwargs)


class _DynamicCombo(_PortType):
    @staticmethod
    def Option(name, inputs):
        return name, inputs


class _Autogrow:
    Type = dict

    class TemplatePrefix:
        def __init__(self, input, prefix, min=1, max=10):
            self.input = input
            self.prefix = prefix
            self.min = min
            self.max = max

    @staticmethod
    def Input(name, **kwargs):
        return _Port(name, **kwargs)


class _NodeOutput:
    def __init__(self, *values, expand=None, **kwargs):
        self.values = values
        self.expand = expand
        self.kwargs = kwargs


class _Schema:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _NestedTensor:
    is_nested = True

    def __init__(self, values):
        self.values = tuple(values)
        self.tensors = self.values

    def unbind(self):
        return self.values


def _h3_context_latent(value: int | float = 0, video_steps: int = 7):
    video = torch.full((1, 24, video_steps, 2, 2), float(value))
    pixel_frames = sum((1, 4, 4, 4, 4)[index % 5] for index in range(video_steps))
    audio_steps = round(pixel_frames * 5 / 3)
    audio = torch.full((1, 32, 2, audio_steps), float(value) + 100)
    return {"samples": _NestedTensor((video, audio))}


def _empty_h3_context_latent(video_steps: int = 7):
    video = torch.zeros(1, 24, video_steps, 2, 2)
    pixel_frames = sum((1, 4, 4, 4, 4)[index % 5] for index in range(video_steps))
    audio_steps = round(pixel_frames * 5 / 3)
    audio = torch.zeros(1, 32, 2, audio_steps)
    return {"samples": _NestedTensor((video, audio))}


def _h3_conditioning_cache_dir(tmp_path):
    return tmp_path / "easy_media" / "h3_conditioning_cache"


def _h3_video_anchor_latent(value: int | float = 0):
    return {"samples": torch.full((1, 24, 2, 2, 2), float(value))}


@pytest.fixture
def existing_video_project(monkeypatch, tmp_path):
    node_module = _load_minimax_node(monkeypatch)._project_module
    monkeypatch.delitem(sys.modules, "easy_media.utils.h3_project_video", raising=False)
    project_video = import_module("easy_media.utils.h3_project_video")
    project_dir = project_video.h3_project_directory("demo")
    project_dir.mkdir(parents=True)
    for name in ("video_0_1.mp4", "video_0_2.mp4", "video_2_1.mp4"):
        (project_dir / name).write_text(name)
    manifest = {
        "segments": {
            "2": {"active_generation": 1, "generations": {"1": {"video": "video_2_1.mp4"}}},
            "0": {
                "active_generation": 2,
                "generations": {
                    "1": {"video": "video_0_1.mp4"},
                    "2": {"video": "video_0_2.mp4", "continuity_mode": "context"},
                },
            },
        },
    }
    (project_dir / "project.json").write_text(json.dumps(manifest))
    return node_module, project_video, project_dir, manifest


@pytest.mark.parametrize("joint", [True, False])
def test_get_project_video_uses_selected_version(existing_video_project, monkeypatch, joint):
    from easy_media.utils.h3_conditioning_cache import save_project_conditioning

    nodes, project_video, project_dir, manifest = existing_video_project
    node = nodes.EasyGetVideosFromProject
    schema = node.define_schema()
    assert [item.name for item in schema.inputs] == ["project_name", "segment_number"]
    assert [item.name for item in schema.outputs] == ["VIDEO", "LATENT", "CONDITIONING", "width", "height", "frames"]
    version = manifest["segments"]["0"]["generations"]["2"]
    version["joint_decode"] = joint
    for stage, value in (("render", 1), ("context", 2)):
        for kind in ("latent", "conditioning"):
            field = f"{stage}_{kind}"
            version[field] = f"{field}_0_2.safetensors"
        project_video.save_h3_latent(_h3_context_latent(value), project_dir / version[f"{stage}_latent"])
        save_project_conditioning([[torch.tensor([value]), {"data": (1, 2)}]], project_dir / version[f"{stage}_conditioning"])
    (project_dir / "project.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(project_video, "ffprobe_info", lambda _: dict(width=512, height=320, frame_count=39))
    video, latent, conditioning, *dimensions = node.execute("demo", 1).values
    assert Path(video.path) == project_dir / "video_0_2.mp4"
    assert dimensions == [512, 320, 39]
    assert torch.all(latent["samples"].unbind()[0] == (1 if joint else 2))
    assert conditioning[0][0].item() == (1 if joint else 2)
    assert conditioning[0][1]["data"] == (1, 2)
    with pytest.raises(ValueError, match="no active"):
        node.execute("demo", 2)


@pytest.mark.parametrize("save_mode", ["new", "override"])
def test_save_joint_version_round_trip(existing_video_project, monkeypatch, save_mode):
    from easy_media.utils.h3_conditioning_cache import save_project_conditioning

    nodes, project_video, directory, manifest = existing_video_project
    versions = manifest["segments"]["0"]["generations"]
    generation = versions["2"]
    generation.update(joint_decode=True, render_latent="render_latent_0_2.safetensors",
                      render_conditioning="render_conditioning_0_2.safetensors")
    project_video.save_h3_latent(_h3_context_latent(1), directory / generation["render_latent"])
    save_project_conditioning([[torch.ones(1), {}]], directory / generation["render_conditioning"])
    (directory / "project.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(project_video, "_stage_replacement_video",
                        lambda video, original, locked_audio, staged: staged.write_text(video))
    monkeypatch.setattr(project_video, "ffprobe_info", lambda _: dict(width=512, height=320, frame_count=39))
    nodes.EasySaveVideosToProject.execute("new video", "demo", 1, save_mode, _h3_context_latent(7))
    video, latent, conditioning, *_ = nodes.EasyGetVideosFromProject.execute("demo", 1).values
    assert Path(video.path).read_text() == "new video"
    assert torch.all(latent["samples"].unbind()[0] == 7)
    assert conditioning[0][0].item() == 1
    segment = json.loads((directory / "project.json").read_text())["segments"]["0"]
    assert segment["active_generation"] == (3 if save_mode == "new" else 2)
    assert segment["generations"]["1"] == versions["1"]


def test_overwrite_project_video_keeps_generation_and_full_render_latent(
    existing_video_project, monkeypatch,
):
    nodes, project_video, project_dir, manifest = existing_video_project
    monkeypatch.setattr(
        project_video, "_stage_replacement_video",
        lambda video, original, locked_audio, staged: staged.write_text(video),
    )
    video, _ = _h3_context_latent(3, 12)["samples"].unbind()
    _, audio = _h3_context_latent(8, 12)["samples"].unbind()
    node = nodes.EasySaveVideosToProject
    schema = node.define_schema()
    assert schema.is_output_node is True
    assert schema.node_id == "easy saveProjectVideos"
    assert schema.display_name == "Save Video to Project"
    assert [port.name for port in schema.inputs] == [
        "video", "latent", "project_name", "segment_number", "project_save",
    ]
    assert schema.inputs[1].kwargs["optional"] is True
    assert schema.inputs[-1].kwargs["options"] == ["override", "new"]
    assert schema.inputs[-1].kwargs["default"] == "override"
    assert node.execute(
        "replacement", "demo", 1,
        latent={"samples": _NestedTensor((video, audio))},
    ).values == ("demo",)

    updated = json.loads((project_dir / "project.json").read_text())["segments"]
    assert updated["0"]["active_generation"] == 2
    assert updated["0"]["generations"]["1"] == manifest["segments"]["0"]["generations"]["1"]
    assert updated["2"] == manifest["segments"]["2"]
    generation = updated["0"]["generations"]["2"]
    assert generation["continuity_mode"] == "context"
    assert (project_dir / generation["video"]).read_text() == "replacement"
    context_path = project_dir / generation["render_latent"]
    video_tail, audio_tail = project_video.load_h3_latent(context_path)["samples"].unbind()
    assert torch.equal(video_tail, video)
    assert torch.equal(audio_tail, audio)

    context_mtime = context_path.stat().st_mtime_ns
    assert node.execute(
        "second replacement", "demo", 1,
    ).values == ("demo",)
    assert (project_dir / generation["video"]).read_text() == "second replacement"
    assert context_path.stat().st_mtime_ns == context_mtime


@pytest.mark.parametrize("project_save", ["new", "override"])
def test_save_project_videos_refreshes_combine_after_publishing_batch(
    existing_video_project, monkeypatch, project_save,
):
    nodes, project_video, _, _ = existing_video_project
    monkeypatch.setattr(
        project_video, "_stage_replacement_video",
        lambda video, original, locked_audio, staged: staged.write_text(video),
    )
    notifications = []

    def send_sync(event, payload, sid):
        paths = project_video.load_h3_project_video_paths(payload["project_name"], 1, -1)
        notifications.append((event, payload, sid, [path.read_text() for path in paths]))

    _set_project_workflow(nodes.EasySaveVideosToProject)
    monkeypatch.setattr(sys.modules["server"].PromptServer.instance, "send_sync", send_sync)
    nodes.EasySaveVideosToProject.execute(
        "first replacement", "demo", 1, project_save=project_save,
    )
    assert notifications == [(
        "easy_multitrack_project_refresh",
        {"project_name": "demo", "phase": "after_save", "segment_index": 0, "workflow_id": "workflow-a"},
        "client-a",
        ["first replacement", "video_2_1.mp4"],
    )]


def test_project_data_normalizes_clip_frames_to_timeline_fps(
    existing_video_project, monkeypatch,
):
    _, _, directory, manifest = existing_video_project
    manifest.update(fps=12.5, width=512, height=320, task_segments=[])
    (directory / "project.json").write_text(json.dumps(manifest))
    video = import_module("easy_media.utils.video")
    monkeypatch.setattr(video, "ffprobe_info", lambda _: {
        "width": 512, "height": 320, "frame_count": 126, "fps": 25.0, "duration": 5.04,
    })
    data = import_module("easy_media.utils.h3_project").load_h3_project_data("demo")
    assert data["frame_rate"] == 12.5
    assert [clip["source_frame_count"] for clip in data["clips"]] == [63, 63]


@pytest.mark.parametrize("project_save", ["new", "override"])
def test_save_project_videos_restores_media_if_manifest_update_fails(
    existing_video_project, monkeypatch, project_save,
):
    _, project_video, project_dir, manifest = existing_video_project
    monkeypatch.setattr(
        project_video, "_stage_replacement_video",
        lambda video, original, locked_audio, staged: staged.write_text(video),
    )
    original_replace = Path.replace

    def fail_manifest_update(source, destination):
        if destination == project_dir / "project.json":
            raise OSError("manifest blocked")
        return original_replace(source, destination)

    monkeypatch.setattr(Path, "replace", fail_manifest_update)
    original_files = sorted(project_dir.iterdir())
    with pytest.raises(OSError, match="manifest blocked"):
        project_video.save_h3_project_videos(
            "demo", 1, -1, ["one", "two"], project_save=project_save,
        )
    assert json.loads((project_dir / "project.json").read_text()) == manifest
    assert sorted(project_dir.iterdir()) == original_files
    for name in ("video_0_2.mp4", "video_2_1.mp4"):
        assert (project_dir / name).read_text() == name


def test_overwrite_project_video_latent_reuses_saved_audio_context(
    existing_video_project, monkeypatch,
):
    nodes, project_video, project_dir, manifest = existing_video_project
    generation = manifest["segments"]["0"]["generations"]["2"]
    generation["context_latent"] = "context_latent_0_2.safetensors"
    generation["context_latent_low"] = "context_latent_low_0_2.safetensors"
    for field, value in (("context_latent", 1), ("context_latent_low", 2)):
        project_video.save_h3_latent(_h3_context_latent(value), project_dir / generation[field])
    (project_dir / "project.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(
        project_video, "_stage_replacement_video",
        lambda video, original, locked_audio, staged: staged.write_text(video),
    )
    video, _ = _h3_context_latent(9, 12)["samples"].unbind()
    _, saved_audio = _h3_context_latent(1)["samples"].unbind()
    nodes.EasySaveVideosToProject.execute(
        "replacement", "demo", 1, latent={"samples": video}, project_save="override",
    )
    updated = json.loads((project_dir / "project.json").read_text())["segments"]["0"]["generations"]["2"]
    video_tail, audio_tail = project_video.load_h3_latent(
        project_dir / updated["context_latent"],
    )["samples"].unbind()
    assert torch.equal(project_video.load_h3_latent(project_dir / updated["render_latent"])["samples"], video)
    assert torch.all(video_tail == 1)
    assert torch.equal(audio_tail, saved_audio)
    assert updated["context_latent_low"] == generation["context_latent_low"]


def test_overwrite_project_rejects_audio_only_and_incomplete_joint_latents(existing_video_project, monkeypatch):
    _, project_video, project_dir, manifest = existing_video_project
    monkeypatch.setattr(
        project_video, "_stage_replacement_video",
        lambda video, original, locked_audio, staged: staged.write_text(video),
    )
    _, audio = _h3_context_latent()["samples"].unbind()
    for samples, message in ((audio, "H3 video stream"), (_NestedTensor((audio,)), "both video and audio")):
        with pytest.raises(ValueError, match=message):
            project_video.save_h3_project_videos(
                "demo", 1, 1, ["replacement"], project_save="override", latents=[{"samples": samples}],
            )
    assert json.loads((project_dir / "project.json").read_text()) == manifest
    assert (project_dir / "video_0_2.mp4").read_text() == "video_0_2.mp4"


@pytest.mark.parametrize("supply_latent", [False, True])
def test_new_project_video_preserves_history_beyond_generation_limit(
    existing_video_project, monkeypatch, supply_latent,
):
    nodes, project_video, project_dir, manifest = existing_video_project
    versions = manifest["segments"]["0"]["generations"]
    for index in range(3, 11):
        filename = f"video_0_{index}.mp4"
        (project_dir / filename).write_text(filename)
        versions[str(index)] = {"video": filename}
    source = versions["2"]
    for field in ("context_latent", "context_latent_low"):
        source[field] = f"{field}_0_2.safetensors"
        project_video.save_h3_latent(_h3_context_latent(2), project_dir / source[field])
    manifest_path = project_dir / "project.json"
    manifest_path.write_text(json.dumps(manifest))
    original_files = {path: path.read_bytes() for path in project_dir.iterdir() if path != manifest_path}
    monkeypatch.setattr(
        project_video, "_stage_replacement_video",
        lambda video, original, locked_audio, staged: staged.write_text(video),
    )

    latent = _h3_context_latent(11) if supply_latent else None
    assert nodes.EasySaveVideosToProject.execute(
        "replacement", "demo", 1, latent=latent, project_save="new",
    ).values == ("demo",)

    segment = json.loads(manifest_path.read_text())["segments"]["0"]
    assert segment["active_generation"] == 11
    assert {key: segment["generations"][key] for key in versions} == versions
    assert all(path.read_bytes() == contents for path, contents in original_files.items())
    assert project_video.choose_h3_generation(project_dir, 0, override=True) == 11
    generation = segment["generations"]["11"]
    assert project_video.load_h3_project_video_paths("demo", 1, 1) == [project_dir / "video_0_11.mp4"]
    assert (project_dir / generation["video"]).read_text() == "replacement"
    assert generation["continuity_mode"] == source["continuity_mode"]
    video_tail, _ = project_video.load_h3_latent(project_dir / generation["context_latent"])["samples"].unbind()
    assert torch.all(video_tail == 2)
    if supply_latent:
        assert torch.all(project_video.load_h3_latent(project_dir / generation["render_latent"])["samples"].unbind()[0] == 11)
    else:
        assert generation["context_latent_low"] == "context_latent_low_0_11.safetensors"
        assert (project_dir / generation["context_latent_low"]).read_bytes() == original_files[
            project_dir / source["context_latent_low"]
        ]


class _ProgressBar:
    instances = []

    def __init__(self, total):
        self.total = total
        self.updates = []
        self.instances.append(self)

    def update_absolute(self, value, total=None, preview=None):
        self.updates.append((value, total))


class _Clip:
    def __init__(self):
        self.tokenize_calls = []

    def tokenize(self, prompt, **kwargs):
        tokens = {"prompt": prompt, "kwargs": kwargs}
        self.tokenize_calls.append(tokens)
        return tokens

    def encode_from_tokens_scheduled(self, tokens):
        return [(torch.tensor([1.0]), {"tokens": tokens})]


class _Vae:
    def __init__(self):
        self.encoded = []

    def encode(self, value):
        self.encoded.append(value)
        temporal = 2 if value.shape[0] > 1 else 1
        return torch.zeros(1, 24, temporal, 2, 2)


class _AudioVae:
    audio_sample_rate = 32000

    def __init__(self):
        self.encoded = []

    def encode(self, value):
        self.encoded.append(value)
        return torch.zeros(1, 32, 2, 4)


class _ImageResizeKJWithNvidia:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "width": ("INT", {"default": 512}),
                "height": ("INT", {"default": 512}),
                "upscale_method": (["nvidia_rtx_vsr", "lanczos"],),
                "keep_proportion": (["stretch", "resize"], {"default": "stretch"}),
                "pad_color": ("STRING", {"default": "0, 0, 0"}),
                "crop_position": (["center"], {"default": "center"}),
                "divisible_by": ("INT", {"default": 2}),
            }
        }


class _MiniMaxLatentUpscaler:
    pass


class _MiniMaxMotionContextTrim:
    pass


class MiniMaxH3:
    unet_config = {"image_model": "minimax_h3"}


class _MiniMaxH3Model:
    def __init__(self):
        self.model = types.SimpleNamespace(model_config=MiniMaxH3())


def _load_minimax_node(monkeypatch):
    # Collection of multi-track tests can leave a partial prompt builder stub.
    monkeypatch.delitem(sys.modules, "easy_media.utils.prompt_builder", raising=False)
    monkeypatch.setitem(sys.modules, "codecopsd_codec", None)
    io = types.SimpleNamespace(
        Audio=_PortType,
        AnyType=_PortType,
        Autogrow=_Autogrow,
        Boolean=_PortType,
        Clip=_PortType,
        Combo=_PortType,
        ComfyNode=object,
        Conditioning=_PortType,
        ControlAfterGenerate=types.SimpleNamespace(fixed="fixed"),
        DynamicCombo=_DynamicCombo,
        Hidden=types.SimpleNamespace(
            prompt="PROMPT", unique_id="UNIQUE_ID", execution_list="EXECUTION_LIST",
            extra_pnginfo="EXTRA_PNGINFO",
        ),
        Custom=lambda **kwargs: _PortType,
        Float=_PortType,
        Guider=_PortType,
        Image=_PortType,
        Int=_PortType,
        Latent=_PortType,
        Model=_PortType,
        NodeOutput=_NodeOutput,
        Noise=_PortType,
        Sampler=_PortType,
        Schema=_Schema,
        Sigmas=_PortType,
        String=_PortType,
        Vae=_PortType,
        Video=_PortType,
    )
    comfy_api = types.ModuleType("comfy_api")
    comfy_api_latest = types.ModuleType("comfy_api.latest")
    comfy_api_latest.io = io
    comfy_api_latest.InputImpl = types.SimpleNamespace(
        VideoFromFile=lambda path: types.SimpleNamespace(path=path)
    )
    comfy_api_latest.Types = types.SimpleNamespace()
    comfy_api.latest = comfy_api_latest

    core_nodes = types.ModuleType("nodes")
    core_nodes.MAX_RESOLUTION = 16384
    core_nodes.NODE_CLASS_MAPPINGS = {}
    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    model_management = types.ModuleType("comfy.model_management")
    model_management.intermediate_device = lambda: torch.device("cpu")
    model_management.get_torch_device = lambda: torch.device("cpu")
    nested_tensor = types.ModuleType("comfy.nested_tensor")
    nested_tensor.NestedTensor = _NestedTensor
    comfy_utils = types.ModuleType("comfy.utils")
    comfy_utils.common_upscale = (
        lambda samples, width, height, method, crop: F.interpolate(
            samples, size=(height, width), mode="nearest"
        )
    )
    _ProgressBar.instances.clear()
    comfy_utils.ProgressBar = _ProgressBar
    def save_torch_file(state, path, metadata=None):
        torch.save({"state": state, "metadata": metadata}, path)

    def load_torch_file(
        path,
        safe_load=False,
        device=None,
        return_metadata=False,
    ):
        del safe_load
        stored = torch.load(
            BytesIO(Path(path).read_bytes()),
            map_location=device or torch.device("cpu"),
            weights_only=True,
        )
        if isinstance(stored, dict) and set(stored) == {"state", "metadata"}:
            state = stored["state"]
            metadata = stored["metadata"]
        else:
            state = stored
            metadata = None
        return (state, metadata) if return_metadata else state

    comfy_utils.save_torch_file = save_torch_file
    # The fixture writes torch archives; avoid suffix-based safetensors detection.
    comfy_utils.load_torch_file = load_torch_file
    comfy.model_management = model_management
    comfy.nested_tensor = nested_tensor
    comfy.utils = comfy_utils

    node_helpers = types.ModuleType("node_helpers")

    def conditioning_set_values(conditioning, values):
        return [(tensor, {**metadata, **values}) for tensor, metadata in conditioning]

    node_helpers.conditioning_set_values = conditioning_set_values

    torchaudio = types.ModuleType("torchaudio")
    torchaudio.functional = types.SimpleNamespace(
        resample=lambda waveform, source, target: waveform
    )
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_filename_list = lambda category: []
    folder_paths.get_output_directory = lambda: os.environ["EASY_MEDIA_TEST_PROJECT_OUTPUT"]
    folder_paths.get_temp_directory = lambda: "/tmp"
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(client_id="client-a", send_sync=lambda _event, _payload, _sid: None)
    )

    package = types.ModuleType("easy_media")
    package.__path__ = []
    nodes_package = types.ModuleType("easy_media.nodes")
    nodes_package.__path__ = []
    basic_module = types.ModuleType("easy_media.nodes.basic")

    def prepare_multitrack_project_media(info):
        has_locked_audio = any(
            isinstance(track, dict) and track.get("audio_locked") is True
            for track in info.get("tracks", [])
        )
        locked_audio = {"prepared_locked_audio": True} if has_locked_audio else None
        return info, [], [], [], locked_audio

    basic_module.prepare_multitrack_project_media = prepare_multitrack_project_media
    basic_module.crop_multitrack_project_media = (
        lambda shared_audio, shared_video, locked_audio, *_args, **_kwargs: (
            shared_audio,
            shared_video,
            locked_audio,
        )
    )
    project_modules_package = types.ModuleType("easy_media.modules")
    project_modules_package.__path__ = []
    motion_context_package = types.ModuleType("easy_media.modules.motion_context")
    motion_context_package.__path__ = []
    utils_package = types.ModuleType("easy_media.utils")
    utils_package.__path__ = [str(Path(__file__).parents[1] / "utils")]
    utils_package.log_node_info = lambda *_args, **_kwargs: None
    log_spec = importlib.util.spec_from_file_location(
        "stage_log_under_test", Path(__file__).parents[1] / "utils" / "log.py"
    )
    log_module = importlib.util.module_from_spec(log_spec)
    log_spec.loader.exec_module(log_module)
    utils_package.log_stage_time = log_module.log_stage_time
    utils_package.instrument_node_timing = log_module.instrument_node_timing
    utils_package.synchronize_execution_device = log_module.synchronize_execution_device
    utils_package.save_audio_to_temp_wav = lambda _audio: None
    utils_package.FFMPEG_RESIZE_METHODS = frozenset()
    for name in (
        "audio_db_to_gain",
        "audio_volume_db",
        "equirectangular_to_perspective",
        "load_audio_waveform",
        "load_image_tensor",
        "multitrack_is_shared_reference",
        "multitrack_is_muted_image",
        "multitrack_media_identity",
        "multitrack_segments_in_window",
        "multitrack_slot_name",
        "resize_image",
        "resize_video_with_ffmpeg",
        "resolve_video_path",
    ):
        setattr(utils_package, name, lambda *_args, **_kwargs: None)
    utils_package.audio_is_muted = (
        lambda settings: isinstance(settings, dict) and settings.get("muted") is True
    )
    models_module = types.ModuleType("easy_media.utils.models")
    models_module.detect_turbo_model = lambda model: types.SimpleNamespace(
        is_turbo=False,
        as_dict=lambda: {
            "status": "unknown",
            "is_turbo": False,
            "source": "fallback",
            "evidence": "test detector",
            "patch_count": 0,
        }
    )
    models_module.detect_turbo_lora_from_prompt = lambda prompt, node_id: None

    root = Path(__file__).parents[1]
    motion_context_package.__path__ = [str(root / "modules" / "motion_context")]
    monkeypatch.delitem(sys.modules, "easy_media.modules.motion_context.detail", raising=False)
    h3_presets_spec = importlib.util.spec_from_file_location(
        "easy_media.utils.h3_presets", root / "utils" / "h3_presets.py"
    )
    assert h3_presets_spec is not None and h3_presets_spec.loader is not None
    h3_presets_module = importlib.util.module_from_spec(h3_presets_spec)
    h3_presets_spec.loader.exec_module(h3_presets_module)
    monkeypatch.setitem(sys.modules, "comfy_api", comfy_api)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", comfy_api_latest)
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    monkeypatch.setitem(sys.modules, "easy_media.utils", utils_package)
    audio_gain_module = types.ModuleType("easy_media.utils.audio_gain")
    audio_gain_module.audio_db_to_gain = utils_package.audio_db_to_gain
    audio_gain_module.audio_is_muted = utils_package.audio_is_muted
    audio_gain_module.audio_volume_db = utils_package.audio_volume_db
    panorama_module = types.ModuleType("easy_media.utils.panorama")
    panorama_module.equirectangular_to_perspective = (
        utils_package.equirectangular_to_perspective
    )
    monkeypatch.setitem(
        sys.modules,
        "easy_media.utils.audio_gain",
        audio_gain_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "easy_media.utils.panorama",
        panorama_module,
    )
    multitrack_spec = importlib.util.spec_from_file_location(
        "easy_media.utils.multitrack", root / "utils" / "multitrack.py"
    )
    assert multitrack_spec is not None and multitrack_spec.loader is not None
    multitrack_module = importlib.util.module_from_spec(multitrack_spec)
    monkeypatch.setitem(
        sys.modules,
        "easy_media.utils.multitrack",
        multitrack_module,
    )
    multitrack_spec.loader.exec_module(multitrack_module)
    h3_project_spec = importlib.util.spec_from_file_location(
        "easy_media.utils.h3_project", root / "utils" / "h3_project.py"
    )
    assert h3_project_spec is not None and h3_project_spec.loader is not None
    h3_project_module = importlib.util.module_from_spec(h3_project_spec)
    monkeypatch.setitem(
        sys.modules,
        "easy_media.utils.h3_project",
        h3_project_module,
    )
    h3_project_spec.loader.exec_module(h3_project_module)
    h3_project_module.prepare_multitrack_project_media = (
        lambda info: basic_module.prepare_multitrack_project_media(info)
    )
    h3_project_module.crop_multitrack_project_media = (
        lambda shared_audio, shared_video, locked_audio, *args, **kwargs: (
            basic_module.crop_multitrack_project_media(
                shared_audio,
                shared_video,
                locked_audio,
                *args,
                **kwargs,
            )
        )
    )
    utils_spec = importlib.util.spec_from_file_location(
        "easy_media.utils.minimax", root / "utils" / "minimax.py"
    )
    assert utils_spec is not None and utils_spec.loader is not None
    utils_module = importlib.util.module_from_spec(utils_spec)
    utils_spec.loader.exec_module(utils_module)
    motion_context_spec = importlib.util.spec_from_file_location(
        "easy_media.modules.motion_context.core",
        root / "modules" / "motion_context" / "core.py",
    )
    assert motion_context_spec is not None and motion_context_spec.loader is not None
    motion_context_module = importlib.util.module_from_spec(motion_context_spec)
    motion_context_spec.loader.exec_module(motion_context_module)
    monkeypatch.setitem(sys.modules, "easy_media.modules.motion_context.core", motion_context_module)
    planner_spec = importlib.util.spec_from_file_location(
        "easy_media.modules.motion_context.planner",
        root / "modules" / "motion_context" / "planner.py",
    )
    assert planner_spec is not None and planner_spec.loader is not None
    planner_module = importlib.util.module_from_spec(planner_spec)
    monkeypatch.setitem(sys.modules, "easy_media.modules.motion_context.planner", planner_module)
    planner_spec.loader.exec_module(planner_module)
    streaming_vae_spec = importlib.util.spec_from_file_location(
        "easy_media.modules.motion_context.streaming_vae",
        root / "modules" / "motion_context" / "streaming_vae.py",
    )
    assert streaming_vae_spec is not None and streaming_vae_spec.loader is not None
    streaming_vae_module = importlib.util.module_from_spec(streaming_vae_spec)
    monkeypatch.setitem(
        sys.modules, "easy_media.modules.motion_context.streaming_vae", streaming_vae_module
    )
    streaming_vae_spec.loader.exec_module(streaming_vae_module)
    joint_decode_spec = importlib.util.spec_from_file_location(
        "easy_media.modules.motion_context.joint_decode",
        root / "modules" / "motion_context" / "joint_decode.py",
    )
    assert joint_decode_spec is not None and joint_decode_spec.loader is not None
    joint_decode_module = importlib.util.module_from_spec(joint_decode_spec)
    monkeypatch.setitem(sys.modules, "easy_media.modules.motion_context.joint_decode", joint_decode_module)
    joint_decode_spec.loader.exec_module(joint_decode_module)
    drift_control_module = types.ModuleType(
        "easy_media.modules.motion_context.drift_control_av"
    )
    drift_control_module.apply_context_swap_drift_control = (
        lambda model, target_latent, context_latent, **kwargs: (
            model,
            target_latent,
            int(kwargs.get("context_length", 22)),
        )
    )

    modules = {
        "comfy_api": comfy_api,
        "comfy_api.latest": comfy_api_latest,
        "nodes": core_nodes,
        "comfy": comfy,
        "comfy.model_management": model_management,
        "comfy.nested_tensor": nested_tensor,
        "comfy.utils": comfy_utils,
        "node_helpers": node_helpers,
        "torchaudio": torchaudio,
        "folder_paths": folder_paths,
        "server": server,
        "easy_media": package,
        "easy_media.nodes": nodes_package,
        "easy_media.nodes.basic": basic_module,
        "easy_media.modules": project_modules_package,
        "easy_media.modules.motion_context": motion_context_package,
        "easy_media.modules.motion_context.core": motion_context_module,
        "easy_media.modules.motion_context.planner": planner_module,
        "easy_media.modules.motion_context.drift_control_av": drift_control_module,
        "easy_media.utils": utils_package,
        "easy_media.utils.multitrack": multitrack_module,
        "easy_media.utils.h3_presets": h3_presets_module,
        "easy_media.utils.h3_project": h3_project_module,
        "easy_media.utils.models": models_module,
        "easy_media.utils.minimax": utils_module,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "comfy_extras.nodes_minimax_h3", raising=False)
    # Other test modules install a reduced graph_utils stub globally. Reload the
    # real execution package so this module always sees GraphBuilder and
    # ExecutionBlocker regardless of test order.
    monkeypatch.delitem(sys.modules, "comfy_execution.graph_utils", raising=False)
    monkeypatch.delitem(sys.modules, "comfy_execution", raising=False)

    path = root / "nodes" / "minimax.py"
    try:
        spec = importlib.util.spec_from_file_location("easy_media.nodes.minimax", path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        project_spec = importlib.util.spec_from_file_location(
            "easy_media.nodes.project",
            root / "nodes" / "project.py",
        )
        if project_spec is None or project_spec.loader is None:
            return None
        project_module = importlib.util.module_from_spec(project_spec)
        sys.modules[project_spec.name] = project_module
        project_spec.loader.exec_module(project_module)
        monkeypatch.setattr(project_module, "install_project_memory_cleanup", lambda: None)
        module.EasyMultiTrackProject = project_module.EasyMultiTrackProject
        module.EasyMultiTrackProjectVideoCombine = (
            project_module.EasyMultiTrackProjectVideoCombine
        )
        module._project_module = project_module
        return module
    except (FileNotFoundError, ImportError):
        raise


def _image_values(*values):
    return torch.tensor(values, dtype=torch.float32).reshape(len(values), 1, 1, 1)


def _base_inputs(**overrides):
    inputs = {
        "clip": [_Clip()],
        "vae": [_Vae()],
        "audio_vae": [],
        "images": [],
        "videos": [],
        "audios": [],
        "prompt": ["prompt"],
        "mode": ["multi_frames"],
        "width": [32],
        "height": [32],
        "length": [5],
        "ref_image_size": ["match"],
    }
    inputs.update(overrides)
    return inputs


def _h3_project_inputs(**overrides):
    inputs = {
        "model_loader": [{
            "model": _MiniMaxH3Model(),
            "clip": object(),
            "vae": object(),
            "audio_vae": object(),
        }],
        "tracks_info": [{
            "width": 1344,
            "height": 768,
            "frame_rate": 24,
            "format": "MiniMax",
            "tracks": [{
                "type": "task",
                "segments": [{
                    "start_frame": 0,
                    "end_frame": 120,
                    "content": {
                        "task_mode": "default",
                        "continuity_mode": "shot",
                        "images": [],
                        "user_prompt": "a cinematic scene",
                    },
                }],
            }],
        }],
    }
    inputs.update(overrides)
    return inputs


def _h3_sampling_mode(mode, **children):
    return [{"sampling_mode": [mode], **children}]


def _graph_node(output, class_type):
    return next(
        node for node in output.expand.values() if node["class_type"] == class_type
    )


@pytest.mark.parametrize("anchor,start,joint,overlap", [
    (True, 1, True, 22),
    (True, 3, True, 22),
    (True, 1, False, 22),
    (False, 2, True, 5),
])
def test_joint_context_detail_wires_single_pass_locked_audio(monkeypatch, anchor, start, joint, overlap):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(
        module._project_module, "has_h3_context_latent",
        lambda *args, **kwargs: anchor or kwargs.get("resolution") != "render_anchor",
    )
    inputs = _h3_project_inputs(
        sampling_mode=_h3_sampling_mode("single"), seed=[42], segment_start_number=[start],
    )
    info = inputs["tracks_info"][0]
    cuts = [0, 175, 328, 481, 634]
    info["tracks"][0]["segments"] = [
        {
            "start_frame": begin, "end_frame": end,
            "content": {
                "task_mode": "ref", "continuity_mode": "context" if index else "shot",
                "joint_decode": joint and index > 0, "context_overlap_frames": overlap,
            },
        }
        for index, (begin, end) in enumerate(zip(cuts, cuts[1:]))
    ]
    info["tracks"].append({
        "type": "audio", "audio_locked": True,
        "segments": [{"start_frame": 0, "end_frame": cuts[-1], "content": {"media_type": "audio"}}],
    })
    graph = module.EasyMultiTrackProject.execute(**inputs).expand
    details = {node_id: node["inputs"] for node_id, node in graph.items() if node["class_type"] == "easy h3ContextDetail"}
    expected = list(range(max(1, start - 1), 4)) if joint else []
    assert [int(node_id.rsplit("_", 1)[-1]) for node_id in details] == expected
    if anchor and expected:
        assert len({tuple(detail["root_anchor"]) for detail in details.values()}) == 1
    for (node_id, detail), index in zip(details.items(), expected):
        assert detail["masked_hold"] is True
        assert detail["seed"] == 42 + index
        assert detail["tail_noise"] == 0.02
        motion = graph[detail["latent"][0]]
        assert motion["class_type"] == "easy MiniMaxH3MotionContextHard"
        assert motion["inputs"]["hold_full_video_prefix"] is True
        if anchor:
            assert detail["frames_from_root"] == cuts[index]
            source = graph[detail["root_anchor"][0]]
            if start == 1:
                assert source["class_type"] == "easy h3FirstVideoToken"
                assert source["inputs"]["latent"][0].endswith("first_pass_sample_0")
            else:
                assert source["class_type"] == "easy h3ProjectContextLatentLoad"
                assert source["inputs"]["resolution"] == "render_anchor"
                assert source["inputs"]["segment_index"] == 0
        else:
            assert "root_anchor" not in detail
        guider = next(node for key, node in graph.items() if key.endswith(f"first_pass_guider_{index}"))
        assert guider["inputs"]["model"] == [node_id, 0]
        assert guider["inputs"]["conditioning"] == [node_id, 1]
        artifact = next(node for key, node in graph.items() if key.endswith(f"artifact_{index}"))
        metadata = json.loads(artifact["inputs"]["joint_metadata"])
        assert metadata["audio_source"] == "locked"
        assert metadata["hold_full_video_prefix"] is True
        assert metadata["context_detail"] == {"tail_noise": 0.02, **({"first_segment_index": 0} if anchor else {})}
    for index in range(max(1, start - 1), 4):
        motion = next(node for key, node in graph.items() if key.endswith(f"hard_motion_context_{index}"))
        assert motion["inputs"].get("hold_full_video_prefix", False) is joint
        assert motion["inputs"]["context_length"] == str(overlap)
        audio_lock = next(node for key, node in graph.items() if key.endswith(f"audio_lock_{index}"))
        span = graph[audio_lock["inputs"]["prepend_frames"][0]]["inputs"]
        assert span["requested_overlap"] == overlap
        assert span["valid_frames"] == cuts[index + 1] - cuts[index]
        if joint:
            artifact = next(node for key, node in graph.items() if key.endswith(f"artifact_{index}"))
            metadata = json.loads(artifact["inputs"]["joint_metadata"])
            assert metadata["valid_end_video_step"] == (overlap - 5) // 17 * 5 + 47
            assert metadata["direct_latent_context_extractable"] is True
    if joint:
        assert all(node["class_type"] != "VAEEncode" for node in graph.values())


def test_h3_context_detail_resume_reads_only_first_root_token(monkeypatch, tmp_path):
    from safetensors.torch import save_file

    module = _load_minimax_node(monkeypatch)
    project_dir = tmp_path / "easy_media" / "projects" / "demo"
    project_dir.mkdir(parents=True)
    path = project_dir / "render_latent_0_2.safetensors"
    video = torch.arange(36, dtype=torch.float32).view(1, 3, 3, 2, 2)
    save_file({"samples.0": video}, path)
    root = {"joint_decode": True, "valid_frame_start": 0, "latent_stage": "final", "render_latent": path.name}
    manifest = {"segments": {"0": {"active_generation": 2, "generations": {"2": root}}}}
    manifest_path = project_dir / "project.json"
    manifest_path.write_text(json.dumps(manifest))

    loader = module.EasyH3ProjectContextLatentLoad
    out = loader.execute("demo", 0, "render_anchor").values[0]
    torch.testing.assert_close(out["samples"], video[:, :, :1])
    assert loader.fingerprint_inputs("demo", 0, "render_anchor")[0] == str(path)

    root["valid_frame_start"] = 22
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(FileNotFoundError, match="No active H3 render_anchor"):
        loader.execute("demo", 0, "render_anchor")


def test_joint_context_resume_expands_saved_tail_from_render_latent(monkeypatch, tmp_path):
    module = _load_minimax_node(monkeypatch)
    project_dir = tmp_path / "easy_media" / "projects" / "demo"
    project_dir.mkdir(parents=True)
    render_path = project_dir / "render_latent_0_1.safetensors"
    context_path = project_dir / "context_latent_0_1.safetensors"
    full = _h3_context_latent(video_steps=57)
    video, audio = full["samples"].unbind()
    video.add_(torch.arange(57).view(1, 1, 57, 1, 1))
    audio.add_(torch.arange(audio.shape[-1]))
    module.save_h3_latent(full, render_path)
    module.save_h3_latent(module.extract_direct_context_latent(full, 175, 22), context_path)
    root = {
        "continuity_mode": "shot", "joint_decode": True, "sampling_mode": "single",
        "sampling_pass": "single", "latent_stage": "final", "audio_source": "locked",
        "valid_frame_end_exclusive": 175, "valid_end_video_step": 52,
        "direct_latent_context_extractable": True, "video_cut_aligned": True,
        "render_latent": render_path.name, "context_latent": context_path.name,
        "render_latent_hash": module.h3_artifact_file_sha256(render_path),
    }
    manifest = {"segments": {"0": {"active_generation": 1, "generations": {"1": root}}}}
    manifest_path = project_dir / "project.json"
    manifest_path.write_text(json.dumps(manifest))
    inputs = _h3_project_inputs(
        project_name=["demo"], sampling_mode=_h3_sampling_mode("single"),
        segment_start_number=[2], segment_count=[1], project_save=["new"],
    )
    inputs["tracks_info"][0]["tracks"] = [
        {"type": "task", "segments": [
            {"start_frame": 0, "end_frame": 175, "content": {"continuity_mode": "shot", "joint_decode": True}},
            {"start_frame": 175, "end_frame": 328, "content": {
                "continuity_mode": "context", "joint_decode": True, "context_overlap_frames": 39,
            }},
        ]},
        {"type": "audio", "audio_locked": True,
         "segments": [{"start_frame": 0, "end_frame": 328, "content": {"media_type": "audio"}}]},
    ]

    result = module.EasyMultiTrackProject.execute(**inputs)
    assert _graph_node(result, "easy h3ProjectContextLatentLoad")["inputs"]["render_context_frames"] == 39
    assert _graph_node(result, "easy MiniMaxH3MotionContextHard")["inputs"]["hold_full_video_prefix"] is True
    assert all(node["class_type"] != "VAEEncode" for node in result.expand.values())
    node = module.EasyH3ProjectContextLatentLoad
    restored = node.execute("demo", 0, render_context_frames=39).values[0]
    restored_video, restored_audio = restored["samples"].unbind()
    torch.testing.assert_close(restored_video, video[:, :, 40:52], rtol=0, atol=0)
    torch.testing.assert_close(restored_audio, audio[..., 227:292], rtol=0, atol=0)
    assert node.fingerprint_inputs("demo", 0, render_context_frames=39)[0] == str(render_path)

    root["video_cut_aligned"] = False
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="only saved 22 context frames"):
        module.EasyMultiTrackProject.execute(**inputs)


@pytest.mark.parametrize("root_end,strict", [(175, True), (174, False)])
def test_dual_joint_decode_preserves_full_hires_prefix_at_a_native_cut(monkeypatch, root_end, strict):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("dual"), upscale_by=[1.0])
    info = inputs["tracks_info"][0]
    info["tracks"][0]["segments"] = [
        {"start_frame": 0, "end_frame": root_end, "content": {"continuity_mode": "shot", "joint_decode": True}},
        {"start_frame": root_end, "end_frame": root_end + 153,
         "content": {"continuity_mode": "context", "joint_decode": True}},
    ]
    info["tracks"].append({
        "type": "audio", "audio_locked": True,
        "segments": [{"start_frame": 0, "end_frame": root_end + 153, "content": {"media_type": "audio"}}],
    })
    result = module.EasyMultiTrackProject.execute(**inputs)
    first = _graph_node(result, "easy MiniMaxH3MotionContextHard")["inputs"]
    second = _graph_node(result, "easy MiniMaxH3HiResContinuity")["inputs"]

    assert first.get("hold_full_video_prefix", False) is strict
    assert second["video_anchor_only"] is not strict
    assert second["video_transition_steps"] == (0 if strict else 4)


@pytest.mark.parametrize(("length", "steps", "settings", "overlap", "sequential"), [
    (90, 6, {}, 39, 4),
    (141, 10, {}, 39, 7),
    (90, 9, {"continuation_percent": 0, "context_overlap": 5}, 5, 0),
    (90, 9, {"continuation_percent": 50, "context_overlap": 22}, 22, 5),
])
def test_h3_project_context_windows_use_the_effective_sigma_schedule(
    monkeypatch, length, steps, settings, overlap, sequential,
):
    module = _load_minimax_node(monkeypatch)
    model = _MiniMaxH3Model()
    result = module._project_module.EasyH3ProjectContextWindows.execute(
        model, torch.linspace(1, 0, steps + 1), length, **settings,
    )
    assert _graph_node(result, "MiniMaxH3ContextWindows")["inputs"] == {
        "model": model, "context_length": length, "context_overlap": overlap,
        "fuse_method": "pyramid", "freenoise": False, "split_conds_to_windows": True,
        "sequential_steps": sequential, "carry_frames": 5,
    }


def _with_context_windows(inputs, durations, modes):
    segments = inputs["tracks_info"][0]["tracks"][0]["segments"]
    root = segments[0]
    start = 0
    updated = []
    for index, (duration, mode) in enumerate(zip(durations, modes)):
        updated.append({
            **root, "id": f"task-{index}", "start_frame": start, "end_frame": start + duration,
            "content": {**root["content"], "continuity_mode": mode, "user_prompt": f"Prompt {index + 1}"},
        })
        start += duration
    segments[:] = updated
    return inputs


def test_h3_project_context_window_groups_use_one_batch_and_both_passes(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setitem(sys.modules["nodes"].NODE_CLASS_MAPPINGS, "MiniMaxH3ContextWindows", object())
    inputs = _with_context_windows(
        _h3_project_inputs(
            model_loader=[["loader", 0]], sampling_mode=_h3_sampling_mode("dual"), segment_count=[1], upscale_by=[1.0],
        ),
        [124, 124, 124, 124], ["shot", "context_window", "context_window", "shot"],
    )
    segments = inputs["tracks_info"][0]["tracks"][0]["segments"]
    segments[0]["content"].update(context_window_continuation=0, context_window_overlap=22)
    segments[1]["content"].update(context_window_continuation=100, context_window_overlap=5)
    result = module.EasyMultiTrackProject.execute(**inputs)
    nodes = list(result.expand.values())
    patches = [node["inputs"] for node in nodes if node["class_type"] == "easy h3ProjectContextWindows"]
    assert len(patches) == 2
    assert {patch["context_length"] for patch in patches} == {124}
    assert {patch["sigmas"][1] for patch in patches} == {10, 12}
    assert {patch["continuation_percent"] for patch in patches} == {0}
    assert {patch["context_overlap"] for patch in patches} == {22}
    assert [node["inputs"]["task_index"] for node in nodes if node["class_type"] == "easy multiTrackTaskOutput"] == [0, 1, 2]
    assert len([node for node in nodes if node["class_type"] == "ConditioningCombine"]) == 4
    assert len([node for node in nodes if node["class_type"] in {"SamplerCustomAdvanced", "easy h3SamplingPreviewSampler"}]) == 2
    assert _graph_node(result, "EmptyMiniMaxH3LatentAV")["inputs"]["length"] >= 372
    artifact = _graph_node(result, "easy h3ProjectArtifact")["inputs"]
    assert artifact["segment_index"] == 0
    assert artifact["continuity_mode"] == "context_window"
    assert len([node for node in nodes if node["class_type"] == "easy h3ProjectArtifact"]) == 1


def test_h3_project_context_window_rejects_mismatched_predecessor_lengths(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _with_context_windows(_h3_project_inputs(), [124, 141, 124], ["shot", "context_window", "context_window"])
    with pytest.raises(ValueError, match="segment 1.*same duration and frame count"):
        module.EasyMultiTrackProject.execute(**inputs)


def test_h3_project_context_window_split_requires_restarting_the_saved_root(monkeypatch, tmp_path):
    module = _load_minimax_node(monkeypatch)
    inputs = _with_context_windows(
        _h3_project_inputs(project_name=["windows"], segment_start_number=[2], segment_count=[1]),
        [124, 124, 124], ["shot", "context_window", "shot"],
    )
    info = inputs["tracks_info"][0]
    project = module._project_module
    saved_layout = project.compact_h3_task_segments(info)
    path = project.initialize_h3_project("windows", info, tmp_path) / "project.json"
    manifest = json.loads(path.read_text())
    manifest["segments"]["0"] = {"active_generation": 0, "generations": {"0": saved_layout[0]}}
    path.write_text(json.dumps(manifest))
    info["tracks"][0]["segments"][1]["content"]["continuity_mode"] = "shot"
    with pytest.raises(ValueError, match="Generate from segment 1 again"):
        module.EasyMultiTrackProject.execute(**inputs)
    assert json.loads(path.read_text()) == manifest

    inputs["segment_start_number"] = [1]
    result = module.EasyMultiTrackProject.execute(**inputs)
    assert _graph_node(result, "easy h3ProjectArtifact")["inputs"]["segment_index"] == 0


@pytest.mark.parametrize(("generated_channels", "locked_channels"), [(1, 2), (2, 6), (6, 2)])
def test_h3_window_audio_lock_overlays_only_the_locked_members(monkeypatch, generated_channels, locked_channels):
    module = _load_minimax_node(monkeypatch)
    generated = {"waveform": torch.full((1, generated_channels, 48), 0.5), "sample_rate": 24}
    locked = {
        "waveform": torch.ones(1, locked_channels, 48), "sample_rate": 24,
        "_h3_lock_ranges": [(24, 48)], "_h3_lock_fps": 24,
    }
    output = module.EasyH3LockedAudioSelect.execute(generated, locked).values[0]["waveform"]
    channels = max(generated_channels, locked_channels)
    assert output.shape == (1, channels, 48)
    left_channels = channels if generated_channels == 1 else generated_channels
    torch.testing.assert_close(output[:, :left_channels, :24], torch.full((1, left_channels, 24), 0.5))
    torch.testing.assert_close(output[:, left_channels:, :24], torch.zeros(1, channels - left_channels, 24))
    torch.testing.assert_close(output[:, :locked_channels, 24:], torch.ones(1, locked_channels, 24))
    torch.testing.assert_close(output[:, locked_channels:, 24:], torch.zeros(1, channels - locked_channels, 24))


def test_h3_window_audio_uses_the_selected_lock_source_at_each_timeline_offset(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    multitrack = sys.modules["easy_media.utils.multitrack"]
    monkeypatch.setattr(multitrack, "audio_volume_db", lambda _: 0.0)
    monkeypatch.setattr(multitrack, "audio_db_to_gain", lambda _: 1.0)
    waveform = torch.arange(120, dtype=torch.float32).reshape(1, 1, -1)
    task_info = {"_h3_window_audio_sources": {
        "audio": {"waveform": waveform.expand(-1, 2, -1), "sample_rate": 24},
        "video": {"waveform": -waveform.expand(-1, 6, -1), "sample_rate": 24},
    }}
    locked = module._project_module.crop_h3_window_locked_audio(
        task_info, 24, 72, 24, [(0, 24, "audio"), (48, 72, "video")],
    )
    assert locked["_h3_lock_ranges"] == [(0, 24), (48, 72)]
    samples = locked["waveform"]
    torch.testing.assert_close(samples[:, :2, :24], waveform[..., 24:48].expand(-1, 2, -1))
    torch.testing.assert_close(samples[:, 2:, :24], torch.zeros(1, 4, 24))
    torch.testing.assert_close(samples[..., 24:48], torch.zeros(1, 6, 24))
    torch.testing.assert_close(samples[..., 48:], -waveform[..., 72:96].expand(-1, 6, -1))


def test_module_loads_without_native_minimax_nodes(monkeypatch):
    module = _load_minimax_node(monkeypatch)

    assert module is not None


def test_media_to_h3_refmod_refs_outputs_one_bundle_with_images_first(monkeypatch):
    node = _load_minimax_node(monkeypatch).EasyMiniMaxH3MediaToRefs
    schema = node.define_schema()
    first = torch.zeros(1, 8, 16, 3)
    batch = torch.stack((torch.ones(16, 8, 3), torch.full((16, 8, 3), 0.5)))
    first_clip_frames = torch.zeros(4, 16, 8, 3)
    second_clip_frames = torch.ones(7, 8, 16, 3)

    videos = [
        types.SimpleNamespace(
            get_components=lambda: types.SimpleNamespace(images=first_clip_frames)
        ),
        types.SimpleNamespace(
            get_components=lambda: types.SimpleNamespace(images=second_clip_frames)
        ),
    ]

    refs, = node.execute(images=[first, batch], videos=videos).values

    assert schema.category == "EasyUse/Minimax/refmod"
    assert schema.is_input_list is True
    assert [(port.name, port.kwargs["optional"]) for port in schema.inputs] == [
        ("images", True),
        ("videos", True),
    ]
    assert schema.outputs[0].kwargs.get("is_output_list", False) is False
    assert len(refs) == 5
    assert torch.equal(refs[0], first)
    assert torch.equal(refs[1], batch[0:1])
    assert torch.equal(refs[2], batch[1:2])
    assert refs[3] is first_clip_frames
    assert refs[4] is second_clip_frames
    assert len(node.execute(images=[first]).values[0]) == 1
    video_refs, = node.execute(videos=videos).values
    assert len(video_refs) == 2
    assert video_refs[0] is first_clip_frames
    assert video_refs[1] is second_clip_frames
    assert node.execute().values == ([],)


def test_save_h3_refmods_preserves_upstream_results_and_writes_thumbnail(monkeypatch, tmp_path):
    module = _load_minimax_node(monkeypatch)
    node = module.EasyMiniMaxSaveH3RefMods
    mods = [(object(), 0.6)]
    saved_mods = [(object(), 0.6)]
    path = tmp_path / "subject.v1.safetensors"

    class Saver:
        def save(self, refs, filename_prefix, subfolder):
            assert refs == mods
            assert (filename_prefix, subfolder) == ("demo_", "people")
            return {"result": (saved_mods, str(path)), "ui": {"text": [str(path)]}}

    module.comfy_nodes.NODE_CLASS_MAPPINGS["MiniMaxH3RefModSave"] = Saver
    schema = node.define_schema()
    assert schema.is_output_node
    assert schema.is_input_list
    assert [port.name for port in schema.inputs] == [
        "mods", "filename_prefix", "subfolder", "thumbnail",
    ]
    assert schema.inputs[0].kwargs["optional"] is True
    assert [port.name for port in schema.outputs] == ["mods", "saved_paths"]

    output = node.execute([mods], ["demo_"], ["people"], thumbnail=[torch.ones(1, 300, 600, 3)])

    assert output.values == (saved_mods, str(path))
    assert output.kwargs["ui"] == {"text": [str(path)]}
    with Image.open(tmp_path / "subject.v1.png") as thumbnail:
        assert thumbnail.size == (512, 256)
        assert thumbnail.getpixel((0, 0)) == (255, 255, 255)
    assert not (tmp_path / "subject.v1.preview.png").exists()


def test_h3_refmod_thumbnail_without_mods_requires_existing_model(monkeypatch, tmp_path):
    module = _load_minimax_node(monkeypatch)
    node = module.EasyMiniMaxSaveH3RefMods

    class Saver:
        def save(self, *args, **kwargs):
            pytest.fail("Thumbnail-only mode must not call the model saver")

    def find_mod_path(name):
        stem = tmp_path / name
        if not Path(f"{stem}.safetensors").is_file():
            raise FileNotFoundError(f"RefMod '{name}' not found")
        return str(stem)

    upstream = types.ModuleType("refmod_upstream_test")
    upstream._find_mod_path = find_mod_path
    Saver.__module__ = upstream.__name__
    monkeypatch.setitem(sys.modules, upstream.__name__, upstream)
    module.comfy_nodes.NODE_CLASS_MAPPINGS["MiniMaxH3RefModSave"] = Saver
    folder = tmp_path / "people"
    folder.mkdir()
    existing = folder / "demo_subject.safetensors"
    existing.write_bytes(b"original model")
    thumbnail = torch.zeros(1, 3, 4, 3)

    with pytest.raises(ValueError, match="Connect a thumbnail image"):
        node.execute()
    with pytest.raises(ValueError, match="existing RefMod filename"):
        node.execute(thumbnail=thumbnail)
    with pytest.raises(ValueError, match="one nonempty IMAGE"):
        node.execute(filename_prefix="demo_subject", thumbnail=torch.zeros(2, 3, 4, 3))
    with pytest.raises(ValueError, match="one nonempty IMAGE"):
        node.execute(
            filename_prefix=["demo_subject"], subfolder=["people"], thumbnail=[thumbnail, thumbnail],
        )
    assert not (folder / "demo_subject.png").exists()
    with pytest.raises(FileNotFoundError, match="missing/absent"):
        node.execute(filename_prefix="absent", subfolder="missing", thumbnail=thumbnail)
    assert not (tmp_path / "missing").exists()

    output = node.execute(
        filename_prefix="demo_subject.safetensors", subfolder="people", thumbnail=thumbnail,
    )

    preview = folder / "demo_subject.png"
    assert output.values == ([], str(preview))
    assert output.kwargs["ui"] == {"text": [str(preview)]}
    assert preview.is_file()
    assert list(folder.glob("*.safetensors")) == [existing]
    assert existing.read_bytes() == b"original model"


def test_h3_conditioning_cache_round_trips_and_skips_lazy_inputs(
    monkeypatch,
    tmp_path,
):
    module = _load_minimax_node(monkeypatch)
    schema_inputs = {
        item.name: item
        for item in module.EasyH3ConditioningCache.define_schema().inputs
    }
    assert schema_inputs["conditioning"].kwargs["lazy"] is True
    assert schema_inputs["latent"].kwargs["lazy"] is True
    monkeypatch.setattr(
        module.folder_paths,
        "get_temp_directory",
        lambda: str(tmp_path),
    )
    cache_logs = []
    monkeypatch.setattr(
        module,
        "log_node_info",
        lambda name, message: cache_logs.append((name, message)),
    )
    clip = _Clip()
    vae = _Vae()
    audio_vae = _AudioVae()
    model = object()
    conditioning = [(
        torch.arange(6, dtype=torch.float32).reshape(1, 2, 3),
        {
            "pooled_output": torch.ones(1, 3),
            "minimax_token_tags": torch.tensor([0, 1], dtype=torch.int64),
            "minimax_refs": [{
                "kind": "video_audio",
                "latent_t": 2,
                "latent": torch.full((1, 24, 2, 2, 2), 3.0),
                "audio_latent": torch.full((1, 32, 2, 4), 4.0),
            }],
        },
    )]
    latent = _empty_h3_context_latent(video_steps=2)
    first_status = {
        "_easy_media_cache_status": {
            "project_media": "首次加载",
            "segment_media": "首次加载",
            "task_output": "首次加载",
        }
    }
    assert module.EasyH3ConditioningCache.check_lazy_status(
        project_name="demo",
        segment_index=0,
        tracks_info=first_status,
        task_output_ready="prompt",
        model=model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
    ) == ["conditioning", "latent"]

    first = module.EasyH3ConditioningCache.execute(
        project_name="demo",
        segment_index=0,
        tracks_info=first_status,
        task_output_ready="prompt",
        model=model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
        conditioning=conditioning,
        latent=latent,
    )

    cache_path = _h3_conditioning_cache_dir(tmp_path) / "conditioning_0.safetensors"
    assert cache_path.is_file()
    assert first.values == (conditioning, latent)
    stored = torch.load(
        BytesIO(cache_path.read_bytes()),
        map_location=torch.device("cpu"),
        weights_only=True,
    )
    assert not any(name.startswith("latent.") for name in stored["state"])
    cache_metadata = json.loads(
        stored["metadata"]["easy_media_h3_conditioning_cache"]
    )
    assert cache_metadata["schema_version"] == "3"
    assert cache_metadata["scope_token"]
    assert "文件(" in cache_logs[-1][1]
    assert "=主条件(" in cache_logs[-1][1]
    assert "+参考视频(" in cache_logs[-1][1]
    assert "+参考音频(" in cache_logs[-1][1]
    assert "initial latent" not in cache_logs[-1][1]

    hit_status = {
        "_easy_media_cache_status": {
            "project_media": "命中恢复缓存",
            "segment_media": "命中恢复缓存",
            "task_output": "命中恢复缓存",
        }
    }
    original_load = module.load_h3_conditioning_cache
    load_calls = []

    def tracked_load(*args, **kwargs):
        load_calls.append(args)
        return original_load(*args, **kwargs)

    monkeypatch.setattr(module, "load_h3_conditioning_cache", tracked_load)
    required = module.EasyH3ConditioningCache.check_lazy_status(
        project_name="demo",
        segment_index=0,
        tracks_info=hit_status,
        task_output_ready="prompt",
        model=model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
    )
    assert required == []

    restored = module.EasyH3ConditioningCache.execute(
        project_name="demo",
        segment_index=0,
        tracks_info=hit_status,
        task_output_ready="prompt",
        model=model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
    )
    assert len(load_calls) == 1
    restored_conditioning, restored_latent = restored.values
    assert torch.equal(restored_conditioning[0][0], conditioning[0][0])
    assert torch.equal(
        restored_conditioning[0][1]["minimax_refs"][0]["audio_latent"],
        conditioning[0][1]["minimax_refs"][0]["audio_latent"],
    )
    assert restored_latent["samples"].is_nested is True
    assert all(
        torch.equal(actual, expected)
        for actual, expected in zip(
            restored_latent["samples"].unbind(),
            latent["samples"].unbind(),
        )
    )
    assert module.EasyH3ConditioningCache.check_lazy_status(
        project_name="demo",
        segment_index=0,
        tracks_info=hit_status,
        task_output_ready="<Video 1>",
        model=model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
    ) == ["conditioning", "latent"]
    assert module.EasyH3ConditioningCache.check_lazy_status(
        project_name="demo",
        segment_index=0,
        tracks_info=hit_status,
        task_output_ready="prompt",
        model=model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
        generation_frames=141,
    ) == ["conditioning", "latent"]
    assert len(load_calls) == 1


def test_h3_conditioning_cache_reencodes_when_model_changes(
    monkeypatch,
    tmp_path,
):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(
        module.folder_paths,
        "get_temp_directory",
        lambda: str(tmp_path),
    )
    clip = _Clip()
    vae = _Vae()
    audio_vae = _AudioVae()
    model = object()
    hit_status = {
        "_easy_media_cache_status": {
            "project_media": "命中恢复缓存",
            "segment_media": "命中恢复缓存",
            "task_output": "命中恢复缓存",
        }
    }
    module.EasyH3ConditioningCache.execute(
        project_name="demo",
        segment_index=1,
        tracks_info=hit_status,
        task_output_ready="prompt",
        model=model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
        conditioning=[(torch.ones(1), {})],
        latent=_empty_h3_context_latent(),
    )

    replacement_model = object()
    required = module.EasyH3ConditioningCache.check_lazy_status(
        project_name="demo",
        segment_index=1,
        tracks_info=hit_status,
        task_output_ready="prompt",
        model=replacement_model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
    )

    assert required == ["conditioning", "latent"]
    module.EasyH3ConditioningCache.execute(
        project_name="demo",
        segment_index=1,
        tracks_info=hit_status,
        task_output_ready="prompt",
        model=replacement_model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
        conditioning=[(torch.full((1,), 2.0), {})],
        latent=_empty_h3_context_latent(),
    )
    cache_dir = _h3_conditioning_cache_dir(tmp_path)
    assert [path.name for path in cache_dir.glob("conditioning_1*.safetensors")] == [
        "conditioning_1.safetensors"
    ]
    assert module.EasyH3ConditioningCache.check_lazy_status(
        project_name="demo",
        segment_index=1,
        tracks_info=hit_status,
        task_output_ready="prompt",
        model=replacement_model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
    ) == []


def test_h3_conditioning_cache_refuses_nonzero_initial_latent(
    monkeypatch,
    tmp_path,
):
    module = _load_minimax_node(monkeypatch)
    cache_path = tmp_path / "conditioning_0.safetensors"

    with pytest.raises(ValueError, match="must be zero-filled"):
        module.save_h3_conditioning_cache(
            [(torch.ones(1), {})],
            _h3_context_latent(1),
            cache_path,
            "encoder",
            "scope",
        )

    assert not cache_path.exists()


def test_h3_conditioning_cache_invalidates_temp_pool_once_per_queue(
    monkeypatch,
    tmp_path,
):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(
        module.folder_paths,
        "get_temp_directory",
        lambda: str(tmp_path),
    )
    clip = _Clip()
    vae = _Vae()
    audio_vae = _AudioVae()
    model = object()
    miss_status = {
        "_easy_media_cache_status": {
            "project_media": "首次加载",
            "segment_media": "首次加载",
            "task_output": "首次加载",
        }
    }

    for segment_index in (0, 1):
        module.EasyH3ConditioningCache.execute(
            project_name="demo",
            segment_index=segment_index,
            tracks_info=miss_status,
            task_output_ready="prompt",
            model=model,
            clip=clip,
            vae=vae,
            audio_vae=audio_vae,
            conditioning=[(torch.tensor([segment_index]), {})],
            latent=_empty_h3_context_latent(),
        )

    assert sorted(
        path.name for path in _h3_conditioning_cache_dir(tmp_path).glob("*.safetensors")
    ) == ["conditioning_0.safetensors", "conditioning_1.safetensors"]


def test_h3_conditioning_cache_switching_project_resets_temp_pool(
    monkeypatch,
    tmp_path,
):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(
        module.folder_paths,
        "get_temp_directory",
        lambda: str(tmp_path),
    )
    clip = _Clip()
    vae = _Vae()
    audio_vae = _AudioVae()
    model = object()
    hit_status = {
        "_easy_media_cache_status": {
            "project_media": "命中恢复缓存",
            "segment_media": "命中恢复缓存",
            "task_output": "命中恢复缓存",
        }
    }

    for project_name, segment_index in (("first", 0), ("second", 1)):
        module.EasyH3ConditioningCache.execute(
            project_name=project_name,
            segment_index=segment_index,
            tracks_info=hit_status,
            task_output_ready="prompt",
            model=model,
            clip=clip,
            vae=vae,
            audio_vae=audio_vae,
            conditioning=[(torch.tensor([segment_index]), {})],
            latent=_empty_h3_context_latent(),
        )

    assert [
        path.name for path in _h3_conditioning_cache_dir(tmp_path).glob("*.safetensors")
    ] == ["conditioning_1.safetensors"]


def test_h3_conditioning_cache_keeps_only_five_recent_segments(
    monkeypatch,
    tmp_path,
):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(
        module.folder_paths,
        "get_temp_directory",
        lambda: str(tmp_path),
    )
    clip = _Clip()
    vae = _Vae()
    audio_vae = _AudioVae()
    model = object()
    hit_status = {
        "_easy_media_cache_status": {
            "project_media": "命中恢复缓存",
            "segment_media": "命中恢复缓存",
            "task_output": "命中恢复缓存",
        }
    }

    for segment_index in range(6):
        module.EasyH3ConditioningCache.execute(
            project_name="demo",
            segment_index=segment_index,
            tracks_info=hit_status,
            task_output_ready="prompt",
            model=model,
            clip=clip,
            vae=vae,
            audio_vae=audio_vae,
            conditioning=[(torch.tensor([segment_index]), {})],
            latent=_empty_h3_context_latent(),
        )

    cache_files = sorted(
        path.name for path in _h3_conditioning_cache_dir(tmp_path).glob("*.safetensors")
    )
    assert len(cache_files) == 5
    assert "conditioning_0.safetensors" not in cache_files


def test_h3_conditioning_cache_unavailable_pool_falls_back_to_encoding(
    monkeypatch,
    tmp_path,
):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(
        module.folder_paths,
        "get_temp_directory",
        lambda: str(tmp_path),
    )
    monkeypatch.setattr(
        module,
        "prepare_h3_conditioning_cache_pool",
        lambda *_args, **_kwargs: None,
    )
    clip = _Clip()
    vae = _Vae()
    audio_vae = _AudioVae()
    model = object()
    hit_status = {
        "_easy_media_cache_status": {
            "project_media": "命中恢复缓存",
            "segment_media": "命中恢复缓存",
            "task_output": "命中恢复缓存",
        }
    }

    required = module.EasyH3ConditioningCache.check_lazy_status(
        project_name="demo",
        segment_index=0,
        tracks_info=hit_status,
        task_output_ready="prompt",
        model=model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
    )

    assert required == ["conditioning", "latent"]
    conditioning = [(torch.ones(1), {})]
    latent = _empty_h3_context_latent()
    result = module.EasyH3ConditioningCache.execute(
        project_name="demo",
        segment_index=0,
        tracks_info=hit_status,
        task_output_ready="prompt",
        model=model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
        conditioning=conditioning,
        latent=latent,
    )
    assert result.values == (conditioning, latent)
    assert not _h3_conditioning_cache_dir(tmp_path).exists()


def test_h3_conditioning_cache_scope_rejects_stale_file_when_clear_fails(
    monkeypatch,
    tmp_path,
):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(
        module.folder_paths,
        "get_temp_directory",
        lambda: str(tmp_path),
    )
    clip = _Clip()
    vae = _Vae()
    audio_vae = _AudioVae()
    model = object()
    hit_status = {
        "_easy_media_cache_status": {
            "project_media": "命中恢复缓存",
            "segment_media": "命中恢复缓存",
            "task_output": "命中恢复缓存",
        }
    }
    module.EasyH3ConditioningCache.execute(
        project_name="first",
        segment_index=0,
        tracks_info=hit_status,
        task_output_ready="prompt",
        model=model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
        conditioning=[(torch.ones(1), {})],
        latent=_empty_h3_context_latent(),
    )
    cache_path = _h3_conditioning_cache_dir(tmp_path) / "conditioning_0.safetensors"
    assert cache_path.is_file()
    cache_module = sys.modules["easy_media.utils.h3_conditioning_cache"]
    monkeypatch.setattr(
        cache_module,
        "_clear_h3_conditioning_cache_files",
        lambda _cache_dir: None,
    )

    required = module.EasyH3ConditioningCache.check_lazy_status(
        project_name="second",
        segment_index=0,
        tracks_info=hit_status,
        task_output_ready="prompt",
        model=model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
    )

    assert cache_path.is_file()
    assert required == ["conditioning", "latent"]


def test_h3_conditioning_cache_corrupt_body_falls_back_in_same_queue(
    monkeypatch,
    tmp_path,
):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(
        module.folder_paths,
        "get_temp_directory",
        lambda: str(tmp_path),
    )
    clip = _Clip()
    vae = _Vae()
    audio_vae = _AudioVae()
    model = object()
    hit_status = {
        "_easy_media_cache_status": {
            "project_media": "命中恢复缓存",
            "segment_media": "命中恢复缓存",
            "task_output": "命中恢复缓存",
        }
    }
    module.EasyH3ConditioningCache.execute(
        project_name="demo",
        segment_index=0,
        tracks_info=hit_status,
        task_output_ready="prompt",
        model=model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
        conditioning=[(torch.ones(1), {})],
        latent=_empty_h3_context_latent(),
    )
    cache_path = _h3_conditioning_cache_dir(tmp_path) / "conditioning_0.safetensors"
    monkeypatch.setattr(
        module,
        "load_h3_conditioning_cache",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("corrupt body")),
    )

    required = module.EasyH3ConditioningCache.check_lazy_status(
        project_name="demo",
        segment_index=0,
        tracks_info=hit_status,
        task_output_ready="prompt",
        model=model,
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
    )

    assert required == ["conditioning", "latent"]
    assert not cache_path.exists()


def test_fallback_conditioning_nodes_use_native_node_ids(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    assert (
        module.MiniMaxH3ImageToVideoFallback.define_schema().node_id
        == "MiniMaxH3ImageToVideo"
    )
    assert (
        module.MiniMaxH3ReferenceToVideoFallback.define_schema().node_id
        == "MiniMaxH3ReferenceToVideo"
    )


def test_missing_native_conditioning_nodes_are_selected_for_registration(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    assert module.get_minimax_h3_fallback_nodes() == [
        module.MiniMaxH3ImageToVideoFallback,
        module.MiniMaxH3ReferenceToVideoFallback,
    ]


def test_reference_mode_routes_to_native_node_when_available(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    module.comfy_nodes.NODE_CLASS_MAPPINGS.update(
        {
            "MiniMaxH3ImageToVideo": object,
            "MiniMaxH3ReferenceToVideo": object,
        }
    )

    output = module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(mode=["reference"], images=[_image_values(1)])
    )

    assert module.get_minimax_h3_fallback_nodes() == []
    assert _graph_node(output, module.REFERENCE_BRIDGE_NODE_ID)


def test_missing_native_reference_registers_fallback_and_routes_through_bridge(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    module.comfy_nodes.NODE_CLASS_MAPPINGS["MiniMaxH3ImageToVideo"] = object

    output = module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(mode=["reference"], images=[_image_values(1)])
    )

    assert module.get_minimax_h3_fallback_nodes() == [
        module.MiniMaxH3ReferenceToVideoFallback,
    ]
    assert _graph_node(output, module.REFERENCE_BRIDGE_NODE_ID)


def test_schema_exposes_list_media_inputs_without_image_position(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    schema = module.EasyMiniMaxH3ToVideo.define_schema()
    inputs = {port.name: port for port in schema.inputs}

    assert schema.node_id == "easy minimaxH3ToVideo"
    assert schema.is_input_list is True
    assert schema.enable_expand is True
    assert list(inputs) == [
        "clip",
        "vae",
        "audio_vae",
        "images",
        "audios",
        "videos",
        "prompt",
        "mode",
        "width",
        "height",
        "length",
        "locked_video_timing_frames",
        "ref_image_size",
        "ref2va_mode",
    ]
    assert inputs["audio_vae"].kwargs["optional"] is True
    assert inputs["mode"].kwargs["options"] == [
        "reference",
        "multi_frames",
        "last_frame",
    ]
    assert [output.name for output in schema.outputs] == ["positive", "latent"]


def test_multitrack_h3_project_schema_exposes_pipeline_configuration(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    schema = module.EasyMultiTrackProject.define_schema()
    inputs = {port.name: port for port in schema.inputs}

    assert schema.node_id == "easy multitrackProject"
    assert schema.is_input_list is True
    assert schema.enable_expand is True
    assert not getattr(schema, "is_output_node", False)
    assert schema.not_idempotent is True
    assert schema.hidden == ["PROMPT", "UNIQUE_ID"]
    assert list(inputs) == [
        "tracks_info",
        "model_loader",
        "model_loader_2nd",
        "sampler",
        "sampler_2nd",
        "sigmas",
        "sigmas_2nd",
        "project_name",
        "project_save",
        "segment_start_number",
        "segment_count",
        "seed",
        "sampling_plan",
        "sampling_mode",
        "1st_pass_only",
        "disable_2nd_noise",
        "upscale_by",
        "upscale_model",
        "enabled_tiling",
        "ref2va_mode",
    ]
    for name in (
        "sampler",
        "sigmas",
    ):
        assert inputs[name].kwargs["optional"] is True
        assert inputs[name].kwargs["raw_link"] is True
        assert inputs[name].kwargs["lazy"] is True
    assert inputs["model_loader"].kwargs["raw_link"] is True
    assert inputs["model_loader"].kwargs["lazy"] is True
    assert inputs["project_name"].kwargs["default"] == ""
    assert inputs["project_save"].kwargs["options"] == ["new", "override"]
    assert inputs["project_save"].kwargs["default"] == "override"
    sampling_plan_options = inputs["sampling_plan"].kwargs["options"]
    assert sampling_plan_options == [
        "custom",
        "ultra_light",
        "light",
        "medium",
        "high",
    ]
    assert json.loads(json.dumps(sampling_plan_options)) == sampling_plan_options
    assert inputs["sampling_plan"].kwargs["default"] == "light"
    modes = inputs["ref2va_mode"].kwargs["options"]
    assert [mode for mode, _ in modes] == ["auto", "native", "custom"]
    assert {child.name: child.kwargs["default"] for child in modes[2][1]} == {
        "enable_codecopsd": True, "vlm_bf16": True, "disable_ref_cache": False,
    }
    sampling_mode_options = inputs["sampling_mode"].kwargs["options"]
    assert [name for name, _ in sampling_mode_options] == [
        "single",
        "dual",
        "selflift",
        "passthrough",
    ]
    assert sampling_mode_options[0][1] == []
    assert sampling_mode_options[1][1] == []
    assert sampling_mode_options[3][1] == []
    selflift_inputs = {port.name: port for port in sampling_mode_options[2][1]}
    assert list(selflift_inputs) == [
        "transition_ratio",
        "lowres_scale",
    ]
    assert selflift_inputs["transition_ratio"].kwargs["default"] == 0.6
    assert selflift_inputs["lowres_scale"].kwargs["default"] == 0.6
    for name in ("sampler_2nd", "sigmas_2nd", "model_loader_2nd"):
        assert inputs[name].kwargs["optional"] is True
        assert inputs[name].kwargs["raw_link"] is True
        assert inputs[name].kwargs["lazy"] is True
    assert inputs["1st_pass_only"].kwargs["default"] is False
    assert inputs["disable_2nd_noise"].kwargs["default"] is False
    assert inputs["upscale_by"].kwargs["default"] == 1.4
    assert inputs["upscale_by"].kwargs["step"] == 0.001
    assert inputs["upscale_by"].kwargs["round"] == 0.001
    assert inputs["upscale_by"].kwargs["extra_dict"] == {"precision": 3}
    assert inputs["segment_start_number"].kwargs["default"] == 1
    assert inputs["segment_start_number"].kwargs["min"] == 1
    assert inputs["segment_count"].kwargs["default"] == -1
    assert "context_first_segment_anchor" not in inputs
    assert "context_tail_noise" not in inputs
    assert [output.name for output in schema.outputs] == [
        "PROJECT_NAME",
        "LOCKED_AUDIO",
        "SEGMENT_NUMBER",
        "SEGMENT_COUNT",
    ]


def test_h3_project_passthrough_shot_keeps_outgoing_context(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(sampling_mode=_h3_sampling_mode("passthrough"))
    )
    nodes = list(result.expand.values())
    types = {node["class_type"] for node in nodes}
    assert "easy h3PassthroughVideo" in types
    assert "easy minimaxH3ToVideo" not in types
    assert "easy h3ConditioningCache" not in types
    assert "SamplerCustomAdvanced" not in types
    assert "easy h3SegmentSamplingStart" not in types
    passthrough = _graph_node(result, "easy h3PassthroughVideo")
    assert passthrough["inputs"]["frame_count"] == 120
    assert passthrough["inputs"]["fps"] == 24.0
    assert "easy saveVideo" not in types
    artifact = _graph_node(result, "easy h3ProjectArtifact")
    assert "context_latent" in artifact["inputs"]
    assert artifact["inputs"]["continuity_mode"] == "shot"


def test_h3_project_task_passthrough_can_mix_with_sampling(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs()
    task_segments = inputs["tracks_info"][0]["tracks"][0]["segments"]
    task_segments[0]["content"]["task_mode"] = "passthrough"
    task_segments.extend([
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "default",
                "continuity_mode": "context",
                "images": [],
                "user_prompt": "continue after source",
            },
        },
        {
            "start_frame": 240,
            "end_frame": 360,
            "content": {
                "task_mode": "passthrough",
                "continuity_mode": "context_swap",
                "images": [],
                "user_prompt": "ignored",
            },
        },
        {
            "start_frame": 360,
            "end_frame": 480,
            "content": {
                "task_mode": "default",
                "continuity_mode": "context",
                "images": [],
                "user_prompt": "continue after second source",
            },
        },
    ])
    result = module.EasyMultiTrackProject.execute(**inputs)
    nodes = list(result.expand.values())
    assert sum(node["class_type"] == "easy h3PassthroughVideo" for node in nodes) == 2
    assert sum(node["class_type"] == "easy minimaxH3ToVideo" for node in nodes) == 2
    assert sum(node["class_type"] == "easy h3ProjectArtifact" for node in nodes) == 4
    assert not any(node["class_type"] == "easy h3ProjectContextLatentLoad" for node in nodes)
    artifacts = [node for node in nodes if node["class_type"] == "easy h3ProjectArtifact"]
    assert [node["inputs"]["continuity_mode"] for node in artifacts] == ["shot", "context", "shot", "context"]


def test_h3_project_single_task_passthrough_skips_prior_context_and_sampler(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(segment_start_number=[2], segment_count=[1])
    task_segments = inputs["tracks_info"][0]["tracks"][0]["segments"]
    task_segments.append({
        "start_frame": 120,
        "end_frame": 240,
        "content": {
            "task_mode": "passthrough",
            "continuity_mode": "context",
            "images": [],
            "user_prompt": "ignored",
        },
    })
    monkeypatch.setattr(module._project_module, "has_h3_context_latent", lambda *args, **kwargs: False)
    result = module.EasyMultiTrackProject.execute(**inputs)
    types = {node["class_type"] for node in result.expand.values()}
    assert "easy h3PassthroughVideo" in types
    assert "easy h3ProjectContextLatentLoad" not in types
    assert "SamplerCustomAdvanced" not in types
    assert "easy minimaxH3ToVideo" not in types


@pytest.mark.parametrize("continuity_mode", ["shot", "context", "context_swap"])
def test_h3_project_passthrough_ignores_continuity_mode_and_encodes_tail(
    monkeypatch, continuity_mode,
):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("passthrough"))
    inputs["tracks_info"][0]["tracks"][0]["segments"][0]["content"]["continuity_mode"] = continuity_mode
    result = module.EasyMultiTrackProject.execute(**inputs)
    passthrough = _graph_node(result, "easy h3PassthroughVideo")
    assert "keep_context" not in passthrough["inputs"]
    artifact = _graph_node(result, "easy h3ProjectArtifact")
    assert artifact["inputs"]["continuity_mode"] == "shot"
    context = result.expand[artifact["inputs"]["context_latent"][0]]
    assert context["class_type"] == "easy h3MotionContextLatentTrim"
    assert context["inputs"]["context_length"] == "22"


def test_h3_project_context_loads_saved_passthrough_shot_tail(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(segment_start_number=[2], segment_count=[1])
    task_segments = inputs["tracks_info"][0]["tracks"][0]["segments"]
    task_segments.append({
        "start_frame": 120,
        "end_frame": 240,
        "content": {
            "task_mode": "default",
            "continuity_mode": "context",
            "images": [],
            "user_prompt": "a new scene",
        },
    })
    monkeypatch.setattr(module._project_module, "has_h3_context_latent", lambda *args, **kwargs: True)
    result = module.EasyMultiTrackProject.execute(**inputs)
    assert any(
        node["class_type"] == "easy h3ProjectContextLatentLoad"
        for node in result.expand.values()
    )
    assert any(
        node["class_type"] == "easy h3ContextSampleSpan"
        and node["inputs"]["requested_overlap"] == 22
        for node in result.expand.values()
    )
    artifact = _graph_node(result, "easy h3ProjectArtifact")
    assert artifact["inputs"]["continuity_mode"] == "context"


def test_h3_project_static_prepare_exposes_media_cache_boundary(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    static_schema = module._project_module.EasyH3ProjectStaticPrepare.define_schema()
    assert [port.name for port in static_schema.outputs[8:]] == [
        "LOCKED_AUDIO", "SAMPLER", "SIGMAS", "SAMPLER_2ND", "SIGMAS_2ND", "CONTEXT_SIGMAS_2ND",
    ]

    assert static_schema.node_id == "easy h3ProjectStaticPrepare"
    assert static_schema.enable_expand is True


@pytest.mark.parametrize("sampling_plan", ["custom", "medium", "legacy"])
def test_h3_project_static_prepare_falls_back_to_second_pass_sigmas(
    monkeypatch, sampling_plan,
):
    module = _load_minimax_node(monkeypatch)
    project_module = module._project_module
    loader = _h3_project_inputs()["model_loader"][0]
    custom_sampling = {}
    if sampling_plan == "legacy":
        presets = project_module.load_h3_presets()
        legacy = presets["medium"]
        for variant in legacy["dual"].values():
            variant.pop("sigmas_2nd_context")
        monkeypatch.setattr(project_module, "load_h3_presets", lambda: {"legacy": legacy})
    else:
        custom_sampling.update(sampler_2nd=["sampler", 0], sigmas_2nd=["sigmas", 0])
        if sampling_plan == "custom":
            custom_sampling.update(sampler=["first_sampler", 0], sigmas=["first_sigmas", 0])

    result = project_module.EasyH3ProjectStaticPrepare.execute(
        model_loader=loader,
        sampling_mode="dual",
        sampling_plan=sampling_plan,
        run_second_pass=True,
        has_context_second_pass=True,
        **custom_sampling,
    )

    assert result.values[12] is not None
    assert result.values[13] == result.values[12]


def test_multitrack_h3_project_keeps_model_and_media_as_prepare_links(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(model_loader=[["loader", 0]])
    module.EasyMultiTrackProject.hidden = types.SimpleNamespace(
        prompt={
            "project-node": {
                "inputs": {
                    "tracks_info": ["multitrack-info", 0],
                    "model_loader": ["loader", 0],
                },
            },
        },
        unique_id="project-node",
    )

    result = module.EasyMultiTrackProject.execute(**inputs)
    media_id, media_node = next(
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3ProjectStaticPrepare"
        and node_id.endswith("project_media_prepare")
    )
    model_id, model_node = next(
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3ProjectStaticPrepare"
        and node_id.endswith("project_model_prepare")
    )
    segment_id, segment_node = next(
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3ProjectStaticPrepare"
        and node_id.endswith("segment_static_prepare_0")
    )
    task_id, task = next(
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy multiTrackTaskOutput"
    )
    conditioning = _graph_node(result, "easy minimaxH3ToVideo")

    assert model_node["inputs"]["model_loader"] == ["loader", 0]
    assert "tracks_info" not in model_node["inputs"]
    assert media_node["inputs"]["tracks_info"] == ["multitrack-info", 0]
    assert "model_loader" not in media_node["inputs"]
    assert segment_node["inputs"]["project_static"] == [media_id, 0]
    assert task["inputs"]["tracks_info"] == [segment_id, 1]
    assert conditioning["inputs"]["clip"] == [model_id, 4]
    assert conditioning["inputs"]["images"] == [task_id, 4]
    assert "seed" not in model_node["inputs"]
    assert "seed" not in media_node["inputs"]
    assert "seed" not in segment_node["inputs"]
    assert "seed" not in task["inputs"]
    assert "seed" not in conditioning["inputs"]


def test_linked_selflift_keeps_segment_order_after_cached_media(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(
        model_loader=[["loader", 0]],
        sampling_mode=_h3_sampling_mode("selflift"),
    )
    first = inputs["tracks_info"][0]["tracks"][0]["segments"][0]
    inputs["tracks_info"][0]["tracks"][0]["segments"].append({
        **first,
        "start_frame": 120,
        "end_frame": 240,
        "content": {**first["content"]},
    })

    result = module.EasyMultiTrackProject.execute(**inputs)
    artifact_id = next(
        node_id
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3ProjectArtifact"
        and node["inputs"]["segment_index"] == 0
    )
    second_selflift = next(
        node
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy minimaxH3SelfLiftSampler"
        and node_id.endswith("selflift_sample_1")
    )
    second_segment_prepare = next(
        node
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3ProjectStaticPrepare"
        and node_id.endswith("segment_static_prepare_1")
    )

    assert second_selflift["inputs"]["previous"] == [artifact_id, 0]
    assert second_segment_prepare["inputs"]["previous"] == [artifact_id, 0]


def test_h3_project_static_prepare_materializes_once_then_crops(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    project_module = module._project_module
    loader = {
        "model": _MiniMaxH3Model(),
        "clip": "clip",
        "vae": "vae",
        "audio_vae": "audio-vae",
    }
    prepared = []
    shared_image = _image_values(1)
    shared_audio = {"waveform": torch.ones(1, 1, 1), "sample_rate": 1}
    shared_video = object()
    locked_audio = {"waveform": torch.ones(1, 1, 1), "sample_rate": 1}

    def prepare(info):
        prepared.append(info)
        return info, [shared_image], [shared_audio], [shared_video], locked_audio

    monkeypatch.setattr(project_module, "prepare_multitrack_project_media", prepare)
    monkeypatch.setattr(
        project_module,
        "crop_multitrack_project_media",
        lambda audio, video, locked, *_args: (audio, video, locked),
    )
    tracks_info = _h3_project_inputs()["tracks_info"]
    global_result = project_module.EasyH3ProjectStaticPrepare.execute(
        model_loader=loader,
        tracks_info=tracks_info,
        sampling_plan="custom",
        sampler="sampler",
        sigmas="sigmas",
    )
    segment_result = project_module.EasyH3ProjectStaticPrepare.execute(
        project_static=global_result.values[0],
        task_start_frame=0,
        task_duration_frames=120,
        generation_mode="reference",
    )
    restored_global = project_module.EasyH3ProjectStaticPrepare.execute(
        tracks_info=tracks_info,
    )
    restored_segment = project_module.EasyH3ProjectStaticPrepare.execute(
        project_static=restored_global.values[0],
        task_start_frame=0,
        task_duration_frames=120,
        generation_mode="reference",
    )

    def assert_no_container_cycle(value, ancestors=None):
        if not isinstance(value, (dict, list, tuple)):
            return
        ancestors = set() if ancestors is None else ancestors
        assert id(value) not in ancestors
        nested_ancestors = ancestors | {id(value)}
        children = value.values() if isinstance(value, dict) else value
        for child in children:
            assert_no_container_cycle(child, nested_ancestors)

    assert len(prepared) == 1
    assert global_result.values[2:7] == (
        loader["model"],
        loader["model"],
        "clip",
        "vae",
        "audio-vae",
    )
    assert segment_result.values[1]["_preloaded_media"] == {
        "images": [shared_image],
        "audio": [shared_audio],
        "video": [shared_video],
    }
    assert segment_result.values[8] is locked_audio
    assert restored_global.values[0]["shared_images"] is global_result.values[0]["shared_images"]
    assert restored_global.values[0]["shared_audio"] is global_result.values[0]["shared_audio"]
    assert restored_global.values[0]["shared_video"] is global_result.values[0]["shared_video"]
    assert restored_segment.values[1] is segment_result.values[1]
    assert restored_segment.values[8] is locked_audio
    assert_no_container_cycle(tracks_info)


def test_multitrack_h3_project_loads_segment_media_from_tracks_info(monkeypatch):
    module = _load_minimax_node(monkeypatch)

    result = module.EasyMultiTrackProject.execute(**_h3_project_inputs())
    task_node = next(
        node
        for node in result.expand.values()
        if node["class_type"] == "easy multiTrackTaskOutput"
    )

    assert set(task_node["inputs"]) == {
        "tracks_info",
        "task_index",
        "prompt_format",
    }


@pytest.mark.parametrize(
    "sampling_mode,first_only",
    [
        ("single", False),
        ("dual", False),
        ("dual", True),
        ("selflift", False),
    ],
)
def test_project_memory_boundaries_follow_artifact_saves(monkeypatch, sampling_mode, first_only):
    module = _load_minimax_node(monkeypatch)
    installed = []
    monkeypatch.setattr(module._project_module, "install_project_memory_cleanup", lambda: installed.append(True))
    result = module.EasyMultiTrackProject.execute(**_h3_project_inputs(
        sampling_mode=_h3_sampling_mode(sampling_mode, **{"1st_pass_only": [first_only]}),
        upscale_by=[1.0],
    ))
    assert installed == [True]
    tagged = [node for node in result.expand.values() if "easy_media_segment" in node.get("_meta", {})]
    assert tagged
    assert all(node["_meta"]["easy_media_segment"] == 0 for node in tagged)
    boundaries = [node for node in tagged if node["_meta"].get("easy_media_segment_saved")]
    assert len(boundaries) == 1
    assert boundaries[0]["class_type"] == "easy h3ProjectArtifact"
    assert "video_path" in boundaries[0]["inputs"]
    assert "context_latent" in boundaries[0]["inputs"]
    checkpoints = [node for node in tagged if node["class_type"] == "easy h3FirstPassCheckpoint"]
    if sampling_mode == "dual" and not first_only:
        checkpoint, = checkpoints
        sample, socket = checkpoint["inputs"]["latent"]
        assert result.expand[sample]["class_type"] == "SamplerCustomAdvanced"
        assert socket == 1
    else:
        assert not checkpoints
    assert all(
        "easy_media_segment" not in node.get("_meta", {})
        for node in result.expand.values()
        if node["class_type"] in {
            "KSamplerSelect",
            "ManualSigmas",
            "easy h3ProjectStaticPrepare",
            "easy multiTrackTaskOutput",
        }
    )
    conditioning = _graph_node(result, "easy minimaxH3ToVideo")
    assert conditioning["_meta"]["easy_media_segment"] == 0


def test_dual_context_retry_keeps_first_pass_inputs_when_upscale_changes(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module._project_module, "has_h3_context_latent", lambda *args, **kwargs: True)
    inputs = _h3_project_inputs(model_loader=[["loader", 0]], segment_start_number=[2], segment_count=[1])
    inputs["tracks_info"][0]["tracks"][0]["segments"].append({
        "start_frame": 120,
        "end_frame": 240,
        "content": {"task_mode": "l2v", "continuity_mode": "context"},
    })

    def expand(scale, upscaler):
        module.GraphBuilder.set_default_prefix("project", 0, 0)
        return module.EasyMultiTrackProject.execute(
            **inputs, sampling_mode=_h3_sampling_mode(
                "dual", upscale_by=[scale], upscale_model=[upscaler],
            ),
        ).expand

    def branch(graph, output):
        pending = [output]
        nodes = {}
        while pending:
            node_id = pending.pop()
            if node_id in graph and node_id not in nodes:
                node = graph[node_id]
                nodes[node_id] = node["inputs"]
                pending.extend(
                    value[0] for value in node["inputs"].values()
                    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
                )
        return nodes

    before = expand(1.0, "None")
    after = expand(1.5, "h3.safetensors")
    first_pass = next(node_id for node_id in before if node_id.endswith("first_pass_checkpoint_1"))
    second_pass = next(node_id for node_id in before if node_id.endswith("second_pass_sample_1"))
    assert branch(before, first_pass) == branch(after, first_pass)
    assert branch(before, second_pass) != branch(after, second_pass)
    cue = next(node_id for node_id in after if node_id.endswith("context_prompt_1"))
    for suffix, key in (
        (".conditioning_1", "prompt"),
        (".second_pass_conditioning_1", "prompt"),
        (".conditioning_cache_1", "task_output_ready"),
    ):
        node = next(node for node_id, node in after.items() if node_id.endswith(suffix))
        assert node["inputs"][key] == [cue, 0]


@pytest.mark.parametrize(("video_steps", "expected"), [(7, "01:00.817"), (2, "01:00.108")])
def test_h3_context_prompt_offsets_shot_headers_using_the_actual_prefix(monkeypatch, video_steps, expected):
    module = _load_minimax_node(monkeypatch)
    prompt = (
        "[Shot 1] Hold the incoming frame. Use <Video 1> at 00:02.000. "
        "[Shot 2] At 00:59.900, the speaker says <d>[Shot 3] At 00:01.000</d>."
    )
    result = module._project_module.EasyH3ContextPrompt.execute(
        prompt, _h3_context_latent(video_steps=video_steps), 22,
    )
    assert result.values == (prompt.replace("00:59.900", expected),)


def test_h3_context_prompt_offsets_chinese_shots_and_dialogue_ranges(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    prompt = (
        "[Shot 1] 反打特寫。參考 <Video 1> 的 00:05.000。\n"
        "[Shot 2] 在 00:01.000 至 00:01.500 期間說：<d>好。</d>\n"
        "在 00:00.600 至 00:02.300 期間說：<d>[Chinese] 是她。</d>\n"
        "[Shot 7] 在 00:07.500 時切到兩人擁抱。\n"
        "在 00:08.300 至 00:10.900 期間說：<d>[Chinese] 熏，我想起来了。</d>"
        "整句對白必須在 00:11.000 之前結束。"
    )
    result = module._project_module.EasyH3ContextPrompt.execute(prompt, _h3_context_latent(), 22)
    expected = (
        "[Shot 1] 反打特寫。參考 <Video 1> 的 00:05.000。\n"
        "[Shot 2] 在 00:01.917 至 00:02.417 期間說：<d>好。</d>\n"
        "在 00:01.517 至 00:03.217 期間說：<d>[Chinese] 是她。</d>\n"
        "[Shot 7] 在 00:08.417 時切到兩人擁抱。\n"
        "在 00:09.217 至 00:11.817 期間說：<d>[Chinese] 熏，我想起来了。</d>"
        "整句對白必須在 00:11.917 之前結束。"
    )
    assert result.values == (expected,)


def test_dual_first_pass_disk_checkpoint_is_lazy_and_replaces_previous_sample(monkeypatch, tmp_path):
    module = _load_minimax_node(monkeypatch)
    project = module._project_module
    checkpoint = project.EasyH3FirstPassCheckpoint
    monkeypatch.setattr(module.folder_paths, "get_temp_directory", lambda: str(tmp_path))
    execution = types.SimpleNamespace()
    checkpoint.hidden = types.SimpleNamespace(execution_list=execution, unique_id="sample0")
    monkeypatch.setattr(project, "h3_first_pass_cache_key", lambda _, node_id: node_id)

    sample = _h3_context_latent()
    sample["noise_mask"] = _NestedTensor(tuple(
        torch.ones_like(stream[:, :1]) for stream in sample["samples"].unbind()
    ))
    sample.update(batch_index=[0], downscale_ratio_spacial=16)
    assert checkpoint.check_lazy_status() == ["latent"]
    assert checkpoint.execute(sample).values[0] is sample
    assert not vars(execution)

    assert checkpoint.check_lazy_status() == []
    restored, = checkpoint.execute().values
    assert restored["batch_index"] == [0]
    assert restored["downscale_ratio_spacial"] == 16
    for name in ("samples", "noise_mask"):
        assert all(torch.equal(actual, original) for actual, original in zip(
            restored[name].unbind(), sample[name].unbind(), strict=True,
        ))
    assert not vars(execution)

    checkpoint.hidden.unique_id = "sample1"
    assert checkpoint.check_lazy_status() == ["latent"]
    checkpoint.execute(sample)
    assert len(list(tmp_path.rglob("*.safetensors"))) == 1
    checkpoint.hidden.unique_id = "sample0"
    assert checkpoint.check_lazy_status() == ["latent"]


def test_multitrack_h3_project_prepends_shared_media_before_h3_conditioning(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    shared_image = _image_values(1)
    shared_audio = {"waveform": torch.ones(1, 1, 1), "sample_rate": 1}
    shared_video = object()
    inputs = _h3_project_inputs()
    inputs["tracks_info"][0]["tracks"][0]["segments"][0]["content"][
        "task_mode"
    ] = "ref"
    monkeypatch.setattr(
        module._project_module,
        "prepare_multitrack_project_media",
        lambda info: (
            info,
            [shared_image],
            [shared_audio],
            [shared_video],
            None,
        ),
    )
    monkeypatch.setattr(
        module._project_module,
        "crop_multitrack_project_media",
        lambda shared_audios, shared_videos, locked_audio, *_args: (
            shared_audios,
            shared_videos,
            locked_audio,
        ),
    )

    result = module.EasyMultiTrackProject.execute(**inputs)
    conditioning = _graph_node(result, "easy minimaxH3ToVideo")
    task_node_id, task_node = next(
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy multiTrackTaskOutput"
    )
    preloaded_media = task_node["inputs"]["tracks_info"]["_preloaded_media"]

    assert preloaded_media["images"][0] is shared_image
    assert preloaded_media["audio"][0] is shared_audio
    assert preloaded_media["video"][0] is shared_video
    assert conditioning["inputs"]["images"] == [task_node_id, 4]
    assert conditioning["inputs"]["audios"] == [task_node_id, 5]
    assert conditioning["inputs"]["videos"] == [task_node_id, 6]
    assert not any(name.startswith("shared_") for name in conditioning["inputs"])
    assert not any(
        node["class_type"] == "easy h3ProjectMediaPreprocessor"
        for node in result.expand.values()
    )


def test_multitrack_h3_minus_one_defers_each_task_media_until_its_loop(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(segment_count=[-1])
    inputs["tracks_info"][0]["tracks"][0]["segments"].append({
        "start_frame": 120,
        "end_frame": 240,
        "content": {"user_prompt": "second", "task_mode": "default"},
    })

    result = module.EasyMultiTrackProject.execute(**inputs)
    task_nodes = sorted(
        (
            (node_id, node)
            for node_id, node in result.expand.items()
            if node["class_type"] == "easy multiTrackTaskOutput"
        ),
        key=lambda item: item[1]["inputs"]["task_index"],
    )
    first_artifact_id = next(
        node_id
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3ProjectArtifact"
        and node["inputs"]["segment_index"] == 0
    )
    assert "previous" not in task_nodes[0][1]["inputs"]
    assert task_nodes[1][1]["inputs"]["previous"] == [first_artifact_id, 0]


def test_multitrack_h3_project_outputs_locked_audio_used_by_generation(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs()
    inputs["tracks_info"][0]["tracks"].append({
        "type": "audio",
        "audio_locked": True,
        "segments": [{
            "start_frame": 0,
            "end_frame": 120,
            "content": {"media_type": "audio"},
        }],
    })

    result = module.EasyMultiTrackProject.execute(**inputs)
    audio_lock = _graph_node(result, "easy minimaxH3AudioLock")
    align = _graph_node(result, "easy h3LockedAudioDurationAlign")
    saved_video = _graph_node(result, "easy saveVideo")

    assert result.values[1] == {"prepared_locked_audio": True}
    assert audio_lock["inputs"]["audio"] == {"prepared_locked_audio": True}
    artifact = _graph_node(result, "easy h3ProjectArtifact")
    assert "locked_audio" not in artifact["inputs"]
    assert align["inputs"]["fps"] == 24.0
    selector = _graph_node(result, "easy h3LockedAudioSelect")
    assert selector["inputs"]["locked_audio"] == {"prepared_locked_audio": True}
    assert saved_video["inputs"]["input_mode.audio"][0].endswith(
        "locked_audio_select_0"
    )
    assert not any(
        node["class_type"] == "easy multiTrackTaskOutput"
        and node["inputs"]["task_index"] == -1
        for node in result.expand.values()
    )


def test_multitrack_h3_project_outputs_none_without_locked_audio(monkeypatch):
    module = _load_minimax_node(monkeypatch)

    result = module.EasyMultiTrackProject.execute(**_h3_project_inputs())

    assert result.values[1] is None
    assert not any(
        node["class_type"] == "easy h3LockedAudioDurationAlign"
        for node in result.expand.values()
    )
    saved_video = _graph_node(result, "easy saveVideo")
    audio_link = saved_video["inputs"]["input_mode.audio"]
    assert result.expand[audio_link[0]]["class_type"] == "VAEDecodeAudio"


def test_muted_locked_video_preserves_timing_without_audio_lock(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs()
    info = inputs["tracks_info"][0]
    info["tracks"].append({
        "type": "video",
        "audio_locked": True,
        "muted": True,
        "segments": [{
            "start_frame": 0,
            "end_frame": 120,
            "content": {"media_type": "video"},
        }],
    })

    result = module.EasyMultiTrackProject.execute(**inputs)

    assert not any(
        node["class_type"] == "easy minimaxH3AudioLock"
        for node in result.expand.values()
    )
    trim = _graph_node(result, "easy h3ContextMediaTrim")
    assert trim["inputs"]["output_frames"] == 120
    assert trim["inputs"]["fit_video_duration"] is True
    assert trim["inputs"]["pad_audio"] is True
    saved_video = _graph_node(result, "easy saveVideo")
    audio_link = saved_video["inputs"]["input_mode.audio"]
    assert result.expand[audio_link[0]]["class_type"] == "easy h3ContextMediaTrim"


def test_locked_audio_select_falls_back_when_video_has_no_audio(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    generated = {"waveform": torch.ones(1, 1, 4), "sample_rate": 24}

    missing = module.EasyH3LockedAudioSelect.execute(generated, None)
    malformed = module.EasyH3LockedAudioSelect.execute(generated, {})

    assert missing.values[0] is generated
    assert malformed.values[0] is generated


def test_multitrack_h3_project_does_not_log_execution_events_while_expanding(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    messages = []
    monkeypatch.setattr(
        module._project_module,
        "log_node_info",
        lambda node_name, message: messages.append((node_name, message)),
    )

    module.EasyMultiTrackProject.execute(**_h3_project_inputs())

    assert messages == [
        ("MultiTrack Project", "Found 1 segments; processing 1"),
    ]


def _set_project_workflow(node: type, workflow_id: str | None = "workflow-a") -> None:
    assert "EXTRA_PNGINFO" in node.define_schema().hidden
    node.hidden = types.SimpleNamespace(
        unique_id="17", extra_pnginfo={"workflow": {"id": workflow_id}}
    )


@pytest.mark.parametrize("client_id, workflow_id", [(None, "workflow-a"), ("", "workflow-a"), ("client-a", None)])
def test_project_notifications_never_broadcast_without_a_destination(
    monkeypatch: pytest.MonkeyPatch, client_id: str | None, workflow_id: str | None
) -> None:
    module = _load_minimax_node(monkeypatch)
    node = module.EasyMultiTrackProjectVideoCombine
    _set_project_workflow(node, workflow_id)
    server = sys.modules["server"].PromptServer.instance
    server.client_id = client_id
    server.send_sync = lambda *_args: pytest.fail("unscoped project event")
    node.execute("demo", {"project_name": "demo", "auto_combine": False})


def test_h3_segment_execution_markers_log_the_current_segment(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    messages = []
    notifications = []
    monkeypatch.setattr(
        module,
        "log_node_info",
        lambda node_name, message: messages.append((node_name, message)),
    )
    _set_project_workflow(module.EasyH3SegmentSamplingStart)
    server = sys.modules["server"].PromptServer.instance
    server.send_sync = lambda *args: notifications.append(args)

    latent = {"samples": torch.zeros(1)}
    sampling_output = module.EasyH3SegmentSamplingStart.execute(
        object(), object(), object(), object(), latent, "demo", 3, "first"
    )
    save_end_output = module.EasyH3SegmentSaveEnd.execute("video.mp4", "demo", 3)

    assert sampling_output.values[-1] is latent
    assert save_end_output.values == ("video.mp4",)
    assert notifications == [
        (
            "easy_multitrack_project_refresh",
            {
                "project_name": "demo",
                "phase": "before",
                "segment_index": 3,
                "sampling_pass": "first",
                "workflow_id": "workflow-a",
            },
            "client-a",
        ),
    ]
    assert len(messages) == 1
    assert messages[0][0] == "MultiTrack Project"
    assert messages[0][1].startswith("Sampling segment 3 (first):")
    assert "sampler_name=None" in messages[0][1]


def test_h3_context_media_trim_removes_head_and_grid_tail_together(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    images = torch.arange(40, dtype=torch.float32).reshape(40, 1, 1, 1)
    audio = {
        "waveform": torch.arange(80, dtype=torch.float32).reshape(1, 1, 80),
        "sample_rate": 48,
    }

    result = module.EasyH3ContextMediaTrim.execute(
        images,
        audio,
        trim_frames=5,
        output_frames=22,
        fps=24.0,
    )
    output_images, output_audio = result.values

    assert output_images[:, 0, 0, 0].tolist() == list(range(5, 27))
    assert output_audio["waveform"].flatten().tolist() == list(range(10, 54))
    assert output_audio["sample_rate"] == 48


def test_h3_context_media_trim_can_leave_locked_audio_short_for_alignment(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    images = torch.zeros(5, 1, 1, 3)
    audio = {
        "waveform": torch.arange(8, dtype=torch.float32).reshape(1, 1, 8),
        "sample_rate": 2,
    }

    result = module.EasyH3ContextMediaTrim.execute(
        images,
        audio,
        trim_frames=0,
        output_frames=5,
        pad_audio=False,
        fps=1.0,
    )

    assert result.values[0].shape[0] == 5
    assert result.values[1]["waveform"].shape[-1] == 8


@pytest.mark.parametrize(
    ("total_frames", "expected_start", "expected_padding"),
    [
        (22, 0, 0),
        (120, 102, 4),
        (124, 102, 0),
        (153, 136, 5),
        (168, 153, 7),
        (240, 221, 3),
    ],
)
def test_h3_context_media_trim_preserves_vae_chunk_phase_for_encoding(
    monkeypatch,
    total_frames,
    expected_start,
    expected_padding,
):
    module = _load_minimax_node(monkeypatch)
    images = torch.arange(total_frames, dtype=torch.float32).reshape(
        total_frames, 1, 1, 1
    )
    audio = {
        "waveform": torch.zeros(1, 1, total_frames * 2),
        "sample_rate": 48,
    }

    result = module.EasyH3ContextMediaTrim.execute(
        images,
        audio,
        trim_frames=0,
        output_frames=22,
        phase_align_video_encode=True,
    )

    output_images, output_audio = result.values
    expected = list(range(expected_start, total_frames))
    expected.extend([total_frames - 1] * expected_padding)
    assert output_images[:, 0, 0, 0].tolist() == expected
    assert len(output_images) == 22
    assert output_images[-1].item() == images[-1].item()
    assert output_audio is audio


def test_h3_context_media_trim_rejects_empty_phase_aligned_video(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    audio = {"waveform": torch.zeros(1, 1, 2), "sample_rate": 48}

    with pytest.raises(ValueError, match="at least one frame"):
        module.EasyH3ContextMediaTrim.execute(
            torch.empty(0, 1, 1, 1),
            audio,
            output_frames=22,
            phase_align_video_encode=True,
        )


def test_h3_context_trim_embeds_phase_aligned_five_frame_anchor(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    images = torch.arange(9 * 2 * 2 * 3, dtype=torch.float32).reshape(9, 2, 2, 3)
    vae = _Vae()
    trimmed = {"samples": "trimmed"}
    monkeypatch.setattr(
        module,
        "trim_motion_context_latent",
        lambda _latent, context_length: trimmed.copy(),
    )

    output = module.EasyH3MotionContextLatentTrim.execute(
        {"samples": "full"},
        "22",
        anchor_images=images,
        vae=vae,
    ).values[0]

    assert len(vae.encoded) == 1
    expected = images[-1:].expand(5, *images.shape[1:])
    assert torch.equal(vae.encoded[0], expected)
    assert output["samples"] == "trimmed"
    assert output["anchor_samples"].shape[2] == 2


def test_h3_locked_audio_duration_align_matches_decoded_video_without_padding(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    images = torch.zeros(209, 1, 1, 3)
    waveform = torch.linspace(-1.0, 1.0, 417_600).reshape(1, 1, -1)

    result = module.EasyH3LockedAudioDurationAlign.execute(
        images,
        {"waveform": waveform, "sample_rate": 48_000},
        fps=24.0,
    )
    aligned = result.values[0]

    assert aligned["sample_rate"] == 48_000
    assert aligned["waveform"].shape == (1, 1, 418_000)
    assert aligned["waveform"][..., 0].item() == pytest.approx(-1.0, abs=1e-4)
    assert aligned["waveform"][..., -1].item() == pytest.approx(1.0, abs=1e-4)


def test_h3_locked_audio_duration_align_rejects_more_than_one_audio_latent_hop(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    images = torch.zeros(209, 1, 1, 3)
    waveform = torch.zeros(1, 1, 416_000)

    with pytest.raises(ValueError, match="mismatch is too large"):
        module.EasyH3LockedAudioDurationAlign.execute(
            images,
            {"waveform": waveform, "sample_rate": 48_000},
            fps=24.0,
        )


def test_multitrack_h3_project_waits_for_previous_artifact_before_sampling(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs()
    first_segment = inputs["tracks_info"][0]["tracks"][0]["segments"][0]
    inputs["tracks_info"][0]["tracks"][0]["segments"].append({
        **first_segment,
        "start_frame": 121,
        "end_frame": 241,
        "content": {**first_segment["content"]},
    })

    result = module.EasyMultiTrackProject.execute(**inputs)
    sampling_starts = sorted(
        (
            node
            for node in result.expand.values()
            if node["class_type"] == "easy h3SegmentSamplingStart"
        ),
        key=lambda node: node["inputs"]["segment_index"],
    )
    artifacts = sorted(
        (
            node
            for node in result.expand.values()
            if node["class_type"] == "easy h3ProjectArtifact"
        ),
        key=lambda node: node["inputs"]["segment_index"],
    )

    assert "previous" not in sampling_starts[0]["inputs"]
    assert sampling_starts[1]["inputs"]["previous"] == artifacts[1]["inputs"][
        "previous"
    ]


def test_h3_project_artifact_schema(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    artifact_schema = module.EasyH3ProjectArtifact.define_schema()
    artifact_inputs = {port.name: port for port in artifact_schema.inputs}
    assert list(artifact_inputs) == [
        "project_name",
        "project_save",
        "segment_index",
        "context_latent",
        "context_latent_low",
        "video_path",
        "tracks_info",
        "continuity_mode",
        "sampling_pass",
        "seed",
        "previous",
        "audio",
        "geiru_drop",
        "geiru_context_frames",
        "render_latent",
        "conditioning",
        "context_length",
        "joint_metadata",
        "preview_decoder",
        "vae",
        "audio_vae",
        "render_trim_frames",
        "render_valid_frames",
    ]
    assert artifact_inputs["render_latent"].kwargs["optional"] is True
    assert artifact_inputs["joint_metadata"].kwargs["optional"] is True
    assert artifact_inputs["context_latent_low"].kwargs["optional"] is True
    assert artifact_inputs["seed"].kwargs["optional"] is True
    assert artifact_inputs["project_save"].kwargs["options"] == [
        "new",
        "override",
    ]
    assert artifact_inputs["project_save"].kwargs["default"] == "new"


def test_multitrack_h3_project_render_schema_uses_project_data_widget(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    schema = module.EasyMultiTrackProjectVideoCombine.define_schema()
    inputs = {port.name: port for port in schema.inputs}

    assert schema.node_id == "easy multitrackProjectVideoCombine"
    assert not getattr(schema, "is_output_node", False)
    assert inputs["project_name"].kwargs["force_input"] is True
    assert "project_data" in inputs
    assert inputs["model_loader"].kwargs["optional"] is True
    assert inputs["model_loader"].kwargs["lazy"] is True
    assert schema.hidden == ["UNIQUE_ID", "EXTRA_PNGINFO", "PROMPT"]
    assert [output.name for output in schema.outputs] == [
        "VIDEO",
        "FILENAME_PREFIX",
    ]
    assert module.EasyMultiTrackProjectVideoCombine.check_lazy_status(
        "demo",
        {"project_name": "demo", "clips": []},
    ) == []


def test_multitrack_h3_project_render_returns_video_and_filename_prefix(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    compose_calls = []
    notifications = []
    def compose(project_name, data, *, on_progress, **kwargs):
        compose_calls.append((project_name, data))
        on_progress("merging", 0.5)
        return Path("/temp/demo.mp4")

    monkeypatch.setattr(module._project_module, "compose_h3_project_video", compose)
    _set_project_workflow(module.EasyMultiTrackProjectVideoCombine)
    server = sys.modules["server"].PromptServer.instance
    server.send_sync = lambda *args: notifications.append(args)

    output = module.EasyMultiTrackProjectVideoCombine.execute(
        "demo",
        json.dumps({"project_name": "demo", "clips": []}),
    )

    assert output.values[0].path == "/temp/demo.mp4"
    assert output.values[1] == "easy_media/projects/demo/out/demo"
    assert compose_calls == [("demo", {"project_name": "demo", "clips": []})]
    assert notifications[0] == (
        "easy-media.project.selected",
        {"node_id": "17", "project_name": "demo", "workflow_id": "workflow-a"},
        "client-a",
    )
    assert notifications[1:] == [
        ("easy-media.project.combine-progress", {
            "node_id": "17", "project_name": "demo", "workflow_id": "workflow-a",
            "stage": stage, "percent": percent,
        }, "client-a")
        for stage, percent in [("preparing", None), ("merging", 50), ("finished", None)]
    ]


def test_project_video_combine_blocks_both_outputs_when_auto_combine_is_disabled(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    compose = monkeypatch.setattr(
        module._project_module,
        "compose_h3_project_video",
        lambda *_args: pytest.fail("disabled auto combine must not compose video"),
    )
    del compose

    output = module.EasyMultiTrackProjectVideoCombine.execute(
        "demo",
        {"project_name": "demo", "clips": [], "auto_combine": False},
    )

    assert type(output.values[0]).__name__ == "ExecutionBlocker"
    assert output.values[1] is output.values[0]


def test_easy_h3_hard_and_hires_context_schemas_and_wrappers(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert not hasattr(module, "EasyMiniMaxH3MotionContext")
    hard_schema = module.EasyMiniMaxH3MotionContextHard.define_schema()
    hard_inputs = {port.name: port for port in hard_schema.inputs}
    assert hard_schema.node_id == "easy MiniMaxH3MotionContextHard"
    assert hard_inputs["context_length"].kwargs["default"] == "22"
    assert hard_inputs["masked_hold"].kwargs["default"] is False
    assert "audio_context_length" not in hard_inputs
    assert [output.name for output in hard_schema.outputs] == [
        "conditioning",
        "trim_frames",
        "latent",
    ]
    motion_context_calls = []
    monkeypatch.setattr(
        module,
        "apply_reencoded_anchor_motion_context",
        lambda **kwargs: motion_context_calls.append(kwargs)
        or ("conditioned", 22, "hard-latent"),
    )
    hard_output = module.EasyMiniMaxH3MotionContextHard.execute(
        "conditioning",
        "vae",
        {"samples": "target"},
        {"samples": "context"},
    )
    assert hard_output.values == ("conditioned", 22, "hard-latent")
    assert motion_context_calls == [
        {
            "conditioning": "conditioning",
            "vae": "vae",
            "latent": {"samples": "target"},
            "context_length": "22",
            "context_latent": {"samples": "context"},
            "anchor_length": "5",
        }
    ]
    monkeypatch.setattr(
        module,
        "apply_masked_motion_context",
        lambda **_kwargs: ("masked-conditioning", 22, "masked-latent"),
    )
    masked_output = module.EasyMiniMaxH3MotionContextHard.execute(
        "conditioning", "vae", {"samples": "target"}, {"samples": "context"}, masked_hold=True
    )
    assert masked_output.values == ("masked-conditioning", 22, "masked-latent")

    hires_schema = module.EasyMiniMaxH3HiResContinuity.define_schema()
    assert hires_schema.node_id == "easy MiniMaxH3HiResContinuity"
    monkeypatch.setattr(
        module,
        "apply_hires_anchor_continuity",
        lambda **_kwargs: ("hires-latent", 22),
    )
    hires_output = module.EasyMiniMaxH3HiResContinuity.execute(
        {"samples": "current"},
        {"samples": "previous"},
    )
    assert hires_output.values == ("hires-latent", 22)

    trim_schema = module.EasyH3MotionContextLatentTrim.define_schema()
    assert trim_schema.node_id == "easy h3MotionContextLatentTrim"
    monkeypatch.setattr(
        module,
        "trim_motion_context_latent",
        lambda latent, context_length: {
            "source": latent,
            "context_length": context_length,
        },
    )
    trim_output = module.EasyH3MotionContextLatentTrim.execute(
        {"samples": "full"},
        "22",
    )
    assert trim_output.values == (
        {"source": {"samples": "full"}, "context_length": "22"},
    )


def test_easy_h3_hard_and_hires_context_have_chinese_localization():
    node_defs = json.loads(
        (Path(__file__).parents[1] / "locales" / "zh" / "nodeDefs.json").read_text()
    )
    hard_translation = node_defs["easy MiniMaxH3MotionContextHard"]
    assert set(hard_translation["inputs"]) == {
        "conditioning",
        "vae",
        "latent",
        "context_latent",
        "context_length",
        "video_transition_steps",
        "audio_transition_steps",
        "video_anchor_only",
        "masked_hold",
        "geiru_drop",
        "hold_full_video_prefix",
    }
    assert "easy MiniMaxH3HiResContinuity" in node_defs
    assert "easy MiniMaxH3MotionContextAnchor" not in node_defs
    assert "easy MiniMaxH3HiResAnchorContinuity" not in node_defs


def test_multitrack_h3_project_has_matching_chinese_localization():
    node_defs = json.loads(
        (Path(__file__).parents[1] / "locales" / "zh" / "nodeDefs.json").read_text()
    )
    translation = node_defs["easy multitrackProject"]

    assert translation["display_name"] == "多轨项目"
    assert set(translation["inputs"]) == {
        "model_loader",
        "tracks_info",
        "sampler",
        "sigmas",
        "project_name",
        "project_save",
        "sampling_plan",
        "sampling_mode",
        "transition_ratio",
        "lowres_scale",
        "enabled_tiling",
        "tile_count",
        "ref2va_mode", "enable_codecopsd", "vlm_bf16", "disable_ref_cache",
        "model_loader_2nd",
        "1st_pass_only",
        "disable_2nd_noise",
        "upscale_by",
        "upscale_model",
        "segment_start_number",
        "segment_count",
        "seed",
        "sampler_2nd",
        "sigmas_2nd",
    }
    assert translation["outputs"] == {
        "0": {"name": "项目名称"},
        "1": {"name": "锁定音频"},
        "2": {"name": "片段编号"},
        "3": {"name": "片段数量"},
    }


def test_multitrack_h3_project_expands_single_task_sampling_pipeline(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    log_messages = []
    monkeypatch.setattr(
        module._project_module,
        "log_node_info",
        lambda node_name, message=None: log_messages.append((node_name, message)),
    )

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            project_name="demo",
            sampling_mode=_h3_sampling_mode("single"),
        )
    )

    nodes_by_type = {node["class_type"]: node for node in result.expand.values()}
    assert result.values[0][1] == 0
    assert result.values[2:] == (1, 1)
    assert nodes_by_type["KSamplerSelect"]["inputs"]["sampler_name"] == "er_sde"
    assert "ManualSigmas" in nodes_by_type
    conditioning = nodes_by_type["easy minimaxH3ToVideo"]["inputs"]
    assert conditioning["mode"] == "multi_frames"
    assert conditioning["ref_image_size"] == "match"
    assert (conditioning["width"], conditioning["height"]) == (1344, 768)
    assert "SamplerCustomAdvanced" in nodes_by_type
    assert "easy h3SegmentSamplingStart" in nodes_by_type
    assert (
        nodes_by_type["easy h3SegmentSamplingStart"]["inputs"]["project_name"]
        == "demo"
    )
    assert "easy h3SegmentSaveEnd" in nodes_by_type
    assert "VAEDecode" in nodes_by_type
    assert "VAEDecodeAudio" in nodes_by_type
    assert "easy h3SegmentEncodingStart" not in nodes_by_type
    assert "easy saveVideo" in nodes_by_type
    save_inputs = nodes_by_type["easy saveVideo"]["inputs"]
    assert save_inputs["input_mode"] == "images+audio"
    assert save_inputs["output_mode"] == "hide&save"
    assert "input_mode.images" in save_inputs
    assert "input_mode.audio" in save_inputs
    assert save_inputs["input_mode.fps"] == 24.0
    assert "easy h3ProjectArtifact" in nodes_by_type
    save_video_id = next(
        node_id
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy saveVideo"
    )
    save_end_id = next(
        node_id
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3SegmentSaveEnd"
    )
    assert nodes_by_type["easy h3SegmentSaveEnd"]["inputs"]["video_path"] == [
        save_video_id,
        1,
    ]
    assert nodes_by_type["easy h3SegmentSaveEnd"]["inputs"]["project_name"] == "demo"
    assert nodes_by_type["easy h3ProjectArtifact"]["inputs"]["video_path"] == [
        save_end_id,
        0,
    ]
    assert nodes_by_type["easy h3ProjectArtifact"]["inputs"]["project_save"] == "new"
    assert nodes_by_type["easy h3ProjectArtifact"]["inputs"]["seed"] == 42
    assert log_messages == [
        ("MultiTrack Project", "Found 1 segments; processing 1"),
    ]


@pytest.mark.parametrize("recover_with_kj", [False, True])
def test_multitrack_project_patches_sampler_when_loader_has_preview_vae(monkeypatch, recover_with_kj):
    module = _load_minimax_node(monkeypatch)
    module.comfy_nodes.NODE_CLASS_MAPPINGS["ImageResizeKJv2"] = _ImageResizeKJWithNvidia
    module.EasyMultiTrackProject.hidden = types.SimpleNamespace(unique_id="42")
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("dual"))
    preview_vae = object()
    loader = inputs["model_loader"][0]
    if recover_with_kj:
        kj_module = types.ModuleType("kj_project_preview_test")

        def load_tiny_vae_decoder(filename, max_res=0):
            assert filename == "taeh3-multiexit.safetensors"
            assert max_res == 640
            return preview_vae

        kj_module.load_tiny_vae_decoder = load_tiny_vae_decoder
        monkeypatch.setitem(sys.modules, kj_module.__name__, kj_module)
        module.comfy_nodes.NODE_CLASS_MAPPINGS["ModelPreviewOverrideKJ"] = type(
            "ModelPreviewOverrideKJ", (), {"__module__": kj_module.__name__}
        )
        loader["params"] = {"preview_vae_name": "taeh3-multiexit.safetensors"}
    else:
        loader["preview_vae"] = preview_vae

    result = module.EasyMultiTrackProject.execute(**inputs)
    preview_samplers = [
        node
        for node in result.expand.values()
        if node["class_type"] == "easy h3SamplingPreviewSampler"
    ]

    assert len(preview_samplers) == 2
    assert not any(
        node["class_type"] == "SamplerCustomAdvanced"
        for node in result.expand.values()
    )
    assert {node["inputs"]["sampling_pass"] for node in preview_samplers} == {
        "first",
        "second",
    }
    assert all(node["inputs"]["preview_vae"] is preview_vae for node in preview_samplers)
    assert all(node["inputs"]["preview_node_id"] == "42" for node in preview_samplers)
    assert all(node["inputs"]["preview_fps"] == 24.0 for node in preview_samplers)


def test_h3_sampling_preview_sampler_exposes_optional_tiling(monkeypatch):
    module = _load_minimax_node(monkeypatch)

    schema = module._project_module.EasyH3SamplingPreviewSampler.define_schema()
    inputs = {port.name: port for port in schema.inputs}

    assert inputs["enabled_tiling"].kwargs["default"] is False
    assert inputs["enabled_tiling"].kwargs["optional"] is True
    assert inputs["tile_count"].kwargs["default"] == 2
    assert inputs["tile_count"].kwargs["min"] == 2
    assert inputs["tile_count"].kwargs["max"] == 8
    assert inputs["preview_vae"].kwargs["optional"] is True


def test_multitrack_project_tiles_inside_second_pass_sampler(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    module.comfy_nodes.NODE_CLASS_MAPPINGS["ImageResizeKJv2"] = _ImageResizeKJWithNvidia
    inputs = _h3_project_inputs(
        sampling_mode=_h3_sampling_mode("dual"),
        enabled_tiling=[{"enabled_tiling": ["true"], "tile_count": [4]}],
    )

    result = module.EasyMultiTrackProject.execute(**inputs)
    nodes = list(result.expand.values())
    tiled_sampler = next(
        node
        for node in nodes
        if node["class_type"] == "easy h3SamplingPreviewSampler"
    )

    assert tiled_sampler["inputs"]["enabled_tiling"] is True
    assert tiled_sampler["inputs"]["tile_count"] == 4
    assert not any(node["class_type"] == "easy h3TiledModel" for node in nodes)


def test_multitrack_project_adds_preview_inputs_to_selflift_sampler(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    module.EasyMultiTrackProject.hidden = types.SimpleNamespace(unique_id="84")
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("selflift"))
    preview_vae = object()
    inputs["model_loader"][0]["preview_vae"] = preview_vae

    result = module.EasyMultiTrackProject.execute(**inputs)
    sampler = _graph_node(result, "easy minimaxH3SelfLiftSampler")

    assert sampler["inputs"]["preview_vae"] is preview_vae
    assert sampler["inputs"]["preview_node_id"] == "84"
    assert sampler["inputs"]["sampling_pass"] == "selflift"


def test_multitrack_h3_project_reads_ref_image_size_from_each_segment(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("single"))
    inputs["tracks_info"][0]["tracks"][0]["segments"][0]["content"].update({
        "task_mode": "ref",
        "ref_image_size": "max",
    })

    result = module.EasyMultiTrackProject.execute(**inputs)
    conditioning = _graph_node(result, "easy minimaxH3ToVideo")["inputs"]

    assert conditioning["mode"] == "reference"
    assert conditioning["ref_image_size"] == "max"


def test_multitrack_h3_project_shares_refmod_loads_and_wires_apply(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    loads = []

    class Loader:
        def load(self, mod_1):
            loads.append(mod_1)
            return ([(mod_1, 1.0)], "")

    class Apply:
        @classmethod
        def execute(cls, conditioning, mods):
            return conditioning, mods

    module.comfy_nodes.NODE_CLASS_MAPPINGS.update(
        MiniMaxH3RefModApply=Apply,
        MiniMaxH3RefModsLoader=Loader,
    )
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("single"))
    segments = inputs["tracks_info"][0]["tracks"][0]["segments"]
    segments[0]["content"]["mods"] = [
        {"file_path": "actors/shared.safetensors", "shared_reference": True},
        {"file_path": "ignored.safetensors", "muted": True},
    ]
    segments.append({"start_frame": 120, "end_frame": 240, "content": {"task_mode": "default"}})

    result = module.EasyMultiTrackProject.execute(**inputs)
    assert loads == []
    contexts = []
    for graph_node in result.expand.values():
        if graph_node["class_type"] != "MiniMaxH3RefModApply":
            continue
        assert "easy_media_timing" in graph_node["_meta"]
        apply_inputs = graph_node["inputs"]
        task_id, slot = apply_inputs["mods"]
        assert slot == 9
        task = result.expand[task_id]
        assert task["class_type"] == "easy multiTrackTaskOutput"
        contexts.append(task["inputs"]["tracks_info"]["_refmod_context"])
        cache = result.expand[apply_inputs["conditioning"][0]]
        assert result.expand[cache["inputs"]["conditioning"][0]]["class_type"] == "easy minimaxH3ToVideo"

    assert len(contexts) == 2
    assert contexts[0]["cache"] is contexts[1]["cache"]
    for context in contexts:
        assert context["names"] == ["actors/shared"]
        assert context["use_track_video"] is False
        assert context["cache"].load(context["names"]) == [("actors/shared", 1.0)]
    assert loads == ["actors/shared"]


def test_multitrack_h3_project_logs_steps_and_reports_progress(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    log_messages = []
    monkeypatch.setattr(
        module._project_module,
        "log_node_info",
        lambda node_name, message=None: log_messages.append((node_name, message)),
    )

    module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(sampling_mode=_h3_sampling_mode("single"))
    )

    assert log_messages == [
        ("MultiTrack Project", "Found 1 segments; processing 1"),
    ]

    progress = _ProgressBar.instances[-1]
    assert progress.total == 100
    assert progress.updates[0] == (0, 100)
    assert progress.updates[-1] == (100, 100)
    assert all(
        current[0] <= following[0]
        for current, following in zip(progress.updates, progress.updates[1:])
    )


def test_multitrack_h3_project_locks_task_audio_before_sampling(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("single"))
    task = inputs["tracks_info"][0]["tracks"][0]["segments"][0]
    inputs["tracks_info"][0]["tracks"].append({
        "id": "locked-audio-track",
        "type": "audio",
        "audio_locked": True,
        "segments": [{
            "id": "locked-audio",
            "start_frame": task["start_frame"],
            "end_frame": task["end_frame"],
            "content": {"media_type": "audio"},
        }],
    })

    result = module.EasyMultiTrackProject.execute(**inputs)

    nodes = result.expand
    lock_id, audio_lock = next(
        (node_id, node)
        for node_id, node in nodes.items()
        if node["class_type"] == "easy minimaxH3AudioLock"
    )
    conditioning_cache_id = next(
        node_id
        for node_id, node in nodes.items()
        if node["class_type"] == "easy h3ConditioningCache"
    )
    sampling_start = next(
        node
        for node in nodes.values()
        if node["class_type"] == "easy h3SegmentSamplingStart"
    )

    assert audio_lock["inputs"]["latent"] == [conditioning_cache_id, 1]
    assert audio_lock["inputs"]["audio"] == {"prepared_locked_audio": True}
    assert audio_lock["inputs"]["remix_strength"] == 1.0
    assert audio_lock["inputs"]["prepend_frames"] == 0
    assert audio_lock["inputs"]["frame_rate"] == 24.0
    assert sampling_start["inputs"]["latent_image"] == [lock_id, 0]



def test_multitrack_h3_fast_dual_non_turbo_uses_preset_sigmas_and_pixel_upscale(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    module.comfy_nodes.NODE_CLASS_MAPPINGS["ImageResizeKJv2"] = (
        _ImageResizeKJWithNvidia
    )

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            sampling_mode=_h3_sampling_mode("dual", disable_2nd_noise=[True]),
            sampling_plan=["light"],
        )
    )

    nodes = list(result.expand.values())
    conditioning = next(
        node for node in nodes if node["class_type"] == "easy minimaxH3ToVideo"
    )
    resize = next(node for node in nodes if node["class_type"] == "ImageResizeKJv2")
    separate = next(
        node for node in nodes if node["class_type"] == "LTXVSeparateAVLatent"
    )
    encode = next(node for node in nodes if node["class_type"] == "VAEEncode")
    concat = next(
        node for node in nodes if node["class_type"] == "LTXVConcatAVLatent"
    )
    samples = [
        node for node in nodes if node["class_type"] == "SamplerCustomAdvanced"
    ]

    assert not any(node["class_type"] == "SplitSigmas" for node in nodes)
    sigma_schedules = [
        node["inputs"]["sigmas"]
        for node in nodes
        if node["class_type"] == "ManualSigmas"
    ]
    assert len(sigma_schedules) == 2
    assert sigma_schedules[0].startswith("1.0000, 0.9901")
    assert sigma_schedules[1].startswith("0.6316, 0.4877")
    assert (conditioning["inputs"]["width"], conditioning["inputs"]["height"]) == (
        1344,
        768,
    )
    assert resize["inputs"]["upscale_method"] == "nvidia_rtx_vsr"
    assert (resize["inputs"]["width"], resize["inputs"]["height"]) == (1888, 1088)
    separate_id = next(
        node_id for node_id, node in result.expand.items() if node is separate
    )
    encode_id = next(
        node_id for node_id, node in result.expand.items() if node is encode
    )
    assert concat["inputs"]["video_latent"] == [encode_id, 0]
    assert concat["inputs"]["audio_latent"] == [separate_id, 1]
    assert len(samples) == 2
    sampler_names = [
        node["inputs"]["sampler_name"]
        for node in nodes
        if node["class_type"] == "KSamplerSelect"
    ]
    assert sampler_names == ["euler", "sa_solver"]
    assert any(node["class_type"] == "DisableNoise" for node in nodes)


def test_multitrack_h3_selflift_uses_target_size_and_one_progressive_sample(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            sampling_mode=_h3_sampling_mode("selflift"),
            sampling_plan=["medium"],
            upscale_by=[1.25],
            upscale_model=["None"],
        )
    )

    nodes = list(result.expand.values())
    selflift = next(
        node
        for node in nodes
        if node["class_type"] == "easy minimaxH3SelfLiftSampler"
    )
    artifact = next(
        node
        for node in nodes
        if node["class_type"] == "easy h3ProjectArtifact"
    )
    conditioning = next(
        node for node in nodes if node["class_type"] == "easy minimaxH3ToVideo"
    )
    sigma_nodes = [node for node in nodes if node["class_type"] == "ManualSigmas"]

    assert len(sigma_nodes) == 1
    assert sigma_nodes[0]["inputs"]["sigmas"].startswith("1.0000, 0.9956")
    assert not any(node["class_type"] == "KSamplerSelect" for node in nodes)
    assert not any(node["class_type"] == "SamplerCustomAdvanced" for node in nodes)
    assert not any(node["class_type"] == "VAEEncode" for node in nodes)
    assert not any(node["class_type"] == "ImageResizeKJv2" for node in nodes)
    assert (conditioning["inputs"]["width"], conditioning["inputs"]["height"]) == (
        1344,
        768,
    )
    assert selflift["inputs"]["transition_ratio"] == 0.6
    assert selflift["inputs"]["lowres_scale"] == 0.6
    assert selflift["inputs"]["rho"] == 0.0
    assert selflift["inputs"]["w_min"] == 0.25
    assert selflift["inputs"]["w_max"] == 0.7
    assert selflift["inputs"]["enabled_tiling"] is False
    assert "project_name" not in selflift["inputs"]
    assert "segment_index" not in selflift["inputs"]
    assert "upscale_by" not in selflift["inputs"]
    assert selflift["inputs"]["upscaler_model"] == "None"
    assert selflift["inputs"]["highres_model"] is selflift["inputs"]["model"]
    assert artifact["inputs"]["sampling_pass"] == "single"
    assert artifact["inputs"]["tracks_info"]["width"] == 1344
    assert artifact["inputs"]["tracks_info"]["height"] == 768


def test_multitrack_h3_selflift_reads_nested_upscale_model(monkeypatch):
    module = _load_minimax_node(monkeypatch)

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            sampling_mode=_h3_sampling_mode(
                "selflift",
                upscale_by=[2.5],
                upscale_model=["h3_upscale.safetensors"],
            ),
        )
    )

    selflift = next(
        node
        for node in result.expand.values()
        if node["class_type"] == "easy minimaxH3SelfLiftSampler"
    )
    assert selflift["inputs"]["lowres_scale"] == 0.6
    assert "upscale_by" not in selflift["inputs"]
    assert selflift["inputs"]["upscaler_model"] == "h3_upscale.safetensors"


def test_multitrack_h3_selflift_passes_dynamic_sampling_values(monkeypatch):
    module = _load_minimax_node(monkeypatch)

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            sampling_mode=_h3_sampling_mode(
                "selflift",
                transition_ratio=[0.75],
                lowres_scale=[0.5],
            ),
            enabled_tiling=[
                {"enabled_tiling": ["true"], "tile_count": [4]}
            ],
        )
    )

    selflift = next(
        node
        for node in result.expand.values()
        if node["class_type"] == "easy minimaxH3SelfLiftSampler"
    )
    assert selflift["inputs"]["transition_ratio"] == 0.75
    assert selflift["inputs"]["lowres_scale"] == 0.5
    assert selflift["inputs"]["enabled_tiling"] is True
    assert selflift["inputs"]["tile_count"] == 4


@pytest.mark.parametrize("continuity_mode", ["context", "context_swap"])
def test_multitrack_h3_selflift_supports_context_and_locked_audio(
    monkeypatch,
    continuity_mode,
):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("selflift"))
    info = inputs["tracks_info"][0]
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "default",
                "continuity_mode": continuity_mode,
                "images": [],
                "user_prompt": "continue seamlessly",
            },
        }
    )
    info["tracks"].append(
        {
            "id": "locked-audio-track",
            "type": "audio",
            "audio_locked": True,
            "segments": [
                {
                    "id": "locked-audio",
                    "start_frame": 0,
                    "end_frame": 240,
                    "content": {"media_type": "audio"},
                }
            ],
        }
    )

    result = module.EasyMultiTrackProject.execute(**inputs)

    selflift_nodes = [
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy minimaxH3SelfLiftSampler"
    ]
    assert len(selflift_nodes) == 2
    context_selflift = selflift_nodes[1][1]
    audio_lock_id = next(
        node_id
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy minimaxH3AudioLock"
        and node["inputs"]["prepend_frames"] != 0
    )
    context_type = (
        "easy MiniMaxH3MotionContextHard"
        if continuity_mode == "context"
        else "easy MiniMaxH3ContextSwap"
    )
    context_id, context_node = next(
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == context_type
    )
    assert context_node["inputs"]["latent"] == [audio_lock_id, 0]
    latent_output = 2 if continuity_mode == "context" else 1
    assert context_selflift["inputs"]["latent_image"] == [context_id, latent_output]
    low_context_link = context_selflift["inputs"]["low_context_latent"]
    low_context_node = result.expand[low_context_link[0]]
    assert low_context_node["class_type"] == "easy h3MotionContextLatentTrim"
    if continuity_mode == "context_swap":
        assert context_selflift["inputs"]["model"] == [context_id, 0]


def test_selflift_sampler_schema_forces_euler_by_not_exposing_a_sampler(monkeypatch):
    module = _load_minimax_node(monkeypatch)

    schema = module.EasyMiniMaxH3SelfLiftSampler.define_schema()
    inputs = {port.name: port for port in schema.inputs}

    assert schema.node_id == "easy minimaxH3SelfLiftSampler"
    assert schema.is_dev_only is True
    assert "sampler" not in inputs
    assert list(inputs)[-2:] == ["previous", "highres_model"]
    assert inputs["highres_model"].kwargs["optional"] is True
    assert inputs["transition_ratio"].kwargs["default"] == 0.6
    assert inputs["lowres_scale"].kwargs["default"] == 0.6
    assert inputs["rho"].kwargs["default"] == pytest.approx(0.1)
    assert inputs["w_max"].kwargs["default"] == pytest.approx(0.7)
    assert inputs["w_min"].kwargs["default"] == pytest.approx(0.25)
    assert inputs["enabled_tiling"].kwargs["default"] is False
    assert inputs["enabled_tiling"].kwargs["optional"] is True
    assert inputs["highres_tiling"].kwargs["default"] is False
    assert inputs["highres_tiling"].kwargs["optional"] is True
    assert inputs["highres_tiling"].kwargs["advanced"] is True
    assert inputs["low_context_latent"].kwargs["optional"] is True
    assert "project_name" not in inputs
    assert inputs["segment_index"].kwargs["optional"] is True
    assert len(schema.outputs) == 2
    assert "upscale_by" not in inputs


def test_bundled_h3_latent_upscaler_schema_exposes_three_resize_modes(monkeypatch):
    module = _load_minimax_node(monkeypatch)

    schema = module.EasyMiniMaxH3LatentUpscaler.define_schema()
    inputs = {port.name: port for port in schema.inputs}
    modes = inputs["mode"].kwargs["options"]

    assert schema.node_id == "easy minimaxH3LatentUpscaler"
    assert list(inputs) == [
        "latent",
        "model_name",
        "mode",
        "align",
        "enable_temporal_chunking",
        "force_unload",
    ]
    assert [name for name, _ in modes] == [
        "scale by multiplier",
        "target dimensions",
        "megapixels",
    ]
    assert inputs["align"].kwargs["default"] == 32
    assert inputs["enable_temporal_chunking"].kwargs["default"] is True
    assert inputs["force_unload"].kwargs["default"] is True
    node_defs = json.loads(
        (Path(__file__).parents[1] / "locales" / "zh" / "nodeDefs.json").read_text()
    )
    assert set(node_defs["easy minimaxH3LatentUpscaler"]["inputs"]) == {
        "latent",
        "model_name",
        "mode",
        "scale",
        "width",
        "height",
        "megapixels",
        "align",
        "enable_temporal_chunking",
        "force_unload",
    }


def test_bundled_h3_latent_upscaler_preserves_audio_and_resizes_mask(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    calls = []
    upscaler_module = types.ModuleType(
        "easy_media.modules.selflift.h3_latent_upscale"
    )

    def learned_latent_lift(video, target_size, model_name, **kwargs):
        calls.append((tuple(video.shape), target_size, model_name, kwargs))
        return torch.full(
            (*video.shape[:-2], *target_size),
            7.0,
            dtype=video.dtype,
        )

    upscaler_module.learned_latent_lift = learned_latent_lift
    monkeypatch.setitem(
        sys.modules,
        "easy_media.modules.selflift.h3_latent_upscale",
        upscaler_module,
    )
    video = torch.zeros(1, 24, 3, 4, 6)
    audio = torch.randn(1, 32, 2, 9)
    video_mask = torch.ones(1, 1, 3, 4, 6)
    audio_mask = torch.zeros(1, 1, 2, 9)
    latent = {
        "samples": _NestedTensor((video, audio)),
        "noise_mask": _NestedTensor((video_mask, audio_mask)),
        "batch_index": [0],
    }

    output = module.EasyMiniMaxH3LatentUpscaler.execute(
        latent=latent,
        model_name="h3_upscale.safetensors",
        mode={"mode": "target dimensions", "width": 192, "height": 128},
        align=32,
        enable_temporal_chunking=False,
        force_unload=False,
    ).values[0]

    upscaled_video, output_audio = output["samples"].unbind()
    upscaled_mask, output_audio_mask = output["noise_mask"].unbind()
    assert calls == [
        (
            (1, 24, 3, 4, 6),
            (8, 12),
            "h3_upscale.safetensors",
            {"enable_temporal_chunking": False, "force_unload": False},
        )
    ]
    assert upscaled_video.shape == (1, 24, 3, 8, 12)
    assert torch.equal(output_audio, audio)
    assert upscaled_mask.shape == (1, 1, 3, 8, 12)
    assert torch.equal(output_audio_mask, audio_mask)
    assert output["batch_index"] == [0]


def test_selflift_sampler_uses_lowres_scale(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    captured = {}
    sampled = {"samples": object()}
    low_context = {"samples": object()}
    sampling_module = types.ModuleType("easy_media.modules.selflift.sampling")

    def progressive_sample_h3(**kwargs):
        captured.update(kwargs)
        return sampled, low_context

    sampling_module.progressive_sample_h3 = progressive_sample_h3
    monkeypatch.setitem(
        sys.modules,
        "easy_media.modules.selflift.sampling",
        sampling_module,
    )

    result = module.EasyMiniMaxH3SelfLiftSampler.execute(
        model=object(),
        positive=[],
        vae=object(),
        latent_image={"samples": torch.zeros(1, 24, 1, 60, 104)},
        sigmas=torch.tensor([1.0, 0.0]),
        seed=42,
        transition_ratio=0.6,
        lowres_scale=0.6,
    )

    assert captured["lowres_scale"] == pytest.approx(0.6)
    assert captured["rho"] == pytest.approx(0.1)
    assert captured["w_min"] == 0.25
    assert captured["w_max"] == 0.7
    assert captured["highres_tiling"] is False
    assert captured["low_context_latent"] is None
    assert result.values == (sampled, low_context)


def test_selflift_sampler_forwards_high_resolution_model(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    captured = {}
    sampling_module = types.ModuleType("easy_media.modules.selflift.sampling")

    def progressive_sample_h3(**kwargs):
        captured.update(kwargs)
        return {"samples": object()}, {"samples": object()}

    sampling_module.progressive_sample_h3 = progressive_sample_h3
    monkeypatch.setitem(sys.modules, "easy_media.modules.selflift.sampling", sampling_module)
    first_model = object()
    second_model = object()

    module.EasyMiniMaxH3SelfLiftSampler.execute(
        model=first_model,
        highres_model=second_model,
        positive=[],
        vae=object(),
        latent_image={"samples": torch.zeros(1, 24, 1, 60, 104)},
        sigmas=torch.tensor([1.0, 0.0]),
        seed=42,
    )

    assert captured["model"] is first_model
    assert captured["highres_model"] is second_model


def test_selflift_sampler_forwards_artifact_correction_controls(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    captured = {}
    sampling_module = types.ModuleType("easy_media.modules.selflift.sampling")

    def progressive_sample_h3(**kwargs):
        captured.update(kwargs)
        return {"samples": object()}, {"samples": object()}

    sampling_module.progressive_sample_h3 = progressive_sample_h3
    monkeypatch.setitem(
        sys.modules,
        "easy_media.modules.selflift.sampling",
        sampling_module,
    )

    module.EasyMiniMaxH3SelfLiftSampler.execute(
        model=object(),
        positive=[],
        vae=object(),
        latent_image={"samples": torch.zeros(1, 24, 1, 60, 104)},
        sigmas=torch.tensor([1.0, 0.0]),
        seed=42,
        rho=0.2,
        w_max=0.8,
        w_min=0.3,
    )

    assert captured["rho"] == pytest.approx(0.2)
    assert captured["w_max"] == pytest.approx(0.8)
    assert captured["w_min"] == pytest.approx(0.3)


def test_selflift_sampler_uses_saved_low_context_for_masked_video(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    captured = {}
    sampled = {"samples": object()}
    low_result = {"samples": object()}
    sampling_module = types.ModuleType("easy_media.modules.selflift.sampling")

    def progressive_sample_h3(**kwargs):
        captured.update(kwargs)
        return sampled, low_result

    sampling_module.progressive_sample_h3 = progressive_sample_h3
    monkeypatch.setitem(
        sys.modules,
        "easy_media.modules.selflift.sampling",
        sampling_module,
    )
    video = torch.zeros(1, 24, 7, 4, 6)
    audio = torch.zeros(1, 32, 2, 20)
    video_mask = torch.ones(1, 1, 7, 4, 6)
    video_mask[:, :, :2] = 0.0
    audio_mask = torch.ones(1, 1, 2, 20)
    saved_low_context = {
        "samples": _NestedTensor(
            (torch.ones(1, 24, 2, 3, 4), torch.ones_like(audio))
        )
    }

    result = module.EasyMiniMaxH3SelfLiftSampler.execute(
        model=object(),
        positive=[],
        vae=object(),
        latent_image={
            "samples": _NestedTensor((video, audio)),
            "noise_mask": _NestedTensor((video_mask, audio_mask)),
        },
        sigmas=torch.tensor([1.0, 0.5, 0.0]),
        seed=42,
        enabled_tiling=True,
        tile_count=4,
        low_context_latent=saved_low_context,
    )

    assert captured["highres_tiling"] is True
    assert captured["tile_count"] == 4
    assert captured["low_context_latent"] is saved_low_context
    assert captured["rho"] == 0.1
    assert captured["w_min"] == 0.25
    assert captured["w_max"] == 0.7
    assert result.values == (sampled, low_result)


def test_selflift_sampler_keeps_audio_only_mask_on_selflift(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    captured = {}
    sampled = {"samples": object()}
    low_context = {"samples": object()}
    sampling_module = types.ModuleType("easy_media.modules.selflift.sampling")

    def progressive_sample_h3(**kwargs):
        captured.update(kwargs)
        return sampled, low_context

    sampling_module.progressive_sample_h3 = progressive_sample_h3
    monkeypatch.setitem(
        sys.modules,
        "easy_media.modules.selflift.sampling",
        sampling_module,
    )
    video = torch.zeros(1, 24, 7, 4, 6)
    audio = torch.zeros(1, 32, 2, 20)
    video_mask = torch.ones(1, 1, 7, 4, 6)
    audio_mask = torch.zeros(1, 1, 2, 20)

    result = module.EasyMiniMaxH3SelfLiftSampler.execute(
        model=object(),
        positive=[],
        vae=object(),
        latent_image={
            "samples": _NestedTensor((video, audio)),
            "noise_mask": _NestedTensor((video_mask, audio_mask)),
        },
        sigmas=torch.tensor([1.0, 0.5, 0.0]),
        seed=42,
    )

    assert captured["rho"] == pytest.approx(0.1)
    assert captured["lowres_scale"] == pytest.approx(0.6)
    assert result.values == (sampled, low_context)


@pytest.mark.parametrize("upscale_model", ["None", "h3_upscale.safetensors"])
@pytest.mark.parametrize(
    ("upscale_by", "expected_size"),
    [
        (None, (1888, 1088)), ([1.0], (1344, 768)), ([1.234], (1664, 960)),
        ([1.25], (1664, 960)), (2.0, (2688, 1536)),
    ],
)
def test_multitrack_project_uses_flat_upscale_by(
    monkeypatch, tmp_path, upscale_model, upscale_by, expected_size
):
    module = _load_minimax_node(monkeypatch)
    module.comfy_nodes.NODE_CLASS_MAPPINGS["ImageResizeKJv2"] = _ImageResizeKJWithNvidia
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    inputs = _h3_project_inputs(sampling_mode=["dual"], upscale_model=[upscale_model])
    if upscale_by is not None:
        inputs["upscale_by"] = upscale_by

    result = module.EasyMultiTrackProject.execute(**inputs)

    conditioning = _graph_node(result, "easy minimaxH3ToVideo")["inputs"]
    assert (conditioning["width"], conditioning["height"]) == (1344, 768)
    artifact_info = _graph_node(result, "easy h3ProjectArtifact")["inputs"]["tracks_info"]
    assert (artifact_info["width"], artifact_info["height"]) == expected_size
    manifest = json.loads((tmp_path / "easy_media/projects/default/project.json").read_text())
    assert (manifest["width"], manifest["height"]) == expected_size
    assert (inputs["tracks_info"][0]["width"], inputs["tracks_info"][0]["height"]) == (1344, 768)
    upscale_type = "ImageResizeKJv2" if upscale_model == "None" else "easy minimaxH3LatentUpscaler"
    if expected_size == (1344, 768):
        assert not any(node["class_type"] == upscale_type for node in result.expand.values())
    else:
        upscale = _graph_node(result, upscale_type)["inputs"]
        prefix = "" if upscale_model == "None" else "mode."
        assert (upscale[f"{prefix}width"], upscale[f"{prefix}height"]) == expected_size
        conditionings = [node["inputs"] for node in result.expand.values()
                        if node["class_type"] == "easy minimaxH3ToVideo"]
        assert (conditionings[1]["width"], conditionings[1]["height"]) == expected_size


def test_multitrack_reference_dual_reuses_conditioning_for_second_pass(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    module.comfy_nodes.NODE_CLASS_MAPPINGS["ImageResizeKJv2"] = _ImageResizeKJWithNvidia
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("dual"))
    inputs["tracks_info"][0]["tracks"][0]["segments"][0]["content"]["task_mode"] = "ref"

    result = module.EasyMultiTrackProject.execute(**inputs)
    graph = result.expand
    conditioning_nodes = [
        node for node in graph.values()
        if node["class_type"] == "easy minimaxH3ToVideo"
    ]
    assert len(conditioning_nodes) == 1
    assert conditioning_nodes[0]["inputs"]["mode"] == "reference"
    cache_id = next(
        node_id for node_id, node in graph.items()
        if node["class_type"] == "easy h3ConditioningCache"
    )
    guiders = [
        node for node in graph.values()
        if node["class_type"] == "BasicGuider"
    ]
    assert len(guiders) == 2
    assert all(node["inputs"]["conditioning"] == [cache_id, 0] for node in guiders)


def test_multitrack_h3_project_forwards_override_save_mode(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(project_save=["override"])
    )

    artifact = _graph_node(result, "easy h3ProjectArtifact")
    assert artifact["inputs"]["project_save"] == "override"


def test_multitrack_project_clears_remaining_old_segments_only_for_unlimited_override(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    clear_calls = []
    monkeypatch.setattr(
        module._project_module,
        "clear_h3_project_segments_from",
        lambda project_name, start_index, output_directory: clear_calls.append(
            (project_name, start_index, output_directory)
        ) or [],
    )

    module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            project_save=["new"],
            segment_start_number=[1],
            segment_count=[-1],
        )
    )
    assert clear_calls == []

    module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            project_save=["override"],
            segment_start_number=[1],
            segment_count=[-1],
        )
    )
    assert clear_calls == [("default", 0, module.folder_paths.get_output_directory())]

    clear_calls.clear()
    module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            project_save=["override"],
            segment_start_number=[1],
            segment_count=[1],
        )
    )
    assert clear_calls == []


def test_multitrack_project_rejects_zero_start_number(monkeypatch):
    module = _load_minimax_node(monkeypatch)

    with pytest.raises(ValueError, match="segment_start_number must be at least 1"):
        module.EasyMultiTrackProject.execute(
            **_h3_project_inputs(segment_start_number=[0])
        )


def test_multitrack_h3_medium_dual_uses_selected_latent_upscale_model(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            sampling_mode=_h3_sampling_mode("dual"),
            upscale_model=["h3_upscale.safetensors"],
        )
    )

    nodes = list(result.expand.values())
    sampler_names = [
        node["inputs"]["sampler_name"]
        for node in nodes
        if node["class_type"] == "KSamplerSelect"
    ]
    upscale = next(
        node
        for node in nodes
        if node["class_type"] == "easy minimaxH3LatentUpscaler"
    )
    separate = next(
        node for node in nodes if node["class_type"] == "LTXVSeparateAVLatent"
    )
    concat = next(
        node for node in nodes if node["class_type"] == "LTXVConcatAVLatent"
    )

    assert sampler_names == ["er_sde", "sa_solver"]
    assert sum(node["class_type"] == "ManualSigmas" for node in nodes) == 2
    assert upscale["inputs"]["model_name"] == "h3_upscale.safetensors"
    assert upscale["inputs"]["mode"] == "target dimensions"
    assert upscale["inputs"]["align"] == 32
    assert upscale["inputs"]["enable_temporal_chunking"] is True
    assert upscale["inputs"]["force_unload"] is True
    assert (
        upscale["inputs"]["mode.width"],
        upscale["inputs"]["mode.height"],
    ) == (
        1888,
        1088,
    )
    separate_id = next(
        node_id for node_id, node in result.expand.items() if node is separate
    )
    upscale_id = next(
        node_id for node_id, node in result.expand.items() if node is upscale
    )
    assert upscale["inputs"]["latent"] == [separate_id, 0]
    assert concat["inputs"]["video_latent"] == [upscale_id, 0]
    assert concat["inputs"]["audio_latent"] == [separate_id, 1]
    assert not any(
        node["class_type"] == "LatentUpscaleModelLoader" for node in nodes
    )
    assert not any(node["class_type"] == "ImageResizeKJv2" for node in nodes)


def test_multitrack_h3_selected_upscale_model_uses_bundled_node(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            sampling_mode=_h3_sampling_mode("dual"),
            upscale_model=["h3_upscale.safetensors"],
        )
    )

    assert _graph_node(result, "easy minimaxH3LatentUpscaler")


def test_multitrack_h3_second_pass_at_one_x_reuses_first_pass_latent(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            sampling_mode=_h3_sampling_mode("dual", upscale_by=[1.0]),
        )
    )

    nodes = list(result.expand.values())
    assert sum(node["class_type"] == "SamplerCustomAdvanced" for node in nodes) == 2
    assert sum(
        node["class_type"] == "easy h3SegmentSamplingStart" for node in nodes
    ) == 2
    assert sum(node["class_type"] == "easy h3SegmentSaveEnd" for node in nodes) == 1
    assert not any(node["class_type"] == "ImageResizeKJv2" for node in nodes)
    assert not any(
        node["class_type"] == "easy minimaxH3LatentUpscaler" for node in nodes
    )


def test_multitrack_h3_connected_sampler_and_sigmas_force_custom(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    custom_sampler = object()
    custom_sigmas = torch.tensor([1.0, 0.0])

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            sampling_plan=["medium"],
            sampler=[custom_sampler],
            sigmas=[custom_sigmas],
        )
    )

    nodes = list(result.expand.values())
    sampling_start = next(
        node
        for node in nodes
        if node["class_type"] == "easy h3SegmentSamplingStart"
    )
    assert sampling_start["inputs"]["sampler"] is custom_sampler
    assert sampling_start["inputs"]["sigmas"] is custom_sigmas
    assert not any(node["class_type"] == "KSamplerSelect" for node in nodes)
    assert not any(node["class_type"] == "ManualSigmas" for node in nodes)


def test_multitrack_h3_dynamic_dual_sampler_and_sigmas_override_each_preset(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    first_pass_sampler = object()
    first_pass_sigmas = torch.tensor([1.0, 0.0])
    second_pass_sampler = object()
    second_pass_sigmas = torch.tensor([0.8, 0.0])

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            sampler=[first_pass_sampler],
            sigmas=[first_pass_sigmas],
            seed=[12],
                sampling_mode=_h3_sampling_mode(
                    "dual",
                    sampler_2nd=[second_pass_sampler],
                    sigmas_2nd=[second_pass_sigmas],
                    upscale_by=[1.0],
                ),
        )
    )

    samples = [
        node
        for node in result.expand.values()
        if node["class_type"] == "SamplerCustomAdvanced"
    ]
    noise_seeds = [
        node["inputs"]["noise_seed"]
        for node in result.expand.values()
        if node["class_type"] == "RandomNoise"
    ]
    sampling_starts = [
        node
        for node in result.expand.values()
        if node["class_type"] == "easy h3SegmentSamplingStart"
    ]
    assert sampling_starts[0]["inputs"]["sampler"] is first_pass_sampler
    assert sampling_starts[0]["inputs"]["sigmas"] is first_pass_sigmas
    assert sampling_starts[1]["inputs"]["sampler"] is second_pass_sampler
    assert sampling_starts[1]["inputs"]["sigmas"] is second_pass_sigmas
    assert samples[1]["inputs"]["sampler"] == [
        next(
            node_id
            for node_id, node in result.expand.items()
            if node is sampling_starts[1]
        ),
        2,
    ]
    assert noise_seeds == [12, 12]
    assert not any(node["class_type"] == "KSamplerSelect" for node in result.expand.values())
    assert not any(node["class_type"] == "ManualSigmas" for node in result.expand.values())


def test_multitrack_h3_dynamic_dual_model_loader_uses_second_model_for_second_pass(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    first_model = _MiniMaxH3Model()
    second_model = _MiniMaxH3Model()
    first_vae = object()
    first_audio_vae = object()
    second_vae = object()
    second_audio_vae = object()

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            model_loader=[
                {
                    "model": first_model,
                    "clip": object(),
                    "vae": first_vae,
                    "audio_vae": first_audio_vae,
                }
            ],
                sampling_mode=_h3_sampling_mode(
                    "dual",
                    model_loader_2nd=[
                    {
                        "model": second_model,
                        "clip": object(),
                        "vae": second_vae,
                        "audio_vae": second_audio_vae,
                        }
                    ],
                    upscale_by=[1.0],
                ),
        )
    )

    guider_models = [
        node["inputs"]["model"]
        for node in result.expand.values()
        if node["class_type"] == "BasicGuider"
    ]
    assert guider_models == [first_model, second_model]
    assert _graph_node(result, "VAEDecode")["inputs"]["vae"] is first_vae
    assert _graph_node(result, "VAEDecodeAudio")["inputs"]["vae"] is first_audio_vae


def test_multitrack_h3_selflift_uses_second_model_only_for_high_resolution(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    first_model = _MiniMaxH3Model()
    second_model = _MiniMaxH3Model()

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            model_loader=[{
                "model": first_model,
                "clip": object(),
                "vae": object(),
                "audio_vae": object(),
            }],
            sampling_mode=_h3_sampling_mode(
                "selflift",
                model_loader_2nd=[{"model": second_model}],
            ),
        )
    )

    selflift = _graph_node(result, "easy minimaxH3SelfLiftSampler")
    assert selflift["inputs"]["model"] is first_model
    assert selflift["inputs"]["highres_model"] is second_model


def test_linked_selflift_forwards_second_model_loader(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            model_loader=[["first-loader", 0]],
            sampling_mode=_h3_sampling_mode(
                "selflift", model_loader_2nd=[["second-loader", 0]]
            ),
        )
    )

    model_id, model_prepare = next(
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3ProjectStaticPrepare"
        and node_id.endswith("project_model_prepare")
    )
    selflift = _graph_node(result, "easy minimaxH3SelfLiftSampler")
    assert model_prepare["inputs"]["model_loader_2nd"] == ["second-loader", 0]
    assert selflift["inputs"]["model"] == [model_id, 2]
    assert selflift["inputs"]["highres_model"] == [model_id, 3]


def test_multitrack_h3_rejects_incomplete_custom_sampling(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    with pytest.raises(ValueError, match="both sampler and sigmas"):
        module.EasyMultiTrackProject.execute(
            **_h3_project_inputs(sampler=[object()])
        )


def test_multitrack_h3_first_pass_preview_skips_second_model_loader(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            sampling_mode=_h3_sampling_mode(
                "dual",
                    **{"1st_pass_only": [True]},
                model_loader_2nd=[{}],
            )
        )
    )

    assert sum(
        node["class_type"] == "SamplerCustomAdvanced"
        for node in result.expand.values()
    ) == 1


def test_multitrack_h3_first_pass_preview_only_builds_first_selected_task(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    info = _h3_project_inputs()["tracks_info"][0]
    second = {
        "start_frame": 120,
        "end_frame": 240,
        "content": {
            "task_mode": "l2v",
            "continuity_mode": "context",
            "images": [{"media_index": 0}],
            "user_prompt": "continue",
        },
    }
    info["tracks"][0]["segments"].append(second)

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            tracks_info=[info],
                sampling_mode=_h3_sampling_mode("dual", **{"1st_pass_only": [True]}),
            sampling_plan=["light"],
        )
    )

    nodes = list(result.expand.values())
    assert sum(node["class_type"] == "easy multiTrackTaskOutput" for node in nodes) == 1
    assert sum(node["class_type"] == "SamplerCustomAdvanced" for node in nodes) == 1
    assert not any(node["class_type"] == "ImageResizeKJv2" for node in nodes)
    conditioning = next(
        node for node in nodes if node["class_type"] == "easy minimaxH3ToVideo"
    )
    assert (conditioning["inputs"]["width"], conditioning["inputs"]["height"]) == (
        1344,
        768,
    )
    artifact = next(
        node for node in nodes if node["class_type"] == "easy h3ProjectArtifact"
    )
    assert artifact["inputs"]["sampling_pass"] == "first"
    first_pass_sample_id = next(
        node_id
        for node_id, node in result.expand.items()
        if node["class_type"] == "SamplerCustomAdvanced"
    )
    assert artifact["inputs"]["context_latent"] == [first_pass_sample_id, 1]
    low_context = artifact["inputs"]["context_latent_low"]
    assert result.expand[low_context[0]]["class_type"] == "easy h3MotionContextLatentTrim"


def test_multitrack_h3_dual_resumes_saved_first_pass_checkpoint(
    monkeypatch, tmp_path
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    monkeypatch.setattr(
        module.folder_paths,
        "get_output_directory",
        lambda: str(tmp_path),
    )
    project_dir = tmp_path / "easy_media" / "projects" / "demo"
    project_dir.mkdir(parents=True)
    (project_dir / "context_latent_0_1.safetensors").write_bytes(b"checkpoint")
    (project_dir / "project.json").write_text(
        json.dumps({
            "segments": {
                "0": {
                    "active_generation": 1,
                    "generations": {
                        "1": {
                            "context_latent": "context_latent_0_1.safetensors",
                            "sampling_pass": "first",
                        }
                    },
                }
            }
        }),
        encoding="utf-8",
    )

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            project_name="demo",
            project_save=["override"],
            sampling_mode=_h3_sampling_mode("dual", upscale_by=[1.0]),
        )
    )
    nodes = list(result.expand.values())
    sampling_starts = [
        node
        for node in nodes
        if node["class_type"] == "easy h3SegmentSamplingStart"
    ]

    assert sum(
        node["class_type"] == "SamplerCustomAdvanced" for node in nodes
    ) == 1
    assert [node["inputs"]["sampling_pass"] for node in sampling_starts] == [
        "second"
    ]
    checkpoint_load = next(
        node
        for node in nodes
        if node["class_type"] == "easy h3ProjectContextLatentLoad"
    )
    assert checkpoint_load["inputs"] == {
        "project_name": "demo",
        "segment_index": 0,
        "resolution": "checkpoint",
    }
    artifact = next(
        node for node in nodes if node["class_type"] == "easy h3ProjectArtifact"
    )
    assert artifact["inputs"]["sampling_pass"] == "second"
    retained_manifest = json.loads(
        (project_dir / "project.json").read_text(encoding="utf-8")
    )
    assert "0" in retained_manifest["segments"]


@pytest.mark.parametrize(
    ("sampling_mode", "fps", "expected"),
    [
        ("single", 24, True),
        ("dual", 24, True),
        ("single", 30, False),
        ("selflift", 24, False),
    ],
)
def test_multitrack_h3_applies_masked_hold_to_supported_first_passes(
    monkeypatch, sampling_mode, fps, expected
):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(
        sampling_mode=_h3_sampling_mode(sampling_mode),
        upscale_by=[1],
    )
    info = inputs["tracks_info"][0]
    info["frame_rate"] = fps
    info["tracks"][0]["segments"].append({
        "start_frame": 120,
        "end_frame": 240,
        "content": {"task_mode": "default", "continuity_mode": "context", "user_prompt": "continue"},
    })

    expanded = module.EasyMultiTrackProject.execute(**inputs).expand
    motion_id, motion = next(
        (node_id, node) for node_id, node in expanded.items()
        if node["class_type"] == "easy MiniMaxH3MotionContextHard"
    )
    assert motion["inputs"].get("masked_hold", False) is expected
    assert motion["inputs"].get("geiru_drop", False) is expected
    if expected:
        assert any(
            node["class_type"] == "BasicGuider" and node["inputs"]["conditioning"] == [motion_id, 0]
            for node in expanded.values()
        )
        assert any(
            node["class_type"] == "easy h3SegmentSamplingStart"
            and node["inputs"]["latent_image"] == [motion_id, 2]
            for node in expanded.values()
        )
    if sampling_mode == "dual":
        hires = next(node for node in expanded.values() if node["class_type"] == "easy MiniMaxH3HiResContinuity")
        assert hires["inputs"]["video_anchor_only"] is True


@pytest.mark.parametrize("fps", [24, 30])
def test_multitrack_h3_context_checkpoints_the_full_sample(monkeypatch, fps):
    module = _load_minimax_node(monkeypatch)
    project_module = sys.modules[module.EasyMultiTrackProject.__module__]
    monkeypatch.setattr(project_module, "has_h3_context_latent", lambda *_args, **_kwargs: True)
    inputs = _h3_project_inputs(
        sampling_mode=_h3_sampling_mode("dual"), segment_start_number=[2],
        **{"1st_pass_only": [True]},
    )
    inputs["tracks_info"][0]["frame_rate"] = fps
    inputs["tracks_info"][0]["tracks"][0]["segments"].append({
        "start_frame": 120,
        "end_frame": 240,
        "content": {"task_mode": "default", "continuity_mode": "context"},
    })

    output = module.EasyMultiTrackProject.execute(**inputs)

    sample_id = next(
        node_id for node_id, node in output.expand.items()
        if node["class_type"] == "SamplerCustomAdvanced"
    )
    artifact = _graph_node(output, "easy h3ProjectArtifact")
    assert artifact["inputs"]["sampling_pass"] == "first"
    assert artifact["inputs"]["context_latent"] == [sample_id, 1]
    low_context = artifact["inputs"]["context_latent_low"]
    assert output.expand[low_context[0]]["class_type"] == "easy h3MotionContextLatentTrim"
    assert artifact["inputs"].get("geiru_drop", False) is (fps == 24)


@pytest.mark.parametrize("fps", [24, 30])
def test_multitrack_h3_resumes_context_checkpoint_at_second_pass(monkeypatch, fps):
    geiru_drop = fps == 24
    module = _load_minimax_node(monkeypatch)
    project_module = sys.modules[module.EasyMultiTrackProject.__module__]
    monkeypatch.setattr(project_module, "has_h3_context_latent", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        project_module, "has_h3_first_pass_checkpoint",
        lambda *_args, **kwargs: (
            kwargs["geiru_drop"] is geiru_drop
            and kwargs["geiru_context_frames"] == (22 if geiru_drop else 0)
            and kwargs["require_full_span"]
        ),
    )
    inputs = _h3_project_inputs(
        sampling_mode=_h3_sampling_mode("dual"), upscale_by=[1],
        project_save=["new"], segment_start_number=[2],
    )
    inputs["tracks_info"][0]["frame_rate"] = fps
    inputs["tracks_info"][0]["tracks"][0]["segments"].append({
        "start_frame": 120,
        "end_frame": 240,
        "content": {"task_mode": "default", "continuity_mode": "context", "user_prompt": "continue"},
    })

    output = module.EasyMultiTrackProject.execute(**inputs)
    motion = _graph_node(output, "easy MiniMaxH3MotionContextHard")
    assert "masked_hold" not in motion["inputs"]
    assert motion["inputs"]["context_length"] == "22"
    checkpoint = next(node for name, node in output.expand.items() if "resume_first_pass_1" in name)
    assert checkpoint["inputs"]["resolution"] == "checkpoint"
    assert [
        node["inputs"]["sampling_pass"] for node in output.expand.values()
        if node["class_type"] == "easy h3SegmentSamplingStart"
    ] == ["second"]


@pytest.mark.parametrize("mode", ["single", "dual"])
def test_multitrack_h3_geiru_keeps_the_same_sample_length_and_trims(monkeypatch, mode):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode(mode), upscale_by=[1])
    inputs["tracks_info"][0]["tracks"][0]["segments"].append({
        "start_frame": 120,
        "end_frame": 240,
        "content": {"task_mode": "default", "continuity_mode": "context"},
    })
    output = module.EasyMultiTrackProject.execute(**inputs)

    def graph_node(suffix):
        return next((key, node) for key, node in output.expand.items() if key.endswith(suffix))

    assert all(not node_id.endswith("context_length_0") for node_id in output.expand)
    _, shot_tail = graph_node("trim_hires_context_latent_0")
    assert "geiru_source" not in shot_tail["inputs"]
    length_id, length_node = graph_node("context_length_1")
    assert length_node["class_type"] == "easy h3ContextSampleSpan"
    assert length_node["inputs"]["requested_overlap"] == 22
    _, cache = graph_node("conditioning_cache_1")
    assert cache["inputs"]["generation_frames"] == [length_id, 0]
    _, delivery = graph_node("motion_context_trim_1")
    assert delivery["inputs"]["output_frames"] == length_node["inputs"]["valid_frames"]
    latent_trim_id, latent_trim = graph_node("trim_hires_context_latent_1")
    assert "geiru_source" in latent_trim["inputs"]
    _, artifact = graph_node("artifact_1")
    assert artifact["inputs"]["geiru_drop"] is True
    assert artifact["inputs"]["geiru_context_frames"] == [length_id, 1]
    assert artifact["inputs"]["context_latent"] == [latent_trim_id, 0]

    motion = _graph_node(output, "easy MiniMaxH3MotionContextHard")
    assert motion["inputs"]["masked_hold"] is True
    assert motion["inputs"]["geiru_drop"] is True
    assert motion["inputs"]["context_length"] == "22"
    if mode == "dual":
        _, low_tail = graph_node("trim_low_context_latent_1")
        assert low_tail["inputs"]["geiru_source"] == latent_trim["inputs"]["geiru_source"]
        hires = _graph_node(output, "easy MiniMaxH3HiResContinuity")
        assert hires["inputs"]["context_length"] == "22"
    join = output.expand[latent_trim["inputs"]["geiru_join_frame"][0]]
    _, delivery = graph_node("motion_context_trim_1")
    assert join["inputs"]["values.b"] == delivery["inputs"]["trim_frames"]

    inputs["tracks_info"][0]["frame_rate"] = 30
    regular_output = module.EasyMultiTrackProject.execute(**inputs)
    regular_length = next(
        node for node_id, node in regular_output.expand.items()
        if node_id.endswith("context_length_1")
    )
    assert regular_length["inputs"]["requested_overlap"] == 22
    regular_motion = _graph_node(regular_output, "easy MiniMaxH3MotionContextHard")
    assert regular_motion["inputs"]["context_length"] == "22"
    assert "geiru_drop" not in regular_motion["inputs"]


@pytest.mark.parametrize("task_mode, image_count", [("l2v", 1), ("default", 2)])
def test_multitrack_h3_geiru_keeps_explicit_last_frame_targets(monkeypatch, task_mode, image_count):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs()
    inputs["tracks_info"][0]["tracks"][0]["segments"].append({
        "start_frame": 120,
        "end_frame": 240,
        "content": {
            "task_mode": task_mode,
            "continuity_mode": "context",
            "images": [{"media_index": index} for index in range(image_count)],
        },
    })

    output = module.EasyMultiTrackProject.execute(**inputs)

    motion = _graph_node(output, "easy MiniMaxH3MotionContextHard")
    assert motion["inputs"]["geiru_drop"] is True
    assert motion["inputs"]["context_length"] == "22"
    length = next(node for name, node in output.expand.items() if name.endswith("context_length_1"))
    assert length["inputs"]["requested_overlap"] == 22


def test_multitrack_h3_context_chain_uses_previous_segment_latent(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    module.comfy_nodes.NODE_CLASS_MAPPINGS["MiniMaxH3MotionContextTrim"] = (
        _MiniMaxMotionContextTrim
    )
    info = _h3_project_inputs()["tracks_info"][0]
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "l2v",
                "continuity_mode": "context",
                "images": [{"media_index": 0}],
                "user_prompt": "continue",
            },
        }
    )
    info["tracks"].append(
        {
            "id": "locked-audio-track",
            "type": "audio",
            "audio_locked": True,
            "segments": [
                {
                    "id": "locked-audio",
                    "start_frame": 0,
                    "end_frame": 240,
                    "content": {"media_type": "audio"},
                }
            ],
        }
    )

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(tracks_info=[info])
    )

    nodes = list(result.expand.values())
    motion_id, motion = next(
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy MiniMaxH3MotionContextHard"
    )
    first_context_trim_id = motion["inputs"]["context_latent"][0]
    first_context_trim = result.expand[first_context_trim_id]
    assert first_context_trim["class_type"] == "easy h3MotionContextLatentTrim"
    assert first_context_trim["inputs"]["context_length"] == "22"
    first_context_source = result.expand[first_context_trim["inputs"]["latent"][0]]
    assert first_context_source["class_type"] == "LTXVConcatAVLatent"
    assert motion["inputs"]["context_latent"] == [first_context_trim_id, 0]
    assert "audio_context_length" not in motion["inputs"]
    assert "masked_hold" not in motion["inputs"]
    assert motion["inputs"]["context_length"] == "22"
    audio_locks = [
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy minimaxH3AudioLock"
    ]
    span_id, span = next(
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3ContextSampleSpan"
    )
    assert [node["inputs"]["prepend_frames"] for _, node in audio_locks] == [0, [span_id, 1]]
    assert motion["inputs"]["latent"] == [audio_locks[1][0], 0]
    assert span["inputs"]["requested_overlap"] == 22
    assert span["inputs"]["valid_frames"] == 120
    assert any(node["class_type"] == "easy minimaxH3ToVideo" and node["inputs"]["length"] == [span_id, 0] for node in nodes)
    trim = next(
        node
        for node in nodes
        if node["class_type"] == "easy h3ContextMediaTrim"
        and node["inputs"]["trim_frames"] == [motion_id, 1]
    )
    assert trim["inputs"]["trim_frames"] == [motion_id, 1]
    assert trim["inputs"]["output_frames"] == 120
    assert trim["inputs"]["pad_audio"] is False
    assert "fit_video_duration" not in trim["inputs"]
    trim_id = next(
        node_id for node_id, node in result.expand.items() if node is trim
    )
    context_align = next(
        node
        for node in nodes
        if node["class_type"] == "easy h3LockedAudioDurationAlign"
        and node["inputs"]["audio"] == [trim_id, 1]
    )
    assert context_align["inputs"]["images"] == [trim_id, 0]
    context_video = next(
        node for node in nodes
        if node["class_type"] == "easy saveVideo"
        and node["inputs"]["input_mode.images"] == [trim_id, 0]
    )
    # The task audio already excludes the context prefix; do not trim it again.
    context_selector = result.expand[
        context_video["inputs"]["input_mode.audio"][0]
    ]
    assert context_selector["class_type"] == "easy h3LockedAudioSelect"
    assert context_selector["inputs"]["locked_audio"] == {
        "prepared_locked_audio": True,
    }
    artifacts = [
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3ProjectArtifact"
    ]
    assert len(artifacts) == 2
    assert artifacts[1][1]["inputs"]["previous"] == [artifacts[0][0], 0]


def test_multitrack_h3_context_uses_direct_latent_anchor(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    info = _h3_project_inputs()["tracks_info"][0]
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "default",
                "continuity_mode": "context",
                "images": [],
                "user_prompt": "test direct anchor",
            },
        }
    )

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(tracks_info=[info])
    )

    motion = next(
        node
        for node in result.expand.values()
        if node["class_type"] == "easy MiniMaxH3MotionContextHard"
    )
    context_id, context_output = motion["inputs"]["context_latent"]
    assert context_output == 0
    context_trim = result.expand[context_id]
    assert context_trim["class_type"] == "easy h3MotionContextLatentTrim"
    assert set(context_trim["inputs"]) == {
        "latent",
        "context_length",
        "direct_extract",
        "valid_end_frames",
    }
    first_artifact = next(
        node
        for node_id, node in result.expand.items()
        if "artifact_0" in node_id and node["class_type"] == "easy h3ProjectArtifact"
    )
    assert first_artifact["inputs"]["context_latent"] == [context_id, 0]
    assert "anchor_latent" not in first_artifact["inputs"]
    assert not any(
        node["class_type"] in {
            "easy h3VideoAnchorEncode",
            "easy MiniMaxH3MotionContextAnchor",
        }
        for node in result.expand.values()
    )


def test_multitrack_h3_partial_shot_run_uses_the_full_chain_alignment(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    info = _h3_project_inputs()["tracks_info"][0]
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "default",
                "continuity_mode": "context",
                "images": [],
                "user_prompt": "generate later",
            },
        }
    )

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            tracks_info=[info],
            segment_start_number=[1],
            segment_count=[1],
        )
    )

    context_id, context_trim = next(
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3MotionContextLatentTrim"
    )
    artifact = next(
        node
        for node in result.expand.values()
        if node["class_type"] == "easy h3ProjectArtifact"
    )
    assert artifact["inputs"]["context_latent"] == [context_id, 0]
    assert context_trim["inputs"]["direct_extract"] is True
    assert context_trim["inputs"]["valid_end_frames"] == 124
    assert json.loads(artifact["inputs"]["joint_metadata"])["context_timeline_range"] == [0, 124]
    assert "anchor_latent" not in artifact["inputs"]


def test_multitrack_h3_first_context_task_does_not_add_an_empty_prefix(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs()
    info = inputs["tracks_info"][0]
    info["tracks"][0]["segments"][0]["content"]["continuity_mode"] = "context"
    info["tracks"].append(
        {
            "type": "audio",
            "audio_locked": True,
            "segments": [
                {
                    "start_frame": 0,
                    "end_frame": 120,
                    "content": {"media_type": "audio"},
                }
            ],
        }
    )

    result = module.EasyMultiTrackProject.execute(**inputs)
    nodes = list(result.expand.values())
    conditioning = next(
        node for node in nodes if node["class_type"] == "easy minimaxH3ToVideo"
    )
    audio_lock = next(
        node for node in nodes if node["class_type"] == "easy minimaxH3AudioLock"
    )

    assert conditioning["inputs"]["length"] == 124
    assert audio_lock["inputs"]["prepend_frames"] == 0
    delivery_trim = next(
        node for node in nodes
        if node["class_type"] == "easy h3ContextMediaTrim"
        and not node["inputs"].get("phase_align_video_encode")
    )
    assert delivery_trim["inputs"]["output_frames"] == 120
    assert "fit_video_duration" not in delivery_trim["inputs"]
    assert not any(
        node["class_type"] in {
            "ComfyMathExpression",
            "easy MiniMaxH3MotionContextHard",
        }
        for node in nodes
    )


@pytest.mark.parametrize("continuity_mode", ["context", "context_test"])
def test_multitrack_h3_dual_context_uses_separate_low_and_hires_latents(
    monkeypatch, continuity_mode,
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    module.comfy_nodes.NODE_CLASS_MAPPINGS.update(
        {
            "ImageResizeKJv2": _ImageResizeKJWithNvidia,
            "MiniMaxH3MotionContextTrim": _MiniMaxMotionContextTrim,
        }
    )
    info = _h3_project_inputs()["tracks_info"][0]
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "l2v",
                "continuity_mode": continuity_mode,
                "images": [{"media_index": 0}],
                "user_prompt": "continue",
            },
        }
    )
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 240,
            "end_frame": 360,
            "content": {
                "task_mode": "default",
                "continuity_mode": "shot",
                "images": [],
                "user_prompt": "cut to another shot",
            },
        }
    )

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            tracks_info=[info],
            sampling_mode=["dual"],
            sampling_plan=["light"],
        )
    )

    samples = [
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "SamplerCustomAdvanced"
    ]
    motion = next(
        node
        for node in result.expand.values()
        if node["class_type"] == "easy MiniMaxH3MotionContextHard"
    )
    checkpoint_id = next(
        node_id
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3FirstPassCheckpoint"
        and node["inputs"]["latent"] == [samples[0][0], 1]
    )
    low_trim_id, low_trim = next(
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3MotionContextLatentTrim"
        and node["inputs"]["latent"] == [checkpoint_id, 0]
    )
    assert motion["inputs"]["context_latent"] == [low_trim_id, 0]
    assert low_trim["inputs"]["context_length"] == "22"
    hires = next(
        node
        for node in result.expand.values()
        if node["class_type"] == "easy MiniMaxH3HiResContinuity"
    )
    high_trim_id, high_trim = next(
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3MotionContextLatentTrim"
        and node["inputs"]["latent"] == [samples[1][0], 1]
    )
    assert hires["inputs"]["previous_hires_latent"] == [high_trim_id, 0]
    assert high_trim["inputs"]["context_length"] == "22"
    motion_id = next(
        node_id
        for node_id, node in result.expand.items()
        if node is motion
    )
    low_context_conditioning_id = motion["inputs"]["conditioning"][0]
    low_context_conditioning = result.expand[low_context_conditioning_id]
    encoded_low_conditioning = result.expand[
        low_context_conditioning["inputs"]["conditioning"][0]
    ]
    hires_context_conditioning_id = next(
        node_id
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy minimaxH3ToVideo"
        and node["inputs"]["prompt"]
        == encoded_low_conditioning["inputs"]["prompt"]
        and node["inputs"]["width"] == 1888
        and node["inputs"]["height"] == 1088
    )
    context_guiders = [
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "BasicGuider"
        and tuple(node["inputs"]["conditioning"]) in {
            (motion_id, 0),
            (hires_context_conditioning_id, 0),
        }
    ]
    assert len(context_guiders) == 2
    first_context_guider = next(
        (node_id, node)
        for node_id, node in context_guiders
        if node["inputs"]["conditioning"] == [motion_id, 0]
    )
    second_context_guider = next(
        (node_id, node)
        for node_id, node in context_guiders
        if node["inputs"]["conditioning"] == [hires_context_conditioning_id, 0]
    )
    second_sampling_start = [
        node
        for node in result.expand.values()
        if node["class_type"] == "easy h3SegmentSamplingStart"
        and node["inputs"]["sampling_pass"] == "second"
        and node["inputs"]["segment_index"] == 1
    ][0]
    first_second_pass_start = [
        node
        for node in result.expand.values()
        if node["class_type"] == "easy h3SegmentSamplingStart"
        and node["inputs"]["sampling_pass"] == "second"
        and node["inputs"]["segment_index"] == 0
    ][0]
    final_second_pass_start = [
        node
        for node in result.expand.values()
        if node["class_type"] == "easy h3SegmentSamplingStart"
        and node["inputs"]["sampling_pass"] == "second"
        and node["inputs"]["segment_index"] == 2
    ][0]
    normal_sigma_node = result.expand[first_second_pass_start["inputs"]["sigmas"][0]]
    context_sigma_node = result.expand[second_sampling_start["inputs"]["sigmas"][0]]
    assert normal_sigma_node["class_type"] == "ManualSigmas"
    assert normal_sigma_node["inputs"]["sigmas"].startswith("0.6316, 0.4877")
    assert context_sigma_node["class_type"] == "ManualSigmas"
    assert context_sigma_node["inputs"]["sigmas"] == (
        "0.50, 0.30, 0.14, 0.06, 0.0"
    )
    assert final_second_pass_start["inputs"]["sigmas"] == (
        first_second_pass_start["inputs"]["sigmas"]
    )
    assert first_context_guider[1]["inputs"]["conditioning"] == [motion_id, 0]
    assert second_sampling_start["inputs"]["guider"] == [
        second_context_guider[0],
        0,
    ]
    second_segment_artifact = [
        node
        for node in result.expand.values()
        if node["class_type"] == "easy h3ProjectArtifact"
    ][1]
    hires_context_link = second_segment_artifact["inputs"]["context_latent"]
    low_context_link = second_segment_artifact["inputs"]["context_latent_low"]
    hires_trim = result.expand[hires_context_link[0]]
    assert hires_trim["class_type"] == "easy h3MotionContextLatentTrim"
    assert result.expand[hires_trim["inputs"]["latent"][0]]["class_type"] == (
        "LTXVConcatAVLatent"
    )
    low_context_trim = result.expand[low_context_link[0]]
    assert low_context_trim["class_type"] == "easy h3MotionContextLatentTrim"
    assert "anchor_images" not in low_context_trim["inputs"]
    assert hires_context_link != low_context_link
    context_concat_links = [
        hires_trim["inputs"]["latent"],
        low_context_trim["inputs"]["latent"],
    ]
    for concat_link in context_concat_links:
        concat = result.expand[concat_link[0]]
        video_encode = result.expand[concat["inputs"]["video_latent"][0]]
        video_trim = result.expand[video_encode["inputs"]["pixels"][0]]
        audio_encode = result.expand[concat["inputs"]["audio_latent"][0]]
        assert video_encode["class_type"] == "VAEEncode"
        assert video_trim["class_type"] == "easy h3ContextMediaTrim"
        assert video_trim["inputs"]["output_frames"] == 22
        assert video_trim["inputs"]["phase_align_video_encode"] is True
        assert audio_encode["class_type"] == "VAEEncodeAudio"
        assert audio_encode["inputs"]["audio"] == [
            video_encode["inputs"]["pixels"][0],
            1,
        ]


@pytest.mark.parametrize("continuity_mode", ["context_drift", "context_swap"])
def test_multitrack_h3_context_swap_uses_drift_control_only_in_first_pass(
    monkeypatch, continuity_mode,
):
    module = _load_minimax_node(monkeypatch)
    module.comfy_nodes.NODE_CLASS_MAPPINGS.update(
        {
            "ImageResizeKJv2": _ImageResizeKJWithNvidia,
            "MiniMaxH3MotionContextTrim": _MiniMaxMotionContextTrim,
        }
    )
    info = _h3_project_inputs()["tracks_info"][0]
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "ref",
                "continuity_mode": continuity_mode,
                "images": [{"media_index": 0}],
                "user_prompt": "replace the character and preserve motion",
            },
        }
    )

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            tracks_info=[info],
            sampling_mode=["dual"],
            sampling_plan=["light"],
        )
    )

    noise_nodes = [
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy MiniMaxH3ContextSwap"
    ]
    assert len(noise_nodes) == 1
    first_noise_id, first_noise = noise_nodes[0]
    assert "first_pass_context_swap_noise" in first_noise_id
    hires = _graph_node(result, "easy MiniMaxH3HiResContinuity")
    assert first_noise["inputs"]["context_length"] == "22"
    assert not any(
        node["class_type"] == "easy MiniMaxH3MotionContextHard"
        for node in result.expand.values()
    )
    artifacts = [
        node
        for node in result.expand.values()
        if node["class_type"] == "easy h3ProjectArtifact"
    ]
    for artifact in artifacts:
        for field in ("context_latent", "context_latent_low"):
            trim = result.expand[artifact["inputs"][field][0]]
            assert trim["inputs"]["direct_extract"] is True
            assert "geiru_source" not in trim["inputs"]
    assert all(
        "first_pass_reencode_" in node_id
        for node_id, node in result.expand.items() if node["class_type"] == "VAEEncode"
    )
    low_context_id = first_noise["inputs"]["context_latent"][0]
    low_context = result.expand[low_context_id]
    assert low_context["class_type"] == "easy h3MotionContextLatentTrim"
    assert artifacts[0]["inputs"]["context_latent_low"] == [low_context_id, 0]
    checkpoint = result.expand[low_context["inputs"]["latent"][0]]
    assert checkpoint["class_type"] == "easy h3FirstPassCheckpoint"
    assert result.expand[checkpoint["inputs"]["latent"][0]]["class_type"] == "SamplerCustomAdvanced"
    assert hires["inputs"]["previous_hires_latent"] == artifacts[0]["inputs"][
        "context_latent"
    ]
    assert artifacts[1]["inputs"]["continuity_mode"] == continuity_mode
    assert all(
        artifact["inputs"]["context_latent"] != [first_noise_id, 0]
        for artifact in artifacts
    )


def test_multitrack_h3_connected_second_pass_sampling_overrides_context_preset(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    info = _h3_project_inputs()["tracks_info"][0]
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "l2v",
                "continuity_mode": "context",
                "images": [{"media_index": 0}],
                "user_prompt": "continue",
            },
        }
    )
    second_pass_sampler = object()
    second_pass_sigmas = torch.tensor([0.4, 0.2, 0.0])

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            tracks_info=[info],
            sampling_plan=["medium"],
            sampling_mode=_h3_sampling_mode(
                "dual",
                sampler_2nd=[second_pass_sampler],
                sigmas_2nd=[second_pass_sigmas],
                upscale_by=[1.0],
            ),
        )
    )

    second_pass_starts = [
        node
        for node in result.expand.values()
        if node["class_type"] == "easy h3SegmentSamplingStart"
        and node["inputs"]["sampling_pass"] == "second"
    ]
    assert len(second_pass_starts) == 2
    assert all(
        node["inputs"]["sampler"] is second_pass_sampler
        and node["inputs"]["sigmas"] is second_pass_sigmas
        for node in second_pass_starts
    )
    assert not any(
        node["class_type"] == "ManualSigmas"
        and node["inputs"]["sigmas"] == "0.50, 0.30, 0.14, 0.06, 0.0"
        for node in result.expand.values()
    )


def test_multitrack_h3_consecutive_context_uses_previous_trimmed_latent(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    info = _h3_project_inputs()["tracks_info"][0]
    task_track = info["tracks"][0]
    task_track["segments"].extend(
        [
            {
                "start_frame": 120,
                "end_frame": 240,
                "content": {
                    "task_mode": "l2v",
                    "continuity_mode": "context",
                    "images": [],
                    "user_prompt": "continue once",
                },
            },
            {
                "start_frame": 240,
                "end_frame": 360,
                "content": {
                    "task_mode": "l2v",
                    "continuity_mode": "context",
                    "images": [],
                    "user_prompt": "continue twice",
                },
            },
        ]
    )
    info["tracks"].append(
        {
            "type": "audio",
            "audio_locked": True,
            "segments": [
                {
                    "start_frame": 0,
                    "end_frame": 360,
                    "content": {"media_type": "audio"},
                }
            ],
        }
    )

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(tracks_info=[info])
    )
    motions = [
        node
        for node in result.expand.values()
        if node["class_type"] == "easy MiniMaxH3MotionContextHard"
    ]
    artifacts = [
        node
        for node in result.expand.values()
        if node["class_type"] == "easy h3ProjectArtifact"
    ]
    assert len(motions) == 2
    assert len(artifacts) == 3
    first_context_link = artifacts[0]["inputs"]["context_latent"]
    first_context_trim = result.expand[first_context_link[0]]
    assert first_context_trim["class_type"] == (
        "easy h3MotionContextLatentTrim"
    )
    first_context_source = result.expand[first_context_trim["inputs"]["latent"][0]]
    assert first_context_source["class_type"] == "LTXVConcatAVLatent"
    assert motions[0]["inputs"]["context_latent"] == first_context_link
    second_context_link = artifacts[1]["inputs"]["context_latent"]
    assert result.expand[second_context_link[0]]["class_type"] == (
        "easy h3MotionContextLatentTrim"
    )
    assert motions[1]["inputs"]["context_latent"] == second_context_link
    second_context_trim = result.expand[second_context_link[0]]
    second_context_source = result.expand[second_context_trim["inputs"]["latent"][0]]
    assert second_context_source["class_type"] == "LTXVConcatAVLatent"
    assert [
        node["inputs"]["prepend_frames"]
        for node in result.expand.values()
        if node["class_type"] == "easy minimaxH3AudioLock"
    ] == [0, *[
        [node_id, 1]
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3ContextSampleSpan"
    ]]


def test_multitrack_h3_loop_start_loads_previous_project_context(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    project_module = sys.modules["easy_media.nodes.project"]
    monkeypatch.setattr(
        project_module, "has_h3_context_latent", lambda *args, **kwargs: True
    )
    module.comfy_nodes.NODE_CLASS_MAPPINGS.update(
        {
            "MiniMaxH3MotionContextTrim": _MiniMaxMotionContextTrim,
        }
    )
    info = _h3_project_inputs()["tracks_info"][0]
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "l2v",
                "continuity_mode": "context",
                "images": [{"media_index": 0}],
                "user_prompt": "continue",
            },
        }
    )

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            tracks_info=[info],
            segment_start_number=[2],
            segment_count=[1],
        )
    )

    nodes = list(result.expand.values())
    load = next(
        node
        for node in nodes
        if node["class_type"] == "easy h3ProjectContextLatentLoad"
    )
    assert load["inputs"]["segment_index"] == 0
    assert load["inputs"]["resolution"] == "high"
    assert any(
        node["class_type"] == "easy MiniMaxH3MotionContextHard" for node in nodes
    )


def test_multitrack_h3_context_loop_start_loads_single_saved_context(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    project_module = sys.modules["easy_media.nodes.project"]
    monkeypatch.setattr(
        project_module, "has_h3_context_latent", lambda *args, **kwargs: True
    )
    info = _h3_project_inputs()["tracks_info"][0]
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "default",
                "continuity_mode": "context",
                "images": [],
                "user_prompt": "resume direct anchor",
            },
        }
    )

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            tracks_info=[info],
            segment_start_number=[2],
            segment_count=[1],
        )
    )

    loads = {
        node["inputs"]["resolution"]: (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3ProjectContextLatentLoad"
    }
    assert set(loads) == {"high"}
    motion = next(
        node
        for node in result.expand.values()
        if node["class_type"] == "easy MiniMaxH3MotionContextHard"
    )
    assert motion["inputs"]["context_latent"] == [loads["high"][0], 0]


def test_multitrack_h3_context_swap_loop_start_uses_saved_high_context(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    project_module = sys.modules["easy_media.nodes.project"]
    monkeypatch.setattr(
        project_module, "has_h3_context_latent", lambda *args, **kwargs: True
    )
    info = _h3_project_inputs()["tracks_info"][0]
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "default",
                "continuity_mode": "context_swap",
                "images": [],
                "user_prompt": "resume swap",
            },
        }
    )

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            tracks_info=[info],
            segment_start_number=[2],
            segment_count=[1],
        )
    )

    loads = [
        (node_id, node)
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3ProjectContextLatentLoad"
    ]
    assert len(loads) == 1
    assert loads[0][1]["inputs"]["resolution"] == "high"
    swap = next(
        node
        for node in result.expand.values()
        if node["class_type"] == "easy MiniMaxH3ContextSwap"
    )
    assert swap["inputs"]["context_latent"] == [loads[0][0], 0]


def test_multitrack_h3_context_start_rejects_missing_previous_latent(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    project_module = sys.modules["easy_media.nodes.project"]
    monkeypatch.setattr(
        project_module, "has_h3_context_latent", lambda *args, **kwargs: False
    )
    info = _h3_project_inputs()["tracks_info"][0]
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "l2v",
                "continuity_mode": "context",
                "images": [{"media_index": 0}],
            },
        }
    )

    with pytest.raises(ValueError, match="segment 1 has no active context latent"):
        module.EasyMultiTrackProject.execute(
            **_h3_project_inputs(
                tracks_info=[info],
                segment_start_number=[2],
                segment_count=[1],
            )
        )


def test_multitrack_h3_selflift_context_start_requires_exact_low_latent(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    project_module = sys.modules["easy_media.nodes.project"]
    checked_resolutions = []

    def has_context(*args, **kwargs):
        checked_resolutions.append(
            (kwargs.get("resolution"), kwargs.get("allow_low_fallback", True))
        )
        return kwargs.get("resolution") == "high"

    monkeypatch.setattr(project_module, "has_h3_context_latent", has_context)
    info = _h3_project_inputs()["tracks_info"][0]
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "l2v",
                "continuity_mode": "context_swap",
                "images": [{"media_index": 0}],
            },
        }
    )

    with pytest.raises(ValueError, match="no active low-resolution context latent"):
        module.EasyMultiTrackProject.execute(
            **_h3_project_inputs(
                tracks_info=[info],
                sampling_mode=_h3_sampling_mode("selflift"),
                segment_start_number=[2],
                segment_count=[1],
            )
        )

    # Resume checks both high-resolution availability and its aligned range.
    assert checked_resolutions == [("high", True), ("high", True), ("low", False)]


def test_multitrack_h3_selflift_resumes_after_saved_passthrough(
    monkeypatch, tmp_path,
):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    project_dir = tmp_path / "easy_media" / "projects" / "demo"
    project_dir.mkdir(parents=True)
    (project_dir / "context_latent_0_1.safetensors").write_bytes(b"saved context")
    (project_dir / "project.json").write_text(json.dumps({
        "segments": {
            "0": {
                "active_generation": 1,
                "task_mode": "default",
                "generations": {
                    "1": {
                        "task_mode": "passthrough",
                        "context_latent": "context_latent_0_1.safetensors",
                    },
                },
            },
        },
    }))
    info = _h3_project_inputs()["tracks_info"][0]
    info["tracks"][0]["segments"][0]["content"]["task_mode"] = "passthrough"
    info["tracks"][0]["segments"].append({
        "start_frame": 120,
        "end_frame": 240,
        "content": {
            "task_mode": "default",
            "continuity_mode": "context",
            "images": [],
        },
    })

    result = module.EasyMultiTrackProject.execute(**_h3_project_inputs(
        project_name=["demo"],
        tracks_info=[info],
        sampling_mode=_h3_sampling_mode("selflift"),
        segment_start_number=[2],
        segment_count=[1],
    ))

    loads = [node for node in result.expand.values()
             if node["class_type"] == "easy h3ProjectContextLatentLoad"]
    assert {node["inputs"]["resolution"] for node in loads} == {"high", "low"}
    assert any(node["class_type"] == "easy minimaxH3SelfLiftSampler"
               for node in result.expand.values())


def test_multitrack_h3_selflift_context_swap_start_uses_both_saved_resolutions(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    project_module = sys.modules["easy_media.nodes.project"]
    monkeypatch.setattr(
        project_module, "has_h3_context_latent", lambda *args, **kwargs: True
    )
    info = _h3_project_inputs()["tracks_info"][0]
    info["tracks"][0]["segments"].append(
        {
            "start_frame": 120,
            "end_frame": 240,
            "content": {
                "task_mode": "default",
                "continuity_mode": "context_swap",
                "images": [],
            },
        }
    )

    result = module.EasyMultiTrackProject.execute(
        **_h3_project_inputs(
            tracks_info=[info],
            sampling_mode=_h3_sampling_mode("selflift"),
            segment_start_number=[2],
            segment_count=[1],
        )
    )
    loads = {
        node["inputs"]["resolution"]: node_id
        for node_id, node in result.expand.items()
        if node["class_type"] == "easy h3ProjectContextLatentLoad"
    }
    assert set(loads) == {"high", "low"}
    swap = _graph_node(result, "easy MiniMaxH3ContextSwap")
    selflift = _graph_node(result, "easy minimaxH3SelfLiftSampler")
    assert swap["inputs"]["context_latent"] == [loads["high"], 0]
    assert selflift["inputs"]["low_context_latent"] == [loads["low"], 0]


def test_multitrack_h3_project_uses_prompt_graph_as_last_turbo_fallback(
    monkeypatch, capsys
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    prompt = {
        "3": {
            "class_type": "easy multitrackProject",
            "inputs": {"model_loader": ["2", 0]},
        },
        "2": {
            "class_type": "easy modelLoaderPack",
            "inputs": {"model": ["1", 0]},
        },
        "1": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"lora_name": "minimax_h3_turbo_4step.safetensors"},
        },
    }
    graph_result = types.SimpleNamespace(
        is_turbo=True,
        as_dict=lambda: {
            "status": "turbo",
            "is_turbo": True,
            "source": "graph_prompt",
            "evidence": "node 1",
            "patch_count": 0,
        },
    )
    graph_calls = []
    monkeypatch.setattr(
        module._project_module,
        "detect_turbo_lora_from_prompt",
        lambda received_prompt, node_id: graph_calls.append(
            (received_prompt, node_id)
        )
        or graph_result,
    )
    module.EasyMultiTrackProject.hidden = types.SimpleNamespace(
        prompt=prompt,
        unique_id="3",
    )

    module.EasyMultiTrackProject.execute(**_h3_project_inputs())

    assert graph_calls == [(prompt, "3")]
    assert graph_calls == [(prompt, "3")]


def test_multitrack_h3_project_skips_prompt_graph_after_model_turbo_match(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    model_result = types.SimpleNamespace(
        is_turbo=True,
        as_dict=lambda: {
            "status": "turbo",
            "is_turbo": True,
            "source": "model_patches",
            "evidence": "patch match",
            "patch_count": 1,
        },
    )
    monkeypatch.setattr(
        module._project_module,
        "detect_turbo_model",
        lambda model: model_result,
    )

    def fail_graph_fallback(prompt, node_id):
        raise AssertionError("graph fallback must not run after a model match")

    monkeypatch.setattr(
        module._project_module, "detect_turbo_lora_from_prompt", fail_graph_fallback
    )

    module.EasyMultiTrackProject.execute(**_h3_project_inputs())


def test_multitrack_h3_project_requires_a_model_loader_dictionary(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    with pytest.raises(TypeError, match="FAST_MODEL_LOADER dictionary"):
        module.EasyMultiTrackProject.execute(
            model_loader=[],
            tracks_info=[{}],
        )


def test_multitrack_h3_project_requires_core_model_components(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    with pytest.raises(ValueError, match="clip, vae"):
        module.EasyMultiTrackProject.execute(
            model_loader=[{"model": object()}],
            tracks_info=[{}],
        )


def test_multitrack_project_rejects_non_minimax_h3_model(monkeypatch):
    module = _load_minimax_node(monkeypatch)

    with pytest.raises(ValueError, match="supports only MiniMaxH3"):
        module.EasyMultiTrackProject.execute(
            **_h3_project_inputs(model_loader=[{
                "model": object(),
                "clip": object(),
                "vae": object(),
                "audio_vae": object(),
            }])
        )


def test_h3_project_artifact_writes_manifest_and_rotates_ten_generations(
    monkeypatch, tmp_path
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    monkeypatch.setattr(
        module.folder_paths,
        "get_output_directory",
        lambda: str(tmp_path),
    )
    info = _h3_project_inputs()["tracks_info"][0]
    project_dir = tmp_path / "easy_media" / "projects" / "demo"
    project_dir.mkdir(parents=True)

    for run in range(12):
        staged = project_dir / f".staged_{run}.mp4"
        staged.write_bytes(f"video-{run}".encode())
        high_context = _h3_context_latent(run, video_steps=12)
        high_context["anchor_samples"] = _h3_video_anchor_latent(run)["samples"]
        low_context = _h3_context_latent(-run, video_steps=12)
        low_context["anchor_samples"] = _h3_video_anchor_latent(-run)["samples"]
        output = module.EasyH3ProjectArtifact.execute(
            project_name="demo",
            project_save="new",
            segment_index=0,
            context_latent=high_context,
            context_latent_low=low_context,
            video_path=f"output/{staged.relative_to(tmp_path)}",
            tracks_info=info,
            seed=0xFFFFFFFFFFFFFFFF,
        )
        assert output.values == ("demo",)

    assert len(list(project_dir.glob("video_0_*.mp4"))) == 10
    assert not list(project_dir.glob("latent_0_*"))
    assert len(list(project_dir.glob("context_latent_0_*.safetensors"))) == 10
    assert len(list(project_dir.glob("context_latent_low_0_*.safetensors"))) == 10
    assert not list(project_dir.glob("anchor_latent_0_*.safetensors"))
    assert not list(project_dir.glob("anchor_latent_low_0_*.safetensors"))
    manifest = json.loads((project_dir / "project.json").read_text())
    assert manifest["version"] == 2
    assert manifest["project_name"] == "demo"
    assert (manifest["width"], manifest["height"], manifest["fps"]) == (
        1344,
        768,
        24.0,
    )
    assert "tracks_info" not in manifest
    assert manifest["task_segments"] == [
        {
            "index": 0,
            "continuity_mode": "shot",
            "task_mode": "default",
            "audio_locked": False,
        },
    ]
    assert manifest["segments"]["0"]["task_mode"] == "default"
    assert len(manifest["segments"]["0"]["generations"]) == 10
    loaded = module.EasyH3ProjectContextLatentLoad.execute("demo", 0)
    loaded_streams = loaded.values[0]["samples"].unbind()
    assert len(loaded_streams) == 2
    assert all(isinstance(stream, torch.Tensor) for stream in loaded_streams)
    assert loaded_streams[0].shape[2] == 7
    assert loaded_streams[1].shape[-1] == 37
    assert loaded.values[0]["anchor_samples"].shape == (1, 24, 2, 2, 2)
    loaded_low = module.EasyH3ProjectContextLatentLoad.execute(
        "demo", 0, resolution="low"
    )
    loaded_low_streams = loaded_low.values[0]["samples"].unbind()
    assert loaded_low_streams[0].shape[2] == 12
    assert loaded_low_streams[1].shape[-1] == 65
    assert loaded_low.values[0]["anchor_samples"].shape == (1, 24, 2, 2, 2)
    active_generation = str(manifest["segments"]["0"]["active_generation"])
    active_files = manifest["segments"]["0"]["generations"][active_generation]
    assert active_files["context_latent_low"].startswith("context_latent_low_0_")
    assert "anchor_latent" not in active_files
    assert "anchor_latent_low" not in active_files
    assert active_files["continuity_mode"] == "shot"
    assert active_files["seed"] == 0xFFFFFFFFFFFFFFFF


def test_h3_project_artifact_shot_saves_outgoing_context(monkeypatch, tmp_path):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    project_dir = tmp_path / "easy_media" / "projects" / "demo"
    project_dir.mkdir(parents=True)
    staged = project_dir / ".staging_video_0.mp4"
    staged.write_bytes(b"video")

    tracks_info = _h3_project_inputs()["tracks_info"][0]
    tracks_info["tracks"][0]["segments"][0]["content"]["task_mode"] = "passthrough"
    module.EasyH3ProjectArtifact.execute(
        project_name="demo",
        project_save="new",
        segment_index=0,
        context_latent=_h3_context_latent(1),
        video_path=f"output/{staged.relative_to(tmp_path)}",
        tracks_info=tracks_info,
        continuity_mode="shot",
    )

    manifest = json.loads((project_dir / "project.json").read_text())
    active = str(manifest["segments"]["0"]["active_generation"])
    generation = manifest["segments"]["0"]["generations"][active]
    assert "context_cut" not in generation
    assert generation["task_mode"] == "passthrough"
    assert generation["context_latent"] == f"context_latent_0_{active}.safetensors"
    assert module._project_module.has_h3_context_latent(
        "demo", 0, resolution="high", output_directory=tmp_path,
    )

    context_path = project_dir / generation["context_latent"]
    old_context = context_path.read_bytes()
    staged.write_bytes(b"replacement video")
    module.EasyH3ProjectArtifact.execute(
        project_name="demo",
        project_save="override",
        segment_index=0,
        context_latent=_h3_context_latent(2),
        video_path=f"output/{staged.relative_to(tmp_path)}",
        tracks_info=tracks_info,
        continuity_mode="shot",
    )
    assert context_path.exists()
    assert context_path.read_bytes() != old_context


@pytest.mark.parametrize("failure", ["latent", "manifest"])
def test_h3_project_artifact_override_rolls_back_every_published_file(monkeypatch, tmp_path, failure):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    project_dir = tmp_path / "easy_media/projects/demo"
    project_dir.mkdir(parents=True)
    stage = project_dir / ".stage.mp4"
    stage.write_bytes(b"old media")
    info = _h3_project_inputs()["tracks_info"][0]
    previous = _h3_context_latent(1)
    module.EasyH3ProjectArtifact.execute("demo", "new", 0, previous, info, video_path=str(stage), render_latent=previous)
    assets = {path.name: path.read_bytes() for path in project_dir.iterdir()}
    stage.write_bytes(b"new media")

    if failure == "latent":
        original_save = module.save_h3_latent

        def fail_save(latent, destination):
            if destination.name.startswith("render_latent_"):
                raise OSError("disk write failed")
            original_save(latent, destination)

        monkeypatch.setattr(module, "save_h3_latent", fail_save)
    else:
        original_replace = Path.replace

        def fail_publish(source, destination):
            if destination == project_dir / "project.json":
                raise OSError("disk write failed")
            return original_replace(source, destination)

        monkeypatch.setattr(Path, "replace", fail_publish)

    with pytest.raises(OSError, match="disk write failed"):
        module.EasyH3ProjectArtifact.execute(
            "demo", "override", 0, _h3_context_latent(2), info,
            video_path=str(stage), render_latent=_h3_context_latent(2),
        )
    assert {path.name: path.read_bytes() for path in project_dir.iterdir() if path != stage} == assets


def test_h3_project_artifact_notifies_only_after_new_video_is_in_manifest(
    monkeypatch, tmp_path
):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(
        module.folder_paths,
        "get_output_directory",
        lambda: str(tmp_path),
    )
    project_dir = tmp_path / "easy_media" / "projects" / "demo"
    project_dir.mkdir(parents=True)
    staged = project_dir / ".staged.mp4"
    staged.write_bytes(b"video")
    notifications = []

    def send_sync(event, payload, sid):
        manifest = json.loads((project_dir / "project.json").read_text())
        active_generation = str(
            manifest["segments"]["0"]["active_generation"]
        )
        video_name = manifest["segments"]["0"]["generations"][
            active_generation
        ]["video"]
        notifications.append((event, payload, sid, (project_dir / video_name).is_file()))

    _set_project_workflow(module.EasyH3ProjectArtifact)
    sys.modules["server"].PromptServer.instance.send_sync = send_sync

    module.EasyH3ProjectArtifact.execute(
        project_name="demo",
        project_save="new",
        segment_index=0,
        context_latent=_h3_context_latent(),
        video_path=f"output/{staged.relative_to(tmp_path)}",
        tracks_info=_h3_project_inputs()["tracks_info"][0],
    )

    assert notifications == [
        (
            "easy_multitrack_project_refresh",
            {"project_name": "demo", "phase": "after_save", "segment_index": 0, "workflow_id": "workflow-a"},
            "client-a",
            True,
        )
    ]


@pytest.mark.parametrize("geiru_drop", [False, True])
def test_h3_project_artifact_preserves_complete_first_pass_checkpoint(
    monkeypatch, tmp_path, geiru_drop
):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(
        module.folder_paths,
        "get_output_directory",
        lambda: str(tmp_path),
    )
    info = _h3_project_inputs()["tracks_info"][0]
    project_dir = tmp_path / "easy_media" / "projects" / "demo"
    project_dir.mkdir(parents=True)
    staged = project_dir / ".first-pass.mp4"
    staged.write_bytes(b"first-pass")

    context_low = module.trim_motion_context_latent(_h3_context_latent(1, video_steps=12))
    if geiru_drop:
        context_low["geiru_audio"] = torch.ones((1, 32, 2, 65))
    module.EasyH3ProjectArtifact.execute(
        project_name="demo",
        project_save="new",
        segment_index=0,
        context_latent=_h3_context_latent(1, video_steps=12),
        context_latent_low=context_low,
        video_path=f"output/{staged.relative_to(tmp_path)}",
        tracks_info=info,
        sampling_pass="first",
        geiru_drop=geiru_drop,
    )

    high = module.EasyH3ProjectContextLatentLoad.execute("demo", 0).values[0]
    low = module.EasyH3ProjectContextLatentLoad.execute(
        "demo", 0, resolution="low"
    ).values[0]
    checkpoint = module.EasyH3ProjectContextLatentLoad.execute(
        "demo", 0, resolution="checkpoint"
    ).values[0]
    for latent in (high, low):
        video, audio = latent["samples"].unbind()
        assert video.shape[2] == 7
        assert audio.shape[-1] == 37
        if geiru_drop:
            torch.testing.assert_close(latent["geiru_audio"], context_low["geiru_audio"])
    assert checkpoint["samples"].unbind()[0].shape[2] == 12
    assert "geiru_audio" not in checkpoint


def test_h3_project_context_round_trip_matches_runtime_context(monkeypatch, tmp_path):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(
        module.folder_paths,
        "get_output_directory",
        lambda: str(tmp_path),
    )
    project_dir = tmp_path / "easy_media" / "projects" / "demo"
    project_dir.mkdir(parents=True)
    staged = project_dir / ".context-round-trip.mp4"
    staged.write_bytes(b"video")
    high = module.trim_motion_context_latent(
        _h3_context_latent(3, video_steps=12)
    )
    low = module.trim_motion_context_latent(
        _h3_context_latent(7, video_steps=12)
    )
    high["anchor_samples"] = _h3_video_anchor_latent(3)["samples"]
    low["anchor_samples"] = _h3_video_anchor_latent(7)["samples"]
    geiru_audio = torch.ones((1, 32, 2, 57))
    high["geiru_audio"] = low["geiru_audio"] = geiru_audio
    high["geiru_audio_tail_steps"] = low["geiru_audio_tail_steps"] = torch.tensor(20)

    module.EasyH3ProjectArtifact.execute(
        project_name="demo",
        project_save="new",
        segment_index=0,
        context_latent=high,
        context_latent_low=low,
        video_path=f"output/{staged.relative_to(tmp_path)}",
        tracks_info=_h3_project_inputs()["tracks_info"][0],
        sampling_pass="single",
        geiru_drop=True,
    )

    for resolution, runtime in (("high", high), ("low", low)):
        loaded = module.EasyH3ProjectContextLatentLoad.execute(
            "demo", 0, resolution=resolution
        ).values[0]
        for actual, expected in zip(
            loaded["samples"].unbind(), runtime["samples"].unbind()
        ):
            assert torch.equal(actual, expected)
        assert torch.equal(loaded["anchor_samples"], runtime["anchor_samples"])
        torch.testing.assert_close(loaded["geiru_audio"], geiru_audio)
        assert loaded["geiru_audio_tail_steps"].item() == 20


def test_h3_project_artifact_override_reuses_latest_generation(monkeypatch, tmp_path):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    monkeypatch.setattr(
        module.folder_paths,
        "get_output_directory",
        lambda: str(tmp_path),
    )
    info = _h3_project_inputs()["tracks_info"][0]
    project_dir = tmp_path / "easy_media" / "projects" / "default"
    project_dir.mkdir(parents=True)

    for run, project_save in enumerate(("new", "new", "override")):
        staged = project_dir / f".override_{run}.mp4"
        staged.write_bytes(f"video-{run}".encode())
        module.EasyH3ProjectArtifact.execute(
            project_name="",
            project_save=project_save,
            segment_index=3,
            context_latent=_h3_context_latent(run),
            video_path=f"output/{staged.relative_to(tmp_path)}",
            tracks_info=info,
        )

    assert sorted(path.name for path in project_dir.glob("video_3_*.mp4")) == [
        "video_3_1.mp4",
        "video_3_2.mp4",
    ]
    assert (project_dir / "video_3_1.mp4").read_bytes() == b"video-0"
    assert (project_dir / "video_3_2.mp4").read_bytes() == b"video-2"
    assert not list(project_dir.glob("latent_3_*"))
    assert sorted(
        path.name for path in project_dir.glob("context_latent_3_*.safetensors")
    ) == [
        "context_latent_3_1.safetensors",
        "context_latent_3_2.safetensors",
    ]
    manifest = json.loads((project_dir / "project.json").read_text())
    assert manifest["segments"]["3"]["active_generation"] == 2
    assert set(manifest["segments"]["3"]["generations"]) == {"1", "2"}


@pytest.mark.parametrize("project_save", ["new", "override"])
def test_h3_project_artifact_uses_embedded_audio_without_sidecar(
    monkeypatch, tmp_path, project_save,
):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(
        module.folder_paths,
        "get_output_directory",
        lambda: str(tmp_path),
    )
    info = _h3_project_inputs()["tracks_info"][0]
    project_dir = tmp_path / "easy_media" / "projects" / "demo"
    project_dir.mkdir(parents=True)
    if project_save == "override":
        (project_dir / "locked_audio_0_1.wav").write_bytes(b"legacy-audio")
        (project_dir / "project.json").write_text(json.dumps({
            "segments": {"0": {"generations": {"1": {
                "locked_audio": "locked_audio_0_1.wav",
            }}}},
        }))
    staged = project_dir / ".staged.mp4"
    staged.write_bytes(b"video")

    module.EasyH3ProjectArtifact.execute(
        project_name="demo",
        project_save=project_save,
        segment_index=0,
        context_latent=_h3_context_latent(1),
        video_path=f"output/{staged.relative_to(tmp_path)}",
        tracks_info=info,
    )

    manifest = json.loads((project_dir / "project.json").read_text())
    generation = manifest["segments"]["0"]["generations"]["1"]
    assert "locked_audio" not in generation
    assert not list(project_dir.glob("locked_audio_*.wav"))
    assert (project_dir / generation["video"]).read_bytes() == b"video"


def test_reference_bridge_uses_fixed_inputs_instead_of_autogrow(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    schema = module.EasyMiniMaxH3ReferenceToVideoBridge.define_schema()
    input_names = [port.name for port in schema.inputs]

    assert schema.node_id == module.REFERENCE_BRIDGE_NODE_ID
    assert "ref_images" not in input_names
    assert input_names[-21:] == [
        *[f"ref_image_{index}" for index in range(9)],
        *[f"ref_video_{index}" for index in range(3)],
        *[f"ref_video_fps_{index}" for index in range(3)],
        *[f"ref_video_audio_{index}" for index in range(3)],
        *[f"ref_audio_{index}" for index in range(3)],
    ]


def test_multi_frames_routes_first_and_last_expanded_images(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    clip = _Clip()
    vae = _Vae()

    output = module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(
            clip=[clip],
            vae=[vae],
            images=[[_image_values(0, 1)], _image_values(2)],
        )
    )

    conditioning = _graph_node(output, "MiniMaxH3ImageToVideo")
    assert conditioning["inputs"]["first_frame"][0, 0, 0, 0].item() == 0
    assert conditioning["inputs"]["last_frame"][0, 0, 0, 0].item() == 2


def test_multi_frames_with_one_image_routes_only_first_frame(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    output = module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(images=[_image_values(7)])
    )

    conditioning = _graph_node(output, "MiniMaxH3ImageToVideo")
    assert "first_frame" in conditioning["inputs"]
    assert "last_frame" not in conditioning["inputs"]


def test_last_frame_routes_only_last_expanded_image(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    output = module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(
            mode=["last_frame"],
            images=[[_image_values(0, 1)], _image_values(2)],
        )
    )

    conditioning = _graph_node(output, "MiniMaxH3ImageToVideo")
    assert "first_frame" not in conditioning["inputs"]
    assert conditioning["inputs"]["last_frame"][0, 0, 0, 0].item() == 2


def test_last_frame_with_one_image_routes_only_last_frame(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    output = module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(mode=["last_frame"], images=[_image_values(7)])
    )

    conditioning = _graph_node(output, "MiniMaxH3ImageToVideo")
    assert "first_frame" not in conditioning["inputs"]
    assert conditioning["inputs"]["last_frame"].shape == (1, 1, 1, 1)
    assert conditioning["inputs"]["last_frame"].item() == 7


@pytest.mark.parametrize("mode", ["reference", "multi_frames", "last_frame"])
def test_empty_media_routes_to_text_to_video_for_every_mode(monkeypatch, mode):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    clip = _Clip()

    output = module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(clip=[clip], mode=[mode])
    )

    conditioning = _graph_node(output, "MiniMaxH3ImageToVideo")
    assert conditioning["inputs"]["prompt"] == "prompt"
    assert "first_frame" not in conditioning["inputs"]
    assert "last_frame" not in conditioning["inputs"]


@pytest.mark.parametrize(
    ("mode", "media_kind"),
    [
        ("multi_frames", "video"),
        ("multi_frames", "audio"),
        ("last_frame", "video"),
        ("last_frame", "audio"),
    ],
)
def test_frame_modes_with_video_or_audio_route_to_reference_subgraph(
    monkeypatch, mode, media_kind
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    audio = {"waveform": torch.ones(1, 1, 4), "sample_rate": 32000}
    overrides = {
        "audio_vae": [_AudioVae()],
        "images": [_image_values(1, 2)],
        "videos": [object()] if media_kind == "video" else [],
        "audios": [audio] if media_kind == "audio" else [],
    }

    output = module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(mode=[mode], **overrides)
    )

    nodes_by_type = {node["class_type"]: node for node in output.expand.values()}
    conditioning = nodes_by_type[module.REFERENCE_BRIDGE_NODE_ID]
    assert "MiniMaxH3ImageToVideo" not in nodes_by_type
    assert "ref_image_0" in conditioning["inputs"]
    assert "ref_image_1" in conditioning["inputs"]
    if media_kind == "video":
        assert "GetVideoComponents" in nodes_by_type
        assert "ref_video_0" in conditioning["inputs"]
    else:
        assert conditioning["inputs"]["ref_audio_0"] is audio


def test_reference_video_extraction_is_deferred_to_a_cacheable_subnode(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    video = object()

    output = module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(
            mode=["reference"],
            audio_vae=[_AudioVae()],
            videos=[video],
        )
    )

    assert output.expand is not None
    nodes_by_type = {node["class_type"]: node for node in output.expand.values()}
    components = nodes_by_type["GetVideoComponents"]
    conditioning = nodes_by_type[module.REFERENCE_BRIDGE_NODE_ID]
    components_id = next(
        node_id
        for node_id, node in output.expand.items()
        if node["class_type"] == "GetVideoComponents"
    )
    assert components["inputs"] == {"video": video}
    assert "easy minimaxH3ResampleVideoFrames" not in nodes_by_type
    assert conditioning["inputs"]["ref_video_0"] == [components_id, 0]
    assert conditioning["inputs"]["ref_video_audio_0"] == [components_id, 1]


def test_locked_video_timing_is_forwarded_to_reference_bridge(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    output = module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(
            mode=["reference"],
            videos=[object()],
            locked_video_timing_frames=[56],
        )
    )

    conditioning = _graph_node(output, module.REFERENCE_BRIDGE_NODE_ID)
    assert conditioning["inputs"]["locked_video_timing_frames"] == 56


def test_sampled_reference_reaches_h3_before_internal_vae_padding(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    video = types.SimpleNamespace(easy_media_reference_fps=4)
    output = module.EasyMiniMaxH3ToVideo.execute(**_base_inputs(mode=["reference"], videos=[video]))
    conditioning = _graph_node(output, module.REFERENCE_BRIDGE_NODE_ID)
    component_id = conditioning["inputs"]["ref_video_0"][0]
    assert conditioning["inputs"]["ref_video_fps_0"] == [component_id, 2]

    clip, vae = _Clip(), _Vae()
    frames = _image_values(*range(8)).expand(-1, 32, 32, 3)
    module.EasyMiniMaxH3ReferenceToVideoBridge.execute(
        clip=clip, vae=vae, prompt="prompt", width=32, height=32, length=56,
        ref_video_0=frames, ref_video_fps_0=4,
    )
    item = clip.tokenize_calls[0]["kwargs"]["minimax_ref_items"][0]
    assert item["timestamps"] == [0, 0.5, 1, 1.5]
    assert torch.equal(item["data"], frames[::2])
    assert vae.encoded[0].shape[0] == 22
    assert torch.equal(vae.encoded[0][:8], frames)
    assert torch.equal(vae.encoded[0][8:], frames[-1:].expand(14, *frames.shape[1:]))


def test_easy_node_reports_progress_for_each_media_input(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    audio = {"waveform": torch.ones(1, 1, 4), "sample_rate": 32000}

    module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(
            mode=["reference"],
            audio_vae=[_AudioVae()],
            images=[_image_values(1, 2)],
            videos=[object(), object()],
            audios=[audio],
        )
    )

    progress = _ProgressBar.instances[-1]
    assert progress.total == 6
    assert progress.updates == [
        (1, 6),
        (2, 6),
        (3, 6),
        (4, 6),
        (5, 6),
        (6, 6),
    ]


def test_easy_node_reports_complete_progress_for_empty_inputs(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    module.EasyMiniMaxH3ToVideo.execute(**_base_inputs(mode=["reference"]))

    progress = _ProgressBar.instances[-1]
    assert progress.total == 1
    assert progress.updates == [(1, 1)]


def test_multi_frames_reports_progress_for_each_expanded_image(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(
            mode=["multi_frames"],
            images=[_image_values(1, 2, 3)],
        )
    )

    progress = _ProgressBar.instances[-1]
    assert progress.total == 4
    assert progress.updates == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_reference_encodes_images_video_audio_and_standalone_audio(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    clip = _Clip()
    vae = _Vae()
    audio_vae = _AudioVae()
    video_audio = {"waveform": torch.ones(1, 1, 8), "sample_rate": 32000}

    class _Video:
        def get_components(self):
            return types.SimpleNamespace(
                images=_image_values(0, 1, 2, 3, 4),
                audio=video_audio,
                frame_rate=Fraction(12),
            )

    standalone_audio = {"waveform": torch.zeros(1, 1, 4), "sample_rate": 16000}
    output = module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(
            clip=[clip],
            vae=[vae],
            mode=["reference"],
            audio_vae=[audio_vae],
            images=[_image_values(9, 10)],
            videos=[[_Video()]],
            audios=[[standalone_audio]],
        )
    )

    conditioning = _graph_node(output, module.REFERENCE_BRIDGE_NODE_ID)
    components = _Video().get_components()
    fallback_output = module.MiniMaxH3ReferenceToVideoFallback.execute(
        clip=clip,
        vae=vae,
        audio_vae=audio_vae,
        prompt="prompt",
        width=32,
        height=32,
        length=5,
        ref_images={
            "ref_image_0": _image_values(9),
            "ref_image_1": _image_values(10),
        },
        ref_videos={"ref_video_0": components.images},
        ref_video_audios={"ref_video_audio_0": components.audio},
        ref_audios={"ref_audio_0": standalone_audio},
    )

    refs = fallback_output.values[0][0][1]["minimax_refs"]
    assert [ref["kind"] for ref in refs] == ["image", "image", "video_audio", "audio"]
    assert [
        item["type"] for item in clip.tokenize_calls[0]["kwargs"]["minimax_ref_items"]
    ] == [
        "image",
        "image",
        "audio",
        "video",
        "audio",
    ]
    assert vae.encoded[-1].shape[0] == 5
    assert len(audio_vae.encoded) == 2
    assert conditioning["inputs"]["ref_video_0"][1] == 0


@pytest.mark.parametrize("sampling", ["single", "dual", "selflift"])
@pytest.mark.parametrize("use_codec", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
def test_project_ref2va_custom_controls_are_independent(monkeypatch, sampling, use_codec, bf16):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setitem(sys.modules, "codecopsd_codec", types.SimpleNamespace(read=object()))
    config = {
        "ref2va_mode": ["custom"], "enable_codecopsd": [use_codec],
        "vlm_bf16": [bf16], "disable_ref_cache": [True],
    }
    module.comfy_nodes.NODE_CLASS_MAPPINGS["ImageResizeKJv2"] = _ImageResizeKJWithNvidia
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode(sampling), ref2va_mode=config)
    inputs["tracks_info"][0]["tracks"][0]["segments"][0]["content"]["task_mode"] = "ref"
    result = module.EasyMultiTrackProject.execute(**inputs)
    encoder = _graph_node(result, "easy minimaxH3ToVideo")["inputs"]
    cache = _graph_node(result, "easy h3ConditioningCache")["inputs"]
    expected = module.CODEC_NODE_ID if use_codec else module.REFERENCE_BRIDGE_NODE_ID
    assert cache["reference_encoder"] == expected + ("/bf16" if bf16 else "")
    assert cache["disable_ref_cache"] is True
    assert encoder["ref2va_mode"] == "custom"
    for key in ("enable_codecopsd", "vlm_bf16", "disable_ref_cache"):
        assert encoder[f"ref2va_mode.{key}"] is config[key][0]
    parent = module.EasyMiniMaxH3ToVideo
    graph = parent.execute(**_base_inputs(mode=["reference"], images=[_image_values(1)], ref2va_mode=config))
    child = _graph_node(graph, expected)["inputs"]
    assert child.get("vlm_bf16", False) is bf16
    assert child["disable_ref_cache"] is True
    node = module.EasyCodecOPSDRef2VAEncode if use_codec else module.EasyMiniMaxH3ReferenceToVideoBridge
    assert math.isnan(node.fingerprint_inputs(**child))
    assert math.isnan(parent.fingerprint_inputs(ref2va_mode=config))
    assert math.isnan(module.EasyMultiTrackProject.fingerprint_inputs(ref2va_mode=config)[0])


def test_ref2va_native_overrides_reader_and_ignores_hidden_options(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setitem(sys.modules, "codecopsd_codec", types.SimpleNamespace(read=object()))
    config = [{"ref2va_mode": ["native"], "vlm_bf16": [True], "disable_ref_cache": [True]}]
    graph = module.EasyMiniMaxH3ToVideo.execute(**_base_inputs(
        mode=["reference"], images=[_image_values(1)], videos=[object()], ref2va_mode=config,
    ))
    child = _graph_node(graph, module.REFERENCE_BRIDGE_NODE_ID)["inputs"]
    assert "vlm_bf16" not in child and "disable_ref_cache" not in child
    assert module.EasyMiniMaxH3ToVideo.fingerprint_inputs(ref2va_mode=config) == module.REFERENCE_BRIDGE_NODE_ID
    project = module.EasyMultiTrackProject.execute(**_h3_project_inputs(
        ref2va_mode={"ref2va_mode": "custom", "disable_ref_cache": True},
    ))
    assert "ref2va_mode" not in _graph_node(project, "easy minimaxH3ToVideo")["inputs"]
    assert _graph_node(project, "easy h3ConditioningCache")["inputs"]["disable_ref_cache"] is False


def test_ref2va_cache_bypass_and_precision_isolation(monkeypatch, tmp_path):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module.folder_paths, "get_temp_directory", lambda: str(tmp_path))
    node = module.EasyH3ConditioningCache
    args = dict(
        project_name="demo", segment_index=0, task_output_ready="same prompt",
        tracks_info={"_easy_media_cache_status": {
            key: "命中恢复缓存" for key in ("project_media", "segment_media", "task_output")
        }},
        clip=_Clip(), vae=_Vae(), model=object(),
    )
    latent = _empty_h3_context_latent()
    stored = [(torch.ones(1), {})]
    fresh = [(torch.zeros(1), {})]
    for encoder in (module.REFERENCE_BRIDGE_NODE_ID, module.CODEC_NODE_ID):
        for suffix in ("", "/bf16"):
            args["reference_encoder"] = encoder + suffix
            assert node.check_lazy_status(**args) == ["conditioning", "latent"]
            node.execute(**args, conditioning=stored, latent=latent)
            assert node.check_lazy_status(**args) == []
            assert node.check_lazy_status(**args, disable_ref_cache=True) == ["conditioning", "latent"]
            result = node.execute(**args, disable_ref_cache=True, conditioning=fresh, latent=latent)
            assert result.values[0] is fresh
            assert node.check_lazy_status(**args) == []
            assert node.execute(**args).values[0][0][0].item() == 1


def test_native_bf16_is_scoped_and_removed_on_error(monkeypatch, capsys):
    module = _load_minimax_node(monkeypatch)
    management = sys.modules["comfy.model_management"]
    management.should_use_bf16 = lambda device: True
    observed = []

    class Visual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Identity()])

        def forward(self, x):
            observed.append(x.dtype)
            return self.blocks[0](x.float())

    class Language(torch.nn.Module):
        def forward(self, embeds, dtype, deepstack_embeds):
            observed.extend([embeds.dtype, dtype, deepstack_embeds[0].dtype])
            return embeds

    transformer = types.SimpleNamespace(visual=Visual(), model=Language())

    class Clip(_Clip):
        cond_stage_model = types.SimpleNamespace(qwen3vl_32b=types.SimpleNamespace(transformer=transformer))

        def encode_from_tokens_scheduled(self, tokens):
            x = transformer.visual(torch.ones(1))
            observed.append(x.dtype)
            embeds = transformer.model(embeds=x.float(), dtype=torch.float32, deepstack_embeds=[x.float()])
            return [(embeds.float(), {})]

    args = dict(clip=Clip(), vae=_Vae(), prompt="test", width=32, height=32, length=5, ref_image_0=_image_values(1))
    bridge = module.EasyMiniMaxH3ReferenceToVideoBridge
    bridge.execute(**args, vlm_bf16=True, disable_ref_cache=True)
    assert observed == [torch.bfloat16] * 5
    logs = capsys.readouterr().out
    assert "VLM BF16=ON" in logs and "Ref cache=BYPASS" in logs and "VAE=" in logs and "VLM=" in logs
    management.should_use_bf16 = lambda device: False
    with pytest.raises(RuntimeError, match="BF16 is unavailable"):
        bridge.execute(**args, vlm_bf16=True)
    assert not any(layer._forward_pre_hooks for layer in (
        transformer.visual, transformer.visual.blocks[0], transformer.model,
    ))
    bridge.execute(**args)
    assert observed[5:] == [torch.float32] * 5


@pytest.mark.parametrize(("images", "audio"), [(1, False), (2, True), (0, True)])
def test_ref2va_auto_without_video_uses_native_even_with_reader(monkeypatch, images, audio):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setitem(sys.modules, "codecopsd_codec", types.SimpleNamespace(read=object()))
    output = module.EasyMiniMaxH3ToVideo.execute(**_base_inputs(
        mode=["reference"], ref2va_mode=[{"ref2va_mode": ["auto"]}],
        images=[_image_values(i) for i in range(images)], videos=[[None], []],
        audios=[{"waveform": torch.ones(1, 1, 4), "sample_rate": 32000}] if audio else [],
        audio_vae=[_AudioVae()], ref_image_size=["max"],
    ))
    child = _graph_node(output, module.REFERENCE_BRIDGE_NODE_ID)["inputs"]
    assert child["ref_image_size"] == "max"
    assert ("ref_audio_0" in child) == audio
    for index in range(images):
        assert f"ref_image_{index}" in child


def test_ref2va_auto_project_cache_scope_is_shared_and_distinct_from_forced_codec(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setitem(sys.modules, "codecopsd_codec", types.SimpleNamespace(read=object()))
    inputs = _with_context_windows(_h3_project_inputs(), [120, 120], ["shot", "shot"])
    for segment in inputs["tracks_info"][0]["tracks"][0]["segments"]:
        segment["content"]["task_mode"] = "ref"
    output = module.EasyMultiTrackProject.execute(**inputs)
    signatures = [
        node["inputs"]["reference_encoder"] for node in output.expand.values()
        if node["class_type"] == "easy h3ConditioningCache"
    ]
    signature = module.EasyMultiTrackProject.fingerprint_inputs()[0]
    assert signatures == [signature, signature]
    assert signature == module.EasyMiniMaxH3ToVideo.fingerprint_inputs()
    assert signature not in (module.CODEC_NODE_ID, module.REFERENCE_BRIDGE_NODE_ID)


@pytest.mark.parametrize("installed", [False, True])
@pytest.mark.parametrize("upstream_registered", [False, True])
@pytest.mark.parametrize("with_image", [False, True])
def test_reference_graph_uses_easy_codec_only_with_reader(monkeypatch, installed, upstream_registered, with_image):
    module = _load_minimax_node(monkeypatch)
    if upstream_registered:
        module.comfy_nodes.NODE_CLASS_MAPPINGS["CodecOPSDRef2VAEncode"] = object()
    if installed:
        monkeypatch.setitem(sys.modules, "codecopsd_codec", types.SimpleNamespace(read=object()))

    output = module.EasyMiniMaxH3ToVideo.execute(**_base_inputs(
        mode=["reference"], videos=[types.SimpleNamespace(easy_media_reference_fps=4)],
        images=[_image_values(9)] if with_image else [], length=[22], locked_video_timing_frames=[22],
        ref_image_size=["max"],
    ))
    expected = module.CODEC_NODE_ID if installed else module.REFERENCE_BRIDGE_NODE_ID
    signature = expected + "/video-only" if installed else expected
    assert module.EasyMiniMaxH3ToVideo.fingerprint_inputs() == signature
    assert {node["class_type"] for node in output.expand.values()} == {expected, "GetVideoComponents"}
    inputs = _graph_node(output, expected)["inputs"]
    assert inputs.get("ref_image_size") == (None if installed else "max")
    assert inputs["locked_video_timing_frames"] == 22
    assert inputs["ref_video_0"][1] == 0
    assert inputs["ref_video_audio_0"][1] == 1
    assert inputs["ref_video_fps_0"][1] == 2
    assert ("ref_image_0" in inputs) == with_image


def test_easy_codec_dev_schema_and_missing_reader(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    node = module.EasyCodecOPSDRef2VAEncode
    schema = node.define_schema()
    assert schema.node_id == "easy codecOPSDRef2VAEncode"
    assert schema.is_dev_only is True
    native = module.EasyMiniMaxH3ReferenceToVideoBridge.define_schema()
    assert [port.name for port in schema.inputs] == [
        port.name for port in native.inputs if port.name != "ref_image_size"
    ]
    with pytest.raises(RuntimeError, match="codecopsd-codec"):
        node.execute(clip=_Clip(), vae=_Vae(), prompt="prompt", width=32, height=32, length=22)


def test_codecopsd_runtime_failure_is_not_retried_with_native(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setitem(sys.modules, "codecopsd_codec", types.SimpleNamespace(read=object()))

    def fail(**inputs):
        assert isinstance(inputs["codec"], module.CodecReferences)
        assert inputs["ref_videos"]["ref_video_1"].shape[0] == 22
        raise RuntimeError("codec encode failed")

    monkeypatch.setattr(module, "_encode_h3_references", fail)
    with pytest.raises(RuntimeError, match="codec encode failed"):
        module.EasyCodecOPSDRef2VAEncode.execute(
            clip=_Clip(), vae=_Vae(), prompt="prompt", width=32, height=32,
            length=22, locked_video_timing_frames=22, ref_video_1=_image_values(*range(20)),
        )


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
def test_codec_reader_prunes_vision_and_preserves_reference_timing(monkeypatch, sampled, bf16, capsys):
    module = _load_minimax_node(monkeypatch)
    codec = import_module("easy_media.utils.h3_codecopsd")
    monkeypatch.setattr(codec, "_size", lambda *_: (64, 32))
    monkeypatch.setattr(codec, "get_ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(codec.subprocess, "run", lambda *args, **kwargs: None)

    def read(path, count, height, width, threads):
        blocks = count * height * width // 256
        return bytes(4 * blocks), bytes(4 * blocks), bytes(blocks)

    monkeypatch.setitem(sys.modules, "codecopsd_codec", types.SimpleNamespace(read=read))
    extra = {}
    module.comfy_nodes.NODE_CLASS_MAPPINGS["CodecOPSDRef2VAEncode"] = object()
    if sampled:
        extra["ref_video_fps_0"] = 4.0

    class LanguageModel(torch.nn.Module):
        def forward(self, **kwargs):
            if bf16:
                assert kwargs["embeds"].dtype == kwargs["deepstack_embeds"][0].dtype == torch.bfloat16
            rows = kwargs["position_ids"].flatten()
            assert torch.equal(rows, kwargs["embeds"].flatten())
            assert kwargs["deepstack_embeds"][0].flatten().tolist() == [0, 2]
            assert kwargs["visual_pos_masks"].sum() == 2
            return kwargs["embeds"]

    model = LanguageModel()
    visual = torch.nn.Identity()
    visual.blocks = torch.nn.ModuleList([torch.nn.Identity()])
    sys.modules["comfy.model_management"].should_use_bf16 = lambda device: True

    class Clip(_Clip):
        cond_stage_model = types.SimpleNamespace(
            qwen3vl_32b=types.SimpleNamespace(transformer=types.SimpleNamespace(model=model, visual=visual))
        )

        def encode_from_tokens_scheduled(self, tokens):
            blocks = 3 if sampled else 2
            positions = torch.arange(2 * blocks + 2)
            hidden = model(
                embeds=positions.view(1, -1, 1),
                position_ids=positions.view(1, -1),
                visual_pos_masks=((positions > 0) & (positions <= 2 * blocks))[None],
                deepstack_embeds=[torch.arange(2 * blocks)[:, None]],
                embeds_info=[
                    {"type": "image", "index": 2 * i + 1, "size": 2, "extra": {"grid": torch.tensor([[1, 2, 4]])}}
                    for i in range(blocks)
                ],
            )
            return [(hidden, {"minimax_token_tags": positions})]

    clip = Clip()
    vae = _Vae()
    audio = {"waveform": torch.ones(1, 1, 8), "sample_rate": 32000}
    output = module.EasyCodecOPSDRef2VAEncode.execute(
        clip=clip, vae=vae, audio_vae=_AudioVae(), prompt="prompt",
        width=832, height=480, length=22, vlm_bf16=bf16,
        ref_image_0=torch.ones(1, 32, 64, 3), ref_video_0=torch.ones(8 if sampled else 5, 32, 64, 3),
        ref_video_audio_0=audio, ref_audio_0=audio, **extra,
    )
    hidden, metadata = output.values[0][0]
    assert not model._forward_pre_hooks and not visual._forward_pre_hooks
    logs = capsys.readouterr().out
    assert f"Vision=2/{6 if sampled else 4}" in logs and "Codec wait=" in logs
    assert torch.equal(hidden.flatten(), metadata["minimax_token_tags"])
    assert hidden.flatten().tolist() == [0, 1, 3, 7 if sampled else 5]
    refs = metadata["minimax_refs"]
    assert [ref["kind"] for ref in refs] == ["image", "video_audio", "audio"]
    assert "codecopsd" not in refs[2]
    assert refs[0]["codecopsd"]["keep"].tolist() == [True, False]
    assert refs[1]["codecopsd"]["keep"].numel() == (14 if sampled else 4)
    assert metadata["codecopsd"]["kept"] == 2
    assert metadata["codecopsd"]["drop"] == pytest.approx(0.66)
    items = clip.tokenize_calls[0]["kwargs"]["minimax_ref_items"]
    assert items[2]["timestamps"] == ([0, 0.5, 1, 1.5] if sampled else [0])
    assert vae.encoded[1].shape[0] == (22 if sampled else 5)


def test_codecopsd_audio_only_has_no_vision_masks(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    monkeypatch.setitem(sys.modules, "codecopsd_codec", types.SimpleNamespace(read=object()))
    output = module.EasyCodecOPSDRef2VAEncode.execute(
        clip=_Clip(), vae=_Vae(), audio_vae=_AudioVae(), prompt="prompt",
        width=32, height=32, length=5,
        ref_audio_0={"waveform": torch.ones(1, 1, 8), "sample_rate": 32000},
    )
    metadata = output.values[0][0][1]
    assert metadata["codecopsd"]["vlm_drop"] is False
    assert metadata["codecopsd"]["total"] == 0
    assert "codecopsd" not in metadata["minimax_refs"][0]


def test_codecopsd_priority_drop_keeps_highest_residual_with_stable_ties(monkeypatch):
    _load_minimax_node(monkeypatch)
    codec = import_module("easy_media.utils.h3_codecopsd")
    monkeypatch.setattr(codec, "get_ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(codec.subprocess, "run", lambda *args, **kwargs: None)

    def read(path, count, height, width, threads):
        # Two spatial tokens per frame. The two highest residuals tie across time.
        errors = torch.full((5, 2, 4), 512, dtype=torch.int32)
        errors[0, :, 2:] = 768
        errors[4, :, :2] = 768
        return bytes(160), errors.numpy().tobytes(), bytes(40)

    pixels = torch.zeros(5, 32, 64, 3, dtype=torch.uint8).numpy()
    keep, vision = codec._masks(read, pixels, 0.70, [0])
    assert keep.tolist() == [False, True, False, False]
    assert vision.flatten().tolist() == [False, True]


def test_codecopsd_shared_text_rows_round_trip_safetensors(monkeypatch, tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    module = _load_minimax_node(monkeypatch)
    utils = sys.modules["comfy.utils"]

    def load(path, **kwargs):
        with safe_open(path, framework="pt") as f:
            return {key: f.get_tensor(key) for key in f.keys()}, f.metadata()

    monkeypatch.setattr(utils, "save_torch_file", save_file)
    monkeypatch.setattr(utils, "load_torch_file", load)
    rows = torch.tensor([True, False, True])
    refs = [{"kind": kind, "codecopsd": {"text_rows": rows, "keep": torch.ones(2, dtype=torch.bool)}}
            for kind in ("image", "video")]
    path = tmp_path / "segment.safetensors"
    module.save_h3_conditioning_cache(
        [(torch.ones(1, 2, 3), {"minimax_refs": refs})], _empty_h3_context_latent(), path, "enc", "scope",
    )
    restored, _ = module.load_h3_conditioning_cache(path, "enc", "scope")
    for ref in restored[0][1]["minimax_refs"]:
        assert torch.equal(ref["codecopsd"]["text_rows"], rows)


def test_reference_bridge_groups_fixed_inputs_before_direct_execute(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    calls = []

    class _NativeReferenceNode:
        @classmethod
        def execute(cls, **kwargs):
            calls.append(kwargs)
            return _NodeOutput("conditioning", "latent")

    module.comfy_nodes.NODE_CLASS_MAPPINGS[
        "MiniMaxH3ReferenceToVideo"
    ] = _NativeReferenceNode
    audio = {"waveform": torch.ones(1, 1, 8), "sample_rate": 32000}

    output = module.EasyMiniMaxH3ReferenceToVideoBridge.execute(
        clip=_Clip(),
        vae=_Vae(),
        audio_vae=_AudioVae(),
        prompt="prompt",
        width=32,
        height=32,
        length=5,
        ref_image_0=_image_values(9),
        ref_video_0=_image_values(0, 1, 2, 3, 4),
        ref_video_audio_0=audio,
        ref_audio_0=audio,
    )

    assert output.values == ("conditioning", "latent")
    assert list(calls[0]["ref_images"]) == ["ref_image_0"]
    assert list(calls[0]["ref_videos"]) == ["ref_video_0"]
    assert list(calls[0]["ref_video_audios"]) == ["ref_video_audio_0"]
    assert list(calls[0]["ref_audios"]) == ["ref_audio_0"]


def test_reference_bridge_pads_video_tail_without_resizing(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    calls = []

    def unexpected_resize(*_args, **_kwargs):
        raise AssertionError("reference bridge must leave spatial resizing to core")

    monkeypatch.setattr(module, "_resize", unexpected_resize)

    class _NativeReferenceNode:
        @classmethod
        def execute(cls, **kwargs):
            calls.append(kwargs)
            return _NodeOutput("conditioning", "latent")

    module.comfy_nodes.NODE_CLASS_MAPPINGS[
        "MiniMaxH3ReferenceToVideo"
    ] = _NativeReferenceNode
    frames = _image_values(*range(120))

    module.EasyMiniMaxH3ReferenceToVideoBridge.execute(
        clip=_Clip(),
        vae=_Vae(),
        prompt="prompt",
        width=32,
        height=32,
        length=120,
        ref_video_0=frames,
    )

    aligned = calls[0]["ref_videos"]["ref_video_0"]
    assert aligned.shape == (124, 1, 1, 1)
    assert aligned[:120, 0, 0, 0].tolist() == list(map(float, range(120)))
    assert aligned[120:, 0, 0, 0].tolist() == [119.0] * 4


@pytest.mark.parametrize("source_frame_count", [39, 40, 41, 55, 56, 57])
def test_reference_bridge_uniformly_fits_locked_video_timing(
    monkeypatch,
    source_frame_count,
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    calls = []

    class _NativeReferenceNode:
        @classmethod
        def execute(cls, **kwargs):
            calls.append(kwargs)
            return _NodeOutput("conditioning", "latent")

    module.comfy_nodes.NODE_CLASS_MAPPINGS[
        "MiniMaxH3ReferenceToVideo"
    ] = _NativeReferenceNode
    target_frame_count = module._align_frame_count(source_frame_count)
    frames = _image_values(*range(source_frame_count))

    module.EasyMiniMaxH3ReferenceToVideoBridge.execute(
        clip=_Clip(),
        vae=_Vae(),
        prompt="prompt",
        width=32,
        height=32,
        length=target_frame_count,
        locked_video_timing_frames=target_frame_count,
        ref_video_0=frames,
    )

    fitted = calls[0]["ref_videos"]["ref_video_0"]
    expected_indexes = torch.linspace(
        0,
        source_frame_count - 1,
        target_frame_count,
    ).round().long()
    assert fitted.shape == (target_frame_count, 1, 1, 1)
    assert torch.equal(fitted[:, 0, 0, 0], expected_indexes.float())
    restored_indexes = torch.linspace(
        0,
        target_frame_count - 1,
        source_frame_count,
    ).round().long()
    assert fitted.index_select(0, restored_indexes)[:, 0, 0, 0].tolist() == list(
        map(float, range(source_frame_count))
    )


def test_reference_fallback_pads_video_tail_instead_of_dropping_frames(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    vae = _Vae()
    frames = _image_values(*range(120))

    module.MiniMaxH3ReferenceToVideoFallback.execute(
        clip=_Clip(),
        vae=vae,
        audio_vae=None,
        prompt="prompt",
        width=32,
        height=32,
        length=120,
        ref_videos={"ref_video_0": frames},
    )

    encoded = vae.encoded[-1]
    assert encoded.shape[0] == 124
    assert encoded[119:, 0, 0, 0].tolist() == [119.0] * 5


def test_reference_bridge_directly_executes_fallback_when_native_is_missing(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    output = module.EasyMiniMaxH3ReferenceToVideoBridge.execute(
        clip=_Clip(),
        vae=_Vae(),
        prompt="prompt",
        width=32,
        height=32,
        length=5,
        ref_image_0=_image_values(9),
    )

    refs = output.values[0][0][1]["minimax_refs"]
    assert [ref["kind"] for ref in refs] == ["image"]


def test_reference_audio_requires_audio_vae(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    audio = {"waveform": torch.ones(1, 1, 4), "sample_rate": 32000}

    with pytest.raises(ValueError, match="audio_vae is required"):
        module.EasyMiniMaxH3ToVideo.execute(
            **_base_inputs(mode=["reference"], audios=[audio])
        )


def test_silent_reference_video_does_not_require_audio_vae(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    output = module.EasyMiniMaxH3ToVideo.execute(
        **_base_inputs(mode=["reference"], videos=[object()])
    )

    conditioning = _graph_node(output, module.REFERENCE_BRIDGE_NODE_ID)
    assert conditioning["inputs"]["audio_vae"] is None


@pytest.mark.parametrize(
    ("overrides", "media_name", "limit"),
    [
        ({"images": [_image_values(*range(10))]}, "images", 9),
        ({"videos": [object()] * 4, "audio_vae": [_AudioVae()]}, "videos", 3),
        (
            {
                "audios": [{"waveform": torch.ones(1, 1, 4), "sample_rate": 32000}] * 4,
                "audio_vae": [_AudioVae()],
            },
            "audios",
            3,
        ),
    ],
)
def test_reference_media_over_native_limits_is_rejected(
    monkeypatch, overrides, media_name, limit
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    with pytest.raises(
        ValueError,
        match=rf"reference mode supports at most {limit} {media_name}",
    ):
        module.EasyMiniMaxH3ToVideo.execute(
            **_base_inputs(mode=["reference"], **overrides)
        )


def test_minimax_node_has_complete_chinese_localization():
    locale_path = Path(__file__).parents[1] / "locales" / "zh" / "nodeDefs.json"
    node_defs = json.loads(locale_path.read_text(encoding="utf-8"))

    translation = node_defs["easy minimaxH3ToVideo"]

    assert translation["display_name"] == "简易 MiniMax H3 视频生成"
    assert set(translation["inputs"]) == {
        "clip",
        "vae",
        "audio_vae",
        "images",
        "videos",
        "audios",
        "prompt",
        "mode",
        "width",
        "height",
        "length",
        "ref_image_size",
        "ref2va_mode", "enable_codecopsd", "vlm_bf16", "disable_ref_cache",
    }
    assert translation["inputs"]["mode"]["options"] == {
        "reference": "参考生视频",
        "multi_frames": "首尾帧生视频",
        "last_frame": "尾帧生视频",
    }
    assert translation["inputs"]["ref_image_size"]["options"] == {
        "match": "匹配生成尺寸",
        "max": "最大参考尺寸",
    }
    assert translation["outputs"] == {
        "0": {"name": "正向条件"},
        "1": {"name": "潜空间"},
    }
    assert "重采样" not in translation["description"]
    assert "重采样" not in translation["inputs"]["videos"]["tooltip"]
    assert "任何参考视频" in translation["inputs"]["audio_vae"]["tooltip"]
    assert "均仅缩小" in translation["inputs"]["ref_image_size"]["tooltip"]
    assert "输入后会自动改走参考生视频" in translation["inputs"]["videos"]["tooltip"]
    assert "输入后会自动改走参考生视频" in translation["inputs"]["audios"]["tooltip"]

    for node_id in ["MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo"]:
        fallback_translation = node_defs[node_id]
        assert fallback_translation["display_name"]
        assert fallback_translation["description"]
        assert fallback_translation["inputs"]
        assert fallback_translation["outputs"] == {
            "0": {"name": "正向条件"},
            "1": {"name": "潜空间"},
        }


def test_remove_h3_motion_context_latent_schema(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    assert module is not None

    schema = module.EasyRemoveH3MotionContextLatent.define_schema()

    assert schema.node_id == "easy removeH3MotionContextLatent"
    assert schema.display_name == "!!Remove h3 motion context latent"
    assert schema.is_output_node is True
    assert schema.not_idempotent is True
    assert schema.inputs[0].name == "filename_path"
    assert schema.inputs[0].kwargs["default"] == "h3_context/clip"
    assert schema.inputs[1].name == "input"
    assert [output.name for output in schema.outputs] == ["output", "deleted_count"]


def test_remove_h3_motion_context_latent_has_matching_chinese_localization():
    node_defs = json.loads(
        (Path(__file__).parents[1] / "locales" / "zh" / "nodeDefs.json").read_text()
    )
    translation = node_defs["easy removeH3MotionContextLatent"]

    assert translation["inputs"]["input"]["name"] == "输入"
    assert translation["outputs"] == {
        "0": {"name": "输出"},
        "1": {"name": "已删除数量"},
    }


def test_remove_h3_motion_context_latent_deletes_matching_output_files(
    monkeypatch, tmp_path
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    latent_directory = tmp_path / "h3_context"
    latent_directory.mkdir()
    matching_files = [
        latent_directory / "clip_00001.safetensors",
        latent_directory / "clip_00002_.safetensors",
    ]
    for path in matching_files:
        path.write_bytes(b"latent")
    preserved_file = latent_directory / "other_00001.safetensors"
    preserved_file.write_bytes(b"latent")

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_output_directory = lambda: str(tmp_path)
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    monkeypatch.setattr(module, "folder_paths", folder_paths)

    passthrough = object()
    output = module.EasyRemoveH3MotionContextLatent.execute(
        passthrough,
        "h3_context/clip",
    )

    assert output.values == (passthrough, 2)
    assert not any(path.exists() for path in matching_files)
    assert preserved_file.exists()


@pytest.mark.parametrize(
    "filename_path",
    ["", "../clip", "h3_context/../clip", "/h3_context/clip"],
)
def test_remove_h3_motion_context_latent_rejects_unsafe_paths(
    monkeypatch, tmp_path, filename_path
):
    module = _load_minimax_node(monkeypatch)
    assert module is not None
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_output_directory = lambda: str(tmp_path)
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)

    with pytest.raises(ValueError, match="filename_path"):
        module.EasyRemoveH3MotionContextLatent.execute(object(), filename_path)


@pytest.mark.parametrize("mode,first_only", [("single", False), ("dual", False), ("dual", True)])
@pytest.mark.parametrize("with_context", [False, True])
def test_audio_only_project_never_decodes_or_saves_video(monkeypatch, mode, first_only, with_context):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(
        sampling_mode=_h3_sampling_mode(mode, **{"1st_pass_only": first_only}),
        upscale_model=["unused-upscaler"],
    )
    info = inputs["tracks_info"][0]
    info.update(width=32, height=32)
    if with_context:
        info["tracks"][0]["segments"].append({
            "start_frame": 120, "end_frame": 240,
            "content": {"continuity_mode": "context", "user_prompt": "continue"},
        })
    result = module.EasyMultiTrackProject.execute(**inputs)
    types_in_graph = {node["class_type"] for node in result.expand.values()}
    assert "VAEDecodeAudio" in types_in_graph
    assert not types_in_graph.intersection({
        "VAEDecode", "VAEEncode", "ImageResizeKJv2", "easy minimaxH3LatentUpscaler",
        "easy saveVideo", "easy h3SegmentEncodingStart", "easy h3SegmentSaveEnd",
        "easy h3LockedAudioDurationAlign",
    })
    artifacts = [n for n in result.expand.values() if n["class_type"] == "easy h3ProjectArtifact"]
    for artifact in artifacts:
        assert "audio" in artifact["inputs"]
        assert "video_path" not in artifact["inputs"]
    if with_context and not first_only:
        assert "easy h3AudioContextLatent" in types_in_graph
        trims = [n for n in result.expand.values() if n["class_type"] == "easy h3ContextMediaTrim"]
        assert trims
        assert all("images" not in n["inputs"] for n in trims)


@pytest.mark.parametrize("dimensions", [(32, 64), (64, 32), (64, 64)])
def test_audio_only_project_requires_both_dimensions_to_be_32(monkeypatch, dimensions):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("single"))
    inputs["tracks_info"][0].update(width=dimensions[0], height=dimensions[1])
    result = module.EasyMultiTrackProject.execute(**inputs)
    assert _graph_node(result, "VAEDecode")
    assert _graph_node(result, "easy saveVideo")


def test_audio_only_project_saves_original_locked_audio(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs()
    inputs["tracks_info"][0].update(width=32, height=32)
    inputs["tracks_info"][0]["tracks"].append({
        "type": "audio", "audio_locked": True,
        "segments": [{"start_frame": 0, "end_frame": 120, "content": {"media_type": "audio"}}],
    })
    result = module.EasyMultiTrackProject.execute(**inputs)
    artifact = _graph_node(result, "easy h3ProjectArtifact")
    selector = result.expand[artifact["inputs"]["audio"][0]]
    assert selector["class_type"] == "easy h3LockedAudioSelect"
    assert selector["inputs"]["locked_audio"] == {"prepared_locked_audio": True}


def test_audio_only_context_trims_samples_and_retains_encoded_audio(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    audio = {"waveform": torch.arange(80).reshape(1, 1, 80).float(), "sample_rate": 48}
    trimmed = module.EasyH3ContextMediaTrim.execute(
        audio=audio, trim_frames=5, output_frames=22, fps=24,
    )
    assert trimmed.values[0] is None
    assert trimmed.values[1]["waveform"].flatten().tolist() == list(range(10, 54))
    encoded = torch.randn(1, 32, 2, 37)
    context = module.EasyH3AudioContextLatent.execute({"samples": encoded}, 22)
    video, retained_audio = context.values[0]["samples"].unbind()
    assert video.shape == (1, 24, 7, 2, 2)
    assert torch.count_nonzero(video) == 0
    assert retained_audio is encoded


def test_audio_only_artifact_writes_wav_manifest_and_cleans_up(monkeypatch, tmp_path):
    import soundfile as sf

    module = _load_minimax_node(monkeypatch)
    monkeypatch.setattr(module.folder_paths, "get_output_directory", lambda: str(tmp_path))
    info = _h3_project_inputs()["tracks_info"][0]
    info.update(width=32, height=32)
    audio = {"waveform": torch.linspace(-0.5, 0.5, 4800).reshape(1, 1, -1), "sample_rate": 48000}
    project_dir = tmp_path / "easy_media" / "projects" / "audio-demo"
    for mode in ("new", "new", "override"):
        module.EasyH3ProjectArtifact.execute(
            project_name="audio-demo", project_save=mode, segment_index=0,
            context_latent=_h3_context_latent(), tracks_info=info, audio=audio,
        )
    assert len(list(project_dir.glob("audio_0_*.wav"))) == 2
    assert not list(project_dir.glob("*.mp4"))
    manifest = json.loads((project_dir / "project.json").read_text())
    active = manifest["segments"]["0"]["generations"]["1"]
    assert "video" not in active
    waveform, sr = sf.read(project_dir / active["audio"])
    assert sr == 48000
    assert len(waveform) == 4800
    assert torch.allclose(torch.from_numpy(waveform), audio["waveform"].flatten().double(), atol=1e-6)
    loaded_video, loaded_audio = module.EasyH3ProjectContextLatentLoad.execute(
        "audio-demo", 0
    ).values[0]["samples"].unbind()
    assert loaded_video.shape[2] == 7
    assert loaded_audio.shape[-1] == 37
    module._project_module.clear_h3_project_segments_from("audio-demo", 0, tmp_path)
    assert not list(project_dir.glob("*.wav"))
    assert not list(project_dir.glob("*.safetensors"))


@pytest.mark.parametrize("hidden_id", ["15", ["15"]])
def test_audio_only_project_rejects_video_combine_before_any_project_changes(monkeypatch, hidden_id):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(project_save=["override"], segment_count=[-1])
    inputs["tracks_info"][0].update(width=32, height=32)
    module.EasyMultiTrackProject.hidden = types.SimpleNamespace(
        unique_id=hidden_id,
        prompt={"17": {
            "class_type": "easy multitrackProjectVideoCombine",
            "inputs": {"project_name": ["15", 0]},
        }},
    )
    def unexpected_work(*args, **kwargs):
        pytest.fail("Unsupported audio/video combination must fail before project or sampling work")

    for name in ("initialize_h3_project", "clear_h3_project_segments_from", "GraphBuilder", "detect_turbo_model"):
        monkeypatch.setattr(module._project_module, name, unexpected_work)
    with pytest.raises(ValueError, match="Project audio merging is not implemented yet"):
        module.EasyMultiTrackProject.execute(**inputs)


@pytest.mark.parametrize("width,height,source", [
    (32, 32, ["99", 0]),
    (32, 32, "another-project"),
    (32, 64, ["15", 0]),
    (64, 32, ["15", 0]),
])
def test_audio_project_preflight_does_not_block_other_projects_or_video(monkeypatch, width, height, source):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("single"))
    inputs["tracks_info"][0].update(width=width, height=height)
    module.EasyMultiTrackProject.hidden = types.SimpleNamespace(
        unique_id="15",
        prompt={"17": {
            "class_type": "easy multitrackProjectVideoCombine",
            "inputs": {"project_name": source},
        }},
    )
    result = module.EasyMultiTrackProject.execute(**inputs)
    assert _graph_node(result, "easy h3ProjectArtifact")


def test_project_timing_keeps_native_nodes_and_inputs(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    module.comfy_nodes.NODE_CLASS_MAPPINGS["ImageResizeKJv2"] = _ImageResizeKJWithNvidia
    inputs = _h3_project_inputs(
        project_name="timing-demo",
        sampling_mode=_h3_sampling_mode("dual"),
    )
    inputs["tracks_info"][0]["tracks"][0]["segments"].append({
        "start_frame": 120,
        "end_frame": 240,
        "content": {
            "task_mode": "l2v",
            "continuity_mode": "context",
            "images": [],
            "user_prompt": "continue",
        },
    })
    module.GraphBuilder.set_default_prefix("timing", 0, 0)
    result = module.EasyMultiTrackProject.execute(**inputs)
    tagged = [node for node in result.expand.values() if "easy_media_timing" in node.get("_meta", {})]
    assert len(tagged) >= 5
    assert {node["class_type"] for node in tagged} == {
        "SamplerCustomAdvanced",
        "VAEEncode",
        "VAEDecode",
        "VAEDecodeAudio",
    }
    labels = [node["_meta"]["easy_media_timing"] for node in tagged]
    assert len(set(labels)) == len(labels)
    assert all(label.startswith("timing-demo / ") for label in labels)
    assert any("first_pass_sample_0" in label for label in labels)
    assert any("second_pass_sample_0" in label for label in labels)
    assert any("first_pass_reencode_1" in label for label in labels)
    assert not any("_context_1_" in label for label in labels)

    monkeypatch.setattr(
        module._project_module,
        "_timed_h3_project_graph",
        lambda graph, _name, _segments=None: graph.finalize(),
    )
    module.GraphBuilder.set_default_prefix("timing", 0, 0)
    without_timing = module.EasyMultiTrackProject.execute(**inputs)
    graph_without_metadata = {
        node_id: {key: value for key, value in node.items() if key != "_meta"}
        for node_id, node in result.expand.items()
    }
    assert graph_without_metadata == without_timing.expand


@pytest.mark.parametrize("duration", [120, 125, 124])
@pytest.mark.parametrize("continuity", ["shot", "context", "context_swap"])
@pytest.mark.parametrize("sampling", ["single", "dual"])
@pytest.mark.parametrize("track_type", ["audio", "video"])
def test_locked_media_preserves_source_span_in_both_passes(
    monkeypatch, duration, continuity, sampling, track_type,
):
    module = _load_minimax_node(monkeypatch)
    module.comfy_nodes.NODE_CLASS_MAPPINGS["ImageResizeKJv2"] = _ImageResizeKJWithNvidia
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode(sampling))
    info = inputs["tracks_info"][0]
    info["tracks"][0]["segments"] = [
        {
            "start_frame": index * duration,
            "end_frame": (index + 1) * duration,
            "content": {"task_mode": "ref", "continuity_mode": continuity},
        }
        for index in range(2)
    ]
    info["tracks"].append({
        "type": track_type, "audio_locked": True,
        "segments": [{
            "start_frame": 0, "end_frame": duration * 2,
            "content": {"media_type": track_type},
        }],
    })
    result = module.EasyMultiTrackProject.execute(**inputs)
    graph = result.expand
    if continuity == "context":
        motion = _graph_node(result, "easy MiniMaxH3MotionContextHard")
        assert "masked_hold" not in motion["inputs"]
        assert "geiru_drop" not in motion["inputs"]
    assert all("geiru_source" not in node["inputs"] for node in graph.values())
    expected_generated = {120: 124, 125: 141, 124: 124}[duration]
    conditioning = [n for node_id, n in graph.items()
                    if n["class_type"] == "easy minimaxH3ToVideo"
                    and "second_pass_conditioning" not in node_id]
    for index, node in enumerate(conditioning):
        length = node["inputs"]["length"]
        if index == 1 and continuity != "shot":
            span = graph[length[0]]
            assert span["class_type"] == "easy h3ContextSampleSpan"
            assert span["inputs"]["valid_frames"] == duration
            assert span["inputs"]["preserve_source_timing"] is True
            assert span["inputs"]["requested_overlap"] == 22
            assert length[1] == 0
        else:
            assert length == expected_generated
        if track_type == "video":
            assert node["inputs"]["locked_video_timing_frames"] == expected_generated
        else:
            assert "locked_video_timing_frames" not in node["inputs"]
    trims = [
        n for n in graph.values()
        if n["class_type"] == "easy h3ContextMediaTrim"
        and not n["inputs"].get("phase_align_video_encode")
    ]
    direct_count = (2 if continuity == "shot" else 1) if track_type == "audio" and duration == 124 else 0
    assert len(trims) == (4 - direct_count if sampling == "dual" else 2)
    assert all(n["inputs"]["output_frames"] == duration for n in trims)
    assert all(
        n["inputs"].get("fit_video_duration", False) is (track_type == "video")
        for n in trims
    )
    saves = [n for n in graph.values() if n["class_type"] == "easy saveVideo"]
    assert len(saves) == 2
    for node in saves:
        trim = graph[node["inputs"]["input_mode.images"][0]]
        assert trim["inputs"]["output_frames"] == duration
        selector = graph[node["inputs"]["input_mode.audio"][0]]
        assert selector["class_type"] == "easy h3LockedAudioSelect"
        assert selector["inputs"]["locked_audio"] == {"prepared_locked_audio": True}
    # Every delivered segment, including the initial shot, supplies fresh context.
    encodes = [n for n in graph.values() if n["class_type"] == "VAEEncode"
               and "hires_context" in n["inputs"]["pixels"][0]]
    assert len(encodes) == 2 - direct_count


def test_audio_locked_context_mv_delivers_exact_timeline_spans(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("single"))
    info = inputs["tracks_info"][0]
    durations = [187, 185, 197, 223, 203, 191, 228, 204, 195, 222, 209]
    cursor = 0
    task_segments = []
    for duration in durations:
        task_segments.append({
            "start_frame": cursor,
            "end_frame": cursor + duration,
            "content": {
                "task_mode": "default",
                "continuity_mode": "context",
            },
        })
        cursor += duration
    info["tracks"][0]["segments"] = task_segments
    info["tracks"].append({
        "type": "audio",
        "audio_locked": True,
        "segments": [{
            "start_frame": 0,
            "end_frame": cursor,
            "content": {"media_type": "audio"},
        }],
    })

    result = module.EasyMultiTrackProject.execute(**inputs)

    delivery_trims = sorted(
        (
            node for node in result.expand.values()
            if node["class_type"] == "easy h3ContextMediaTrim"
            and not node["inputs"].get("phase_align_video_encode")
        ),
        key=lambda node: node["_meta"]["easy_media_segment"],
    )
    assert [node["inputs"]["output_frames"] for node in delivery_trims] == durations
    assert all("fit_video_duration" not in node["inputs"] for node in delivery_trims)
    assert sum(node["inputs"]["output_frames"] for node in delivery_trims) == 2244


def test_audio_lock_priority_keeps_locked_video_timing(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("single"))
    info = inputs["tracks_info"][0]
    info["tracks"][0]["segments"][0]["end_frame"] = 125
    info["tracks"].extend([
        {
            "type": "video",
            "audio_locked": True,
            "segments": [{
                "start_frame": 0,
                "end_frame": 125,
                "content": {"media_type": "video"},
            }],
        },
        {
            "type": "audio",
            "audio_locked": True,
            "segments": [{
                "start_frame": 0,
                "end_frame": 125,
                "content": {"media_type": "audio"},
            }],
        },
    ])

    result = module.EasyMultiTrackProject.execute(**inputs)

    conditioning = _graph_node(result, "easy minimaxH3ToVideo")
    assert conditioning["inputs"]["length"] == 141
    audio_lock = _graph_node(result, "easy minimaxH3AudioLock")
    assert audio_lock["inputs"]["audio"] == {"prepared_locked_audio": True}


@pytest.mark.parametrize("track_type,locked,audio_only,preserves_timing,fits_video", [
    ("video", False, False, False, False),
    ("audio", False, False, False, False),
    ("audio", True, False, True, False),
    ("video", True, False, True, True),
    ("video", True, True, False, False),
    ("audio", True, True, False, False),
])
@pytest.mark.parametrize("duration", [120, 125, 131])
def test_source_timing_policy_leaves_other_tasks_unchanged(
    monkeypatch, track_type, locked, audio_only, preserves_timing, fits_video, duration,
):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(sampling_mode=_h3_sampling_mode("single"))
    info = inputs["tracks_info"][0]
    info["tracks"][0]["segments"][0]["end_frame"] = duration
    if audio_only:
        info.update(width=32, height=32)
    info["tracks"].append({
        "type": track_type, "audio_locked": locked,
        "segments": [{"start_frame": 0, "end_frame": duration,
                      "content": {"media_type": track_type}}],
    })
    result = module.EasyMultiTrackProject.execute(**inputs)
    length = _graph_node(result, "easy minimaxH3ToVideo")["inputs"]["length"]
    if preserves_timing:
        assert length == module._align_frame_count(duration)
        trims = [
            node for node in result.expand.values()
            if node["class_type"] == "easy h3ContextMediaTrim"
            and not node["inputs"].get("phase_align_video_encode")
        ]
        assert len(trims) == 1
        assert trims[0]["inputs"]["output_frames"] == duration
        assert trims[0]["inputs"].get("fit_video_duration", False) is fits_video
    else:
        assert isinstance(length, list)
        assert length[1] == 3
        assert result.expand[length[0]]["class_type"] == "easy multiTrackTaskOutput"
        assert not any(
            node["class_type"] == "easy h3ContextMediaTrim"
            for node in result.expand.values()
        )


@pytest.mark.parametrize("duration", [120, 125, 124])
@pytest.mark.parametrize("prefix", [0, 22])
def test_video_locked_trim_fits_full_generated_span_without_dropping_tail(
    monkeypatch, duration, prefix,
):
    module = _load_minimax_node(monkeypatch)
    generated = module._align_frame_count(duration) + (34 if prefix else 0)
    images = torch.arange(generated, dtype=torch.float32).reshape(-1, 1, 1, 1)
    audio = {"waveform": torch.arange(generated * 2).reshape(1, 1, -1), "sample_rate": 48}
    result = module.EasyH3ContextMediaTrim.execute(
        images,
        audio,
        trim_frames=prefix,
        output_frames=duration,
        pad_audio=False,
        fit_video_duration=True,
        fps=24,
    )
    available = images[prefix:]
    expected_indexes = torch.linspace(0, len(available) - 1, duration).round().long()
    assert torch.equal(result.values[0], available.index_select(0, expected_indexes))
    assert result.values[0][0].item() == images[prefix].item()
    assert result.values[0][-1].item() == images[-1].item()
    assert torch.equal(result.values[1]["waveform"], audio["waveform"][..., prefix * 2:(prefix + duration) * 2])


def test_audio_locked_trim_discards_generated_tail_without_time_compression(
    monkeypatch,
):
    module = _load_minimax_node(monkeypatch)
    duration = 187
    prefix = 22
    generated = module._align_frame_count(duration) + 34
    images = torch.arange(generated, dtype=torch.float32).reshape(-1, 1, 1, 1)
    audio = {
        "waveform": torch.arange(generated * 2).reshape(1, 1, -1),
        "sample_rate": 48,
    }

    result = module.EasyH3ContextMediaTrim.execute(
        images,
        audio,
        trim_frames=prefix,
        output_frames=duration,
        pad_audio=False,
        fps=24,
    )

    assert torch.equal(result.values[0], images[prefix:prefix + duration])
    assert result.values[0][-1].item() == images[prefix + duration - 1].item()
    assert result.values[0][-1].item() != images[-1].item()
    assert torch.equal(
        result.values[1]["waveform"],
        audio["waveform"][..., prefix * 2:(prefix + duration) * 2],
    )


@pytest.mark.parametrize("track_type", ["video"])
def test_audio_lock_first_pass_checkpoint_keeps_full_sampling_latent(monkeypatch, track_type):
    module = _load_minimax_node(monkeypatch)
    inputs = _h3_project_inputs(
        sampling_mode=_h3_sampling_mode("dual", **{"1st_pass_only": True}),
    )
    info = inputs["tracks_info"][0]
    info["tracks"][0]["segments"][0]["end_frame"] = 125
    info["tracks"].append({
        "type": track_type, "audio_locked": True,
        "segments": [{"start_frame": 0, "end_frame": 125,
                      "content": {"media_type": track_type}}],
    })
    result = module.EasyMultiTrackProject.execute(**inputs)
    artifact = _graph_node(result, "easy h3ProjectArtifact")["inputs"]
    assert artifact["sampling_pass"] == "first"
    checkpoint = artifact["context_latent"]
    assert result.expand[checkpoint[0]]["class_type"] == "SamplerCustomAdvanced"
    assert checkpoint[1] == 1
    # The clean low context is still used for continuing the next segment.
    low = artifact["context_latent_low"]
    low_trim = result.expand[low[0]]
    assert low_trim["class_type"] == "easy h3MotionContextLatentTrim"
    assert result.expand[low_trim["inputs"]["latent"][0]]["class_type"] == "LTXVConcatAVLatent"


def test_minimax_prompt_override_node_serializes_ordered_prompts(monkeypatch):
    module = _load_minimax_node(monkeypatch)
    result = module.EasyMinimaxPromptOverride.execute(
        {
            "prompt_1": "second prompt",
            "prompt_0": "@图片1 first prompt",
            "prompt_2": None,
        },
        duration="10,5,10",
        generation_type="r2v,i2v,l2v",
        continuity_mode="shot,context,context_swap",
        system_prompt="custom system prompt",
        video_track_lock=1,
        audio_track_lock=2,
    )

    payload = json.loads(result.values[0])
    assert payload["type"] == "minimax_prompt_override"
    assert payload["prompts"] == ["@图片1 first prompt", "second prompt"]
    assert payload["duration"] == "10,5,10"
    assert payload["generation_type"] == "r2v,i2v,l2v"
    assert payload["continuity_mode"] == "shot,context,context_swap"
    assert payload["system_prompt"] == "custom system prompt"
    assert payload["video_track_lock"] == 1
    assert payload["audio_track_lock"] == 2


def test_minimax_prompt_override_node_has_complete_chinese_localization():
    node_defs = json.loads(
        (Path(__file__).parents[1] / "locales" / "zh" / "nodeDefs.json").read_text()
    )
    translation = node_defs["easy minimaxPromptOverride"]

    assert translation["display_name"] == "MiniMax 提示词覆盖"
    assert set(translation["inputs"]) == {
        "prompts",
        "duration",
        "generation_type",
        "continuity_mode",
        "system_prompt",
        "video_track_lock",
        "audio_track_lock",
    }
    assert translation["inputs"]["duration"]["name"] == "生成时长"
    assert translation["inputs"]["generation_type"]["name"] == "生成类型"
    assert translation["inputs"]["continuity_mode"]["name"] == "衔接模式"
    assert translation["inputs"]["system_prompt"]["name"] == "系统提示词"
    assert translation["inputs"]["video_track_lock"]["name"] == "视频轨锁定"
    assert translation["inputs"]["audio_track_lock"]["name"] == "音频轨锁定"
    assert translation["outputs"] == {"0": {"name": "提示词覆盖"}}


@pytest.mark.parametrize("valid_end, reuse", [(39, True), (38, False)])
def test_joint_artifact_reuses_only_aligned_render_context(monkeypatch, tmp_path, valid_end, reuse):
    module = _load_minimax_node(monkeypatch)
    project_dir = tmp_path / "easy_media" / "projects" / "demo"
    project_dir.mkdir(parents=True)
    staged = project_dir / ".staging_video_0.mp4"
    staged.write_bytes(b"video")
    full = _h3_context_latent(video_steps=17)
    tail = module.extract_direct_context_latent(full, 39, 22)
    module.EasyH3ProjectArtifact.execute(
        project_name="demo", project_save="new", segment_index=0, context_latent=tail,
        video_path=f"output/{staged.relative_to(tmp_path)}", render_latent=full,
        conditioning=[[torch.ones(1), {"test": True}]],
        tracks_info=_h3_project_inputs()["tracks_info"][0], render_valid_frames=valid_end,
        joint_metadata=json.dumps({"sampling_mode": "single", "direct_latent_context_extractable": True}),
    )
    segment = json.loads((project_dir / "project.json").read_text())["segments"]["0"]
    generation = segment["generations"][str(segment["active_generation"])]
    assert (project_dir / generation["render_conditioning"]).is_file()
    assert ("context_latent" not in generation) == reuse
    assert bool(list(project_dir.glob("context_latent_*.safetensors"))) != reuse
    restored = module.EasyH3ProjectContextLatentLoad.execute("demo", 0).values[0]
    for actual, expected in zip(restored["samples"].unbind(), tail["samples"].unbind()):
        torch.testing.assert_close(actual, expected)


def _tela_inputs():
    inputs = _h3_project_inputs(project_name=["tela"], sampling_plan=["light"], project_save=["new"])
    info = inputs["tracks_info"][0]
    info["width"] = 1376
    segment = info["tracks"][0]["segments"][0]
    segment["end_frame"] = 240
    segment["content"].update(task_mode="ref", images=[{"media_index": 0}])
    inputs["model_loader"] = [{"engine": dict(kind="tela", version=1, profile="local",
                                              model_id="h3", two_stage_policy="strict",
                                              warnings=[], loras=[])}]
    return inputs


def _add_tela_lock(inputs, start, end):
    track = dict(type="audio", audio_locked=True, segments=[
        dict(start_frame=start, end_frame=end, content={"media_type": "audio"}),
    ])
    inputs["tracks_info"][0]["tracks"].append(track)
    return track


@pytest.mark.parametrize("mode", ["single", "dual", "selflift"])
def test_tela_audio_lock_uses_only_the_active_shot(monkeypatch, mode):
    import base64
    import soundfile as sf

    project = _load_minimax_node(monkeypatch)._project_module
    sdk = import_module("easy_media.utils.tela_sdk")
    inputs = _with_context_windows(_tela_inputs(), [124, 125], ["shot", "shot"])
    inputs.update(segment_count=[-1], sampling_mode=[mode], upscale_model=["up.safetensors"])
    loader = inputs["model_loader"][0]
    loader["engine"]["two_stage_policy"] = "tela_shared"
    _add_tela_lock(inputs, 124, 249)
    result = project.EasyMultiTrackProject.execute(**inputs)
    graph = result.expand
    tasks = [n["inputs"] for n in graph.values() if n["class_type"] == "easy telaTask"]
    assert "locked_audio" not in tasks[0]
    segment = graph[tasks[1]["locked_audio"][0]]["inputs"]
    assert tasks[1]["locked_audio"][1] == 8 and result.values[1] == [segment["project_static"][0], 8]
    assert (segment["task_start_frame"], segment["task_duration_frames"]) == (124, 125)
    assert [n["inputs"]["timeline_frames"] for n in graph.values()
            if n["class_type"] == "easy telaArtifact"] == [0, 125]

    waveform = torch.full((1, 1, 249000), -0.5)
    waveform[..., 124000:] = 0.25
    audio = import_module("easy_media.utils.multitrack")._trim_track_audio(
        dict(waveform=waveform, sample_rate=24000), segment["task_start_frame"],
        segment["task_duration_frames"], segment["fps"])
    args = ([loader], [dict(tasks[1]["plan"], turbo=True)], ["shot"], [124], [torch.zeros(1, 8, 8, 3)])
    execute = project.EasyTelaTask.execute
    task, refs = execute(*args, audios=[None], locked_audio=[audio]).values
    payload, _ = sdk.build_request(loader["engine"], task, refs)
    assert payload["audio"] == "forced" and payload["frames"] == 141 and len(payload["audios"]) == 1
    samples, rate = sf.read(BytesIO(base64.b64decode(payload["audios"][0]["data"].split(",")[1])))
    assert rate == 24000 and len(samples) == 125000 and (samples == 0.25).all()
    with pytest.raises(ValueError, match="未读取到锁定音频"):
        execute(*args, locked_audio=[None])
    with pytest.raises(ValueError, match="独立参考音频"):
        execute(*args, audios=[audio], locked_audio=[audio])
    for sounds in [(), (b"one", b"two")]:
        with pytest.raises(ValueError, match="一条独立音轨"):
            sdk.build_request(loader["engine"], task, (sdk.References(audios=sounds),))


@pytest.mark.parametrize("start,expected", [(0, "forced"), (124, "forced:5167ms-10333ms")])
def test_tela_window_audio_lock_shares_one_wav(monkeypatch, start, expected):
    project = _load_minimax_node(monkeypatch)._project_module
    sdk = import_module("easy_media.utils.tela_sdk")
    inputs = _with_context_windows(_tela_inputs(), [124, 124], ["shot", "context_window"])
    _add_tela_lock(inputs, start, 248)
    loader = inputs["model_loader"][0]
    graph = project.EasyMultiTrackProject.execute(**inputs).expand
    first, second = [n["inputs"] for n in graph.values() if n["class_type"] == "easy telaTask"]
    prep = graph[first["locked_audio"][0]]["inputs"]
    assert prep["task_duration_frames"] == 248 and prep["window_audio_ranges"] == [(start, 248, "audio")]
    assert "locked_audio" not in second
    audio = dict(waveform=torch.full((1, 1, 248000), 0.25), sample_rate=24000)
    image = torch.zeros(1, 8, 8, 3)
    execute = project.EasyTelaTask.execute
    task, refs = execute([loader], [dict(first["plan"], turbo=True)], ["one"], [124],
                         [image], locked_audio=[audio]).values
    task, refs = execute([loader], [dict(second["plan"], turbo=True)], ["two"], [124],
                         [image + 1], prior_task=[task], prior_refs=[refs]).values
    payload, _ = sdk.build_request(loader["engine"], task, refs)
    assert payload["audio"] == expected and len(payload["audios"]) == 1
    assert "window" not in payload["audios"][0] and payload["frames"] == 260
    assert payload["prompt"] == "one || two"
    for invalid in ["forced:5ms-1ms", "forced:0ms-20000ms", "track.wav"]:
        with pytest.raises(ValueError, match="音频"):
            sdk.build_request(loader["engine"], dict(task, audio=invalid), refs)


def test_tela_video_lock_uses_soundtrack_when_available(monkeypatch):
    project = _load_minimax_node(monkeypatch)._project_module
    sdk = import_module("easy_media.utils.tela_sdk")
    inputs = _tela_inputs()
    video = _add_tela_lock(inputs, 0, 240)
    video["type"] = video["segments"][0]["content"]["media_type"] = "video"
    result = project.EasyMultiTrackProject.execute(**inputs)
    node = _graph_node(result, "easy telaTask")["inputs"]
    loader = inputs["model_loader"][0]
    args = ([loader], [dict(node["plan"], turbo=True)], ["shot"], [243], [torch.zeros(1, 8, 8, 3)])
    audio = dict(waveform=torch.full((1, 1, 240000), 0.25), sample_rate=24000)
    for source, mode in [(audio, "forced"), (None, "generate")]:
        task, refs = project.EasyTelaTask.execute(*args, locked_audio=[source]).values
        payload, _ = sdk.build_request(loader["engine"], task, refs)
        assert payload["audio"] == mode
        assert len(payload.get("audios", [])) == (1 if source else 0)


def test_tela_audio_lock_guards(monkeypatch):
    project = _load_minimax_node(monkeypatch)._project_module
    inputs = _with_context_windows(_tela_inputs(), [124] * 3, ["shot", "context_window", "context_window"])
    track = _add_tela_lock(inputs, 0, 124)
    track["muted"] = True
    result = project.EasyMultiTrackProject.execute(**inputs)
    assert result.values[1] is None
    assert "locked_audio" not in _graph_node(result, "easy telaTask")["inputs"]
    track["muted"] = False
    with pytest.raises(ValueError, match="Single"):
        project.EasyMultiTrackProject.execute(**inputs, sampling_mode=["dual"])
    track["segments"].append(dict(start_frame=248, end_frame=372, content={"media_type": "audio"}))
    with pytest.raises(ValueError, match="连续音频"):
        project.EasyMultiTrackProject.execute(**inputs)
    track["type"] = track["segments"][0]["content"]["media_type"] = "video"
    result = project.EasyMultiTrackProject.execute(**inputs)
    first = _graph_node(result, "easy telaTask")["inputs"]
    assert first["plan"]["audio"] == "forced:0ms-5167ms"
    assert result.expand[first["locked_audio"][0]]["inputs"]["window_audio_ranges"] == [(0, 124, "video")]


@pytest.mark.parametrize("continuity", ["shot", "context_window"])
def test_tela_locked_video_soundtrack_and_audio_priority(monkeypatch, continuity):
    project = _load_minimax_node(monkeypatch)._project_module
    inputs = _with_context_windows(_tela_inputs(), [125, 125], ["shot", continuity])
    inputs["segment_count"] = [-1]
    video = _add_tela_lock(inputs, 0, 250)
    video["type"] = video["segments"][0]["content"]["media_type"] = "video"
    _add_tela_lock(inputs, 125, 250)
    graph = project.EasyMultiTrackProject.execute(**inputs).expand
    first, second = [n["inputs"] for n in graph.values() if n["class_type"] == "easy telaTask"]
    assert first["plan"]["audio"] == second["plan"]["audio"] == "forced"
    assert first["videos"][1] == 6
    ranges = graph[first["locked_audio"][0]]["inputs"]["window_audio_ranges"]
    if continuity == "shot":
        assert ranges == [(0, 125, "video")]
        assert graph[second["locked_audio"][0]]["inputs"]["task_start_frame"] == 125
    else:
        assert ranges == [(0, 125, "video"), (125, 250, "audio")]
        assert "locked_audio" not in second

    video["muted"] = True
    graph = project.EasyMultiTrackProject.execute(**inputs).expand
    first = next(n["inputs"] for n in graph.values() if n["class_type"] == "easy telaTask")
    if continuity == "shot":
        assert "locked_audio" not in first and first["plan"]["total_frames"] == 141
    else:
        assert first["plan"]["audio"] == "forced:5208ms-10417ms"


@pytest.mark.parametrize("mode,source,target", [
    ("single", [1376, 768], [1376, 768]),
    ("dual", [1376, 768], [1920, 1088]),
    ("selflift", [832, 448], [1376, 768]),
])
def test_tela_expansion(monkeypatch, tmp_path, mode, source, target):
    project = _load_minimax_node(monkeypatch)._project_module
    inputs = _tela_inputs()
    loader = inputs["model_loader"][0]
    loader["engine"]["two_stage_policy"] = "tela_shared"
    prompt = {
        "11": {"class_type": "fast h3Loader", "inputs": {"开始加载": ["26", 0]}},
        "26": {"class_type": "fast telaConfig", "inputs": {"enabled": True, "two_stage_policy": "共用主分支"}},
        "10": {"class_type": "fast lorasLoader", "inputs": {"模型加载器": ["11", 0]}},
    }
    monkeypatch.setattr(project.EasyMultiTrackProject, "hidden", types.SimpleNamespace(
        unique_id=["24"], prompt=[prompt]), raising=False)
    monkeypatch.setattr(project, "detect_turbo_lora_from_prompt", lambda *_: types.SimpleNamespace(is_turbo=True))
    inputs.update(model_loader=[["10", 0]], model_loader_2nd=[["21", 0]], sampling_mode=[mode],
                  upscale_by=[1.4], upscale_model=["up.safetensors"], seed=[2**62 + 1])
    output = project.EasyMultiTrackProject.execute(**inputs)
    assert output.values[2:] == (1, 1)
    graph = output.expand
    nodes = {node["class_type"]: (key, node["inputs"]) for key, node in graph.items()}
    assert len(graph) == 7
    assert nodes["easy telaRelease"][1]["project_name"] == [nodes["easy telaArtifact"][0], 0]
    assert nodes["easy telaRender"][1]["refs"] == [nodes["easy telaTask"][0], 1]
    assert nodes["easy telaTask"][1]["images"] == [nodes["easy multiTrackTaskOutput"][0], 4]
    assert nodes["easy telaTask"][1]["audios"] == [nodes["easy multiTrackTaskOutput"][0], 5]
    assert nodes["easy telaTask"][1]["videos"] == [nodes["easy multiTrackTaskOutput"][0], 6]
    assert "second" not in nodes["easy telaTask"][1]
    plan = nodes["easy telaTask"][1]["plan"]
    task = project.EasyTelaTask.execute([loader], [plan], ["example"], [243], [torch.zeros(1, 16, 16, 3)]).values[0]
    assert task["input_size"] == source and task["output_size"] == target
    assert task["seed"] == 2**62 + 1 and task["project_node_id"] == "24"
    assert len(task["sigmas"]) == 7
    if mode == "dual":
        assert task["upscale"]["denoise"] == 0.6316
        loader["engine"]["two_stage_policy"] = plan["policy"] = "strict"
        other = {"engine": dict(loader["engine"], loras=[{}], attention={})}
        with pytest.raises(ValueError, match="无法严格匹配 attention"):
            project.EasyTelaTask.execute([loader], [plan], ["example"], [243], [torch.zeros(1, 16, 16, 3)], [other])
    elif mode == "selflift":
        assert task["upscale"]["steps"] == [4, 2] and task["sampler"] == "euler"
    else:
        assert task["upscale"] is None
    assert not list(tmp_path.rglob("project.json"))


@pytest.mark.parametrize("mode", ["context", "context_drift", "context_window"])
def test_tela_context_fails_before_writes(monkeypatch, tmp_path, mode):
    project = _load_minimax_node(monkeypatch)._project_module
    inputs = _tela_inputs()
    inputs["tracks_info"][0]["tracks"][0]["segments"][0]["content"]["continuity_mode"] = mode
    with pytest.raises(ValueError, match="窗口"):
        project.EasyMultiTrackProject.execute(**inputs)
    assert not list(tmp_path.rglob("project.json"))


def test_tela_artifact_preserves_active_version_on_failure(monkeypatch, tmp_path):
    module = _load_minimax_node(monkeypatch)
    video = types.ModuleType("easy_media.utils.video")
    monkeypatch.setitem(sys.modules, "easy_media.utils.video", video)
    video.ffprobe_info = lambda _: dict(has_audio=True, has_video=True, width=1376, height=768,
                                        frame_count=243, fps=24)
    inputs = _tela_inputs()
    staged = tmp_path / "easy_media" / ".tela-staging" / ("a" * 32 + "-" + "b" * 64 + ".mp4")
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"video")
    task = dict(output_size=[1376, 768], segment_index=0, sampling_mode="single", frames=243, seed=33)
    result = dict(version=1, job_id="test-job", staged_path=str(staged.relative_to(tmp_path)))
    save = module.EasyTelaArtifact.execute
    args = ("tela", inputs["tracks_info"][0], task, result)
    save(*args)
    manifest = tmp_path / "easy_media/projects/tela/project.json"
    before = manifest.read_bytes()
    generation = json.loads(before)["segments"]["0"]["generations"]["1"]
    assert "context_latent" not in generation and generation["video"] == "video_0_1.mp4"
    # Reuse the same project at a different resolution, including graph expansion.
    info = inputs["tracks_info"][0]
    info.update(width=832, height=448)
    module._project_module.EasyMultiTrackProject.execute(**inputs)
    task["output_size"] = [832, 448]
    video.ffprobe_info = lambda _: dict(has_audio=True, has_video=True, width=832, height=448,
                                        frame_count=243, fps=24)
    staged.write_bytes(b"resized")
    save(*args)
    before = manifest.read_bytes()
    saved = json.loads(before)
    assert (saved["width"], saved["height"]) == (832, 448)
    assert saved["segments"]["0"]["active_generation"] == 2
    assert saved["segments"]["0"]["generations"]["1"] == generation
    assert (manifest.parent / "video_0_1.mp4").read_bytes() == b"video"
    staged.write_bytes(b"broken")
    video.ffprobe_info = lambda _: {}
    with pytest.raises(RuntimeError, match="test-job"):
        save(*args)
    assert not staged.exists() and manifest.read_bytes() == before


@pytest.mark.parametrize("fps,frames,timeline", [(24, 24, 0), (24, 141, 125), (12.5, 65, 63), (25, 126, 125)])
def test_tela_video_round_trip(monkeypatch, tmp_path, fps, frames, timeline):
    import shutil
    import subprocess

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Requires FFmpeg and ffprobe")
    module = _load_minimax_node(monkeypatch)
    monkeypatch.delitem(sys.modules, "easy_media.utils.video", raising=False)
    video = import_module("easy_media.utils.video")
    info = dict(_tela_inputs()["tracks_info"][0], width=128, height=96)
    if fps != 24:
        info.update(format="Magi", frame_rate=fps)
        info["tracks"][0]["segments"][0]["end_frame"] = timeline
    elif timeline:
        _add_tela_lock({"tracks_info": [info]}, 0, timeline)
    staged = tmp_path / "easy_media" / ".tela-staging" / ("a" * 32 + "-" + "b" * 64 + ".mp4")
    staged.parent.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=size=128x96:rate={fps}",
                    "-f", "lavfi", "-i", "sine=frequency=440", "-t", str(frames / fps), "-c:v", "mpeg4",
                    "-c:a", "aac", str(staged)], check=True)
    task = dict(fps=fps, output_size=[128, 96], segment_index=0, sampling_mode="single", frames=frames, seed=33)
    result = dict(version=1, job_id="test-job", staged_path=str(staged.relative_to(tmp_path)))
    module.EasyTelaArtifact.execute("roundtrip", info, task, result, timeline_frames=timeline)
    composed = module._project_module.compose_h3_project_video("roundtrip")
    try:
        probe = video.ffprobe_info(str(composed))
        assert probe["fps"] == fps and probe["has_audio"] and probe["frame_count"] == (timeline or frames)
    finally:
        composed.unlink(missing_ok=True)


@pytest.mark.parametrize(("enabled", "policy", "expected"), [
    (False, "共用主分支", None),
    (True, "严格匹配", "strict"),
    (True, "共用主分支", "tela_shared"),
])
def test_tela_fastuse_prompt_fields(monkeypatch, enabled, policy, expected):
    project = _load_minimax_node(monkeypatch)._project_module
    graph = {
        "1": {"class_type": "fast h3Loader", "inputs": {"开始加载": ["2", 0]}},
        "2": {"class_type": "fast telaConfig", "inputs": {"启用Tela": enabled, "两阶段策略": policy}},
    }
    assert project.tela_policy(["1", 0], graph) == expected


def test_tela_split_and_loader_guards(monkeypatch):
    project = _load_minimax_node(monkeypatch)._project_module
    inputs = _tela_inputs()
    loader = inputs["model_loader"][0]
    graph = {"1": {"class_type": "fast h3Loader", "inputs": {"开始加载": ["2", 0]}},
             "2": {"class_type": "fast telaConfig", "inputs": {"enabled": False}}}
    assert project.tela_policy(["1", 0], graph) is None
    graph["2"]["inputs"]["enabled"] = True
    assert project.tela_policy(["1", 0], graph) == "strict"
    with pytest.raises(ValueError, match="v1"):
        project.tela_policy({"engine": {"kind": "tela", "version": 2}}, {})
    with pytest.raises(ValueError, match="一个镜头"):
        project.EasyTelaTask.execute([loader], [{}], ["one", "two"], [243], [])

    helper = sys.modules["easy_media.utils.h3_tela"]
    monkeypatch.setattr(helper, "select_h3_preset", lambda *_: dict(
        sampler="euler", sigmas="1,0.8,0.6,0.4,0", split_step=1))
    plan = dict(node="24", index=0, preset="light", turbo=True, mode="dual", policy="strict",
                seed=7, upscaler="up.safetensors", size=[128, 96], target=[256, 192])
    task = helper.tela_task(plan, loader, loader, "test", 243)
    assert task["upscale"] == {"mode": "split", "steps": [1, 3], "model": "up.safetensors"}


def test_tela_window_and_following_shot(monkeypatch):
    project = _load_minimax_node(monkeypatch)._project_module
    inputs = _with_context_windows(_tela_inputs(), [124, 124, 124], ["shot", "context_window", "shot"])
    inputs.update(segment_count=[-1], project_save=["override"])
    loader = inputs["model_loader"][0]
    graph = project.EasyMultiTrackProject.execute(**inputs).expand
    assert not any(n["class_type"].startswith("fast ") for n in graph.values())
    tasks = [node["inputs"] for node in graph.values() if node["class_type"] == "easy telaTask"]
    releases = [key for key, node in graph.items() if node["class_type"] == "easy telaRelease"]
    assert len(tasks) == 3 and len(releases) == 2
    assert "prior_task" in tasks[1] and "prior_task" not in tasks[2]
    assert graph[tasks[2]["text"][0]]["inputs"]["task_index"] == 2
    assert any(n["inputs"].get("previous") == [releases[0], 0] for n in graph.values())
    assert [t["plan"]["index"] for t in tasks] == [0, 0, 1]
    assert "window" not in tasks[2]["plan"]

    plan = dict(tasks[0]["plan"], turbo=True)
    image = torch.zeros((1, 16, 16, 3))
    execute = project.EasyTelaTask.execute
    first, first_refs = execute([loader], [plan], ["one"], [124], [image]).values
    task, _ = execute([loader], [plan], ["two"], [124], [image],
                      prior_task=[first], prior_refs=[first_refs]).values
    sdk = import_module("easy_media.utils.tela_sdk")
    payload, warnings = sdk.build_request(loader["engine"], task, b"png")
    assert payload["frames"] == 260 and payload["prompt"] == "one || two"
    assert {"window-frames=124", "window-overlap=39", "window-blend=pin:5"} <= set(payload["options"])
    assert any("pin" in warning for warning in warnings)
    task["sampler"] = "euler"
    assert "window-blend=warmup:4:5" in sdk.build_request(loader["engine"], task, b"png")[0]["options"]
    second, scoped = execute([loader], [plan], ["two"], [124], [image + 1],
                             prior_task=[first], prior_refs=[first_refs]).values
    payload, _ = sdk.build_request(loader["engine"], second, scoped)
    assert [item["window"] for item in payload["refs"]] == ["0", "1"]

    inputs.update(segment_start_number=[2], segment_count=[1])
    graph = project.EasyMultiTrackProject.execute(**inputs).expand
    assert [n["inputs"]["task_index"] for n in graph.values()
            if n["class_type"] == "easy multiTrackTaskOutput"] == [2]


def test_tela_override_restores_previous_video(monkeypatch, tmp_path):
    module = _load_minimax_node(monkeypatch)
    video = types.ModuleType("easy_media.utils.video")
    monkeypatch.setitem(sys.modules, "easy_media.utils.video", video)
    video.ffprobe_info = lambda _: dict(has_audio=True, has_video=True, width=1376, height=768,
                                        frame_count=243, fps=24)
    staged = tmp_path / "easy_media" / ".tela-staging" / ("a" * 32 + "-" + "b" * 64 + ".mp4")
    staged.parent.mkdir(parents=True)
    task = dict(output_size=[1376, 768], segment_index=0, sampling_mode="single", frames=243, seed=33)
    result = dict(version=1, job_id="test-job", staged_path=str(staged.relative_to(tmp_path)))
    save = module.EasyTelaArtifact.execute
    args = ("tela", _tela_inputs()["tracks_info"][0], task, result)
    staged.write_bytes(b"first")
    save(*args)
    target = tmp_path / "easy_media/projects/tela/video_0_1.mp4"
    staged.write_bytes(b"second")
    save(*args, project_save="override")
    assert target.read_bytes() == b"second"

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(module, "_register_h3_generation", fail_write)
    staged.write_bytes(b"third")
    with pytest.raises(RuntimeError, match="disk full"):
        save(*args, project_save="override")
    assert target.read_bytes() == b"second" and not staged.exists()


@pytest.mark.parametrize("status,error,expected", [
    ("failed", {"param": "window-frames", "code": "render_failed",
                "message": "bad window\nsecret-token data:audio/wav;base64,QUJD"}, "window-frames | render_failed | bad window"),
    ("failed", "invalid window size", "invalid window size"),
    ("cancelled", None, "服务端未返回错误详情"),
])
def test_tela_poll_reports_safe_job_error(monkeypatch, status, error, expected):
    _load_minimax_node(monkeypatch)
    sdk = import_module("easy_media.utils.tela_sdk")
    client = sdk.Client({"endpoint": "http://127.0.0.1:8765", "request_timeout_s": 10})
    client.key = "secret-token"
    monkeypatch.setattr(client, "get", lambda *_: {
        "id": "vid_test", "status": status, "error": error, "prompt": "private prompt",
    })
    with pytest.raises(sdk.TelaError) as exc:
        client.wait("vid_test", math.inf, lambda: None, lambda _: None)
    message = str(exc.value)
    assert status in message and expected in message
    assert all(part not in message for part in (client.key, "QUJD", "private prompt", "\n"))


def test_tela_upscaler_registration_merges_latest_profile(monkeypatch, tmp_path):
    _load_minimax_node(monkeypatch)
    profiles = import_module("easy_media.utils.tela_sdk.profiles")
    path = tmp_path / "profiles.json"
    monkeypatch.setenv("TELA_PROFILES_FILE", str(path))
    local = dict(id="local", endpoint="http://localhost:8080")
    config = dict(profiles=[local, dict(id="other", endpoint="http://localhost:8081")])
    path.write_text(json.dumps(config))
    active = profiles.profile("local")
    local["latent_upscalers"] = ["existing.safetensors"]
    path.write_text(json.dumps(config))
    for _ in range(2):
        profiles.register_upscaler(active, "up.safetensors")
    local["latent_upscalers"].append("up.safetensors")
    assert json.loads(path.read_text()) == config


@pytest.mark.parametrize("audio_mode, dual, version, client_id, magi, expect_preview", [
    ("generate", False, "0.5.23", "client-a", False, False),
    ("forced", False, "0.5.26", None, False, False),
    ("generate", True, "0.5.26", "client-a", False, True),
    ("generate", False, "0.6.3", "client-a", True, False),
    ("generate", False, "0.6.4", "client-a", True, True),
])
def test_easy_tela_sdk_owns_video_job(
    monkeypatch, tmp_path, caplog, audio_mode, dual, version, client_id, magi, expect_preview,
):
    import base64
    import zlib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    project = _load_minimax_node(monkeypatch)._project_module
    monkeypatch.setattr(project.folder_paths, "models_dir", str(tmp_path), raising=False)
    monkeypatch.setattr(sys.modules["comfy.model_management"], "throw_exception_if_processing_interrupted",
                        lambda: None, raising=False)
    events = []
    transport = sys.modules["server"].PromptServer.instance
    transport.client_id = client_id
    transport.last_node_id = "24.0.telaRender"
    transport.send_sync = lambda *args: events.append(args)
    monkeypatch.setitem(sys.modules, "comfy_execution.utils", types.SimpleNamespace(
        get_executing_context=lambda: types.SimpleNamespace(prompt_id="prompt-1")
    ))
    # First PNG advances to seq 2 before the GET. Later frames race completion
    # or are corrupt, and must not prevent the last good update or MP4 download.
    polls = iter([("queued", 0, None), ("in_progress", 20, None), ("in_progress", 37, 1),
                  ("in_progress", 41, 2), ("in_progress", 52, 3), ("in_progress", 52, 3),
                  ("in_progress", 82, 4),
                  ("in_progress", 95, 5), ("completed", 100, None)])
    caplog.set_level("INFO", logger="easy_media.tela")
    continuous = magi and expect_preview
    if continuous:
        # The status sequence can lag the PNG header. A duplicate must not
        # replace the first frame, and subsequent frames must still arrive.
        polls = iter([("queued", 0, None), ("in_progress", 20, 1), ("in_progress", 37, 1),
                      ("in_progress", 41, 1), ("in_progress", 52, 1), ("in_progress", 82, 3),
                      ("in_progress", 95, 4), ("completed", 100, None)])
    previews = iter([1, 1, 2, 3, 4] if continuous else [2, None, 3, 4, 5])
    png = BytesIO()
    Image.new("RGB", (32, 16), "red").save(png, "PNG")
    client_module = import_module("easy_media.utils.tela_sdk.client")
    monkeypatch.setattr(client_module, "time", types.SimpleNamespace(
        monotonic=client_module.time.monotonic, sleep=lambda _: None,
    ))
    calls = []
    payloads = []

    class Handler(BaseHTTPRequestHandler):
        def reply(self, value, status=200, seq=None):
            calls.append((self.command, self.path))
            binary = isinstance(value, bytes)
            data = value if binary else json.dumps(value).encode()
            self.send_response(status)
            if seq:
                self.send_header("Content-Type", "image/png")
                # The second step still carries the first sequence number.
                self.send_header("X-Tela-Preview-Seq", str(1 if continuous and seq == 2 else seq))
                step = seq - 1 if continuous else seq
                self.send_header("X-Tela-Preview-Step", "0" if seq == 5 else str(step))
                self.send_header("X-Tela-Preview-Steps", str(payloads[0]["steps"]) if continuous else "8")
            else:
                self.send_header("Content-Type", "video/mp4" if binary else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/videos/vid_test":
                status, progress, seq = next(polls)
                self.reply({"id": "vid_test", "status": status, "progress": progress,
                            "preview_available": seq is not None, "preview_seq": seq})
                return
            if self.path == "/v1/videos/vid_test/preview":
                seq = next(previews)
                if continuous:
                    frame = BytesIO()
                    Image.new("RGB", (32, 16), (50 * seq, 0, 0)).save(frame, "PNG")
                    self.reply(frame.getvalue(), seq=seq)
                elif seq is None:
                    self.reply({}, 404)
                else:
                    self.reply(b"invalid" if seq == 4 else png.getvalue(), seq=seq)
                return
            self.reply({
                "/readyz": {"ready": True},
                "/health": {"ready": True, "version": version},
                "/v1/models": {"data": [{"id": "magi-2" if magi else "h3"}]},
                "/v1/videos/vid_test/content": b"local fixture",
            }[self.path])

        def do_POST(self):
            payloads.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if "invalid=1" in payloads[-1]["options"]:
                self.reply({"error": {"param": "options", "code": "invalid_value",
                                      "message": "option 'invalid' is not allowed over HTTP secret-token"}}, 400)
                return
            self.reply({"id": "vid_test"})

        def do_DELETE(self):
            self.reply({})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        profile = dict(id="local", mode="external", endpoint=f"http://127.0.0.1:{server.server_port}")
        config = tmp_path / "profiles.json"
        config.write_text(json.dumps({"profiles": [profile]}))
        monkeypatch.setenv("TELA_PROFILES_FILE", str(config))
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            inputs = _tela_inputs()
            loader = inputs["model_loader"][0]
            plan = dict(node="24", index=0, preset="light", turbo=True, mode="single", policy="strict",
                        seed=99717929091005, size=[128, 96], target=[128, 96])
            if magi:
                monkeypatch.setattr(project.EasyMultiTrackProject, "hidden", types.SimpleNamespace(unique_id="24"), raising=False)
                inputs["tracks_info"][0].update(format="Magi", frame_rate=25)
                loader["engine"]["model_id"] = "magi-2"
                graph = project.EasyMultiTrackProject.execute(**inputs).expand
                plan = next(n["inputs"]["plan"] for n in graph.values() if n["class_type"] == "easy telaTask")
                assert plan["family"] == "magi"
            if dual:
                loader["engine"]["spectral"] = "on"
                plan.update(mode="dual", upscaler="up.safetensors", target=[256, 192])
            locked = None
            if audio_mode == "forced":
                plan["audio"] = "forced"
                locked = [dict(waveform=torch.full((1, 1, 124000), 0.25), sample_rate=24000)]
            task, refs = project.EasyTelaTask.execute(
                [loader], [plan], ["shot"], [124], [torch.zeros(2, 32, 32, 3)], locked_audio=locked,
            ).values
            result, = project.EasyTelaRender.execute(loader, task, refs).values
            if dual:
                assert "latent-upscaler=up.safetensors:denoise=0.6316:size=256x192" in payloads[0]["options"]
                assert "sampler=euler" in payloads[0]["options"]
                assert not any(o.startswith("spectral=") for o in payloads[0]["options"])
                profile["latent_upscalers"] = ["up.safetensors"]
            assert json.loads(config.read_text()) == {"profiles": [profile]}
            bar = _ProgressBar.instances[-1]
            assert bar.total == 100
            assert [value for value, _ in bar.updates] == [0, 20, 37, 41, 52, 82, 95, 100]
            if expect_preview:
                assert payloads[0]["preview"] is True
                assert calls.count(("GET", "/v1/videos/vid_test/preview")) == 5
                if continuous:
                    # A delayed sampling PNG at 95% still represents step four.
                    assert [event[1]["step"] for event in events] == [1, 2, 3, 4]
                    assert len({event[1]["image"] for event in events}) == 4
                    step_logs = [msg for msg in caplog.messages if msg.startswith("Tela vid_test preview seq=")]
                    assert step_logs == [
                        f"Tela vid_test preview seq={seq} step={step}/{payloads[0]['steps']} progress={pct}%"
                        for step, (seq, pct) in enumerate([(1, 20), (1, 52), (3, 82), (4, 95)], 1)
                    ]
                    assert "Tela vid_test progress=37% preview seq=1 无新预览" in caplog.messages
                else:
                    assert [event[1]["step"] for event in events] == [3, 4, 8]
                for name, data, sid in events:
                    assert name == "easy_media.sampling_preview" and sid == client_id
                    assert data["node_id"] == data["display_node_id"] == "24"
                    assert data["prompt_id"] == "prompt-1" and data["segment_index"] == 0
                    assert data["total"] == (payloads[0]["steps"] if continuous else 8)
                    assert data["sampling_pass"] == "tela"
                    assert data["frame_count"] == 1 and data["fps"] is None
                    jpeg = base64.b64decode(data["image"])
                    assert "images" not in data
                    assert data["jpeg_crc32"] == f"{zlib.crc32(jpeg):08x}"
                    assert Image.open(BytesIO(jpeg)).size == (32, 16)
            else:
                assert "preview" not in payloads[0]
                assert not events and not any(path.endswith("/preview") for _, path in calls)
            assert payloads[0]["options"][0] == "lora=none"
            assert payloads[0]["audio"] == audio_mode
            if locked:
                assert len(payloads[0]["audios"]) == 1
                assert payloads[0]["audios"][0]["data"].startswith("data:audio/wav;base64,")
            else:
                assert "audios" not in payloads[0]
            assert len(payloads[0]["refs"]) == 2
            assert (tmp_path / result["staged_path"]).read_bytes() == b"local fixture"
            assert len(payloads) == 1 and payloads[0]["seed"] == plan["seed"]
            assert payloads[0]["refs"][0]["data"].startswith("data:image/png;base64,")
            assert not any(method == "DELETE" for method, _ in calls)
            assert project.EasyTelaRelease.execute(result, "demo").values == ("demo",)
            assert calls[-1] == ("DELETE", "/v1/videos/vid_test")
            sdk = import_module("easy_media.utils.tela_sdk")
            client = sdk.Client(sdk.profile("local"))
            client.key = "secret-token"
            with pytest.raises(sdk.TelaError, match="HTTP 400.*options.*invalid_value.*not allowed") as exc:
                client.submit({"options": ["invalid=1"]})
            assert client.key not in str(exc.value)
            assert len(payloads) == 2
        finally:
            server.shutdown()
            worker.join()


def test_tela_mixed_references(monkeypatch, tmp_path):
    import base64
    import shutil
    import subprocess
    import soundfile as sf

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Requires FFmpeg and ffprobe")
    project = _load_minimax_node(monkeypatch)._project_module
    sdk = import_module("easy_media.utils.tela_sdk")
    inputs = _tela_inputs()
    info = inputs["tracks_info"][0]
    info["tracks"][0]["segments"][0]["content"].update(
        images=[{"media_index": i} for i in range(3)], ref_image_size="max")
    for kind in ("audio", "video", "audio", "video"):
        info["tracks"].append(dict(type=kind, segments=[dict(start_frame=0, end_frame=24, content={})]))
    graph = project.EasyMultiTrackProject.execute(**inputs).expand
    plan = next(n["inputs"]["plan"] for n in graph.values() if n["class_type"] == "easy telaTask")
    plan["turbo"] = True
    assert plan["ref_image_size"] == "max"
    loader = inputs["model_loader"][0]
    images = [torch.stack([torch.zeros(8, 16, 3), torch.ones(8, 16, 3)]), torch.ones(1, 20, 14, 3)]
    audio = [dict(waveform=torch.full((1, 1, 1600), v), sample_rate=16000) for v in (0.25, -0.5)]
    saved = []

    class Clip:
        def __init__(self, width):
            self.width = width

        def save_to(self, path, format):
            assert format == "mp4"
            saved.append(Path(path))
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            f"color=size={self.width}x64:rate=24", "-f", "lavfi", "-i", "sine",
                            "-t", "0.5", "-c:v", "mpeg4", "-c:a", "aac", path], check=True)

    prompt = "<Picture 1> <Picture 2> <Picture 3> <Video 1> <Video 2> <Audio 1>"
    task, media = project.EasyTelaTask.execute([loader], [plan], [prompt], [243], images,
                                                videos=[Clip(96), Clip(128)], audios=audio).values
    payload, _ = sdk.build_request(loader["engine"], task, media)
    assert payload["prompt"] == prompt and payload["audio"] == "generate"
    assert not any(path.exists() for path in saved)

    def decode(item):
        return base64.b64decode(item["data"].split(",", 1)[1])

    pictures = [Image.open(BytesIO(decode(item))) for item in payload["refs"]]
    assert [im.size for im in pictures] == [(16, 8), (16, 8), (14, 20)]
    assert [im.getpixel((0, 0))[0] for im in pictures] == [0, 255, 255]
    assert all(item["size"] == "max" for item in payload["refs"])
    assert len(payload["videos"]) == len(payload["audios"]) == 2
    for i, item in enumerate(payload["videos"]):
        clip = tmp_path / f"clip{i}.mp4"
        clip.write_bytes(decode(item))
        probe = import_module("easy_media.utils.video").ffprobe_info(str(clip))
        assert probe["width"] == [96, 128][i] and probe["has_audio"] and probe["frame_count"] == 12
    for i, item in enumerate(payload["audios"]):
        samples, rate = sf.read(BytesIO(decode(item)))
        assert rate == 16000 and len(samples) == 1600 and samples[0] == [0.25, -0.5][i]

    for refs, key in [(sdk.References(videos=(b"v",)), "videos"), (sdk.References(audios=(b"a",)), "audios")]:
        payload, _ = sdk.build_request(loader["engine"], task, (refs,))
        assert key in payload and "refs" not in payload
    with pytest.raises(ValueError, match="至少"):
        sdk.build_request(loader["engine"], task, (sdk.References(),))


def test_tela_window_reference_scope_and_limits(monkeypatch):
    _load_minimax_node(monkeypatch)
    media = import_module("easy_media.utils.tela_sdk.references")
    shared = dict(images=(b"one", b"two"), audios=(b"voice",))
    a = media.References(**shared, videos=(b"first",))
    b = media.References(**shared, videos=(b"second", b"third"))
    fields = media.reference_fields((a, b))
    assert len(fields["refs"]) == 2 and len(fields["audios"]) == 1
    assert all("window" not in item for item in fields["audios"] + fields["refs"])
    assert [item["window"] for item in fields["videos"]] == ["0", "1", "1"]
    with pytest.raises(ValueError, match="音频"):
        media.reference_fields((a, media.References(audios=(b"changed",))))
    for key in ("audios", "videos"):
        with pytest.raises(ValueError, match="16"):
            media.reference_fields((media.References(**{key: (b"ref",) * 17}),))


@pytest.mark.parametrize("system", ["Windows", "Linux"])
def test_tela_startup_logs(monkeypatch, tmp_path, caplog, system):
    from unittest.mock import Mock

    _load_minimax_node(monkeypatch)
    service = import_module("easy_media.utils.tela_sdk.service")
    caplog.set_level("INFO", logger="easy_media.tela")
    monkeypatch.setattr(service.platform, "system", lambda: system)
    monkeypatch.setenv("TELA_WORK_DIR", str(tmp_path))
    root = tmp_path / "Comfy temp"
    monkeypatch.setattr(sys.modules["folder_paths"], "get_temp_directory", lambda: str(root))
    client = types.SimpleNamespace(
        profile=dict(id="local", executable=sys.executable, models_dir=str(tmp_path),
                     residency="park"),
        endpoint="http://127.0.0.1:8765", key="secret-token",
    )
    monkeypatch.setattr(service.subprocess, "run", Mock(return_value=types.SimpleNamespace(
        returncode=0, stdout=b"sfumato tela 0.6.0 (abi v1)")))
    child = Mock(pid=123, returncode=1, stdout=BytesIO(b"tela: Access is denied secret-token\n"))
    child.poll.return_value = 1
    launch = Mock(return_value=child)
    monkeypatch.setattr(service.subprocess, "Popen", launch)
    deadline = service.time.monotonic() + 5
    service._launch(client, deadline)
    args = launch.call_args.args[0]
    assert "--lora" not in args and "--ref-tokens" not in args
    directory = Path(args[args.index("--work-dir") + 1])
    assert directory.is_dir() and directory.parent == root.resolve()
    for key in ("TELA_WORK_DIR", "TEMP", "TMP", "TMPDIR"):
        assert launch.call_args.kwargs["env"][key] == str(directory)
    assert os.environ["TELA_WORK_DIR"] == str(tmp_path)
    assert launch.call_args.kwargs["cwd"] is None
    assert str(directory) in caplog.text
    with pytest.raises(service.TelaError, match="exit=1") as exc:
        service._wait_ready(client, child, deadline, lambda: None)
    assert "Access is denied" in str(exc.value) and "Access is denied" in caplog.text
    assert client.key not in str(exc.value) + caplog.text

    launch.reset_mock()
    for invalid in ("", sys.executable):
        monkeypatch.setattr(sys.modules["folder_paths"], "get_temp_directory", lambda: invalid)
        with pytest.raises(service.TelaError, match="ComfyUI temp"):
            service._launch(client, deadline)
        launch.assert_not_called()


def test_tela_magi2_launch_resolves_bare_lora_names(monkeypatch, tmp_path):
    from unittest.mock import Mock

    _load_minimax_node(monkeypatch)
    service = import_module("easy_media.utils.tela_sdk.service")
    monkeypatch.setattr(service.platform, "system", lambda: "Linux")
    root = tmp_path / "temp"
    monkeypatch.setattr(sys.modules["folder_paths"], "get_temp_directory", lambda: str(root))
    loras = tmp_path / "models" / "loras"
    loras.mkdir(parents=True)
    profile = dict(
        id="local",
        executable=sys.executable,
        models_dir=str(tmp_path / "models"),
        residency="park",
        component_paths={"turbo_vae": str(tmp_path / "models/vae/turbo_vae.safetensors")},
    )
    client = types.SimpleNamespace(profile=profile, endpoint="http://127.0.0.1:8765", key="")
    monkeypatch.setattr(service.subprocess, "run", Mock(return_value=types.SimpleNamespace(
        returncode=0, stdout=b"sfumato tela 0.6.0 (abi v1)")))
    launch = Mock(return_value=Mock(pid=123, stdout=BytesIO(b"")))
    monkeypatch.setattr(service.subprocess, "Popen", launch)
    service._launch(client, service.time.monotonic() + 5)
    assert launch.call_args.kwargs["cwd"] == loras


def test_tela_vram_budget_profile_and_launch_args(monkeypatch, tmp_path):
    _load_minimax_node(monkeypatch)
    profiles = import_module("easy_media.utils.tela_sdk.profiles")
    service = import_module("easy_media.utils.tela_sdk.service")
    config = tmp_path / "profiles.json"
    config.write_text(json.dumps({"profiles": [{
        "id": "local", "mode": "managed", "endpoint": "http://127.0.0.1:8765",
        "executable": sys.executable, "models_dir": str(tmp_path), "vram_budget": "32gb",
    }]}), encoding="utf-8")
    monkeypatch.setenv("TELA_PROFILES_FILE", str(config))
    profile = profiles.profile("local")
    assert profile["vram_budget"] == "32gb"
    with pytest.raises(ValueError, match="vram_budget"):
        profiles.normalize_vram_budget("32")
    args = service._serve_args(profile, profile["endpoint"])
    assert args[args.index("--vram-budget") + 1] == "32gb"
    assert service._signature(profile) != service._signature(dict(profile, vram_budget="24gb"))
    assert service._signature(dict(profile, vram_budget="auto")) == service._signature(
        {key: value for key, value in profile.items() if key != "vram_budget"}
    )


@pytest.mark.parametrize("case", [
    "timeout", "exited", "denied", "idle", "legacy", "changed_profile", "changed_busy",
    "busy", "queued", "unknown", "shared", "live_parent", "other_args", "other_temp",
    "other_config", "no_state", "other_exe", "no_pid",
])
def test_tela_restart_recovery(monkeypatch, tmp_path, case):
    from unittest.mock import Mock

    _load_minimax_node(monkeypatch)
    service = import_module("easy_media.utils.tela_sdk.service")
    endpoint = "http://127.0.0.1:8765"
    profile = dict(executable=str(tmp_path / "tela.exe"), models_dir=str(tmp_path / "models"),
                   residency="park", startup_timeout_s=10, id="local")
    Path(profile["models_dir"]).mkdir()
    client = Mock(endpoint=endpoint, profile=profile)
    health = dict(ready=True, version="0.5.23", jobs_in_progress=int(case in {"busy", "changed_busy"}),
                  jobs_queued=int(case == "queued"))
    client.get.return_value = {} if case == "unknown" else dict(health, version="0.5.22")
    base = tmp_path / "state"
    legacy = case == "legacy"
    if case != "no_state":
        saved = service._signature(profile, legacy=legacy)
        base.with_suffix(".json").write_text("unrelated" if case == "other_config" else saved)
    if case == "shared":
        base.with_suffix(".shared").touch()
    monkeypatch.setattr(service, "_temp_root", lambda: tmp_path)
    proc = Mock(pid=321)
    proc.parent.return_value = Mock(pid=123) if case == "live_parent" else None
    proc.exe.return_value = sys.executable if case == "other_exe" else profile["executable"]
    args = service._serve_args(profile, endpoint)
    if legacy:
        args.extend(["--lora", "none"])
    if case == "other_args":
        args.append("--unexpected")
    root = tmp_path / "other" if case == "other_temp" else tmp_path
    proc.cmdline.return_value = [*args, "--work-dir", str(root / "tela_serve_abcdefgh")]
    connection = types.SimpleNamespace(pid=None if case == "no_pid" else proc.pid,
                                       status="LISTEN", laddr=("127.0.0.1", 8765))
    monkeypatch.setattr(service.psutil, "net_connections", lambda kind: [connection])
    monkeypatch.setattr(service.psutil, "Process", lambda pid=None: proc)
    if case in {"changed_profile", "changed_busy"}:
        client.profile = dict(profile, executable=str(tmp_path / "new-tela.exe"),
                              models_dir=str(tmp_path), residency="server")
    if case == "other_exe":
        with pytest.raises(service.TelaError, match="非 Tela 进程"):
            service._recover_orphan(client, base)
        proc.terminate.assert_not_called()
        return
    if case == "no_pid":
        with pytest.raises(service.TelaError, match="无法定位监听进程"):
            service._recover_orphan(client, base)
        proc.terminate.assert_not_called()
        return
    if case == "timeout":
        proc.wait.side_effect = [service.psutil.TimeoutExpired(5), None]
        service._recover_orphan(client, base)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        assert proc.wait.call_count == 2
        return
    if case == "denied":
        proc.cmdline.side_effect = service.psutil.AccessDenied(proc.pid)
        service._recover_orphan(client, base)
        proc.terminate.assert_called_once()
        proc.wait.assert_called_once_with(timeout=5)
        return
    if case == "exited":
        proc.wait.side_effect = service.psutil.NoSuchProcess(proc.pid)
    if case in {"idle", "legacy", "changed_profile", "exited", "shared"}:
        from contextlib import nullcontext

        monkeypatch.setattr(service, "_startup_lock", lambda *args: nullcontext(base))
        monkeypatch.setattr(service, "_owned", {})
        monkeypatch.setattr(service, "_available", Mock(side_effect=[False, True]))
        launch = Mock()
        monkeypatch.setattr(service, "_launch", launch)
        monkeypatch.setattr(service, "_wait_ready", Mock(return_value=health))
        assert service._managed(client, lambda: None, []) == (health, False)
        service._owned.pop(endpoint).lease.close()
        client.get.assert_not_called()
        proc.terminate.assert_called_once()
        proc.wait.assert_called_once_with(timeout=5)
        launch.assert_called_once()
        if case == "shared":
            assert not base.with_suffix(".shared").exists()
    else:
        service._recover_orphan(client, base)
        proc.terminate.assert_called_once()
        proc.wait.assert_called_once_with(timeout=5)


@pytest.mark.parametrize("version, supported", [
    ("0.5.22", False), ("0.5.23rc1", False), ("0.5.23", True), ("0.5.100", True),
    ("0.6.0", True), ("1.0.0", True), ("unknown", False), (None, False),
])
def test_tela_minimum_version(monkeypatch, version, supported):
    _load_minimax_node(monkeypatch)
    sdk = import_module("easy_media.utils.tela_sdk")
    client = sdk.Client(dict(endpoint="http://127.0.0.1:8765", request_timeout_s=5))
    monkeypatch.setattr(client, "get", lambda *_: {"ready": True, "version": version})
    if supported:
        assert client.check()["version"] == version
    else:
        with pytest.raises(sdk.TelaError, match=">= 0.5.23"):
            client.check()


@pytest.mark.parametrize("mode", ["dual", "selflift"])
def test_tela_strict_shares_main_loras(monkeypatch, mode):
    project = _load_minimax_node(monkeypatch)._project_module
    sdk = import_module("easy_media.utils.tela_sdk")
    inputs = _tela_inputs()
    loader = inputs["model_loader"][0]
    prompt = {
        "11": {"class_type": "fast h3Loader", "inputs": {"开始加载": ["26", 0]}},
        "26": {"class_type": "fast telaConfig", "inputs": {"enabled": True}},
        "10": {"class_type": "fast lorasLoader", "inputs": {"模型加载器": ["11", 0]}},
        "21": {"class_type": "fast lorasLoader", "inputs": {"模型加载器": ["22", 0]}},
        "22": {"class_type": "fast lorasLoader", "inputs": {"模型加载器": ["11", 0]}},
    }
    monkeypatch.setattr(project.EasyMultiTrackProject, "hidden", types.SimpleNamespace(
        unique_id=["24"], prompt=[prompt]), raising=False)
    monkeypatch.setattr(project, "detect_turbo_lora_from_prompt", lambda *_: types.SimpleNamespace(is_turbo=True))
    inputs.update(model_loader=[["10", 0]], model_loader_2nd=[["21", 0]], sampling_mode=[mode],
                  upscale_by=[1.4], upscale_model=["up.safetensors"])
    graph = project.EasyMultiTrackProject.execute(**inputs).expand
    args = next(n["inputs"] for n in graph.values() if n["class_type"] == "easy telaTask")
    assert args["second"] == ["11", 0]
    assert args["model_loader"] == ["10", 0]
    main = dict(name="main.safetensors", strength=0.75, mode="branch")
    second = {"engine": dict(loader["engine"], loras=[dict(main, name="other.safetensors")])}
    for stack in ([], [main]):
        loader["engine"]["loras"] = stack
        task = project.tela_task(args["plan"], loader, second, "shot", 124)
        options = sdk.build_request(loader["engine"], task, b"png")[0]["options"]
        expected = ["lora=none"] + (["lora=main.safetensors:0.75:branch"] if stack else [])
        assert [o for o in options if o.startswith("lora=")] == expected
    assert second["engine"]["loras"][0]["name"] == "other.safetensors"


def test_tela_lora_stack_is_per_request(monkeypatch):
    project = _load_minimax_node(monkeypatch)._project_module
    sdk = import_module("easy_media.utils.tela_sdk")
    loader = _tela_inputs()["model_loader"][0]
    plan = dict(node="24", index=0, preset="light", turbo=True, mode="single", policy="strict",
                seed=42, size=[128, 96], target=[128, 96])
    task = project.tela_task(plan, loader, None, "shot", 124)
    normal = dict(name="normal.safetensors", strength=0.75, mode="branch")
    codec = dict(name="CodecOPSD_H3.safetensors", strength=1.0, mode="fold")

    def options(*stack):
        engine = dict(loader["engine"], loras=list(stack))
        return sdk.build_request(engine, task, b"png")[0]["options"]

    assert options(normal, codec)[:4] == [
        "lora=none", "lora=normal.safetensors:0.75:branch",
        "lora=CodecOPSD_H3.safetensors:1:ref", "ref-tokens=codec",
    ]
    assert options(normal)[:2] == ["lora=none", "lora=normal.safetensors:0.75:branch"]
    assert "ref-tokens=codec" not in options(normal)
    assert [o for o in options() if o.startswith(("lora=", "ref-tokens="))] == ["lora=none"]
    with pytest.raises(ValueError, match="CodecOPSD"):
        options(codec, dict(codec, name="codecopsd_other.safetensors"))


def test_tela_window_skips_codec_only_for_window_job(monkeypatch):
    project = _load_minimax_node(monkeypatch)._project_module
    sdk = import_module("easy_media.utils.tela_sdk")
    loader = _tela_inputs()["model_loader"][0]
    engine = loader["engine"]
    engine["loras"] = [
        dict(name="turbo.safetensors", strength=1, mode="fold"),
        dict(name="codecopsd_minimax_h3_ref2va.safetensors", strength=1, mode="fold"),
        dict(name="motion.safetensors", strength=0.7, mode="fold"),
    ]
    plan = dict(node="24", index=0, preset="light", turbo=True, mode="single", policy="strict",
                seed=42, size=[768, 1376], target=[768, 1376], audio="forced")
    shot = project.tela_task(plan, loader, None, "one", 73)
    window = dict(shot, frames=158, prompt="one || two",
                  window=dict(length=73, context_overlap=39, continuation_percent=100))
    refs = tuple(sdk.References(videos=(v,), audios=(b"wav",)) for v in (b"first", b"second"))
    payload, warnings = sdk.build_request(engine, window, refs)
    assert payload["audio"] == "forced" and len(payload["audios"]) == 1
    assert [o for o in payload["options"] if o.startswith(("lora=", "ref-tokens="))] == [
        "lora=none", "lora=turbo.safetensors:1:fold", "lora=motion.safetensors:0.7:fold", "ref-tokens=full",
    ]
    assert "window-blend=pin:5" in payload["options"]
    assert any("CodecOPSD" in warning for warning in warnings)
    options = sdk.build_request(engine, shot, refs[:1])[0]["options"]
    assert "ref-tokens=codec" in options and "ref-tokens=full" not in options
    assert "lora=codecopsd_minimax_h3_ref2va.safetensors:1:ref" in options


@pytest.mark.parametrize("binary", ["tela.exe", "tela"])
def test_tela_managed_executable_paths(monkeypatch, tmp_path, binary):
    _load_minimax_node(monkeypatch)
    profiles = import_module("easy_media.utils.tela_sdk.profiles")
    service = import_module("easy_media.utils.tela_sdk.service")
    monkeypatch.setattr(profiles, "_TELA_BINARY", binary)
    root = tmp_path / "Tela Install"
    exe = root / "bin" / binary
    exe.parent.mkdir(parents=True)
    exe.touch()
    config = tmp_path / "profiles.json"
    monkeypatch.setenv("TELA_PROFILES_FILE", str(config))
    endpoint = "http://127.0.0.1:8765"
    entries = [
        dict(id=str(i), mode="managed", executable=str(path), endpoint=endpoint, models_dir=str(tmp_path))
        for i, path in enumerate((root, exe.parent, exe))
    ]
    config.write_text(json.dumps({"profiles": entries}), encoding="utf-8")
    loaded = profiles.profiles()
    assert len(loaded) == 3
    assert {service._serve_args(p, endpoint)[0] for p in loaded.values()} == {str(exe)}
    assert len({service._signature(p) for p in loaded.values()}) == 1


@pytest.mark.parametrize("spectral", ["off", "on", "speed"])
@pytest.mark.parametrize("mode", ["single", "dual", "selflift"])
def test_tela_spectral_and_upscaler_are_mutually_exclusive(monkeypatch, spectral, mode):
    project = _load_minimax_node(monkeypatch)._project_module
    sdk = import_module("easy_media.utils.tela_sdk")
    loader = _tela_inputs()["model_loader"][0]
    engine = loader["engine"]
    engine.update(spectral=spectral)
    plan = dict(node="24", index=0, policy="strict", seed=7, preset="light", turbo=True,
                mode=mode, size=[128, 96], target=[128, 96] if mode == "single" else [256, 192],
                upscaler="up.safetensors", scale=0.5, ratio=0.5)
    task = project.tela_task(plan, loader, None, "test", 243)
    payload, warnings = sdk.build_request(engine, task, b"image")
    options = payload["options"]
    use_spectral = mode == "single" and spectral != "off"
    assert [o for o in options if o.startswith("spectral=")] == ([f"spectral={spectral}"] if use_spectral else [])
    upscalers = [o for o in options if o.startswith("latent-upscaler=")]
    if mode == "single":
        assert upscalers == ([] if use_spectral else ["latent-upscaler=off"])
    else:
        assert len(upscalers) == 1 and upscalers[0].startswith("latent-upscaler=up.safetensors:")
    assert any("关闭 Spectral" in w for w in warnings) == (mode != "single" and spectral != "off")
    assert engine["spectral"] == spectral


@pytest.mark.parametrize("spectral", ["on", "speed"])
def test_tela_spectral_sampling(monkeypatch, spectral):
    project = _load_minimax_node(monkeypatch)._project_module
    monkeypatch.setattr(sys.modules["easy_media.utils.models"], "_has_turbo_name", lambda _, **kwargs: False, raising=False)
    helper = sys.modules["easy_media.utils.h3_tela"]
    loader = _tela_inputs()["model_loader"][0]
    loader["engine"].update(spectral=spectral, two_stage_policy="tela_shared")
    plan = dict(node="24", index=0, policy="tela_shared", seed=7, upscaler="up.safetensors",
                size=[128, 96], target=[256, 192])
    for name in helper.DEFAULT_H3_PRESETS:
        for mode in ("single", "dual"):
            for turbo in (True, False):
                plan.update(preset=name, mode=mode, turbo=turbo)
                assert project.tela_task(plan, loader, None, "test", 243)["sampler"] == "euler"
    plan.update(preset="custom", sampling=dict(sampler_2nd="euler", sigmas_2nd="0.5,0", sigmas="1,0"))
    for sampler in ("lcm", "euler", "piflow", "res_multistep", "dpmpp_2m"):
        plan["sampling"]["sampler"] = sampler
        assert project.tela_task(plan, loader, None, "test", 243)["sampler"] == sampler
    for field in ("sampler", "sampler_2nd"):
        plan["sampling"][field] = "er_sde"
        with pytest.raises(ValueError, match=field + "=er_sde.*lcm.*euler.*piflow.*res_multistep.*dpmpp_2m"):
            project.tela_task(plan, loader, None, "test", 243)
        plan["sampling"][field] = "euler"


def test_tela_strict_custom_refine_sampler(monkeypatch):
    project = _load_minimax_node(monkeypatch)._project_module
    loader = _tela_inputs()["model_loader"][0]
    loader["engine"]["spectral"] = "on"
    sampling = dict(sampler="euler", sigmas="1,0.5,0", sampler_2nd="euler", sigmas_2nd="0.6,0.2,0")
    plan = dict(node="24", index=0, policy="strict", seed=7, preset="custom", turbo=True,
                mode="dual", size=[128, 96], target=[256, 192], upscaler="up.safetensors", sampling=sampling)
    task = project.tela_task(plan, loader, loader, "test", 243)
    assert task["upscale"] == dict(model="up.safetensors", mode="refine", denoise=0.6)
    sampling["sampler_2nd"] = "lcm"
    with pytest.raises(ValueError, match="sampler_2nd"):
        project.tela_task(plan, loader, loader, "test", 243)


def test_tela_spectral_custom_links(monkeypatch):
    project = _load_minimax_node(monkeypatch)._project_module
    monkeypatch.setattr(sys.modules["easy_media.utils.models"], "_has_turbo_name", lambda _, **kwargs: False, raising=False)
    inputs = _tela_inputs()
    inputs.update(sampling_plan=["custom"], sampler=[["1", 0]], sigmas=[["2", 0]])
    prompt = {"1": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "lcm"}},
              "2": {"class_type": "ManualSigmas", "inputs": {"sigmas": "1,0.5,0"}}}
    monkeypatch.setattr(project.EasyMultiTrackProject, "hidden", types.SimpleNamespace(
        unique_id=["24"], prompt=[prompt]), raising=False)
    loader = inputs["model_loader"][0]
    loader["engine"]["spectral"] = "on"
    graph = project.EasyMultiTrackProject.execute(**inputs).expand
    plan = next(n["inputs"]["plan"] for n in graph.values() if n["class_type"] == "easy telaTask")
    task = project.tela_task(plan, loader, None, "test", 243)
    assert task["sampler"] == "lcm" and task["sigmas"] == [1, 0.5, 0]


def test_tela_context_chain_and_restart(monkeypatch, tmp_path):
    import base64
    import shutil
    import subprocess

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Requires FFmpeg and ffprobe")
    module = _load_minimax_node(monkeypatch)
    project = module._project_module
    monkeypatch.delitem(sys.modules, "easy_media.utils.video", raising=False)
    video = import_module("easy_media.utils.video")
    sdk = import_module("easy_media.utils.tela_sdk")
    inputs = _with_context_windows(_tela_inputs(), [56, 125], ["shot", "context"])
    info = inputs["tracks_info"][0]
    info.update(width=128, height=96)
    inputs.update(segment_count=[-1], sampling_mode=["single"])
    graph = project.EasyMultiTrackProject.execute(**inputs).expand
    plans = [n["inputs"]["plan"] for n in graph.values() if n["class_type"] == "easy telaTask"]
    assert "extend_project" not in plans[0] and plans[1]["extend_project"] == "tela"
    assert [n["inputs"]["timeline_frames"] for n in graph.values()
            if n["class_type"] == "easy telaArtifact"] == [0, 125]
    inputs["segment_start_number"] = [2]
    with pytest.raises(ValueError, match="恢复第 1 段"):
        project.EasyMultiTrackProject.execute(**inputs)

    staged = tmp_path / "easy_media" / ".tela-staging" / ("a" * 32 + "-" + "b" * 64 + ".mp4")
    staged.parent.mkdir(parents=True)
    result = dict(version=1, job_id="test", staged_path=str(staged.relative_to(tmp_path)))

    def stage(frames, boundary):
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=128x96:rate=24",
                        "-f", "lavfi", "-i", "sine=frequency=440",
                        "-vf", f"drawbox=color=white:t=fill:enable='gte(n,{boundary})'",
                        "-t", str(frames / 24),
                        "-c:v", "mpeg4", "-c:a", "aac", str(staged)], check=True)

    def first_pixel(path):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1",
                                        "-pix_fmt", "gray", "-f", "rawvideo", "-"])[0]

    stage(90, 51)
    first = dict(output_size=[128, 96], segment_index=0, sampling_mode="single", frames=90, seed=33)
    module.EasyTelaArtifact.execute("tela", info, first, result)
    assert plans[1]["context_length"] == 22
    content = info["tracks"][0]["segments"][1]["content"]
    content["context_length"] = "39"
    restart = project.EasyMultiTrackProject.execute(**inputs).expand
    plan = next(n["inputs"]["plan"] for n in restart.values() if n["class_type"] == "easy telaTask")
    loader = inputs["model_loader"]
    task, refs = project.EasyTelaTask.execute(
        loader, [dict(plan, turbo=True)], ["next"], [124], [torch.zeros(1, 8, 8, 3)],
    ).values
    payload, _ = sdk.build_request(loader[0]["engine"], task, refs)
    assert payload["frames"] == 175
    option = next(o for o in payload["options"] if o.startswith("extend="))
    assert option.startswith("extend=data:video/mp4;base64,") and option.endswith(":39")
    anchor = tmp_path / "anchor.mp4"
    anchor.write_bytes(base64.b64decode(option.split(",")[1].split(":")[0]))
    assert video.ffprobe_info(str(anchor))["frame_count"] == 39 and first_pixel(anchor) > 240
    empty = (type(refs[0])(),)
    anchor_only, _ = sdk.build_request(loader[0]["engine"], task, empty)
    assert "refs" not in anchor_only and option in anchor_only["options"]
    with pytest.raises(ValueError, match="Spectral"):
        sdk.build_request(dict(loader[0]["engine"], spectral="on"), dict(task, sampler="euler"), refs)
    soft = dict(task, sampling_mode="dual", input_size=[64, 64],
                upscale=dict(mode="refine", model="up.safetensors", denoise=0.6))
    assert option + ":soft" in sdk.build_request(loader[0]["engine"], soft, refs)[0]["options"]
    for length in (5, 22, 56, 73, 90):
        content["context_overlap_frames"] = length
        graph = project.EasyMultiTrackProject.execute(**inputs).expand
        custom = next(n["inputs"]["plan"] for n in graph.values() if n["class_type"] == "easy telaTask")
        changed, _ = project.EasyTelaTask.execute(
            loader, [dict(custom, turbo=True)], ["next"], [124], [torch.zeros(1, 8, 8, 3)],
        ).values
        request, _ = sdk.build_request(loader[0]["engine"], changed, refs)
        assert any(o.endswith(f":{length}:no-audio") for o in request["options"])
        assert request["frames"] == project.minimax_frame_count(125 + length, round_up=True)
    stage(175, 39)
    module.EasyTelaArtifact.execute("tela", info, task, result, timeline_frames=125)
    saved = project.tela_previous_video("tela", 2)
    probe = video.ffprobe_info(str(saved))
    assert probe["frame_count"] == 125 and probe["has_audio"] and first_pixel(saved) > 240

    # A shorter preceding video can provide only the largest complete H3 span.
    stage(55, 16)
    module.EasyTelaArtifact.execute("tela", info, dict(first, frames=55), result)
    short, _ = project.EasyTelaTask.execute(
        loader, [dict(custom, turbo=True)], ["next"], [124], [torch.zeros(1, 8, 8, 3)],
    ).values
    assert short["extend"]["frames"] == 39
    assert short["frames"] == project.minimax_frame_count(125 + 39, round_up=True)


@pytest.mark.parametrize("fps,duration,frames", [(12.5, 63, 65), (25, 125, 126)])
@pytest.mark.parametrize("mode,image_count", [("default", 0), ("default", 1), ("ref", 2)])
@pytest.mark.parametrize("strength,expected_steps", [(0, 8), (1, 6)])
def test_magi_tela_project_request(monkeypatch, fps, duration, frames, mode, image_count, strength, expected_steps):
    project = _load_minimax_node(monkeypatch)._project_module
    inputs = _tela_inputs()
    info = inputs["tracks_info"][0]
    info.update(format="Magi", frame_rate=fps)
    segment = info["tracks"][0]["segments"][0]
    segment.update(end_frame=duration)
    segment["content"]["task_mode"] = mode
    loader = inputs["model_loader"][0]
    loader["engine"]["model_id"] = "magi-2-w4a8"
    loader["engine"]["loras"] = [dict(name="magi2_dmd2_v4_4-6step_WIP_g0120.safetensors", strength=strength, mode="branch")]
    graph = project.EasyMultiTrackProject.execute(**inputs).expand
    nodes = {node["class_type"]: node["inputs"] for node in graph.values()}
    assert nodes["easy telaArtifact"]["timeline_frames"] == duration
    plan = nodes["easy telaTask"]["plan"]
    images = [torch.zeros(1, 16, 16, 3)] * image_count
    task, refs = project.EasyTelaTask.execute([loader], [plan], ["@图片1 <Picture 2>" if mode == "ref" else "scene"], [duration], images).values
    request = import_module("easy_media.utils.tela_sdk.request")
    payload, _ = request.build_request(loader["engine"], task, refs)
    assert payload["prompt"] == ("figure_1 figure_2" if mode == "ref" else "scene")
    assert payload["fps"] == fps and payload["frames"] == frames and payload["steps"] == expected_steps
    assert payload["size"] == "1376x768" and payload["audio"] == "generate"
    assert len(payload.get("refs", [])) == (2 if mode == "ref" else 0)
    assert any(o.startswith("first-frame=data:image/png;base64,") for o in payload["options"]) == (image_count == 1)
    assert "window-rope=global" in payload["options"]
    assert f"window-frames={frames}" in payload["options"]
    assert not any(o.startswith("window-blend=") for o in payload["options"])
    assert not any(o.startswith(("sampler=", "knots=", "latent-upscaler=")) for o in payload["options"])


@pytest.mark.parametrize("plan,base,dmd", [
    ("ultra_light", 6, 4), ("light", 8, 6), ("medium", 16, 8), ("high", 24, 10),
])
def test_magi_sampling_policy(monkeypatch, plan, base, dmd):
    _load_minimax_node(monkeypatch)
    steps = import_module("easy_media.utils.magi_sampling").magi_sampling_steps
    assert steps(plan, ["style.safetensors"]) == base
    assert steps(plan, ["style.safetensors", "MAGI2-DMD2-v4.safetensors"]) == dmd


def test_magi_custom_sigmas_link_and_tela_knots(monkeypatch):
    project = _load_minimax_node(monkeypatch)._project_module
    inputs = _tela_inputs()
    inputs["tracks_info"][0].update(format="Magi", frame_rate=25)
    inputs["sampling_plan"] = ["custom"]
    with pytest.raises(ValueError, match="SIGMAS"):
        project.EasyMultiTrackProject.execute(**inputs)
    graph = project.EasyMultiTrackProject.execute(**inputs, sigmas=[["77", 0]]).expand
    node = next(n["inputs"] for n in graph.values() if n["class_type"] == "easy telaTask")
    assert node["sigmas"] == ["77", 0]
    loader = inputs["model_loader"][0]
    execute = project.EasyTelaTask.execute
    args = ([loader], [node["plan"]], ["scene"], [125], [])
    with pytest.raises(ValueError, match="SIGMAS"):
        execute(*args, sigmas=[torch.tensor([1., 1., 0.])])
    task, refs = execute(*args, sigmas=[torch.tensor([1., .875, 0.])]).values
    request = import_module("easy_media.utils.tela_sdk.request")
    payload, _ = request.build_request(loader["engine"], task, refs)
    assert payload["steps"] == 2
    assert "knots=1.0,0.5,0.0" in payload["options"]


@pytest.mark.parametrize("fps", [12.5, 25])
def test_magi_explicit_windows_then_single_shot(monkeypatch, fps):
    project = _load_minimax_node(monkeypatch)._project_module
    inputs = _with_context_windows(_tela_inputs(), [63] * 3, ["shot", "context_window", "shot"])
    inputs["tracks_info"][0].update(format="Magi", frame_rate=fps)
    inputs["segment_count"] = [-1]
    loader = inputs["model_loader"][0]
    loader["engine"]["model_id"] = "magi-2"
    graph = project.EasyMultiTrackProject.execute(**inputs).expand
    tasks = [n["inputs"] for n in graph.values() if n["class_type"] == "easy telaTask"]
    assert [n["plan"]["segment_index"] for n in tasks] == [0, 0, 1]
    assert [n["inputs"]["timeline_frames"] for n in graph.values()
            if n["class_type"] == "easy telaArtifact"] == [126, 63]
    execute = project.EasyTelaTask.execute
    first, refs = execute([loader], [tasks[0]["plan"]], ["walk"], [63], []).values
    second, groups = execute([loader], [tasks[1]["plan"]], ["run"], [63], [],
                             prior_task=[first], prior_refs=[refs]).values
    request = import_module("easy_media.utils.tela_sdk.request")
    payload, _ = request.build_request(loader["engine"], second, groups)
    assert payload["prompt"] == "walk || run"
    width, overlap = (73, 20) if fps == 12.5 else (69, 16)
    assert f"window-frames={width}" in payload["options"] and f"window-overlap={overlap}" in payload["options"]
    assert "window-blend=warmup:auto:13" in payload["options"]
    third, refs = execute([loader], [tasks[2]["plan"]], ["jump"], [63], []).values
    payload, _ = request.build_request(loader["engine"], third, refs)
    assert f"window-frames={third['frames']}" in payload["options"]
