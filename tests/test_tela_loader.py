import hashlib
import importlib.util
import io
import json
import sys
import types
import zipfile
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from test_minimax_node import _load_minimax_node, _tela_inputs


@pytest.fixture
def tela(monkeypatch, tmp_path):
    monkeypatch.setenv("EASY_MEDIA_TEST_PROJECT_OUTPUT", str(tmp_path))
    project = _load_minimax_node(monkeypatch)._project_module
    # Other node tests can leave a partial media stub in the shared package.
    monkeypatch.delitem(sys.modules, "easy_media.utils.media", raising=False)
    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("easy_media.nodes.tela", root / "nodes/tela.py")
    nodes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nodes)
    folders = sys.modules["folder_paths"]
    monkeypatch.setattr(folders, "models_dir", str(tmp_path), raising=False)
    folders.get_filename_list = lambda folder: [file.name for file in (tmp_path / folder).iterdir()]
    folders.get_full_path_or_raise = lambda folder, name: str(tmp_path / folder / name)
    monkeypatch.setenv("TELA_PROFILES_FILE", str(tmp_path / "profiles.json"))
    monkeypatch.setenv("EASY_MEDIA_TELA_EXECUTABLE", str(tmp_path / "bin/tela"))
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/tela").touch(mode=0o755)
    for folder, names in {"diffusion_models": ["h3", "h3-int4"], "text_encoders": ["clip"],
                          "vae": ["video", "audio"], "loras": ["turbo", "style", "invalid"]}.items():
        (tmp_path / folder).mkdir()
        for name in names:
            key = "text_encoder.proj" if name == "invalid" else "blocks.0.attn.q.lora_A.weight"
            save_file({key: torch.zeros(1)}, tmp_path / folder / f"{name}.safetensors")
    for filename in ("text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors",
                     "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae/minimax_h3_audio_vae_fp32.safetensors"):
        (tmp_path / filename).touch()
    sdk = import_module("easy_media.utils.tela_sdk")
    monkeypatch.setattr(import_module("easy_media.utils.tela_sdk.profiles"), "_comfy_models_dir", None)
    control = import_module("easy_media.utils.tela_sdk.control")
    monkeypatch.setattr(control.installer, "_catalogs", {})
    monkeypatch.setattr(control.installer, "_retry_after", {})
    return nodes, project, sdk, control


@pytest.mark.parametrize("source", ["env", "path"])
def test_status_persists_discovered_executable_once(tela, tmp_path, monkeypatch, source):
    control = tela[-1]
    binary = str(tmp_path / "bin/tela")
    if source == "path":
        monkeypatch.delenv("EASY_MEDIA_TELA_EXECUTABLE")
    lookup = Mock(return_value=binary)
    monkeypatch.setattr("shutil.which", lookup)
    assert control.status()["executable"] == binary
    config = tmp_path / "profiles.json"
    assert json.loads(config.read_text())["profiles"][0]["executable"] == binary
    monkeypatch.delenv("EASY_MEDIA_TELA_EXECUTABLE", raising=False)
    assert control.status()["executable"] == binary
    assert control.local_profile()["executable"] == binary
    assert lookup.call_count == int(source == "path")


def test_status_does_not_rescan_path_on_every_poll(tela, tmp_path, monkeypatch):
    control = tela[-1]
    monkeypatch.delenv("EASY_MEDIA_TELA_EXECUTABLE")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    lookup = Mock(return_value=None)
    monkeypatch.setattr("shutil.which", lookup)
    for _ in range(3):
        assert not control.status()["installed"]
    assert lookup.call_count == 1
    lookup.return_value = str(tmp_path / "bin/tela")
    assert control.local_profile()["executable"] == lookup.return_value
    assert control.status()["installed"]
    assert lookup.call_count == 2


def test_status_skips_invalid_executable(tela, tmp_path, monkeypatch):
    monkeypatch.setenv("EASY_MEDIA_TELA_EXECUTABLE", str(tmp_path / "missing"))
    assert not tela[-1].status()["installed"]
    assert not (tmp_path / "profiles.json").exists()


@pytest.mark.parametrize("model,mode", [("h3", "fold"), ("h3-int4", "branch")])
def test_native_loader_chain_and_render_request(tela, tmp_path, monkeypatch, model, mode):
    nodes, project, sdk, control = tela
    schema = nodes.EasyTelaLoader.define_schema()
    assert schema.node_id == "easy telaLoader"
    ports = {port.name: port.kwargs for port in schema.inputs}
    assert "two_stage_policy" not in ports
    assert ports["spark"] == {"options": ["off", "on"], "default": "off"}
    lora_schema = nodes.EasyTelaLoraLoader.define_schema()
    assert [port.name for port in lora_schema.inputs] == ["model_loader", "lora_name", "strength"]
    assert lora_schema.node_id == "easy telaLoraLoader"
    _, base = nodes.EasyTelaLoader.execute(
        model + ".safetensors", "clip.safetensors", "video.safetensors", "audio.safetensors",
    ).values
    assert base["engine"]["kind"] == "tela" and base["engine"]["version"] == 1
    add = nodes.EasyTelaLoraLoader.execute
    first, = add(base, "turbo.safetensors", 0.75).values
    second, = add(first, "style.safetensors", -0.2).values
    assert not base["engine"]["loras"] and len(first["engine"]["loras"]) == 1
    assert add(second, "missing", 0).values[0] == second
    with pytest.raises(ValueError, match="重复"):
        add(second, "style.safetensors")
    with pytest.raises(ValueError, match="文本编码器"):
        add(second, "invalid.safetensors")
    prompt = {
        "11": {"class_type": "easy telaLoader", "inputs": {}},
        "12": {"class_type": "easy telaLoraLoader", "inputs": {"model_loader": ["11", 1]}},
        "13": {"class_type": "easy telaLoraLoader", "inputs": {"model_loader": ["12", 0]}},
    }
    monkeypatch.setattr(project.EasyMultiTrackProject, "hidden", types.SimpleNamespace(
        unique_id=["24"], prompt=[prompt]), raising=False)
    inputs = _tela_inputs()
    inputs.update(model_loader=[["13", 0]], sampling_mode=["single"])
    graph = project.EasyMultiTrackProject.execute(**inputs).expand
    plan = next(n["inputs"]["plan"] for n in graph.values() if n["class_type"] == "easy telaTask")
    assert plan["policy"] == "tela_shared"
    assert project.tela_second_loader(["13", 0], prompt) == ["11", 1]
    plan["turbo"] = True
    task, refs = project.EasyTelaTask.execute([second], [plan], ["shot"], [124], [torch.zeros(1, 16, 16, 3)]).values
    payload, _ = sdk.build_request(second["engine"], task, refs)
    assert payload["options"][:3] == ["lora=none", f"lora=turbo.safetensors:0.75:{mode}",
                                      f"lora=style.safetensors:-0.2:{mode}"]
    assert "components" not in payload
    assert "spark=off" in payload["options"] and "spark=on" not in payload["options"]
    _, spark = nodes.EasyTelaLoader.execute(model + ".safetensors", spark="on").values
    spark, = add(spark, "style.safetensors").values
    spark_payload, _ = sdk.build_request(spark["engine"], task, refs)
    assert spark["engine"]["two_stage_policy"] == "tela_shared"
    assert "spark=off" not in spark_payload["options"]
    assert {"spark=on", "spark-topk=0.2", "spark-warmup=0.2"} <= set(spark_payload["options"])
    with pytest.raises(ValueError, match="Spark"):
        nodes.EasyTelaLoader.execute(model + ".safetensors", spark="invalid")
    ready = Mock(side_effect=sdk.TelaError("end of test"))
    monkeypatch.setattr(sdk, "ensure_ready", ready)
    with pytest.raises(sdk.TelaError, match="end of test"):
        sdk.render(second["engine"], task, refs, tmp_path, lambda: None, lambda _: None)
    client = ready.call_args.args[0]
    args = sdk.service._serve_args(client.profile, client.endpoint)
    for flag, filename in [("--checkpoint", f"diffusion_models/{model}"), ("--text-encoder", "text_encoders/clip"),
                           ("--video-vae", "vae/video"), ("--video-vae-decode", "vae/video"),
                           ("--audio-vae", "vae/audio")]:
        assert args[args.index(flag) + 1] == str((tmp_path / (filename + ".safetensors")).resolve())
    assert sdk.service._signature(client.profile) != sdk.service._signature(sdk.profile("easy-media"))


def test_tela_vram_limit_reaches_managed_service(tela, tmp_path, monkeypatch):
    nodes, _, sdk, _ = tela
    schema = nodes.EasyTelaLoader.define_schema()
    vram = next(port for port in schema.inputs if port.name == "vram_limit")
    assert vram.kwargs["default"] == -1 and vram.kwargs["min"] == -1 and vram.kwargs["max"] == 256
    with pytest.raises(ValueError, match="vram_limit"):
        nodes.EasyTelaLoader.execute(
            "h3.safetensors", "clip.safetensors", "video.safetensors", "audio.safetensors",
            vram_limit=257,
        )
    _, base = nodes.EasyTelaLoader.execute(
        "h3.safetensors", "clip.safetensors", "video.safetensors", "audio.safetensors",
        vram_limit=24,
    ).values
    base = nodes.EasyTelaLoraLoader.execute(base, "style.safetensors", 0.75).values[0]
    assert base["engine"]["vram_budget"] == "24gb"
    task = {
        "version": 1, "project_node_id": "1", "segment_index": 0, "prompt": "one",
        "ref_image_size": "match", "audio": "generate", "seed": 1, "frames": 24, "fps": 24,
        "sampling_mode": "single", "input_size": [64, 64], "output_size": [64, 64],
        "sampler": "euler", "sigmas": [1.0, 0.0], "upscale": None,
    }
    ready = Mock(side_effect=sdk.TelaError("end of test"))
    monkeypatch.setattr(sdk, "ensure_ready", ready)
    logged: list[str] = []
    with pytest.raises(sdk.TelaError, match="end of test"):
        sdk.render(
            base["engine"], task, b"png", tmp_path, lambda: None, lambda _: None,
            log_message=logged.append,
        )
    messages = "\n".join(logged)
    for key, filename in (
        ("diffusion_model", "diffusion_models/h3.safetensors"),
        ("text_encoder", "text_encoders/clip.safetensors"),
        ("video_vae", "vae/video.safetensors"),
        ("audio_vae", "vae/audio.safetensors"),
        ("lora[1]", "loras/style.safetensors"),
    ):
        assert f"{key}={str((tmp_path / filename).resolve())}" in messages
    client = ready.call_args.args[0]
    assert client.profile["vram_budget"] == "24gb"
    args = sdk.service._serve_args(client.profile, client.endpoint)
    assert args[args.index("--vram-budget") + 1] == "24gb"
    assert sdk.service._signature(client.profile) != sdk.service._signature(sdk.profile("easy-media"))


def test_native_controls_and_busy_guards(tela, monkeypatch):
    nodes, _, sdk, control = tela
    components = nodes.EasyTelaLoader.execute("h3.safetensors").values[1]["engine"]["components"]
    ready = Mock()
    monkeypatch.setattr(sdk.service, "ensure_ready", ready)
    control.control("start", {"components": components})
    assert ready.call_args.args[1] == "h3.safetensors"
    assert set(ready.call_args.args[0].profile["component_paths"]) == {"diffusion_model"}
    with pytest.raises(ValueError):
        control.control("start", {"components": dict(components, video_vae="../bad.safetensors")})
    assert ready.call_count == 1
    p = sdk.profile("easy-media")
    with pytest.raises(sdk.TelaError):
        control.control("stop", {})
    with pytest.raises(sdk.TelaError):
        control.control("free", {})
    process = Mock(pid=789)
    process.poll.return_value = None
    import os
    service = sdk.service.Service(process, os.getpid(), "", Mock(), p)
    monkeypatch.setitem(sdk.service._owned, p["endpoint"], service)
    health = dict(version="0.5.26", ready=True, jobs_in_progress=0, jobs_queued=0, vram_free_mb=8192)
    monkeypatch.setattr(sdk.Client, "get", lambda *a, **kw: health)
    assert control.status()["free"] == 8192
    with sdk.service.active_job(p["endpoint"]):
        assert control.status()["state"] == "busy"
        for action in ("stop", "free", "install", "configure"):
            with pytest.raises(sdk.TelaError):
                control.control(action, {})
    process.terminate.assert_not_called()
    from unittest.mock import MagicMock
    stream = MagicMock()
    monkeypatch.setattr(sdk.Client, "stream", stream)
    control.control("free", {})
    stream.assert_called_once_with("POST", "/free")
    control.control("stop", {})
    process.terminate.assert_called_once()


@pytest.fixture
def install_root(tela, tmp_path, monkeypatch):
    folders = sys.modules["folder_paths"]
    for name in ("temp", "input", "output", "user"):
        monkeypatch.setattr(folders, f"get_{name}_directory", lambda kind=name: str(tmp_path / kind), raising=False)
    return tmp_path / "AI Tools" / "引擎" / "Tela"


def test_install_requires_explicit_local_directory_before_downloading(tela, install_root, tmp_path, monkeypatch):
    control = tela[-1]
    release = Mock()
    monkeypatch.setattr(control.installer, "release_asset", release)
    for path in (None, "", "relative", "//server/share", str(tmp_path / "bin/tela"),
                 *(str(tmp_path / name / "tela") for name in ("input", "output", "temp", "user"))):
        with pytest.raises(ValueError):
            control.control("install", {"install_dir": path})
    release.assert_not_called()
    assert not control.status()["install_dir"]


def test_installer_verifies_mirror_and_removes_previous_only_after_switch(tela, tmp_path, monkeypatch, install_root):
    nodes, _, sdk, control = tela
    installer = control.installer
    nodes.EasyTelaLoader.execute("h3.safetensors")
    before = sdk.profile("easy-media")["executable"]
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(installer.platform, "system", lambda: "Windows")
    monkeypatch.setattr(installer.platform, "machine", lambda: "AMD64")
    options = {"mirror": "gh-proxy", "install_dir": str(install_root)}
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as package:
        package.writestr("bin/tela.exe", b"fixture")
    data = raw.getvalue()
    asset = dict(name="tela-windows-x86_64-cu128.zip", size=len(data), digest="sha256:" + "0"*64)
    urls = []

    def fetch(url, timeout):
        if isinstance(url, str):
            urls.append(url)
            assert "https://github.com/sfumato-ai/tela/releases/download/" in url
            return io.BytesIO(data)
        assert url.full_url.startswith("https://api.github.com/")
        return io.BytesIO(json.dumps(dict(tag_name="v0.5.26", assets=[asset])).encode())
    monkeypatch.setattr(installer, "urlopen", fetch)
    with pytest.raises(ValueError):
        control.control("install", {"mirror": "http://localhost"})
    with pytest.raises(sdk.TelaError, match="SHA-256"):
        control.control("install", options)
    assert sdk.profile("easy-media")["executable"] == before
    assert [url.split("/")[2] for url in urls] == ["gh-proxy.com", "github.com"]
    asset["digest"] = "sha256:" + hashlib.sha256(data).hexdigest()
    assert not (tmp_path / ".local").exists()
    assert not control.status()["install_dir"]
    destination = install_root / "v0.5.26-cu128"
    original_unpack = installer.unpack

    def interrupted(archive, stage):
        assert archive.parent.parent == install_root
        original_unpack(archive, stage)
        assert (stage / ".installing").exists()
        assert sdk.profile("easy-media")["executable"] == before
        raise PermissionError("locked DLL")

    monkeypatch.setattr(installer, "unpack", interrupted)
    with pytest.raises(PermissionError, match="locked DLL"):
        control.control("install", options)
    assert not destination.exists()
    assert sdk.profile("easy-media")["executable"] == before

    monkeypatch.setattr(installer, "unpack", original_unpack)
    original_rename = Path.rename

    def deny_directory_rename(path, target):
        if path.is_dir():
            raise PermissionError("[WinError 5] Access denied")
        return original_rename(path, target)

    monkeypatch.setattr(Path, "rename", deny_directory_rename)
    result = control.control("install", options)
    assert result["install_dir"] == str(install_root)
    assert sdk.profile("easy-media")["install_dir"] == str(install_root)
    assert result["installed_version"] == "v0.5.26"
    assert Path(result["executable"]) == destination / "bin/tela.exe"
    assert not (destination / ".installing").exists()
    urls.clear()
    new_root = tmp_path / "another disk"
    check = control.control("install", {**options, "install_dir": str(new_root)})
    assert not new_root.exists()
    assert control.status()["install_dir"] == str(install_root)
    assert check["executable"] == result["executable"]
    assert check["confirmation"] == dict(current="v0.5.26", latest="v0.5.26", downgrade=False)
    assert not urls
    reinstall = control.control("install", {**options, "confirmation": check["confirmation"]})
    assert len(urls) == 1 and reinstall["executable"] != result["executable"]
    assert not destination.exists()
    assert Path(reinstall["executable"]).read_bytes() == b"fixture"
    assert Path(before).exists()  # Unmanaged original executable.
    control.configure(Path(reinstall["executable"]), "v0.5.27")
    higher = control.control("install", {**options, "confirmation": check["confirmation"]})
    assert higher["confirmation"] == dict(current="v0.5.27", latest="v0.5.26", downgrade=True)
    assert len(urls) == 1
    assert control.control("install", {**options, "confirmation": higher["confirmation"]})["installed_version"] == "v0.5.26"
    assert len(urls) == 2
    (destination / ".installing").touch()
    with pytest.raises(sdk.TelaError, match="中断"):
        control.control("install", options)
    assert Path(sdk.profile("easy-media")["executable"]).read_bytes() == b"fixture"
    (destination / ".installing").unlink()
    other = {**options, "install_dir": str(new_root)}
    pending = control.control("install", other)
    changed = control.control("install", {**other, "confirmation": pending["confirmation"]})
    assert Path(changed["executable"]).is_relative_to(new_root)
    assert control.status()["install_dir"] == str(new_root)
    assert not destination.exists()
    assert Path(reinstall["executable"]).is_file()  # Manually configured without install_dir.
    assert Path(changed["executable"]).read_bytes() == b"fixture"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mock executable")
def test_managed_process_roundtrip_without_fastuse(tela, tmp_path, monkeypatch, caplog):
    import socket
    nodes, _, sdk, control = tela
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(sdk.service, "_temp_root", lambda: tmp_path)
    monkeypatch.setattr(sdk.service, "platform", types.SimpleNamespace(system=lambda: "Linux"))
    executable = tmp_path / "bin/tela"
    executable.write_text(f"#!{sys.executable}\n" + """
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
if '--version' in sys.argv:
    print('sfumato tela 0.5.26')
    sys.exit(0)
listen = sys.argv[sys.argv.index('--listen')+1]
model = Path(sys.argv[sys.argv.index('--checkpoint')+1]).name
released = False
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        payload = {
            '/readyz': {'ready': True},
            '/health': {'ready': True, 'version': '0.5.26', 'jobs_queued': 0, 'jobs_in_progress': 0,
                        'vram_free_mb': 8192 if released else 512},
            '/v1/models': {'data': [{'id': model}]},
            '/free': {'ok': True},
        }[self.path]
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())
    def do_POST(self):
        global released
        assert self.path == '/free'
        released = True
        self.do_GET()
HTTPServer(('127.0.0.1', int(listen.split(':')[1])), Handler).serve_forever()
""")
    executable.chmod(0o700)
    components = nodes.EasyTelaLoader.execute("h3.safetensors").values[1]["engine"]["components"]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with import_module("easy_media.utils.tela_sdk.profiles").edit_profile("easy-media") as entry:
        entry.update(endpoint=f"http://127.0.0.1:{port}", startup_timeout_s=5)
    try:
        initial = control.status()
        assert initial["state"] == "stopped" and initial["installed_version"] == "0.5.26"
        assert not initial.get("pid")
        info = control.control("start", {"components": components})
        assert info["state"] == "ready" and info["free"] == 512
        previous_pid = info["pid"]
        info = control.control("start", {"components": dict(components, video_vae="video.safetensors")})
        assert info["state"] == "ready" and info["pid"] != previous_pid
        assert any(record.levelname == "WARNING" and "video_vae" in record.message for record in caplog.records)
        assert control.control("free", {})["free"] == 8192
        initial_endpoint = f"http://127.0.0.1:{port}"
        profile = sdk.service._owned[initial_endpoint].profile
        magi = dict(profile, component_paths=dict(profile["component_paths"], turbo_vae="turbo.safetensors"),
                    vram_budget="12gb")
        client = sdk.service.Client(magi)
        with sdk.service.active_job(initial_endpoint):
            with sdk.service.active_job(initial_endpoint), pytest.raises(sdk.TelaError, match="忙碌"):
                sdk.service.ensure_ready(client, "h3.safetensors", lambda: None)
            assert control.status()["pid"] == info["pid"]
            sdk.service.ensure_ready(client, "h3.safetensors", lambda: None)
        restarted = control.status()["pid"]
        assert restarted != info["pid"]
        with sdk.service.active_job(initial_endpoint):
            sdk.service.ensure_ready(client, "h3.safetensors", lambda: None)
        assert control.status()["pid"] == restarted
        limited = sdk.service.Client(dict(magi, vram_budget="10gb"))
        with sdk.service.active_job(initial_endpoint):
            sdk.service.ensure_ready(limited, "h3.safetensors", lambda: None)
        assert control.status()["pid"] != restarted
        assert sdk.service._owned[initial_endpoint].profile["vram_budget"] == "10gb"
        assert control.control("stop", {})["state"] == "stopped"
    finally:
        if control.status().get("pid"):
            control.control("stop", {})


def test_path_configuration_is_host_local_and_validated(tela, monkeypatch, tmp_path):
    nodes, _, sdk, control = tela
    folders = sys.modules["folder_paths"]
    for name in ("temp", "input", "output", "user"):
        monkeypatch.setattr(folders, f"get_{name}_directory", lambda kind=name: str(tmp_path / kind), raising=False)
    filename = "tela.exe" if sys.platform == "win32" else "tela"
    executable = tmp_path / "custom install" / "bin" / filename
    executable.parent.mkdir(parents=True)
    executable.touch(mode=0o700)
    for choice in (executable.parent.parent, executable.parent, executable):
        info = control.control("configure", {"executable": str(choice)})
        assert info["installed"] and info["executable"] == str(executable.resolve())
    uploaded = tmp_path / "input" / filename
    uploaded.parent.mkdir()
    uploaded.touch(mode=0o700)
    for choice in (uploaded, Path(sys.executable), Path("relative"), tmp_path / "missing"):
        with pytest.raises(ValueError):
            control.control("configure", {"executable": str(choice)})
    _, output = nodes.EasyTelaLoader.execute("h3.safetensors", engine="untrusted-workflow").values
    assert "executable" not in output["engine"]
    assert sdk.profile("easy-media")["executable"] == str(executable.resolve())


@pytest.mark.parametrize("key,default_file", [
    ("text_encoder", "text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors"),
    ("video_vae", "vae/minimax_h3_video_vae_int8_convrot.safetensors"),
    ("audio_vae", "vae/minimax_h3_audio_vae_fp32.safetensors"),
])
def test_auto_requires_discoverable_tela_weights(tela, tmp_path, key, default_file):
    nodes, _, _, _ = tela
    loader = nodes.EasyTelaLoader

    def options():
        return {port.name: port.kwargs["options"] for port in loader.define_schema().inputs
                if port.name in ("text_encoder", "video_vae", "audio_vae")}

    assert all(names[0] == "auto" for names in options().values())
    path = tmp_path / default_file
    child = path.parent / "nested"
    child.mkdir()
    path.rename(child / path.name)
    assert ("auto" in options()[key]) == (key != "text_encoder")
    (child / path.name).unlink()
    (tmp_path / "vae/minimax_h3_video_vae_fp16.safetensors").touch()
    choices = options()
    assert "auto" not in choices[key] and choices[key][0] == "Select…"
    assert all("auto" in names for other, names in choices.items() if other != key)
    with pytest.raises(ValueError, match=key):
        loader.execute("h3.safetensors")
    with pytest.raises(ValueError, match=key):
        loader.execute("h3.safetensors", **{key: "Select…"})
    selected = dict(text_encoder="clip.safetensors", video_vae="video.safetensors", audio_vae="audio.safetensors")
    _, result = loader.execute("h3.safetensors", **{key: selected[key]}).values
    assert result["engine"]["components"][key] == selected[key]


def test_auto_diffusion_selection(tela, tmp_path, monkeypatch):
    nodes, _, sdk, control = tela
    loader = nodes.EasyTelaLoader
    folder = tmp_path / "diffusion_models"

    def choices():
        return next(port.kwargs["options"] for port in loader.define_schema().inputs if port.name == "diffusion_model")

    assert choices()[0] == "Select…"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    fp4 = "MiniMax_H3_nvfp4.safetensors"
    (folder / fp4).touch()
    assert "auto" not in choices()
    with pytest.raises(ValueError, match="diffusion_model"):
        loader.execute("auto")
    for suffix in ("bf16", "w4a4"):
        name = f"minimax_h3_{suffix}.safetensors"
        (folder / name).touch()
        assert loader.execute("auto").values[1]["engine"]["model_id"] == name
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    assert loader.execute("auto").values[1]["engine"]["model_id"] == fp4
    for letter in ("z", "a"):
        model = f"minimax_h3_{letter}_int8.safetensors"
        save_file({"blocks.0.weight": torch.zeros(1)}, folder / model)
    assert choices()[0] == "auto"
    _, base = loader.execute("auto").values
    engine = base["engine"]
    assert engine["model_id"] == engine["components"]["diffusion_model"] == model
    assert nodes.EasyTelaLoraLoader.execute(base, "style.safetensors").values[0]["engine"]["model_id"] == model
    ready = Mock()
    monkeypatch.setattr(sdk.service, "ensure_ready", ready)
    control.control("start", {"components": dict(engine["components"], diffusion_model="auto")})
    assert ready.call_args.args[1] == model
    assert ready.call_args.args[0].profile["component_paths"]["diffusion_model"] == str(folder / model)
    assert loader.execute(fp4).values[1]["engine"]["model_id"] == fp4
    for candidate in folder.glob("*.safetensors"):
        candidate.unlink()
    with pytest.raises(ValueError, match="diffusion_model"):
        loader.execute("auto")


def test_fastuse_service_config_reaches_project_render(tela, monkeypatch, tmp_path):
    nodes, project, sdk, _ = tela
    prompt = {
        "10": {"class_type": "easy telaLoader", "inputs": {}},
        "11": {"class_type": "fast h3Loader", "inputs": {"开始加载": ["10", 0]}},
        "12": {"class_type": "fast lorasLoader", "inputs": {"模型加载器": ["11", 0]}},
    }
    monkeypatch.setattr(nodes.EasyTelaLoader, "hidden", types.SimpleNamespace(
        unique_id="10", prompt=prompt), raising=False)
    monkeypatch.setattr(project.EasyMultiTrackProject, "hidden", types.SimpleNamespace(
        unique_id=["24"], prompt=[prompt]), raising=False)
    ready = Mock(side_effect=sdk.TelaError("startup reached"))
    monkeypatch.setattr(sdk, "ensure_ready", ready)
    config, direct = nodes.EasyTelaLoader.execute("Select…", "clip.safetensors", "video.safetensors",
                                                   "audio.safetensors", "on", "speed", 16).values
    assert direct is None
    assert config["type"] == "FAST_TELA_CONFIG" and config["version"] == 1 and config["enabled"] is True
    assert config["profile"] == "easy-media" and config["mode"] == "managed"
    assert config["model_override"] == "" and config["spectral"] == "speed"
    assert config["vram_budget"] == "16gb"
    inputs = _tela_inputs()
    inputs.update(model_loader=[["12", 0]], sampling_mode=["single"])
    graph = project.EasyMultiTrackProject.execute(**inputs).expand
    render = next(n["inputs"] for n in graph.values() if n["class_type"] == "easy telaRender")
    assert render["tela_config"] == ["10", 0] and render["model_loader"] == ["12", 0]
    plan = next(n["inputs"]["plan"] for n in graph.values() if n["class_type"] == "easy telaTask")
    assert plan["policy"] == config["two_stage_policy"] == "tela_shared"
    # FastUse v1 forwards the selected checkpoint and Spectral, not custom fields.
    loader = {"engine": dict(kind="tela", version=1, profile=config["profile"], model_id="h3-int4.safetensors",
                             two_stage_policy=config["two_stage_policy"], spectral=config["spectral"],
                             loras=[], warnings=[])}
    plan["turbo"] = True
    task, refs = project.EasyTelaTask.execute([loader], [plan], ["shot"], [124], [torch.zeros(1, 16, 16, 3)]).values
    ready.assert_not_called()
    monkeypatch.setattr(sys.modules["comfy.model_management"], "throw_exception_if_processing_interrupted",
                        lambda: None, raising=False)
    with pytest.raises(sdk.TelaError, match="startup reached"):
        project.EasyTelaRender.execute(loader, task, refs, config)
    client, model = ready.call_args.args[:2]
    assert model == "h3-int4.safetensors"
    assert client.profile["vram_budget"] == "16gb"
    assert client.profile["component_paths"]["diffusion_model"] == str(tmp_path / "diffusion_models" / model)
    assert client.profile["component_paths"]["video_vae"] == str(tmp_path / "vae/video.safetensors")
    args = sdk.service._serve_args(client.profile, client.endpoint)
    assert args[args.index("--vram-budget") + 1] == "16gb"
    assert "components" not in loader["engine"]
    prompt["11"]["inputs"]["开始加载"] = ["10", 1]
    with pytest.raises(ValueError, match="服务配置"):
        project.tela_policy(["12", 0], prompt)


def test_stopped_version_is_cached_until_executable_changes(tela, tmp_path, monkeypatch):
    _, _, sdk, control = tela
    probe = Mock(side_effect=["0.5.26", "0.5.27"])
    monkeypatch.setattr(sdk.service, "_binary_version", probe)
    for _ in range(2):
        status = control.status()
        assert status["state"] == "stopped" and status["installed_version"] == "0.5.26"
    assert probe.call_count == 1
    (tmp_path / "bin/tela").write_bytes(b"updated")
    assert control.status()["installed_version"] == "0.5.27"
    assert probe.call_count == 2


@pytest.mark.parametrize("phase", ["download", "unpack"])
def test_cancel_install_removes_only_current_files(tela, tmp_path, monkeypatch, phase, install_root):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    _, _, sdk, control = tela
    installer = control.installer
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = install_root
    options = {"install_dir": str(root)}
    previous = root / "v0.5.26-cu128/bin/tela.exe"
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"previous")
    control.configure(previous, "v0.5.26")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr("bin/tela.exe", b"new")
    data = archive.getvalue()
    asset = dict(name="tela-windows-x86_64-cu128.zip", size=len(data),
                 digest="sha256:" + hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(installer, "release_asset", lambda cuda: ("v0.5.27", asset))
    paused, resume = Event(), Event()

    def pause():
        paused.set()
        assert resume.wait(5)

    class Response(io.BytesIO):
        def read1(self, size):
            if phase == "download" and self.tell() == 32:
                pause()
            return self.read(32)

    original = installer.unpack

    def unpack(archive, stage):
        binary = original(archive, stage)
        if phase == "unpack":
            pause()
        return binary

    monkeypatch.setattr(installer, "unpack", unpack)
    monkeypatch.setattr(installer, "urlopen", lambda *args, **kwargs: Response(data))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(control.control, "install", options)
        try:
            assert paused.wait(5)
            with monkeypatch.context() as polling:
                polling.setattr(control, "discover_profile", Mock(side_effect=AssertionError("unexpected probe")))
                status = control.status()
                assert status["executable"] == str(previous)
            assert status["install_id"] and 0 < status["percent"] < 100
            assert control.control("cancel", {"install_id": "stale"})["operation"] == "install"
            assert control.control("cancel", status)["operation"] == "cancel"
        finally:
            resume.set()
        result = future.result(timeout=5)
    assert not result["operation"] and not result["install_id"] and result["percent"] == 0
    assert sdk.profile("easy-media")["executable"] == str(previous)
    assert previous.read_bytes() == b"previous"
    assert list(root.iterdir()) == [previous.parents[1]]
    assert control.control("install", options)["installed_version"] == "v0.5.27"


@pytest.mark.parametrize("wrong_size", [b"bad", b"too long"])
def test_download_retries_with_clean_archive_and_reports_each_failure(tela, tmp_path, monkeypatch, wrong_size):
    installer = tela[-1].installer
    archive = tmp_path / "tela.zip"
    data = b"correct"
    item = dict(size=len(data), digest="sha256:" + hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(installer, "_ATTEMPTS", 1)
    responses = iter([wrong_size, data])

    def fetch(url, timeout):
        if archive.exists():
            assert url.get_header("Range") == "bytes=3-"
        return io.BytesIO(next(responses))

    monkeypatch.setattr(installer, "urlopen", fetch)
    installer._download(archive, "v0.5.26", item, "github", Mock())
    assert archive.read_bytes() == data
    archive.unlink()
    responses = iter([wrong_size, b"corrupt"])
    with pytest.raises(installer.TelaError) as error:
        installer._download(archive, "v0.5.26", item, "github", Mock())
    assert f"已接收 {len(wrong_size)} 字节，预期 7 字节" in str(error.value)
    assert "gh-proxy：SHA-256" in str(error.value)
    assert not archive.exists()


def test_browse_install_dir_lists_only_direct_folders(tela, install_root, tmp_path):
    control = tela[-1]
    child = install_root / "子目录"
    (child / "nested").mkdir(parents=True)
    (install_root / ".hidden").mkdir()
    (install_root / "file.txt").write_text("fixture")
    result = control.control("browse", {"path": str(install_root)})
    assert result == {
        "path": str(install_root), "parent": str(install_root.parent),
        "folders": [{"name": child.name, "path": str(child)}],
    }
    assert not (tmp_path / "profiles.json").exists()
    for invalid in ("relative", str(tmp_path / "input"), str(install_root / "missing")):
        with pytest.raises(ValueError):
            control.control("browse", {"path": invalid})
    assert not (install_root / "missing").exists()


def test_browse_install_dir_windows_drives(tela, monkeypatch):
    import psutil

    control = tela[-1]
    monkeypatch.setattr(control, "os", types.SimpleNamespace(name="nt"))
    disks = [types.SimpleNamespace(mountpoint=letter + ":\\", opts=kind)
             for letter, kind in (("D", "rw,fixed"), ("C", "rw,fixed"), ("E", "cdrom"), ("N", "rw,remote"))]
    monkeypatch.setattr(psutil, "disk_partitions", lambda all: disks)
    result = control.control("browse", {"path": ""})
    assert result["parent"] is None and not result["path"]
    assert [folder["path"] for folder in result["folders"]] == ["C:\\", "D:\\"]


def test_unconfigured_service_uses_native_h3(tela, monkeypatch, tmp_path):
    nodes, project, sdk, _ = tela
    prompt = {
        "10": {"class_type": "easy telaLoader", "inputs": {}},
        "11": {"class_type": "fast h3Loader", "inputs": {"开始加载": ["10", 0]}},
    }
    monkeypatch.setattr(nodes.EasyTelaLoader, "hidden", types.SimpleNamespace(
        unique_id="10", prompt=prompt), raising=False)
    binary = tmp_path / "bin/tela"
    binary.unlink()
    for stale in (False, True):
        if stale:
            binary.touch(mode=0o755)
            assert project.tela_policy(["11", 0], prompt) == "tela_shared"
            binary.unlink()
        config, direct = nodes.EasyTelaLoader.execute("auto").values
        assert config == {"type": "FAST_TELA_CONFIG", "version": 1, "enabled": False}
        assert direct is None
        assert project.tela_policy(["11", 0], prompt) is None
    prompt["12"] = {"inputs": {"model_loader": ["10", 1]}}
    with pytest.raises(sdk.TelaError, match="请先"):
        nodes.EasyTelaLoader.execute("auto")


def test_download_resumes_across_retries_and_sources(tela, tmp_path, monkeypatch):
    installer = tela[-1].installer
    archive = tmp_path / "tela.zip"
    data = b"abcdefg"
    item = dict(size=len(data), digest="sha256:" + hashlib.sha256(data).hexdigest())
    sleep = Mock()
    monkeypatch.setattr(installer, "time", types.SimpleNamespace(sleep=sleep))
    requests = []

    def fetch(request, timeout):
        requests.append(request)
        if len(requests) == 1:
            return io.BytesIO(data[:3])
        assert request.get_header("Range") == "bytes=3-"
        if "gh-proxy.com" in request.full_url:
            raise TimeoutError("offline")
        response = io.BytesIO(data[3:])
        response.status = 206
        response.headers = {"Content-Range": "bytes 3-6/7"}
        return response

    monkeypatch.setattr(installer, "urlopen", fetch)
    installer._download(archive, "v0.5.26", item, "gh-proxy", Mock())
    assert archive.read_bytes() == data
    assert len(requests) == 4
    assert [call.args for call in sleep.call_args_list] == [(1,), (2,)]


def test_download_restarts_after_invalid_range(tela, tmp_path, monkeypatch):
    installer = tela[-1].installer
    archive = tmp_path / "tela.zip"
    archive.write_bytes(b"abc")
    data = b"abcdefg"
    item = dict(size=len(data), digest="sha256:" + hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(installer, "time", Mock())
    invalid = io.BytesIO(b"defg")
    invalid.status = 206
    invalid.headers = {"Content-Range": "bytes 2-5/7"}
    fetch = Mock(side_effect=[invalid, io.BytesIO(data)])
    monkeypatch.setattr(installer, "urlopen", fetch)
    installer._download(archive, "v0.5.26", item, "github", Mock())
    assert fetch.call_count == 2
    assert isinstance(fetch.call_args.args[0], str)
    assert archive.read_bytes() == data


def test_install_resumes_after_all_sources_fail(tela, install_root, monkeypatch):
    installer = tela[-1].installer
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as package:
        package.writestr("bin/tela.exe", b"fixture")
    data = raw.getvalue()
    asset = dict(name="tela.zip", size=len(data), digest="sha256:" + hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(installer, "release_asset", lambda cuda: ("v0.5.27", asset))
    monkeypatch.setattr(installer, "time", Mock())
    monkeypatch.setattr(installer, "configure", Mock())
    fetch = Mock(side_effect=[io.BytesIO(data[:32])] + [ConnectionResetError()] * 5)
    monkeypatch.setattr(installer, "urlopen", fetch)
    args = ("cu128", "github", Mock(), None, str(install_root))
    with pytest.raises(installer.TelaError, match="所有下载源均失败"):
        installer.install(*args)
    partial, = install_root.glob("*.part")
    assert partial.read_bytes() == data[:32]
    response = io.BytesIO(data[32:])
    response.status = 206
    response.headers = {"Content-Range": f"bytes 32-{len(data)-1}/{len(data)}"}
    fetch = Mock(return_value=response)
    monkeypatch.setattr(installer, "urlopen", fetch)
    installer.install(*args)
    assert fetch.call_args.args[0].get_header("Range") == "bytes=32-"
    assert not partial.exists()
    assert (install_root / "v0.5.27-cu128/bin/tela.exe").read_bytes() == b"fixture"


def test_sharded_components_reach_managed_service(tela, tmp_path, monkeypatch):
    nodes, _, sdk, control = tela
    folders = sys.modules["folder_paths"]
    monkeypatch.setattr(folders, "get_filename_list", lambda folder: [
        str(p.relative_to(tmp_path / folder)) for p in (tmp_path / folder).rglob("*.safetensors")
    ])
    model = tmp_path / "diffusion_models/sharded-h3"
    encoder = tmp_path / "text_encoders/Qwen"
    for directory in (model, encoder):
        directory.mkdir()
        weights = {f"layer.{i}": f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)}
        for key, filename in weights.items():
            save_file({key: torch.zeros(1)}, directory / filename)
        (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
    (model.parent / "model-00001-of-00041.safetensors").touch()
    options = nodes.component_options()
    assert model.name in options["diffusion_model"] and encoder.name in options["text_encoder"]
    assert not any("-of-" in name for names in options.values() for name in names)
    _, base = nodes.EasyTelaLoader.execute(model.name, encoder.name).values
    engine = base["engine"]
    assert engine["model_id"] == model.name
    ready = Mock()
    monkeypatch.setattr(sdk.service, "ensure_ready", ready)
    control.control("start", {"components": engine["components"]})
    client, model_id, _ = ready.call_args.args
    assert model_id == model.name
    args = sdk.service._serve_args(client.profile, client.endpoint)
    assert args[args.index("--checkpoint") + 1] == str(model)
    assert args[args.index("--text-encoder") + 1] == str(encoder)
    (model / weights["layer.2"]).unlink()
    assert model.name not in nodes.component_options()["diffusion_model"]
    with pytest.raises(ValueError, match="diffusion_model"):
        nodes.EasyTelaLoader.execute(model.name, encoder.name)


@pytest.mark.parametrize("index", [None, "{", "{}", '{"weight_map": {}}',
                                   '{"weight_map": {"w": "../h3.safetensors"}}',
                                   '{"weight_map": {"w": ["part.safetensors"]}}'])
def test_unusable_shard_directory_is_not_selectable(tela, tmp_path, index):
    nodes = tela[0]
    directory = tmp_path / "diffusion_models/incomplete"
    directory.mkdir()
    (directory / "part.safetensors").touch()
    if index is not None:
        (directory / "model.safetensors.index.json").write_text(index)
    assert directory.name not in nodes.component_options()["diffusion_model"]
    with pytest.raises(ValueError, match="diffusion_model"):
        nodes.EasyTelaLoader.execute(directory.name)


def test_slim_catalog_and_install(tela, tmp_path, monkeypatch, install_root):
    import tarfile

    control = tela[-1]
    installer = control.installer
    runtime = installer.cuda_runtime
    monkeypatch.setattr(control.service, "installed_version", lambda exe: "0.6.3")
    monkeypatch.setattr(installer.platform, "system", lambda: "Windows")
    monkeypatch.setattr(installer.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(runtime, "hardware", lambda: ("sm89", 13040))
    toolkit = tmp_path / "CUDA"
    monkeypatch.setenv("CUDA_PATH", str(toolkit))
    (toolkit / "bin").mkdir(parents=True)
    for name in ("cudart64_12.dll", "cublasLt64_12.dll"):
        (toolkit / "bin" / name).write_bytes(b"runtime")
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:xz") as archive:
        for name, data in [("bin/tela.exe", b"test"), ("BUILD_INFO.txt", b"CUDA=cu128")]:
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    data = raw.getvalue()
    stamp = "20261231-122241"
    def release(tag, label):
        return dict(tag_name=tag, assets=[
            dict(name=f"tela-slim-{label}-{cuda}-{sm}.tar.xz", size=len(data),
                 digest="sha256:" + hashlib.sha256(data).hexdigest())
            for cuda in ("cu128", "cu134") for sm in ("sm86", "sm89")])
    snapshot = release("2026-12-31", stamp)
    stable = release("v0.6.3", "v0.6.3-" + stamp)
    monkeypatch.setattr(installer, "_fetch_catalog", lambda source: [snapshot, stable])
    rows = control.control("releases", {"source": "slim"})["releases"]
    assert [row["stable"] for row in rows] == [False, True]
    assert rows[0]["recommended"] == f"tela-slim-{stamp}-cu128-sm89.tar.xz"
    options = dict(source="slim", tag=rows[0]["tag"], filename=rows[0]["recommended"], install_dir=str(install_root))
    with pytest.raises(installer.TelaError, match="GPU"):
        control.control("install", dict(options, filename=options["filename"].replace("sm89", "sm86")))
    def download(url, timeout):
        assert url == "https://github.com/yolain/tela-slim-ci/releases/download/2026-12-31/" + options["filename"]
        return io.BytesIO(data)
    monkeypatch.setattr(installer, "urlopen", download)
    result = control.control("install", options)
    binary = Path(result["executable"])
    assert binary.read_bytes() == b"test"
    for name in ("cudart64_12.dll", "cublasLt64_12.dll"):
        assert (binary.parent / name).read_bytes() == b"runtime"
    (binary.parent / "cudart64_12.dll").unlink()
    assert runtime.process_env(binary)["PATH"].startswith(str(toolkit / "bin"))
    monkeypatch.setattr(control.service, "installed_version", lambda exe: "0.6.2")
    monkeypatch.setattr(installer, "urlopen", lambda url, timeout: io.BytesIO(data))
    with pytest.raises(installer.TelaError, match="不一致"):
        control.control("install", dict(options, tag=rows[1]["tag"], filename=rows[1]["recommended"]))
    assert control.status()["executable"] == str(binary)
    assert not (install_root / "slim-v0.6.3-cu128-sm89").exists()
    monkeypatch.setattr(runtime, "runtime_files", lambda *args: {})
    assert not control.control("releases", {"source": "slim"})["releases"][0]["recommended"]
    with pytest.raises(installer.TelaError, match="GPU"):
        control.control("install", options)
    assert control.status()["executable"] == str(binary)


@pytest.mark.parametrize("sm,driver,expected", [
    ("sm89", 12070, ""), ("sm86", 12080, "cu128"), ("sm120", 13000, "cu134"), ("sm75", 13040, ""),
])
def test_upstream_automatic_package_selection(tela, monkeypatch, sm, driver, expected):
    installer = tela[-1].installer
    monkeypatch.setattr(installer.platform, "system", lambda: "Linux")
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(installer.cuda_runtime, "hardware", lambda: (sm, driver))
    names = installer.release_filenames()
    assets = [dict(name=name, size=42, digest="sha256:" + "a" * 64) for name in names.values()]
    monkeypatch.setattr(installer, "_github", lambda source, endpoint: [dict(tag_name="v0.6.3", assets=assets)])
    row = installer.releases("upstream", "")["releases"][0]
    assert row["recommended"] == names.get(expected, "")
    assert row["stable"]


def test_release_cache_reuses_verified_metadata_during_github_cooldown(tela, monkeypatch, tmp_path):
    installer = tela[-1].installer
    monkeypatch.setattr(installer.platform, "system", lambda: "Linux")
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(installer.cuda_runtime, "hardware", lambda: ("sm89", 12080))
    monkeypatch.setenv("EASY_MEDIA_TELA_GITHUB_TOKEN", "test-token")
    name = installer.release_filenames()["cu128"]
    asset = dict(name=name, size=42, digest="sha256:" + "a" * 64)
    catalog = [dict(tag_name="v0.6.3", assets=[asset])]
    denied = installer.HTTPError("https://api.github.com", 403, "denied", {"Retry-After": "120"}, None)
    fetch = Mock(side_effect=[io.BytesIO(json.dumps(catalog).encode()), denied])
    monkeypatch.setattr(installer, "urlopen", fetch)
    assert not installer.releases("upstream", "")["stale"]
    assert not installer.releases("upstream", "")["stale"]
    assert fetch.call_count == 1
    request = fetch.call_args.args[0]
    assert request.unredirected_hdrs["Authorization"] == "Bearer test-token"
    assert "EASY_MEDIA_TELA_GITHUB_TOKEN" not in installer.cuda_runtime.process_env(tmp_path / "tela")
    assert installer.releases("upstream", "", refresh=True)["stale"]
    assert installer.releases("upstream", "", refresh=True)["stale"]
    assert installer.selected_asset("upstream", "v0.6.3", name, "")["digest"] == asset["digest"]
    assert fetch.call_count == 2
    installer._catalogs.clear()
    with pytest.raises(installer.TelaError, match="403"):
        installer.releases("upstream", "")
    assert fetch.call_count == 2


@pytest.mark.parametrize("case", ["normal", "shared", "nested", "incomplete", "manual", "wrong_root", "locked"])
def test_old_slim_directory_cleanup(tela, install_root, monkeypatch, case, caplog):
    installer = tela[-1].installer
    old = install_root / "slim-2026-12-31-123456-cu128-sm89-0123456789ab"
    exe = old / "bin/tela.exe"
    exe.parent.mkdir(parents=True)
    exe.touch()
    destination = (old if case == "nested" else install_root) / "v0.6.4-cu134"
    destination.mkdir()
    root = str(install_root)
    if case == "shared":
        monkeypatch.setattr(installer, "profiles", lambda: {"other": {"executable": str(exe)}})
    elif case == "incomplete":
        (old / ".installing").touch()
    elif case == "manual":
        root = ""
    elif case == "wrong_root":
        root = str(install_root.parent)
    elif case == "locked":
        monkeypatch.setattr(installer.shutil, "rmtree", Mock(side_effect=PermissionError("locked DLL")))
    installer._remove_previous(str(exe), root, destination)
    assert destination.is_dir()
    assert old.exists() == (case != "normal")
    if case == "locked":
        assert "locked DLL" in caplog.text


@pytest.mark.parametrize("success", [0, 1, 2])
def test_slim_catalog_fallback_and_cold_install(tela, monkeypatch, success):
    installer = tela[-1].installer
    monkeypatch.setenv("EASY_MEDIA_TELA_GITHUB_TOKEN", "api-only")
    monkeypatch.setattr(installer.platform, "system", lambda: "Windows")
    monkeypatch.setattr(installer, "_compatible", lambda *_: ("sm89", 12080, ["cu128"]))
    name = "tela-slim-20261231-122241-cu128-sm89.tar.xz"
    asset = dict(name=name, size=42, digest="sha256:" + "a" * 64, browser_download_url="https://example.invalid")
    tag = "2026-12-31"
    payload = json.dumps([dict(tag_name=tag, assets=[asset])]).encode()
    urls = [*installer._SLIM_CATALOG_URLS, "https://api.github.com/repos/yolain/tela-slim-ci/releases?per_page=30"]
    calls = []

    def fetch(request, timeout):
        calls.append(request.full_url)
        assert request.get_header("Authorization") == ("Bearer api-only" if request.full_url == urls[2] else None)
        if len(calls) > success:
            return io.BytesIO(payload)
        if len(calls) == 1:
            raise TimeoutError("CDN timeout")
        return io.BytesIO(b'[{"tag_name":"2026-12-31","assets":[]}]')

    monkeypatch.setattr(installer, "urlopen", fetch)
    item = installer.selected_asset("slim", tag, name, "")
    assert item["url"] == f"https://github.com/yolain/tela-slim-ci/releases/download/{tag}/{name}"
    assert installer.releases("slim", "")["releases"][0]["recommended"] == name
    assert calls == urls[:success + 1]
    installer.releases("slim", "", refresh=True)
    assert calls[-1] == urls[0]


@pytest.mark.parametrize("model", ["MAGI2.safetensors", "magi-2-w4a8"])
@pytest.mark.parametrize("audio_dir", ["vae", "audio_vae"])
@pytest.mark.parametrize("turbo", ["turbo_vae/model.safetensors", "magi2_video_vae.safetensors"])
def test_magi2_auto_components_and_pyt_conversion(tela, tmp_path, monkeypatch, model, audio_dir, turbo):
    nodes, _, sdk, control = tela
    model_path = tmp_path / "diffusion_models" / model
    if model_path.suffix:
        model_path.touch()
    else:
        model_path.mkdir()
        (model_path / "part.safetensors").touch()
        (model_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "part.safetensors"}}))
    expected = {
        "--text-encoder": "text_encoders/qwen3.5_27b_w4a8_int.safetensors",
        "--tokenizer": "tokenizer/qwen3.5_27b/tokenizer.json",
        "--turbo-vae": f"vae/{turbo}",
        "--audio-latent-stats": f"{audio_dir}/audio_latent_stats.safetensors",
        "--video-vae": "vae/wan2.2_vae.safetensors",
    }
    for name in expected.values():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    for name in (tmp_path / "vae").glob("minimax*"):
        name.unlink()
    ear = tmp_path / audio_dir / "ear_vae.pyt"
    ear.touch()
    shared = torch.ones(2)
    load = Mock(return_value={"a": shared, "b": shared})
    monkeypatch.setattr(torch, "load", load)
    monkeypatch.setattr(torch, "__version__", "2.6.0")
    monkeypatch.setattr(sdk.service, "_temp_root", lambda: tmp_path / "temp")
    options = nodes.component_options()
    assert options["audio_vae"][0] == "auto" and ear.name in options["audio_vae"]
    assert ear.name not in options["video_vae"]
    _, base = nodes.EasyTelaLoader.execute(model).values
    profile = control.bind_components(sdk.profile("easy-media"), base["engine"]["components"])
    args = sdk.service._serve_args(profile, profile["endpoint"])
    assert "--video-vae-decode" not in args
    save_file({f"block.layers.0.attn.qkv.lora_{side}": torch.zeros(1) for side in "AB"},
              tmp_path / "loras/magi2_dmd2.safetensors")
    adapted, = nodes.EasyTelaLoraLoader.execute(base, "magi2_dmd2.safetensors").values
    assert adapted["engine"]["loras"][0]["mode"] == "branch"
    for flag, name in expected.items():
        assert args[args.index(flag) + 1] == str(tmp_path / name)
    converted = Path(args[args.index("--audio-vae") + 1])
    assert converted.is_file() and converted.suffix == ".safetensors"
    nodes.EasyTelaLoader.execute(model, audio_vae=ear.name)
    load.assert_called_once_with(ear, map_location="cpu", weights_only=True)
    if audio_dir == "audio_vae":
        converted_ear = ear.with_suffix(".safetensors")
        converted_ear.touch()
        choices = nodes.component_options()["audio_vae"]
        assert converted_ear.name in choices
        assert "audio_latent_stats.safetensors" not in choices
        for selection in ("auto", converted_ear.name):
            _, result = nodes.EasyTelaLoader.execute(model, audio_vae=selection).values
            bound = control.bind_components(sdk.profile("easy-media"), result["engine"]["components"])
            assert bound["component_paths"]["audio_vae"] == str(converted_ear)
    if turbo == "magi2_video_vae.safetensors":
        other = tmp_path / "vae/turbo_vae/model.safetensors"
        other.parent.mkdir(exist_ok=True)
        other.touch()
        _, selected = nodes.EasyTelaLoader.execute(model, video_vae=turbo).values
        paths = control.bind_components(sdk.profile("easy-media"), selected["engine"]["components"])["component_paths"]
        assert paths["video_vae"] == str(tmp_path / expected["--video-vae"])
        assert paths["turbo_vae"] == str(tmp_path / expected["--turbo-vae"])
        other.unlink()
        (tmp_path / expected["--video-vae"]).unlink()
        options = nodes.component_options()["video_vae"]
        assert options[0] == "auto" and turbo in options
        for selection in ("auto", turbo):
            _, result = nodes.EasyTelaLoader.execute(model, video_vae=selection).values
            bound = control.bind_components(sdk.profile("easy-media"), result["engine"]["components"])
            args = sdk.service._serve_args(bound, bound["endpoint"])
            assert "--video-vae" not in args
            assert args[args.index("--turbo-vae") + 1] == str(tmp_path / expected["--turbo-vae"])
    (tmp_path / expected["--tokenizer"]).unlink()
    with pytest.raises(ValueError, match="tokenizer"):
        nodes.EasyTelaLoader.execute(model)


@pytest.mark.parametrize("tokenizer_dir", ["Qwen3.5-27B", "qwen35_tokenizer"])
def test_magi2_external_nested_layout_and_manual_overrides(tela, tmp_path, monkeypatch, tokenizer_dir):
    nodes, _, sdk, control = tela
    base = tmp_path / "other_models"
    folders = sys.modules["folder_paths"]
    monkeypatch.setattr(folders, "get_folder_paths", lambda folder: [str(base / folder)], raising=False)
    model = "collection/qtip_2bit_sharded"
    diffusion = base / "diffusion_models" / model
    diffusion.mkdir(parents=True)
    (diffusion / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"foo": "part.safetensors"}}))
    (diffusion / "part.safetensors").touch()
    for name in ("diffusion_models/audio_latent_stats.safetensors",
                 f"text_encoders/{tokenizer_dir}/tokenizer.json", "text_encoders/local/qwen3.5_27b_w4a8_int.safetensors",
                 "vae/sand-ai/MAGI-2-TurboVAED/model.safetensors", "vae/Wan2.2_VAE.pth",
                 "vae/ear_vae/pretrained_weight/ear_vae_44k.pyt", "vae/custom/video.safetensors",
                 "vae/custom/audio.safetensors", "text_encoders/manual/encoder.safetensors",
                 "text_encoders/manual/tokenizer.json"):
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    options = nodes.component_options()
    assert model in options["diffusion_model"]
    assert model + "/part.safetensors" not in options["diffusion_model"]
    assert "Wan2.2_VAE.pth" in options["video_vae"]
    assert "ear_vae/pretrained_weight/ear_vae_44k.pyt" in options["audio_vae"]
    assert "manual/encoder.safetensors" in options["text_encoder"]
    monkeypatch.setattr(import_module("easy_media.utils.tela_sdk.magi2"), "convert_vae", str)
    for manual in (False, True):
        selected = ("manual/encoder.safetensors", "custom/video.safetensors", "custom/audio.safetensors") if manual else ()
        _, result = nodes.EasyTelaLoader.execute(model, *selected).values
        engine = result["engine"]
        assert engine["model_id"] == diffusion.name
        paths = control.bind_components(sdk.profile("easy-media"), engine["components"])["component_paths"]
        assert paths["diffusion_model"] == str(diffusion)
        assert paths["audio_latent_stats"] == str(base / "diffusion_models/audio_latent_stats.safetensors")
        assert paths["turbo_vae"] == str(base / "vae/sand-ai/MAGI-2-TurboVAED/model.safetensors")
        encoder = "manual/encoder.safetensors" if manual else "local/qwen3.5_27b_w4a8_int.safetensors"
        assert paths["text_encoder"] == str(base / "text_encoders" / encoder)
        assert paths["tokenizer"] == str(base / "text_encoders" / ("manual" if manual else tokenizer_dir) / "tokenizer.json")
        assert paths["video_vae"] == str(base / "vae" / ("custom/video.safetensors" if manual else "Wan2.2_VAE.pth"))
        assert paths["audio_vae"] == str(base / "vae" / ("custom/audio.safetensors" if manual else "ear_vae/pretrained_weight/ear_vae_44k.pyt"))


def test_magi2_auto_detects_only_complete_sharded_encoder(tela, tmp_path):
    magi2 = import_module("easy_media.utils.tela_sdk.magi2")
    encoder = tmp_path / "text_encoders/vendor/Qwen3.5-27B"
    encoder.mkdir(parents=True)
    shard = encoder / "model-00001-of-00001.safetensors"
    (encoder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": shard.name}}))
    assert magi2.find_weight(tmp_path, "text_encoder") is None
    shard.touch()
    assert magi2.find_weight(tmp_path, "text_encoder") == encoder
