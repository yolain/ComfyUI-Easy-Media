import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import h3_project, project_demo  # noqa: E402


def test_demo_is_project_scoped_and_independent_of_generated_segments(tmp_path, monkeypatch):
    monkeypatch.setattr(h3_project.folder_paths, "get_output_directory", lambda: str(tmp_path))
    playlist = [
        {"url": "/view?filename=intro.mp4&type=input&subfolder=demo", "duration": 1.5},
        {"url": "https://example.test/video.webm", "duration": 3},
    ]

    assert project_demo.load_project_demo("new project") == []
    assert project_demo.save_project_demo("new project", playlist) == playlist
    assert project_demo.load_project_demo("another project") == []
    assert project_demo.load_project_demo("new project") == playlist
    assert not (h3_project.h3_project_directory("new project") / "project.json").exists()
    assert h3_project.load_h3_project_data("new project", allow_empty=True)["clips"] == []

    h3_project.delete_h3_project("new project")
    assert project_demo.load_project_demo("new project") == []


@pytest.mark.parametrize("url", ["//example.test/video", "file:///tmp/clip.mp4", "https:///clip.mp4"])
def test_invalid_demo_address_does_not_overwrite_existing_playlist(url, tmp_path, monkeypatch):
    monkeypatch.setattr(h3_project.folder_paths, "get_output_directory", lambda: str(tmp_path))
    playlist = [{"url": "/intro.mp4", "duration": 1}]
    project_demo.save_project_demo("default", playlist)

    with pytest.raises(ValueError):
        project_demo.save_project_demo("default", [{"url": url, "duration": 1}])

    assert project_demo.load_project_demo("default") == playlist
    assert project_demo.save_project_demo("default", []) == []
    assert project_demo.load_project_demo("default") == []
