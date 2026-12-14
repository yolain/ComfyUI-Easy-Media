"""Playback-only video playlists stored alongside MultiTrack projects."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any, TypedDict
from urllib.parse import urlsplit

from .h3_project import h3_project_directory


class DemoClip(TypedDict):
    url: str
    duration: float


def _validate_clips(value: Any) -> list[DemoClip]:
    if not isinstance(value, list):
        raise ValueError("Demo clips must be a list")
    clips: list[DemoClip] = []
    for clip in value:
        if not isinstance(clip, dict):
            raise ValueError("Each demo clip must contain a URL and duration")
        url, duration = clip.get("url"), clip.get("duration")
        if not isinstance(url, str) or "\\" in url or any(char.isspace() for char in url):
            raise ValueError("Invalid demo video address")
        parsed = urlsplit(url)
        same_site = url.startswith("/") and not url.startswith("//")
        network = parsed.scheme in {"http", "https"} and bool(parsed.hostname)
        if not (same_site or network):
            raise ValueError("Use a site path or an HTTP(S) video address")
        if type(duration) not in (float, int):
            raise ValueError("Invalid demo video duration")
        try:
            seconds = float(duration)
        except OverflowError as error:
            raise ValueError("Invalid demo video duration") from error
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid demo video duration")
        clips.append({"url": url, "duration": seconds})
    return clips


def _demo_path(project_name: str) -> Path:
    directory = h3_project_directory(project_name)
    path = directory / "project-demo.json"
    if directory.resolve() != directory or path.is_symlink():
        raise ValueError("Demo configuration path must not contain symbolic links")
    return path


def load_project_demo(project_name: str) -> list[DemoClip]:
    path = _demo_path(project_name)
    try:
        return _validate_clips(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return []


def save_project_demo(project_name: str, value: Any) -> list[DemoClip]:
    clips = _validate_clips(value)
    path = _demo_path(project_name)
    if not clips:
        path.unlink(missing_ok=True)
        return clips
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".project-demo-", dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        temporary.write_text(json.dumps(clips, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    return clips
