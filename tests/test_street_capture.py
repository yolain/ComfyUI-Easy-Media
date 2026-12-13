import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest


def _load_capture():
    package = ModuleType("capture_test")
    package.__path__ = [str(Path(__file__).parents[1] / "utils")]
    sys.modules[package.__name__] = package
    return importlib.import_module("capture_test.street_capture")


capture = _load_capture()


def test_google_maps_target_uses_fixed_origin_and_heading():
    url = capture.street_url("https://example.net/@35,121,3a,75y,350h,90t/data=!1sphoto1!2e0", 30, -5, 90)
    assert urlsplit(url).netloc == "www.google.com"
    params = parse_qs(urlsplit(url).query)
    assert params["heading"] == ["20.0"]
    assert params["pano"] == ["photo1"]
    assert params["pitch"] == ["-5"]
    assert params["viewpoint"] == ["35.0,121.0"]


def test_google_maps_zero_heading_is_omitted():
    assert capture._heading(Mock(url="https://www.google.com/maps/@35,121,3a,90y,90t/")) == 0
    assert capture._heading(Mock(url="https://www.google.com/maps/@35,121,3a,90y,34.5h,90t/")) == 34.5
    with pytest.raises(ValueError, match="did not open"):
        capture._heading(Mock(url="https://www.google.com/maps/@35,121,12z/"))


@pytest.mark.parametrize("sign", [1, -1])
def test_warmup_and_recording_cover_the_same_turn(monkeypatch, sign):
    import io
    import math
    from PIL import Image

    page = Mock()
    page.angle = 350
    start = page.angle
    captured = []

    def update(angle):
        page.angle = (page.angle + angle) % 360
        return angle

    def drag(_page, distance, cx, cy):
        return update(math.degrees(2 * math.atan(distance / 720)))

    monkeypatch.setattr(capture, "_heading", lambda page: page.angle)
    monkeypatch.setattr(capture, "_drag", drag)
    calibration = capture._prepare_turn(page, 1280, 720, sign, Mock())
    assert page.angle == pytest.approx(start)

    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "JPEG")

    def screenshot(**kwargs):
        captured.append(page.angle)
        return buf.getvalue()

    def move(x, y):
        page.cursor = math.degrees(math.atan((x - 640) / 360))
        if page.dragging:
            if page.initial is None:
                page.initial = page.cursor
            else:
                update(page.initial - page.cursor)
                page.initial = page.cursor

    def down():
        page.dragging = True
        page.initial = None

    page.dragging = False
    page.mouse.down.side_effect = down
    page.mouse.up.side_effect = lambda: setattr(page, "dragging", False)
    page.mouse.move.side_effect = move
    page.screenshot.side_effect = screenshot
    frames = list(capture._turn_frames(page, 1280, 720, 300, sign, *calibration, Mock()))
    assert len(frames) == 300
    assert page.angle == pytest.approx(start)
    for index, angle in enumerate(captured):
        error = (angle - start - sign * 1.2 * index + 180) % 360 - 180
        assert error == pytest.approx(0, abs=.001)
