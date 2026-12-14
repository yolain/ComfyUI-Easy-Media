"""Capture a Street View turn in an isolated browser, without any tile API."""

from __future__ import annotations

import io
import math
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING
from urllib.parse import urlencode

import numpy as np
from PIL import Image

from .street_view import distance_meters, panorama_heading, panorama_id, parse_location

if TYPE_CHECKING:
    from playwright.sync_api import Page


def street_url(location: str, yaw: float, pitch: float, hfov: float) -> str:
    lat, lng = parse_location(location)
    pano = panorama_id(location)
    heading = panorama_heading(location)
    query = {
        "api": 1, "map_action": "pano", "viewpoint": f"{lat},{lng}",
        "heading": (yaw + (heading or 0)) % 360,
        "pitch": pitch, "fov": hfov,
    }
    if pano:
        query["pano"] = pano
    return "https://www.google.com/maps/@?" + urlencode(query)


def _heading(page: Page) -> float:
    match = re.search(r",([\d.]+)h,", page.url)
    if not match and re.search(r",[\d.]+a,", page.url):
        return 0.0
    if not match:
        raise ValueError("Street View did not open. Check coverage, network access or Google consent.")
    return float(match[1])


def _drag(page: Page, distance: float, cx: float, cy: float) -> float:
    before = _heading(page)
    page.mouse.move(cx + distance / 2 + math.copysign(14, distance), cy)
    page.mouse.down()
    page.mouse.move(cx + distance / 2, cy)
    page.mouse.move(cx - distance / 2, cy, steps=12)
    page.wait_for_timeout(400)
    page.mouse.up()
    page.wait_for_timeout(1000)
    return (_heading(page) - before + 180) % 360 - 180


@contextmanager
def capture_turn(
    location: str, radius: int, width: int, height: int, count: int, direction: str,
    start_yaw: float, pitch: float, hfov: float, check: Callable[[], None],
) -> Iterator[Iterator[np.ndarray]]:
    if count < 12 or hfov > 100:
        raise ValueError("Browser capture needs at least 12 frames and a field of view up to 100 degrees.")
    if width < 640 or height < 360:
        raise ValueError("Browser capture needs at least 640 × 360 pixels for the Maps desktop layout.")
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError as exc:
        raise RuntimeError("Install playwright in ComfyUI's Python environment, then run python -m playwright install chromium") from exc
    url = street_url(location, start_yaw, pitch, hfov)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": width, "height": height}, locale="en-US")
                page.goto(url, wait_until="commit", timeout=45000)
                page.wait_for_url(re.compile(r",[\d.]+a,"), wait_until="commit", timeout=60000)
                page.wait_for_selector('[role="application"] canvas', timeout=20000)
                page.wait_for_selector('img[src*="mapslogo"]:visible', timeout=30000)
                page.wait_for_timeout(1500)
                lat, lng = parse_location(page.url)
                if distance_meters(parse_location(location), (lat, lng)) > radius:
                    raise ValueError("Street View is outside the search radius.")
                check()
                sign = 1 if direction == "clockwise" else -1
                start, focal, arc = _prepare_turn(page, width, height, sign, check)
                page.add_style_tag(content="""
                    body * { visibility: hidden !important; }
                    [role="application"], [role="application"] canvas { visibility: visible !important; }
                """)
                yield _turn_frames(page, width, height, count, sign, start, focal, arc, check)
            finally:
                browser.close()
    except Error as exc:
        raise RuntimeError(f"Street View browser capture failed. Check Chromium installation and Maps access: {exc}") from exc


def _prepare_turn(
    page: Page, width: int, height: int, sign: int, check: Callable[[], None],
) -> tuple[float, float, float]:
    cx, cy = width / 2, height / 2
    start = _heading(page)
    # Measure the pixel-to-angle relationship for the active viewport and zoom.
    # The extra 14 pixels engage Maps' drag gesture before the first sample.
    span = int(min(width, height) * 0.3)
    measured = _drag(page, -sign * span, cx, cy)
    if not 1 < -sign * measured < 120:
        raise ValueError("Street View did not turn as expected. Try a location with a full panorama.")
    focal = span / (2 * math.tan(math.radians(abs(measured)) / 2))
    # Sweep backwards first so high-resolution imagery has loaded before encoding.
    arc = min(50, abs(measured))
    sweeps = math.ceil((360 - abs(measured)) / arc)
    for n in range(sweeps):
        check()
        remaining = (sign * (_heading(page) - start)) % 360
        target = remaining / (sweeps - n)
        distance = 2 * focal * math.tan(math.radians(target / 2))
        if not 0 < distance < width - 32:
            raise ValueError("Cannot calibrate Street View. Try a smaller pitch or wider viewport.")
        _drag(page, -sign * distance, cx, cy)
    page.wait_for_timeout(2000)
    return start, focal, arc


def _turn_frames(
    page: Page, width: int, height: int, count: int, sign: int, start: float,
    focal: float, arc: float, check: Callable[[], None],
) -> Iterator[np.ndarray]:
    cx, cy = width / 2, height / 2
    step = 360 / count
    group = max(1, int(arc / step))
    # Maps publishes heading on release. Correct accumulated error across the next drag.
    for first in range(0, count, group):
        check()
        end = min(count, first + group)
        delta = (sign * (_heading(page) - start) - first * step + 180) % 360 - 180
        if abs(delta) > 6:
            raise RuntimeError("Street View lost the selected heading. Try a smaller pitch or a wider view.")
        half = math.radians(((end - first) * step - delta) / 2)
        page.mouse.move(cx + sign * (focal * math.tan(half) + 14), cy)
        page.mouse.down()
        for index in range(first, end):
            angle = half * (1 - 2 * (index - first) / (end - first))
            page.mouse.move(cx + sign * focal * math.tan(angle), cy)
            page.wait_for_timeout(90)
            shot = page.screenshot(type="png")
            with Image.open(io.BytesIO(shot)) as image:
                yield np.array(image.convert("RGB"))
        page.mouse.move(cx - sign * focal * math.tan(half), cy)
        page.wait_for_timeout(400)
        page.mouse.up()
        page.wait_for_timeout(1000)
    if abs((_heading(page) - start + 180) % 360 - 180) > 6:
        raise RuntimeError("Street View did not complete a full turn.")
