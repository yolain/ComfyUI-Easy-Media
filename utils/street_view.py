"""Parse selected Google Maps coordinates and camera orientation."""

from __future__ import annotations

import math
import re
from urllib.parse import unquote


Position = tuple[float, float]
_COORDS = r"([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)"


def parse_location(location: str) -> Position:
    """Read a coordinate pair or expanded Maps URL without requesting the URL."""
    value = unquote(location.strip())
    match = re.fullmatch(_COORDS, value) or re.search(r"(?:@|[?&](?:viewpoint|query|q)=)" + _COORDS, value)
    if match is None:
        raise ValueError("Enter latitude,longitude or the full Street View address bar URL (not a short link).")
    lat, lon = map(float, match.groups())
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Latitude or longitude out of range")
    return lat, lon


def panorama_id(location: str) -> str | None:
    match = re.search(r"(?:[?&]pano=|!1s)([\w-]+)(?=[!&#]|$)", unquote(location))
    return match[1] if match else None


def panorama_heading(location: str) -> float | None:
    value = unquote(location)
    match = re.search(r"[?&]heading=(-?\d+(?:\.\d+)?)", value) or re.search(r",(-?\d+(?:\.\d+)?)h\b", value)
    return float(match[1]) if match else None


def distance_meters(a: Position, b: Position) -> float:
    lat1, lat2 = math.radians(a[0]), math.radians(b[0])
    dlon = math.radians(b[1] - a[1])
    hav = math.sin((lat1 - lat2) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 12_742_000 * math.asin(math.sqrt(min(hav, 1.0)))
