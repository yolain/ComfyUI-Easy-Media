import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("street_view", Path(__file__).parents[1] / "utils/street_view.py")
street = importlib.util.module_from_spec(spec)
spec.loader.exec_module(street)


@pytest.mark.parametrize("location", [
    "35.1, -122.3",
    "https://www.google.com/maps/@35.1,-122.3,3a,75y,80h,88t/data=!3m7",
    "https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=35.1%2C-122.3",
])
def test_maps_coordinates(location):
    assert street.parse_location(location) == (35.1, -122.3)


@pytest.mark.parametrize("location", ["", "90.1,0", "0,-181", "https://maps.app.goo.gl/abc"])
def test_invalid_location(location):
    with pytest.raises(ValueError):
        street.parse_location(location)


def test_search_radius_wraps_at_date_line():
    assert street.distance_meters((0, 179.9999), (0, -180)) == pytest.approx(11.12, abs=.01)
