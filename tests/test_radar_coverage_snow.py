"""Shorter OPERA range where the model expects snow (content revision 2).

Far from a radar the lowest beam passes above shallow snow showers and
OPERA reports them as dry.  In snow the OPERA circle shrinks to the
snow range, so the satellite estimate or the model fills the ring
between it and the full 200 km; in rain nothing changes.
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import numpy as np
import pytest

from librewxr.data import coverage as cov
from librewxr.data.regions import REGIONS
from librewxr.tiles import renderer
from librewxr.tiles.coordinates import tile_pixel_latlons
from librewxr.tiles.radar_data import (
    FLAG_MODEL,
    FLAG_SATELLITE,
    RADAR_DATA_TILE_SIZE,
    clear_radar_provenance_cache,
    radar_provenance,
)

pytestmark = pytest.mark.store

VILNIUS = (54.6262, 25.1067)
SIZE = RADAR_DATA_TILE_SIZE


@pytest.fixture
def opera_vilnius():
    """OPERA coverage = one station near Vilnius, snow range 150 km."""
    state = [
        cov._COVERAGE_MASKS, cov._FEATHER_MASKS, cov._COVERAGE_MARGINS,
        cov._COVERAGE_RANGES_KM, cov._SNOW_MARGINS_KM,
    ]
    before = [dict(d) for d in state]
    cov.build_coverage_masks({"OPERA": [VILNIUS]}, range_overrides={"OPERA": 200.0})
    cov.set_snow_ranges({"OPERA": 150.0})
    clear_radar_provenance_cache()
    yield
    clear_radar_provenance_cache()
    for d, saved in zip(state, before):
        d.clear()
        d.update(saved)


def _tile_at(lat: float, lon: float, z: int) -> tuple[int, int]:
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return x, y


def _distance_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Distance from Vilnius in the mask builder's own metric."""
    dlat = (lat - VILNIUS[0]) * 111.0
    dlon = (lon - VILNIUS[1]) * 111.0 * math.cos(math.radians(VILNIUS[0]))
    return np.hypot(dlat, dlon)


# A z7 tile ~165-245 km east of Vilnius: it spans the snow ring
# (150-200 km) and the area beyond the full range.
Z = 7
X, Y = _tile_at(VILNIUS[0], VILNIUS[1] + 175.0 / (111.0 * math.cos(math.radians(VILNIUS[0]))), Z)


def _ring_masks(size: int = SIZE):
    lat, lon = tile_pixel_latlons(Z, X, Y, size)
    d = _distance_km(lat, lon)
    # Keep a 1.5 km margin around the two edges (bilinear mask).
    ring = (d > 151.5) & (d < 198.5)
    outside = d > 201.5
    inside = d < 148.5
    return ring, outside, inside


def test_tile_spans_the_ring(opera_vilnius):
    ring, outside, _inside = _ring_masks()
    assert ring.mean() > 0.2 and outside.any()


def test_provenance_in_snow_hands_the_ring_to_the_satellite(opera_vilnius):
    ring, outside, _ = _ring_masks()
    names = ("OPERA", "RRQPE")
    rain = radar_provenance(names, Z, X, Y)
    snow = radar_provenance(names, Z, X, Y, np.ones((SIZE, SIZE), dtype=bool))
    assert (rain[ring] == 0).all()
    assert (snow[ring] == FLAG_SATELLITE).all()
    assert (rain[outside] == FLAG_SATELLITE).all()
    assert (snow[outside] == FLAG_SATELLITE).all()
    assert not snow.flags.writeable

    # Without the satellite the model fills the ring.
    model = radar_provenance(("OPERA",), Z, X, Y, np.ones((SIZE, SIZE), dtype=bool))
    assert (model[ring] == FLAG_MODEL).all()

    # The snow-free result stays the cached, shared one.
    assert radar_provenance(names, Z, X, Y) is rain


def test_tile_coverage_snow_only_where_it_matters(opera_vilnius):
    chain = MagicMock()
    chain.has_data.return_value = True
    chain.get_snow_mask.side_effect = lambda lat, lon, ts: np.ones(lat.shape, dtype=bool)

    snow = renderer.tile_coverage_snow(["OPERA", "RRQPE"], chain, Z, X, Y, SIZE, 4, 123)
    assert snow is not None and snow.shape == (SIZE + 8, SIZE + 8)
    assert chain.get_snow_mask.call_args.args[2] == 123

    # A tile next to the radar never touches the ring: no model lookup.
    chain.get_snow_mask.reset_mock()
    nx, ny = _tile_at(VILNIUS[0], VILNIUS[1], 9)  # a ~45 km tile
    assert renderer.tile_coverage_snow(["OPERA"], chain, 9, nx, ny, SIZE, 0, 123) is None
    chain.get_snow_mask.assert_not_called()

    # No region with a snow range, no model data or no snow: nothing.
    assert renderer.tile_coverage_snow(["RRQPE"], chain, Z, X, Y, SIZE, 0, 123) is None
    assert renderer.tile_coverage_snow(["OPERA"], None, Z, X, Y, SIZE, 0, 123) is None
    chain.get_snow_mask.side_effect = lambda lat, lon, ts: np.zeros(lat.shape, dtype=bool)
    assert renderer.tile_coverage_snow(["OPERA"], chain, Z, X, Y, SIZE, 0, 123) is None
    chain.has_data.return_value = False
    assert renderer.tile_coverage_snow(["OPERA"], chain, Z, X, Y, SIZE, 0, 123) is None


def test_composite_in_snow_lets_the_satellite_fill_the_ring(opera_vilnius):
    """Dry OPERA claims the ring in rain; in snow wet RRQPE shows there."""
    opera, rrqpe = REGIONS["OPERA"], REGIONS["RRQPE"]
    frames = {
        "OPERA": np.zeros((opera.grid_height, opera.grid_width), dtype=np.uint8),
        "RRQPE": np.full((rrqpe.grid_height, rrqpe.grid_width), 120, dtype=np.uint8),
    }
    ring, outside, inside = _ring_masks()
    args = (frames, [opera, rrqpe], Z, X, Y, SIZE, False, False, 0)
    rain = renderer._composite_regions(*args)
    snow = renderer._composite_regions(
        *args, coverage_snow=np.ones((SIZE, SIZE), dtype=bool),
    )
    assert (rain[ring] == 0).all()
    assert (snow[ring] == 120).all()
    assert (rain[outside] == 120).all() and (snow[outside] == 120).all()


def test_model_fill_in_snow_reaches_into_the_ring(opera_vilnius):
    """Without a satellite region the model fills the ring in snow."""
    opera = REGIONS["OPERA"]
    chain = MagicMock()
    chain.has_data.return_value = True
    chain.sample.side_effect = lambda lat, lon, *a, **k: np.full(lat.shape, 110, dtype=np.uint8)
    ring, outside, _ = _ring_masks()
    values = np.zeros((SIZE, SIZE), dtype=np.uint8)
    rain = renderer._fill_ecmwf_fallback(
        values.copy(), [opera], Z, X, Y, SIZE, 0, chain, 123,
    )
    snow = renderer._fill_ecmwf_fallback(
        values.copy(), [opera], Z, X, Y, SIZE, 0, chain, 123,
        coverage_snow=np.ones((SIZE, SIZE), dtype=bool),
    )
    assert (rain[ring] == 0).all() and (snow[ring] > 0).all()
    assert (rain[outside] > 0).all() and (snow[outside] > 0).all()


@pytest.mark.parametrize(("setting", "expected"), [(150.0, {"OPERA": 150.0}), (0.0, {})])
def test_opera_provider_carries_the_snow_range(setting, expected):
    from types import SimpleNamespace

    from librewxr.config import settings
    from librewxr.sources.regional.europe.radar.opera import radar_provider

    assert settings.opera_snow_range_km == 150.0  # documented default
    contribution = radar_provider(
        SimpleNamespace(
            opera_base_url="https://example.invalid", opera_snow_range_km=setting,
            opera_periodic_rebuild=False,
        ),
    )
    assert contribution.snow_range_overrides == expected
