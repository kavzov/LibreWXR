# SPDX-License-Identifier: AGPL-3.0-or-later
"""IFS rain/snow edge: stored snow fraction, interpolated per pixel.

The snow decision used to be a boolean per 0.1° cell looked up with the
nearest (floor) cell, so rain/snow edges ran along 0.1° lines.  IFS frames
now store the snowfall share of precipitation (uint8) and ``get_snow_mask``
interpolates it bilinearly before applying ``ecmwf_snow_ratio_threshold``.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from librewxr.config import settings
from librewxr.data.pinned_model import attach_ifs_pinner, find_pinned_files
from librewxr.data.store import FrameStore, RadarFrame
from librewxr.data.weather_fields import WeatherField
from librewxr.sources.world.ifs.grid import (
    GRID_HEIGHT,
    GRID_WIDTH,
    NORTH,
    PIXEL_SIZE,
    WEST,
    ECMWFGrid,
    encode_snow_fraction,
)
from librewxr.sources.world.ifs.interpolation import interpolate_timesteps
from librewxr.sources.world.ifs.models import WeatherFrame
from librewxr.tiles.coordinates import COMPOSITE_HEIGHT, COMPOSITE_WIDTH

pytestmark = pytest.mark.ecmwf

SHAPE = (GRID_HEIGHT, GRID_WIDTH)
CELL_LAT = NORTH - np.arange(GRID_HEIGHT, dtype=np.float64) * PIXEL_SIZE
CELL_LON = WEST + np.arange(GRID_WIDTH, dtype=np.float64) * PIXEL_SIZE

# A slanted rain/snow edge through (68.4 N, 17.4 E), near Narvik: the snow
# ratio rises 0.04 per 0.1° towards the north-west, so the 0.5 contour is
# a straight line crossing the 0.1° cells at an odd angle.
LAT0, LON0 = 68.4, 17.4
SLOPE_LAT, SLOPE_LON = 0.4, -0.15  # ratio change per degree


def _analytic_ratio(lat, lon):
    return 0.5 + SLOPE_LAT * (lat - LAT0) + SLOPE_LON * (lon - LON0)


def _gradient_fields() -> tuple[np.ndarray, np.ndarray]:
    lat, lon = np.meshgrid(CELL_LAT, CELL_LON, indexing="ij")
    ratio = np.clip(_analytic_ratio(lat, lon), 0.0, 1.0).astype(np.float32)
    precip = np.full(SHAPE, 2.0, dtype=np.float32)  # mm/h everywhere
    return precip, precip * ratio


def _grid_with(snow: np.ndarray, timestamp: int = 1_000) -> ECMWFGrid:
    grid = ECMWFGrid()
    grid._timesteps[timestamp] = WeatherFrame(
        timestamp,
        {WeatherField.PRECIPITATION: np.full(SHAPE, 100, dtype=np.uint8)},
        snow,
    )
    return grid


def _pixels(step: float = 0.004):
    """A dense pixel grid, 1.1 x 3.6 degrees, that the edge crosses."""
    lats = np.arange(67.85, 68.95, step)
    lons = np.arange(15.6, 19.2, step)
    return np.meshgrid(lats, lons, indexing="ij")


def _edge_positions(snow: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Longitude of the first rain pixel in each row (snow lies west)."""
    assert snow.any(axis=1).all() and (~snow).any(axis=1).all()
    first_rain = np.argmax(~snow, axis=1)
    return lon[np.arange(lon.shape[0]), first_rain]


def _gradient_errors(snow_mask: np.ndarray, lat, lon) -> int:
    """Pixels on the wrong side of the true 0.5 contour (beyond rounding)."""
    ratio = _analytic_ratio(lat, lon)
    clear = np.abs(ratio - 0.5) > 1.0 / 255  # the uint8 quantisation step
    return int(((snow_mask != (ratio > 0.5)) & clear).sum())


# --- encoding ---------------------------------------------------------------


def test_encode_precipitation_returns_the_snow_fraction():
    precip, snow = _gradient_fields()
    dbz, fraction = ECMWFGrid._encode_precipitation(precip, snow, "test")
    assert dbz.dtype == np.uint8 and fraction.dtype == np.uint8
    assert fraction.shape == SHAPE
    row = int(round((NORTH - LAT0) / PIXEL_SIZE))
    col = int(round((LON0 - WEST) / PIXEL_SIZE))
    assert abs(int(fraction[row, col]) - 128) <= 1
    # The Z-R choice still uses the cell's own ratio: snow cells encode
    # differently from rain cells at the same rate.
    assert dbz[row - 5, col] != dbz[row + 5, col]


def test_dry_cells_take_the_fraction_of_the_nearest_wet_cell():
    ratio = np.zeros((7, 31), dtype=np.float32)
    defined = np.zeros((7, 31), dtype=bool)
    ratio[:, :3] = 1.0  # snow on the west
    defined[:, :3] = True
    ratio[:, 28:] = 0.2  # rain on the east; dry cells 3..27 meet at 15
    defined[:, 28:] = True
    encoded = encode_snow_fraction(ratio, defined)
    # Wet cells keep their own fraction exactly.
    assert (encoded[:, :3] == 255).all() and (encoded[:, 28:] == 51).all()
    # Dry cells: the nearest wet cell's fraction, softened across the line
    # where the two regions meet.
    assert (encoded[:, 3:10] >= 250).all()  # well inside the snow side
    assert (encoded[:, 21:28] <= 56).all()  # well inside the rain side
    assert (encoded[:, 3:13] > 127).all() and (encoded[:, 18:28] < 128).all()
    assert (np.diff(encoded[3].astype(int)) <= 0).all()  # a ramp, no steps back


def test_no_wet_cell_means_rain_everywhere():
    encoded = encode_snow_fraction(
        np.ones((4, 4), np.float32), np.zeros((4, 4), bool)
    )
    assert encoded.dtype == np.uint8 and not encoded.any()


def test_snow_next_to_dry_cells_has_no_rain_rim():
    """A snow area bordering model-dry cells stays snow up to the border.

    With the ratio set to 0 in dry cells, interpolation (and before it the
    nearest cell of a radar echo over a dry cell) drew a rain rim around
    every snow area.
    """
    precip = np.zeros(SHAPE, dtype=np.float32)
    row = int((NORTH - 68.0) / PIXEL_SIZE)
    col = int((17.0 - WEST) / PIXEL_SIZE)
    precip[row - 10:row + 10, col - 10:col + 10] = 1.0
    _dbz, fraction = ECMWFGrid._encode_precipitation(precip, precip.copy(), "t")
    grid = _grid_with(fraction)
    lat, lon = np.meshgrid(
        np.arange(67.0, 69.0, 0.01), np.arange(16.0, 18.0, 0.01), indexing="ij",
    )
    assert grid.get_snow_mask(lat, lon, 1_000).all()


# --- sampling ---------------------------------------------------------------


def test_snow_edge_follows_a_smooth_gradient_without_cell_steps():
    precip, snow = _gradient_fields()
    _dbz, fraction = ECMWFGrid._encode_precipitation(precip, snow, "test")
    lat, lon = _pixels()
    mask = _grid_with(fraction).get_snow_mask(lat, lon, 1_000)

    assert mask.dtype == bool and mask.shape == lat.shape
    assert _gradient_errors(mask, lat, lon) == 0
    # Row by row the edge moves by about 0.004 * 0.4 / 0.15 = 0.011° of
    # longitude; a cell lookup jumps in 0.1° steps instead.
    jumps = np.abs(np.diff(_edge_positions(mask, lon)))
    assert jumps.max() < 0.03
    # ...and the edge takes many distinct positions, not one per cell.
    assert np.unique(np.round(_edge_positions(mask, lon), 3)).size > 150


def test_legacy_cell_lookup_fails_the_same_check():
    """The check above detects the old 0.1° steps (it is not vacuous)."""
    precip, snow = _gradient_fields()
    ratio = snow / precip
    legacy = ratio > settings.ecmwf_snow_ratio_threshold  # old bool storage
    lat, lon = _pixels()
    mask = _grid_with(legacy).get_snow_mask(lat, lon, 1_000)

    assert _gradient_errors(mask, lat, lon) > 1_000
    jumps = np.abs(np.diff(_edge_positions(mask, lon)))
    assert jumps.max() >= 0.1 - 1e-6


def test_legacy_bool_mask_keeps_the_nearest_cell_lookup():
    """Frames and pins written as bool keep rendering exactly as before."""
    legacy = np.zeros(SHAPE, dtype=bool)
    row = int((NORTH - 68.4) / PIXEL_SIZE)
    col = int((17.4 - WEST) / PIXEL_SIZE)
    legacy[row, col] = True
    grid = _grid_with(legacy)
    cell_lat = NORTH - row * PIXEL_SIZE
    cell_lon = WEST + col * PIXEL_SIZE
    inside = np.array([[cell_lat - 0.01, cell_lat - 0.09]])
    inside_lon = np.array([[cell_lon + 0.01, cell_lon + 0.09]])
    assert grid.get_snow_mask(inside, inside_lon, 1_000).all()
    assert not grid.get_snow_mask(
        np.array([cell_lat + 0.01]), np.array([cell_lon + 0.01]), 1_000,
    ).any()


def test_threshold_applies_to_the_interpolated_fraction(monkeypatch):
    fraction = np.full(SHAPE, 100, dtype=np.uint8)  # ratio 0.39
    grid = _grid_with(fraction)
    lat, lon = np.array([[60.03]]), np.array([[10.07]])
    assert not grid.get_snow_mask(lat, lon, 1_000)[0, 0]
    monkeypatch.setattr(settings, "ecmwf_snow_ratio_threshold", 0.35)
    assert grid.get_snow_mask(lat, lon, 1_000)[0, 0]


# --- interpolation and pins ---------------------------------------------------


def _precip_blob() -> np.ndarray:
    precip = np.zeros(SHAPE, dtype=np.uint8)
    precip[200:260, 1900:1960] = 120
    return precip


def test_synthetic_frames_carry_a_fraction():
    frames = {
        ts: WeatherFrame(
            ts,
            {WeatherField.PRECIPITATION: _precip_blob()},
            np.full(SHAPE, value, dtype=np.uint8),
        )
        for ts, value in ((0, 60), (3600, 180))
    }
    result = interpolate_timesteps(frames, interval_seconds=1800)
    middle = result[1800].snow_mask
    assert middle.dtype == np.uint8
    assert abs(int(middle[230, 1930]) - 120) <= 1  # blended, not 0/1


def test_legacy_masks_interpolate_as_fractions():
    frames = {
        ts: WeatherFrame(
            ts,
            {WeatherField.PRECIPITATION: _precip_blob()},
            np.full(SHAPE, True, dtype=bool),
        )
        for ts in (0, 3600)
    }
    result = interpolate_timesteps(frames, interval_seconds=1800)
    assert all(frame.snow_mask.dtype == np.uint8 for frame in result.values())
    assert (result[1800].snow_mask == 255).all()


def _pinning_store(tmp_path, grid) -> FrameStore:
    store = FrameStore(max_frames=4, cache_dir=tmp_path)
    assert attach_ifs_pinner(store, [grid])
    return store


def _radar() -> np.ndarray:
    data = np.zeros((COMPOSITE_HEIGHT, COMPOSITE_WIDTH), dtype=np.uint8)
    data[2500:2700, 6000:6200] = 128
    return data


def test_pins_keep_the_fraction_on_disk_and_after_restart(tmp_path):
    fraction = np.full(SHAPE, 200, dtype=np.uint8)
    grid = _grid_with(fraction)
    grid._reference_time = "2026-12-07T00:00:00+00:00"
    store = _pinning_store(tmp_path, grid)
    asyncio.run(store.add_frame(RadarFrame(1_200, {"USCOMP": _radar()})))
    assert asyncio.run(store.pin_missing_models()) == 1
    pin = asyncio.run(store.get_frame_models())[1_200]
    assert pin.snow.dtype == np.uint8 and (pin.snow == 200).all()
    _token, _source, _precip, snow_path = find_pinned_files(tmp_path / "radar", 1_200)
    assert snow_path.name.endswith("_snowratio.dat")

    restarted = _pinning_store(tmp_path, grid)
    asyncio.run(restarted.add_frame(RadarFrame(1_200, {"USCOMP": _radar()})))
    asyncio.run(restarted.pin_missing_models())
    reopened = asyncio.run(restarted.get_frame_models())[1_200]
    assert reopened.snow.dtype == np.uint8 and (reopened.snow == 200).all()

    view = grid.pinned_view(reopened.source_time, reopened.precip, reopened.snow)
    assert view.get_snow_mask(np.array([60.0]), np.array([10.0]), 1_000).all()


def test_legacy_bool_pins_reopen_as_masks(tmp_path):
    grid = _grid_with(np.ones(SHAPE, dtype=bool))
    grid._reference_time = "2026-12-07T00:00:00+00:00"
    store = _pinning_store(tmp_path, grid)
    asyncio.run(store.add_frame(RadarFrame(1_200, {"USCOMP": _radar()})))
    asyncio.run(store.pin_missing_models())
    _token, _source, _precip, snow_path = find_pinned_files(tmp_path / "radar", 1_200)
    assert snow_path.name.endswith("_snow.dat")

    restarted = _pinning_store(tmp_path, grid)
    asyncio.run(restarted.add_frame(RadarFrame(1_200, {"USCOMP": _radar()})))
    asyncio.run(restarted.pin_missing_models())
    reopened = asyncio.run(restarted.get_frame_models())[1_200]
    assert reopened.snow.dtype == np.bool_ and reopened.snow.all()


# --- state: fractions under their own keys ------------------------------------


def test_grid_state_keeps_fractions_under_their_own_key(tmp_path):
    """An older reader sees no ``snow_mask`` (rain, refetch), never uint8 as bool."""
    producer = ECMWFGrid(cache_dir=tmp_path)
    run = "2026-12-07T00:00:00Z"
    frames = type(producer._timesteps)()
    for ts, snow in ((1_000, np.full(SHAPE, 200, np.uint8)), (4_600, np.ones(SHAPE, bool))):
        frames[ts] = producer._persist_frame(
            run,
            WeatherFrame(ts, {WeatherField.PRECIPITATION: np.full(SHAPE, 90, np.uint8)}, snow),
        )
    producer._timesteps = frames
    producer._reference_time = run
    state = producer.__getstate__()
    entries = state["timesteps"]
    assert "snow_mask" not in entries["1000"] and "snow_ratio" in entries["1000"]
    assert "snow_mask" in entries["4600"] and "snow_ratio" not in entries["4600"]

    consumer = ECMWFGrid(cache_dir=tmp_path)
    consumer.__setstate__(state)
    assert consumer._timesteps[1_000].snow_mask.dtype == np.uint8
    assert (consumer._timesteps[1_000].snow_mask == 200).all()
    assert consumer._timesteps[4_600].snow_mask.dtype == np.bool_


def test_store_state_keeps_pinned_fractions_under_their_own_key(tmp_path):
    grid = _grid_with(np.full(SHAPE, 200, dtype=np.uint8))
    grid._reference_time = "2026-12-07T00:00:00+00:00"
    store = _pinning_store(tmp_path, grid)
    asyncio.run(store.add_frame(RadarFrame(1_200, {"USCOMP": _radar()})))
    asyncio.run(store.pin_missing_models())
    state = store.__getstate__()
    model = state["frames"][0]["model"]
    assert "snow" not in model and model["snow_ratio"][0].endswith("_snowratio.dat")

    worker = FrameStore.__new__(FrameStore)
    worker.__setstate__(state)
    pin = worker._by_ts[1_200].model
    assert pin.snow.dtype == np.uint8 and (pin.snow == 200).all()
