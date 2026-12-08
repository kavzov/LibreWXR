# SPDX-License-Identifier: AGPL-3.0-or-later
"""IFS fill pinned to past radar frames (radar data tiles, decision 1')."""

from __future__ import annotations

import asyncio
import io
import re
import time

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from librewxr.api import routes
from librewxr.data.nwp_source import NWPChain
from librewxr.data.pinned_model import (
    attach_ifs_pinner,
    find_pinned_files,
    ifs_model_pinner,
)
from librewxr.data.store import FrameStore, RadarFrame
from librewxr.data.weather_fields import WeatherField
from librewxr.sources.world.ifs.grid import GRID_HEIGHT, GRID_WIDTH, ECMWFGrid
from librewxr.sources.world.ifs.models import WeatherFrame
from librewxr.tiles.cache import TileCache
from librewxr.tiles.coordinates import COMPOSITE_HEIGHT, COMPOSITE_WIDTH
from librewxr.tiles.radar_data import (
    FLAG_MODEL,
    RADAR_DATA_FRAME_PATTERN,
    clear_radar_provenance_cache,
    model_token,
    past_model_token,
)

SHAPE = (GRID_HEIGHT, GRID_WIDTH)
RUN_A = "2026-12-04T00:00:00+00:00"
RUN_B = "2026-12-04T06:00:00+00:00"
# z4 8/5 is western Europe: outside USCOMP, so filled by the model only.
EUROPE = (4, 8, 5)


def _radar() -> np.ndarray:
    data = np.zeros((COMPOSITE_HEIGHT, COMPOSITE_WIDTH), dtype=np.uint8)
    data[2500:2700, 6000:6200] = 128
    return data


def _publish(grid: ECMWFGrid, run: str, steps: dict[int, int], snow: bool = False) -> None:
    """Replace the grid's run, as a model publication does."""
    frames = type(grid._timesteps)()
    for ts, value in steps.items():
        frames[ts] = WeatherFrame(
            ts,
            {WeatherField.PRECIPITATION: np.full(SHAPE, value, dtype=np.uint8)},
            np.full(SHAPE, snow, dtype=bool),
        )
    grid._timesteps = frames
    grid._reference_time = run


@pytest.fixture
def grid():
    return ECMWFGrid()


def _store(tmp_path, grid, **kwargs) -> FrameStore:
    store = FrameStore(max_frames=4, cache_dir=tmp_path, **kwargs)
    assert attach_ifs_pinner(store, [object(), grid])
    return store


# --- IFS copy ---------------------------------------------------------------


def test_pin_precipitation_copies_the_nearest_timestep(grid):
    assert grid.pin_precipitation(1_000) is None
    _publish(grid, RUN_A, {1_000: 100, 4_600: 140}, snow=True)
    version, source, precip, snow = grid.pin_precipitation(3_000)
    assert version == grid.model_version
    assert source == 4_600
    assert precip.shape == SHAPE and (precip == 140).all()
    assert snow.dtype == bool and snow.all()
    live = grid._timesteps[4_600]
    assert not np.shares_memory(precip, live.field(WeatherField.PRECIPITATION))
    assert not np.shares_memory(snow, live.snow_mask)


def test_unpublished_run_is_not_pinned(grid):
    _publish(grid, RUN_A, {1_000: 100})
    grid._reference_time = None
    assert ifs_model_pinner(grid)(1_000) is None


def test_pinned_view_answers_from_the_copy_only(grid):
    _publish(grid, RUN_A, {1_000: 0})
    view = grid.pinned_view(1_000, np.full(SHAPE, 150, np.uint8), np.ones(SHAPE, bool))
    lat, lon = np.array([[50.0]]), np.array([[10.0]])
    assert view.sample(lat, lon, 1_000)[0, 0] == 150
    assert view.get_snow_mask(lat, lon, 1_000)[0, 0]
    assert grid.sample(lat, lon, 1_000)[0, 0] == 0  # the live grid is untouched
    assert view.model_version == grid.model_version
    with pytest.raises(ValueError):
        grid.pinned_view(1_000, np.zeros((2, 2), np.uint8), None)


# --- FrameStore -------------------------------------------------------------


def test_frames_are_pinned_once_and_merges_keep_the_pin(tmp_path, grid):
    store = _store(tmp_path, grid)
    asyncio.run(store.add_frame(RadarFrame(1_200, {"USCOMP": _radar()})))
    assert asyncio.run(store.pin_missing_models()) == 0  # no model loaded yet
    assert asyncio.run(store.get_frame_models()) == {1_200: None}

    _publish(grid, RUN_A, {1_000: 120})
    assert asyncio.run(store.pin_missing_models()) == 1
    pin = asyncio.run(store.get_frame_models())[1_200]
    token_a = model_token(grid.model_version)
    assert (pin.token, pin.source_time) == (token_a, 1_000)
    assert (pin.precip == 120).all()
    files = sorted(p.name for p in (tmp_path / "radar").glob("1200_ifspin_*"))
    assert files == [
        f"1200_ifspin_{token_a}_1000_precip.dat",
        f"1200_ifspin_{token_a}_1000_snow.dat",
    ]

    # A new IFS run neither re-pins nor changes the pin of a merged frame.
    _publish(grid, RUN_B, {1_000: 0})
    assert asyncio.run(store.pin_missing_models()) == 0
    changed = _radar()
    changed[0, 0] = 1
    _evicted, merged = asyncio.run(store.add_frame(RadarFrame(1_200, {"USCOMP": changed})))
    assert merged
    assert asyncio.run(store.get_frame_models())[1_200] is pin
    assert store.frame_version(1_200) == 2

    # A new frame is pinned to the run loaded now.
    asyncio.run(store.add_frame(RadarFrame(1_800, {"USCOMP": _radar()})))
    assert asyncio.run(store.pin_missing_models()) == 1
    assert asyncio.run(store.get_frame_models())[1_800].token == model_token(grid.model_version)
    assert store.data_bytes == 2 * _radar().nbytes + 4 * GRID_HEIGHT * GRID_WIDTH


def test_pins_survive_the_state_round_trip(tmp_path, grid):
    store = _store(tmp_path, grid)
    _publish(grid, RUN_A, {1_000: 90})
    asyncio.run(store.add_frame(RadarFrame(1_200, {"USCOMP": _radar()})))
    asyncio.run(store.add_frame(RadarFrame(1_800, {"USCOMP": _radar()})))
    asyncio.run(store.pin_missing_models())
    state = store.__getstate__()
    assert state["frames"][0]["model"]["precip"][0].startswith("1200_ifspin_")

    worker = FrameStore.__new__(FrameStore)
    worker.__setstate__(state)
    pin = worker._by_ts[1_200].model
    assert pin.token == model_token(grid.model_version)
    assert (pin.precip == 90).all() and pin.snow is not None
    # An unchanged pin is reused on the next refresh, not reopened.
    worker.__setstate__(store.__getstate__())
    assert worker._by_ts[1_200].model is pin

    # A pin file that vanished drops the whole frame, like a region file.
    for path in (tmp_path / "radar").glob("1800_ifspin_*"):
        path.unlink()
    fresh = FrameStore.__new__(FrameStore)
    fresh.__setstate__(state)
    assert sorted(fresh._by_ts) == [1_200]


def test_restarted_pipeline_reuses_pins_from_disk(tmp_path, grid):
    store = _store(tmp_path, grid)
    _publish(grid, RUN_A, {1_000: 90})
    asyncio.run(store.add_frame(RadarFrame(1_200, {"USCOMP": _radar()})))
    asyncio.run(store.pin_missing_models())
    token_a = model_token(grid.model_version)

    _publish(grid, RUN_B, {1_000: 10})
    restarted = _store(tmp_path, grid)
    asyncio.run(restarted.add_frame(RadarFrame(1_200, {"USCOMP": _radar()})))
    assert asyncio.run(restarted.pin_missing_models()) == 1
    pin = asyncio.run(restarted.get_frame_models())[1_200]
    assert pin.token == token_a and (pin.precip == 90).all()
    assert find_pinned_files(tmp_path / "radar", 1_200)[0] == token_a


def test_eviction_removes_pin_files(tmp_path, grid):
    store = _store(tmp_path, grid)
    store._max_frames = 1
    _publish(grid, RUN_A, {1_000: 90})
    asyncio.run(store.add_frame(RadarFrame(1_200, {"USCOMP": _radar()})))
    asyncio.run(store.pin_missing_models())
    asyncio.run(store.add_frame(RadarFrame(1_800, {"USCOMP": _radar()})))
    assert not list((tmp_path / "radar").glob("1200_*"))


# --- tokens -----------------------------------------------------------------


class _Regional:
    latest_run_iso = "2026-12-04T10:00:00+00:00"
    frame_count = 18


def test_past_model_token_is_the_pin_unless_regional_models_join():
    pin = "m202612040000g1c3"
    assert past_model_token(pin) == pin
    assert past_model_token(pin, []) == pin
    with_regional = past_model_token(pin, [_Regional()])
    assert with_regional.startswith("m202612041000h")
    assert with_regional == past_model_token(pin, [_Regional()])
    assert with_regional != past_model_token("m202612040600g1c3", [_Regional()])


# --- API --------------------------------------------------------------------


@pytest.fixture
def pinned_api(tmp_path, grid):
    store = _store(tmp_path, grid)
    ts = int(time.time() // 300) * 300
    _publish(grid, RUN_A, {ts: 150})
    asyncio.run(store.add_frame(RadarFrame(ts, {"USCOMP": _radar()})))
    asyncio.run(store.pin_missing_models())

    names = (
        "frame_store", "tile_cache", "ecmwf_grid", "nwp_chain", "nowcast_store",
        "enabled_regions", "precip_mask", "satellite_grids",
    )
    previous = {name: getattr(routes, name) for name in names}
    routes.frame_store = store
    routes.tile_cache = TileCache(max_mb=50)
    routes.ecmwf_grid = grid
    routes.nwp_chain = NWPChain([grid])
    routes.nowcast_store = None
    routes.enabled_regions = ["USCOMP"]
    routes.precip_mask = None
    routes.satellite_grids = {}
    clear_radar_provenance_cache()
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield {"client": client, "ts": ts, "grid": grid}
    for name, value in previous.items():
        setattr(routes, name, value)
    clear_radar_provenance_cache()


def _past_token(api) -> str:
    response = api["client"].get("/public/weather-maps.json")
    assert response.status_code == 200
    (frame,) = response.json()["radar"]["data"]["frames"]
    return frame["frame"]


def _model_codes(api, token: str) -> np.ndarray:
    z, x, y = EUROPE
    response = api["client"].get(f"/v2/radar/data/v1/{token}/{z}/{x}/{y}.png")
    assert response.status_code == 200, response.text
    rgba = np.asarray(Image.open(io.BytesIO(response.content)))
    assert (rgba[..., 3] == 255).all()
    return rgba


def test_ifs_update_keeps_past_token_and_data(pinned_api):
    ts, grid = pinned_api["ts"], pinned_api["grid"]
    token = _past_token(pinned_api)
    token_a = model_token(grid.model_version)
    assert token == f"{ts}-k2r1{token_a}"
    assert re.match(RADAR_DATA_FRAME_PATTERN, token)
    before = _model_codes(pinned_api, token)
    assert (before[..., 0] > 0).all() and (before[..., 1] & FLAG_MODEL).all()

    # A new IFS run with no precipitation at all.
    _publish(grid, RUN_B, {ts: 0})
    routes.tile_cache = TileCache(max_mb=50)  # render again, not from cache
    assert model_token(grid.model_version) != token_a
    assert _past_token(pinned_api) == token  # the token stays
    after = _model_codes(pinned_api, token)
    np.testing.assert_array_equal(after, before)  # drawn from the pin

    # The live model really is dry there: palette tiles follow it.
    lat, lon = np.array([[48.0]]), np.array([[2.0]])
    assert grid.sample(lat, lon, ts)[0, 0] == 0


def test_unpinned_frame_follows_the_live_ifs(pinned_api):
    ts, grid = pinned_api["ts"], pinned_api["grid"]
    store = routes.frame_store
    store._by_ts[ts].model = None
    assert _past_token(pinned_api) == f"{ts}-k2r1{model_token(grid.model_version)}"
    _publish(grid, RUN_B, {ts: 0})
    assert _past_token(pinned_api) == f"{ts}-k2r1{model_token(grid.model_version)}"


def test_unusable_pin_is_never_drawn_from_the_live_model(pinned_api):
    ts = pinned_api["ts"]
    frame = routes.frame_store._by_ts[ts]
    pin = frame.model
    frame.model = type(pin)(pin.token, pin.source_time, np.zeros((2, 2), np.uint8), None)
    z, x, y = EUROPE
    response = pinned_api["client"].get(f"/v2/radar/data/v1/{_past_token(pinned_api)}/{z}/{x}/{y}.png")
    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
