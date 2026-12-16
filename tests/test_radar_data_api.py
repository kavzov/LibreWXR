# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Numeric radar data tile endpoints, metadata, cache and token semantics."""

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
from librewxr.colors.schemes import SCHEME_NAMES, get_lut
from librewxr.data.nowcast import NowcastFrame, NowcastStore
from librewxr.data.store import FrameStore, RadarFrame
from librewxr.tiles.cache import TileCache
from librewxr.tiles.coordinates import COMPOSITE_HEIGHT, COMPOSITE_WIDTH
from librewxr.tiles.radar_data import (
    FLAG_FORECAST,
    FLAG_MODEL,
    RADAR_DATA_FRAME_PATTERN,
    RADAR_DATA_MAX_ZOOM,
    clear_radar_provenance_cache,
    nowcast_frame_token,
    past_frame_token,
    radar_palette_revision,
)
from librewxr.tiles.renderer import compute_tile_geometry

pytestmark = pytest.mark.api

IMMUTABLE = "public, max-age=31536000, immutable"
# z4 3/6 covers the fixture's radar block (see tests/test_api.py).
WET = (4, 3, 6)


class _StubModelGrid:
    """Only what ``_weather_model_version`` reads."""

    def __init__(self, model_version: str) -> None:
        self.model_version = model_version


def _radar(value: int = 128) -> np.ndarray:
    data = np.zeros((COMPOSITE_HEIGHT, COMPOSITE_WIDTH), dtype=np.uint8)
    data[2500:2700, 6000:6200] = value
    return data


@pytest.fixture
def radar_api():
    store = FrameStore(max_frames=12)
    ts = int(time.time() // 300) * 300
    ts_prev = ts - 600
    asyncio.run(store.add_frame(RadarFrame(timestamp=ts_prev, regions={"USCOMP": _radar()})))
    asyncio.run(store.add_frame(RadarFrame(timestamp=ts, regions={"USCOMP": _radar()})))
    cache = TileCache(max_mb=20)

    names = (
        "frame_store", "tile_cache", "ecmwf_grid", "nwp_chain", "nowcast_store",
        "enabled_regions", "precip_mask", "satellite_grids",
    )
    previous = {name: getattr(routes, name) for name in names}
    routes.frame_store = store
    routes.tile_cache = cache
    routes.ecmwf_grid = None
    routes.nwp_chain = None
    routes.nowcast_store = None
    routes.enabled_regions = ["USCOMP"]
    routes.precip_mask = None
    routes.satellite_grids = {}
    clear_radar_provenance_cache()
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield {"client": client, "store": store, "cache": cache, "ts": ts, "ts_prev": ts_prev}
    for name, value in previous.items():
        setattr(routes, name, value)
    clear_radar_provenance_cache()


def _metadata(api) -> dict:
    response = api["client"].get("/public/weather-maps.json")
    assert response.status_code == 200
    return response.json()["radar"]


def _tile_url(frame: str, z: int, x: int, y: int) -> str:
    return f"/v2/radar/data/v1/{frame}/{z}/{x}/{y}.png"


def _rgba(body: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(body))
    assert image.format == "PNG"
    assert image.mode == "RGBA"
    return np.asarray(image)


def _assert_error(response, status: int) -> None:
    assert response.status_code == status, response.text
    assert response.headers["cache-control"] == "no-store"
    if status == 503:
        assert response.headers["retry-after"] == "5"
    else:
        assert "retry-after" not in response.headers


# --- metadata ---------------------------------------------------------------


def test_metadata_adds_radar_data_without_changing_existing_keys(radar_api):
    radar = _metadata(radar_api)
    ts, ts_prev = radar_api["ts"], radar_api["ts_prev"]
    assert [frame["time"] for frame in radar["past"]] == [ts_prev, ts]
    assert radar["past"][0]["version"] == f"r{ts_prev}.1.{routes.RADAR_BLUR_REVISION}"
    assert radar["motion"]["encoding"] == "rgb12-offset-2048"

    data = radar["data"]
    assert data["format_version"] == 1
    assert data["url_template"] == "/v2/radar/data/v1/{frame}/{z}/{x}/{y}.png"
    assert data["palette_url_template"] == (
        f"/v2/radar/data/v1/palette/{radar_palette_revision()}/{{scheme}}.png"
    )
    assert data["tile_size"] == 256
    assert (data["min_zoom"], data["max_zoom"]) == (0, RADAR_DATA_MAX_ZOOM)
    assert data["value"] == {
        "encoding": "uint8-n0q", "dbz_scale": 0.5, "dbz_offset": -32.0,
        "noise_floor_dbz": routes.settings.noise_floor_dbz,
    }
    assert data["flags"] == {"snow": 1, "satellite": 2, "model": 4, "forecast": 8}
    assert data["content_revision"] == 2
    assert data["nodata"] == "alpha-zero"
    assert data["rrqpe_dbz_offset"] == routes.settings.rrqpe_dbz_offset
    assert data["frames"] == [
        {"time": ts_prev, "frame": f"{ts_prev}-k2r1m0", "period": "past"},
        {"time": ts, "frame": f"{ts}-k2r1m0", "period": "past"},
    ]
    for frame in data["frames"]:
        assert re.match(RADAR_DATA_FRAME_PATTERN, frame["frame"])


def test_tokens_carry_the_ifs_model_version(radar_api, monkeypatch):
    monkeypatch.setattr(
        routes, "ecmwf_grid", _StubModelGrid("2026-12-04T06:00:00+00:00:g1:c3")
    )
    frames = _metadata(radar_api)["data"]["frames"]
    assert frames[-1]["frame"] == f"{radar_api['ts']}-k2r1m202612040600g1c3"


def test_nowcast_frames_need_an_anchor(radar_api, monkeypatch):
    ts = radar_api["ts"]
    store = NowcastStore()
    try:
        asyncio.run(store.replace_all([NowcastFrame(timestamp=ts + 600)]))
        monkeypatch.setattr(routes, "nowcast_store", store)
        assert [f["period"] for f in _metadata(radar_api)["data"]["frames"]] == [
            "past", "past",
        ]
    finally:
        store.cleanup()


# --- tiles ------------------------------------------------------------------


def _wet_tile(api, frame: str | None = None):
    if frame is None:
        frame = f"{api['ts']}-k2r1m0"
    return api["client"].get(_tile_url(frame, *WET))


def test_metadata_template_resolves_to_exact_geometry_codes(radar_api):
    data = _metadata(radar_api)["data"]
    frame = data["frames"][-1]
    url = data["url_template"].format(frame=frame["frame"], z=4, x=3, y=6)
    response = radar_api["client"].get(url)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-frame-timestamp"] == str(radar_api["ts"])
    rgba = _rgba(response.content)

    geometry = compute_tile_geometry(
        frame_regions={"USCOMP": _radar()}, z=4, x=3, y=6, tile_size=256,
        smooth=True, snow=True, nwp_chain=None, enabled_regions=["USCOMP"],
        frame_timestamp=radar_api["ts"],
    )
    pad = geometry.pad
    core = geometry.values[pad : pad + 256, pad : pad + 256]
    np.testing.assert_array_equal(rgba[..., 0], core)
    assert (rgba[..., 0] == 128).any()
    assert (rgba[..., 2] == 0).all()
    assert set(np.unique(rgba[..., 3])) <= {0, 255}
    # Without a model, pixels outside radar coverage carry no data at all.
    assert (rgba[rgba[..., 3] == 0, :3] == 0).all()
    wet = rgba[..., 0] > 0
    assert (rgba[wet, 3] == 255).all()
    assert np.isin(rgba[wet, 1], [0, FLAG_MODEL]).all()


def test_data_tile_is_immutable_with_etag_and_304(radar_api):
    response = _wet_tile(radar_api)
    assert response.headers["cache-control"] == IMMUTABLE
    etag = response.headers["etag"]
    again = radar_api["client"].get(
        _tile_url(f"{radar_api['ts']}-k2r1m0", *WET), headers={"If-None-Match": etag}
    )
    assert again.status_code == 304
    assert again.headers["cache-control"] == IMMUTABLE
    assert again.content == b""


def test_data_and_palette_tiles_share_one_geometry(radar_api, monkeypatch):
    ts = radar_api["ts"]
    assert _wet_tile(radar_api).status_code == 200
    assert radar_api["cache"].get((ts, *WET, 256, True, True)) is not None

    def _fail(*_args, **_kwargs):
        raise AssertionError("geometry recomputed")

    monkeypatch.setattr(routes, "compute_tile_geometry", _fail)
    palette = radar_api["client"].get(f"/v2/radar/{ts}/256/4/3/6/2/1_1.png")
    assert palette.status_code == 200
    # The encoded data tile itself is cached under its token too.
    radar_api["cache"].invalidate_timestamp(ts)
    assert _wet_tile(radar_api).status_code == 200


def test_data_tile_reuses_a_palette_tile_geometry(radar_api, monkeypatch):
    ts = radar_api["ts"]
    assert radar_api["client"].get(f"/v2/radar/{ts}/256/4/3/6/2/1_1.png").status_code == 200

    def _fail(*_args, **_kwargs):
        raise AssertionError("geometry recomputed")

    monkeypatch.setattr(routes, "compute_tile_geometry", _fail)
    assert _wet_tile(radar_api).status_code == 200


def test_dry_tile_inside_coverage_is_the_constant_dry_tile(radar_api):
    # z4 4/6 lies inside USCOMP but away from the radar block.
    response = radar_api["client"].get(_tile_url(f"{radar_api['ts']}-k2r1m0", 4, 4, 6))
    assert response.status_code == 200
    rgba = _rgba(response.content)
    assert (rgba[..., :3] == 0).all()
    assert (rgba[..., 3] == 255).any()


def test_tile_without_radar_or_model_has_no_data(radar_api):
    response = radar_api["client"].get(_tile_url(f"{radar_api['ts']}-k2r1m0", 4, 0, 0))
    assert response.status_code == 200
    assert (_rgba(response.content) == 0).all()


class _ModelChain:
    """A dry NWP chain: has data everywhere, never any precipitation."""

    def has_data(self) -> bool:
        return True

    def sample(self, lat, lon, timestamp=None, **_kwargs):
        return np.zeros(np.broadcast_shapes(lat.shape, lon.shape), dtype=np.uint8)

    def get_snow_mask(self, lat, lon, timestamp=None):
        return np.zeros(np.broadcast_shapes(lat.shape, lon.shape), dtype=bool)


def test_with_a_model_every_pixel_has_data(radar_api, monkeypatch):
    monkeypatch.setattr(routes, "nwp_chain", _ModelChain())
    response = radar_api["client"].get(_tile_url(f"{radar_api['ts']}-k2r1m0", 4, 0, 0))
    assert response.status_code == 200
    rgba = _rgba(response.content)
    assert (rgba[..., 3] == 255).all()
    assert (rgba[..., 0] == 0).all() and (rgba[..., 2] == 0).all()
    # No radar region here: every dry pixel says so (coverage mask).
    assert (rgba[..., 1] == FLAG_MODEL).all()


def test_dry_pixels_outside_radar_carry_the_model_flag(radar_api, monkeypatch):
    # z4 3/6 reaches south of USCOMP: dry pixels there are model fill.
    monkeypatch.setattr(routes, "nwp_chain", _ModelChain())
    response = radar_api["client"].get(_tile_url(f"{radar_api['ts']}-k2r1m0", 4, 3, 6))
    assert response.status_code == 200
    rgba = _rgba(response.content)
    assert (rgba[..., 3] == 255).all()
    dry = rgba[..., 0] == 0
    assert set(np.unique(rgba[dry, 1]).tolist()) == {0, FLAG_MODEL}
    # Radar-covered pixels keep G = 0, wet or dry.
    assert (rgba[~dry, 1] == 0).all()


def test_tokens_of_an_older_content_revision_are_gone(radar_api):
    client, ts = radar_api["client"], radar_api["ts"]
    # The same frame before the coverage flags (no k) and before the
    # smooth / snow-aware coverage (k1): cached tiles of it must not mix
    # with the new ones.
    _assert_error(client.get(_tile_url(f"{ts}-r1m0", *WET)), 410)
    _assert_error(client.get(_tile_url(f"{ts}-k1r1m0", *WET)), 410)
    _assert_error(client.get(_tile_url(f"{ts}-k3r1m0", *WET)), 503)


# --- nowcast ----------------------------------------------------------------


@pytest.fixture
def nowcast(radar_api, monkeypatch):
    ts = radar_api["ts"]
    store = NowcastStore()
    asyncio.run(store.replace_all(
        [
            NowcastFrame(timestamp=ts, regions={"USCOMP": _radar()}),
            NowcastFrame(timestamp=ts + 600, regions={"USCOMP": _radar()}),
        ],
        anchor=(ts, 1),
    ))
    monkeypatch.setattr(routes, "nowcast_store", store)
    yield store
    store.cleanup()


def test_nowcast_frames_are_tokened_by_their_anchor(radar_api, nowcast):
    ts = radar_api["ts"]
    frames = _metadata(radar_api)["data"]["frames"]
    assert frames[-1] == {
        "time": ts + 600, "frame": f"{ts + 600}-k2n{ts}v1m0", "period": "nowcast",
    }
    # The slot equal to the newest observation is not advertised twice.
    assert [f["time"] for f in frames].count(ts) == 1
    response = radar_api["client"].get(_tile_url(f"{ts + 600}-k2n{ts}v1m0", *WET))
    assert response.status_code == 200
    rgba = _rgba(response.content)
    wet = rgba[..., 0] > 0
    assert wet.any()
    assert (rgba[wet, 1] & FLAG_FORECAST).all()
    assert (rgba[~wet, 1] == 0).all()


def test_nowcast_anchor_survives_a_state_round_trip(nowcast):
    clone = NowcastStore()
    try:
        clone.__setstate__(nowcast.__getstate__())
        assert clone.anchor == nowcast.anchor == (nowcast.anchor[0], 1)
    finally:
        clone.cleanup()


def test_older_nowcast_is_gone_and_newer_asks_to_retry(radar_api, nowcast):
    ts, client = radar_api["ts"], radar_api["client"]
    _assert_error(client.get(_tile_url(f"{ts + 600}-k2n{ts_prev(radar_api)}v1m0", *WET)), 410)
    _assert_error(client.get(_tile_url(f"{ts + 600}-k2n{ts}v2m0", *WET)), 503)
    # A past token for a slot this worker still forecasts: not loaded yet.
    _assert_error(client.get(_tile_url(f"{ts + 600}-k2r1m0", *WET)), 503)
    # A forecast token for a slot that is now observed: replaced.
    _assert_error(client.get(_tile_url(f"{ts}-k2n{ts_prev(radar_api)}v1m0", *WET)), 410)


class _ChainWithSources(_ModelChain):
    def __init__(self, *sources):
        self.sources = list(sources)


class _Regional:
    def __init__(self, run, count):
        self.latest_run_iso = run
        self.frame_count = count


def test_nowcast_tokens_follow_every_chain_model(radar_api, nowcast, monkeypatch):
    ts, client = radar_api["ts"], radar_api["client"]
    hrrr = _Regional("2026-12-04T10:00:00+00:00", 18)
    ifs = _StubModelGrid("2026-12-04T00:00:00+00:00:g1:c7")
    monkeypatch.setattr(routes, "ecmwf_grid", ifs)
    monkeypatch.setattr(routes, "nwp_chain", _ChainWithSources(ifs, hrrr))
    first = _metadata(radar_api)["data"]["frames"][-1]["frame"]
    assert first.startswith(f"{ts + 600}-k2n{ts}v1m202612041000h")
    assert client.get(_tile_url(first, *WET)).status_code == 200
    past = _metadata(radar_api)["data"]["frames"][0]["frame"]
    # Regional models are not pinned: they enter past tokens live.
    assert re.fullmatch(rf"{ts_prev(radar_api)}-k2r1m202612041000h[0-9a-f]{{8}}", past)

    hrrr.frame_count = 19  # another lead of the same run
    second = _metadata(radar_api)["data"]["frames"][-1]["frame"]
    assert second != first
    assert _metadata(radar_api)["data"]["frames"][0]["frame"] != past
    _assert_error(client.get(_tile_url(first, *WET)), 503)  # cannot order: retry

    hrrr.latest_run_iso, hrrr.frame_count = "2026-12-04T11:00:00+00:00", 1
    _assert_error(client.get(_tile_url(second, *WET)), 410)


def ts_prev(api) -> int:
    return api["ts_prev"]



def test_nowcast_tile_carries_the_coverage_of_its_regions(radar_api, nowcast, monkeypatch):
    # The nowcast frame holds only USCOMP (extrapolated from its anchor):
    # the dry ground south of it is model fill, flagged like a past frame.
    monkeypatch.setattr(routes, "nwp_chain", _ModelChain())
    ts = radar_api["ts"]
    frames = radar_api["client"].get("/public/weather-maps.json").json()["radar"]["data"]
    token = next(f["frame"] for f in frames["frames"] if f["time"] == ts + 600)
    response = radar_api["client"].get(_tile_url(token, 4, 3, 6))
    assert response.status_code == 200
    rgba = _rgba(response.content)
    dry = rgba[..., 0] == 0
    assert set(np.unique(rgba[dry, 1]).tolist()) == {0, FLAG_MODEL}

# --- errors -----------------------------------------------------------------


def test_merged_frame_or_older_model_is_gone(radar_api, monkeypatch):
    ts, client = radar_api["ts"], radar_api["client"]
    _assert_error(client.get(_tile_url(f"{ts}-k2r0m0", *WET)), 410)
    monkeypatch.setattr(
        routes, "ecmwf_grid", _StubModelGrid("2026-12-04T06:00:00+00:00:g1:c3")
    )
    _assert_error(client.get(_tile_url(f"{ts}-k2r1m0", *WET)), 410)
    _assert_error(client.get(_tile_url(f"{ts}-k2r1m202612040600g1c2", *WET)), 410)
    assert client.get(_tile_url(f"{ts}-k2r1m202612040600g1c3", *WET)).status_code == 200


def test_newer_frame_version_or_model_asks_to_retry(radar_api):
    ts, client = radar_api["ts"], radar_api["client"]
    _assert_error(client.get(_tile_url(f"{ts}-k2r2m0", *WET)), 503)
    _assert_error(client.get(_tile_url(f"{ts}-k2r1m202612040600g1c3", *WET)), 503)


def test_frames_outside_the_window(radar_api):
    ts, ts_prev_, client = radar_api["ts"], radar_api["ts_prev"], radar_api["client"]
    _assert_error(client.get(_tile_url(past_frame_token(ts_prev_ - 300, 1, "m0"), *WET)), 410)
    _assert_error(client.get(_tile_url(past_frame_token(ts + 300, 1, "m0"), *WET)), 503)
    _assert_error(client.get(_tile_url(past_frame_token(ts - 300, 1, "m0"), *WET)), 404)
    _assert_error(
        client.get(_tile_url(nowcast_frame_token(ts + 300, ts, 1, "m0"), *WET)), 503
    )


@pytest.mark.parametrize(
    "path",
    [
        "/v2/radar/data/v1/latest/4/3/6.png",
        "/v2/radar/data/v1/1796377500-r1/4/3/6.png",
        "/v2/radar/data/v1/{ts}-r1m0/8/0/0.png",
        "/v2/radar/data/v1/{ts}-r1m0/4/16/0.png",
        "/v2/radar/data/v1/{ts}-r1m0/4/0/16.png",
    ],
)
def test_malformed_or_out_of_range_requests_are_not_found(radar_api, path):
    _assert_error(radar_api["client"].get(path.format(ts=radar_api["ts"])), 404)


def test_no_frame_store_asks_to_retry(radar_api, monkeypatch):
    monkeypatch.setattr(routes, "frame_store", None)
    _assert_error(_wet_tile(radar_api), 503)


# --- palette ----------------------------------------------------------------


def test_palette_is_immutable_and_matches_the_luts(radar_api):
    template = _metadata(radar_api)["data"]["palette_url_template"]
    response = radar_api["client"].get(template.format(scheme=8))
    assert response.status_code == 200
    assert response.headers["cache-control"] == IMMUTABLE
    assert "etag" in response.headers
    rgba = _rgba(response.content)
    np.testing.assert_array_equal(rgba[0], get_lut(8, snow=False))
    np.testing.assert_array_equal(rgba[1], get_lut(8, snow=True))


def test_palette_errors(radar_api):
    client = radar_api["client"]
    revision = radar_palette_revision()
    other = "0" * 8 if revision != "0" * 8 else "1" * 8
    _assert_error(client.get(f"/v2/radar/data/v1/palette/{other}/8.png"), 410)
    _assert_error(client.get(f"/v2/radar/data/v1/palette/latest/8.png"), 404)
    _assert_error(client.get(f"/v2/radar/data/v1/palette/{revision}/{max(SCHEME_NAMES) + 1}.png"), 404)
    _assert_error(client.get(f"/v2/radar/data/v1/palette/{revision}/x.png"), 404)
