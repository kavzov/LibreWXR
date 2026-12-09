# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Radar motion tiles: the pipeline's flow ring, tile vectors and the route."""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import time

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from librewxr.api import routes
from librewxr.config import settings
from librewxr.data.nowcast import NowcastFrame, NowcastStore
from librewxr.data.regions import REGIONS
from librewxr.data.store import FrameStore, RadarFrame
from librewxr.tiles.cache import TileCache
from librewxr.tiles.coordinates import COMPOSITE_HEIGHT, COMPOSITE_WIDTH
from librewxr.tiles.radar_data import clear_radar_provenance_cache
from librewxr.tiles.radar_motion import (
    MOTION_CODEC,
    MOTION_STEP,
    MOTION_TILE_SIZE,
    RegionMotion,
    _region_coords,
    _tile_lonlat,
    encode_motion_png,
    motion_vectors,
    render_radar_motion_tile,
)

IMMUTABLE = "public, max-age=31536000, immutable"
INTERVAL = 300
USCOMP_SHAPE = (COMPOSITE_HEIGHT, COMPOSITE_WIDTH)
# z7 tile over Kentucky, inside USCOMP coverage.
KENTUCKY = (7, 33, 49)


def _uniform_flow(fx: float, fy: float, shape=(40, 90)) -> np.ndarray:
    flow = np.empty((*shape, 2), dtype=np.float32)
    flow[..., 0] = fx
    flow[..., 1] = fy
    return flow


def _rgba(body: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(body))
    assert image.format == "PNG" and image.mode == "RGBA"
    return np.asarray(image)


def _decode(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx = (rgba[..., 0].astype(np.float64) - MOTION_CODEC.bias) * MOTION_CODEC.scale
    dy = (rgba[..., 1].astype(np.float64) - MOTION_CODEC.bias) * MOTION_CODEC.scale
    return dx, dy


@pytest.fixture
def store():
    nowcast = NowcastStore()
    yield nowcast
    nowcast.cleanup()


def _record(store, ts, version=1, fx=4.0, fy=-2.0, shape=USCOMP_SHAPE):
    return asyncio.run(store.record_motion(
        ts, version, INTERVAL, {"USCOMP": _uniform_flow(fx, fy)}, {"USCOMP": shape},
    ))


# --- ring -------------------------------------------------------------------


def test_ring_keeps_reduced_float16_flows(store, monkeypatch):
    monkeypatch.setattr(settings, "radar_motion_ring_dim", 45)
    assert _record(store, 1000)
    entry = store.motion_entry(1000)
    assert entry.version == 1 and entry.interval == INTERVAL
    flow = entry.flows["USCOMP"]
    assert flow.dtype == np.float16
    assert max(flow.shape[:2]) == 45
    assert entry.shapes["USCOMP"] == USCOMP_SHAPE
    np.testing.assert_allclose(flow[..., 0], 4.0)
    np.testing.assert_allclose(flow[..., 1], -2.0)


def test_rrqpe_keeps_a_finer_ring_flow(store):
    # RRQPE's 9000 px global grid keeps 1000 px (RegionDef.motion_ring_dim);
    # other regions keep the setting.
    rrqpe = _uniform_flow(1.5, 0.5, shape=(650, 2250))
    assert asyncio.run(store.record_motion(
        1000, 1, INTERVAL,
        {"RRQPE": rrqpe, "USCOMP": _uniform_flow(4.0, -2.0, shape=(400, 900))},
        {"RRQPE": (3250, 9000), "USCOMP": USCOMP_SHAPE},
    ))
    entry = store.motion_entry(1000)
    assert entry.flows["RRQPE"].shape[:2] == (289, 1000)
    assert max(entry.flows["USCOMP"].shape[:2]) == settings.radar_motion_ring_dim
    np.testing.assert_allclose(entry.flows["RRQPE"][..., 0], 1.5)


def test_ring_never_rewrites_the_same_frame_content(store):
    assert _record(store, 1000, version=1, fx=4.0)
    assert not _record(store, 1000, version=1, fx=9.0)
    assert float(store.motion_entry(1000).flows["USCOMP"][0, 0, 0]) == 4.0
    # A merge into the frame is new content with new tokens: replaced.
    assert _record(store, 1000, version=2, fx=9.0)
    entry = store.motion_entry(1000)
    assert entry.version == 2 and float(entry.flows["USCOMP"][0, 0, 0]) == 9.0


def test_ring_keeps_the_newest_entries(store, monkeypatch):
    monkeypatch.setattr(settings, "radar_motion_ring_size", 3)
    for ts in (1000, 1300, 1600, 1900):
        _record(store, ts)
    assert store.motion_timestamps() == [1300, 1600, 1900]
    assert store.motion_entry(1000) is None


def test_ring_files_reach_render_workers_through_the_state_generation(tmp_path):
    from librewxr.data.master_state import apply_state, dump_state, load_state

    cache = tmp_path / "cache"
    producer = NowcastStore(cache_dir=cache)
    consumer = NowcastStore()
    try:
        _record(producer, 1000, fx=3.0)
        dump_state({"nowcast_store": producer}, cache)
        assert apply_state(load_state(cache), {"nowcast_store": consumer}) == ["nowcast_store"]
        entry = consumer.motion_entry(1000)
        assert entry is not None and entry.shapes == {"USCOMP": USCOMP_SHAPE}
        assert "state-generations" in str(entry.flows["USCOMP"].filename)
        np.testing.assert_array_equal(
            entry.flows["USCOMP"], producer.motion_entry(1000).flows["USCOMP"],
        )
    finally:
        consumer.cleanup()
        producer.cleanup()

def test_ring_size_zero_disables_it(store, monkeypatch):
    monkeypatch.setattr(settings, "radar_motion_ring_size", 0)
    assert not _record(store, 1000)
    assert store.motion_timestamps() == []


def test_ring_survives_a_state_round_trip_and_prune(store, monkeypatch):
    monkeypatch.setattr(settings, "radar_motion_ring_size", 2)
    for ts in (1000, 1300):
        _record(store, ts, fx=ts / 100)
    clone = NowcastStore()
    try:
        clone.__setstate__(store.__getstate__())
        assert clone.motion_timestamps() == [1000, 1300]
        np.testing.assert_array_equal(
            clone.motion_entry(1300).flows["USCOMP"], store.motion_entry(1300).flows["USCOMP"],
        )
        assert clone.motion_entry(1300).shapes == {"USCOMP": USCOMP_SHAPE}
    finally:
        clone.cleanup()

    # Dropping an entry leaves its file to prune_orphan_files.
    _record(store, 1600)
    names = lambda: {n for n in os.listdir(store._memmap_dir) if n.startswith("motion_")}  # noqa: E731
    assert any(n.startswith("motion_1000_") for n in names())
    asyncio.run(store.prune_orphan_files())
    remaining = names()
    assert not any(n.startswith("motion_1000_") for n in remaining)
    assert any(n.startswith("motion_1300_") for n in remaining)
    assert any(n.startswith("motion_1600_") for n in remaining)


def test_restarted_pipeline_restores_the_ring_and_keeps_its_files(tmp_path, monkeypatch):
    from librewxr.data.master_state import dump_state
    from librewxr.data_pipeline import restore_motion_ring

    monkeypatch.setattr(settings, "radar_motion_ring_size", 3)
    cache = tmp_path / "cache"
    before = NowcastStore(cache_dir=cache)
    for ts in (1000, 1300):
        _record(before, ts, fx=ts / 100)
    dump_state({"nowcast_store": before}, cache)
    # The previous process pruned one live file; its state generation keeps it.
    lost = before.motion_entry(1000).flows["USCOMP"].filename
    os.unlink(lost)

    after = NowcastStore(cache_dir=cache)
    try:
        assert restore_motion_ring(after, cache) == 2
        assert after.motion_timestamps() == [1000, 1300]
        assert os.path.exists(lost)
        assert str(after.motion_entry(1000).flows["USCOMP"].filename).startswith(
            str(after._memmap_dir)
        )
        np.testing.assert_array_equal(
            after.motion_entry(1300).flows["USCOMP"],
            before.motion_entry(1300).flows["USCOMP"],
        )
        # The first cycle after the restart keeps the older pairs and files.
        _record(after, 1600)
        dump_state({"nowcast_store": after}, cache)
        asyncio.run(after.prune_orphan_files())
        assert after.motion_timestamps() == [1000, 1300, 1600]
        for ts in (1000, 1300, 1600):
            assert os.path.exists(after.motion_entry(ts).flows["USCOMP"].filename)
    finally:
        after.cleanup()


def test_ring_restore_skips_missing_files_and_absent_state(tmp_path, monkeypatch):
    from librewxr.data_pipeline import restore_motion_ring

    cache = tmp_path / "cache"
    store = NowcastStore(cache_dir=cache)
    try:
        assert restore_motion_ring(store, cache) == 0  # no state.json yet
        assert store.restore_motion_ring(None) == 0
        state = {
            "memmap_dir": str(tmp_path / "gone"),
            "motion_ring": [{
                "timestamp": 1000, "version": 1, "interval": INTERVAL,
                "flows": {"USCOMP": ["motion_1000_v1_USCOMP.dat", "<f2", [4, 9, 2]]},
                "shapes": {"USCOMP": list(USCOMP_SHAPE)},
            }],
        }
        assert store.restore_motion_ring(state) == 0
        assert store.motion_timestamps() == []
    finally:
        store.cleanup()


# --- tile vectors -----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "tile"),
    # Kentucky (latlon grid) and Germany (LAEA grid).
    [("USCOMP", KENTUCKY), ("OPERA", (7, 67, 42))],
)
def test_vectors_move_tile_points_by_the_region_flow(name, tile):
    region = REGIONS[name]
    shape = (region.height, region.width)
    fx, fy = 6.0, -3.5
    motion = RegionMotion(_uniform_flow(fx, fy), shape, factor=1.5)
    dx, dy, known = motion_vectors([(region, motion)], *tile)
    assert known.all()
    centres = (np.arange(MOTION_TILE_SIZE) + 0.5) * (256 / MOTION_TILE_SIZE)
    px, py = np.meshgrid(centres, centres)
    lon, lat = _tile_lonlat(*tile, px, py)
    lon1, lat1 = _tile_lonlat(*tile, px + dx, py + dy)
    col, row = _region_coords(region, lon, lat)
    col1, row1 = _region_coords(region, lon1, lat1)
    np.testing.assert_allclose(col1 - col, fx * 1.5, atol=0.05)
    np.testing.assert_allclose(row1 - row, fy * 1.5, atol=0.05)


def test_regions_without_a_flow_are_unknown_and_outside_is_still():
    region = REGIONS["USCOMP"]
    dx, dy, known = motion_vectors([(region, None)], *KENTUCKY)
    assert not known.any()
    # No region: nothing moves, and that is known.
    dx, dy, known = motion_vectors([], *KENTUCKY)
    assert known.all() and not dx.any() and not dy.any()
    # A repeated scan (factor 0) does not move either.
    motion = RegionMotion(_uniform_flow(5, 5), USCOMP_SHAPE, factor=0.0)
    dx, dy, known = motion_vectors([(region, motion)], *KENTUCKY)
    assert known.all() and not dx.any() and not dy.any()


def test_encoding_quantizes_and_limits_length_keeping_direction():
    dx = np.full((2, 2), 1.3)
    dy = np.full((2, 2), -80.0)  # beyond +-31.75 px
    known = np.array([[True, True], [True, False]])
    rgba = _rgba(encode_motion_png(dx, dy, known))
    assert rgba[..., 3].tolist() == [[255, 255], [255, 0]]
    ddx, ddy = _decode(rgba)
    assert ddy[0, 0] == pytest.approx(-31.75)
    assert ddx[0, 0] == pytest.approx(1.3 * 31.75 / 80.0, abs=0.13)
    assert (ddx[1, 1], ddy[1, 1]) == (0.0, 0.0)


# --- API --------------------------------------------------------------------


def _radar() -> np.ndarray:
    data = np.zeros(USCOMP_SHAPE, dtype=np.uint8)
    data[2500:2700, 6000:6200] = 128
    return data


@pytest.fixture
def motion_api(monkeypatch):
    frames = FrameStore(max_frames=12)
    ts = int(time.time() // INTERVAL) * INTERVAL
    times = [ts - 2 * INTERVAL, ts - INTERVAL, ts]
    for t in times:
        asyncio.run(frames.add_frame(RadarFrame(timestamp=t, regions={"USCOMP": _radar()})))
    nowcast = NowcastStore()
    asyncio.run(nowcast.replace_all(
        [NowcastFrame(timestamp=ts + INTERVAL, regions={"USCOMP": _radar()})],
        anchor=(ts, 1),
    ))
    for t in times[1:]:
        _record(nowcast, t, version=1, fx=4.0, fy=-2.0)

    monkeypatch.setattr(settings, "nowcast_enabled", True)
    names = (
        "frame_store", "tile_cache", "ecmwf_grid", "nwp_chain", "nowcast_store",
        "enabled_regions", "precip_mask", "satellite_grids",
    )
    previous = {name: getattr(routes, name) for name in names}
    routes.frame_store = frames
    routes.tile_cache = TileCache(max_mb=20)
    routes.ecmwf_grid = None
    routes.nwp_chain = None
    routes.nowcast_store = nowcast
    routes.enabled_regions = ["USCOMP"]
    routes.precip_mask = None
    routes.satellite_grids = {}
    clear_radar_provenance_cache()
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield {"client": client, "ts": ts, "times": times, "nowcast": nowcast}
    for name, value in previous.items():
        setattr(routes, name, value)
    nowcast.cleanup()
    clear_radar_provenance_cache()


def _frames(api) -> list[str]:
    response = api["client"].get("/public/weather-maps.json")
    assert response.status_code == 200
    return [f["frame"] for f in response.json()["radar"]["data"]["frames"]]


def _motion_url(frame0, frame1, z, x, y) -> str:
    return f"/v2/radar/data/v1/motion/{frame0}/{frame1}/{z}/{x}/{y}.png"


def _assert_error(response, status: int) -> None:
    assert response.status_code == status, response.text
    assert response.headers["cache-control"] == "no-store"
    if status == 503:
        assert response.headers["retry-after"] == "5"


def test_metadata_describes_motion_tiles(motion_api, monkeypatch):
    response = motion_api["client"].get("/public/weather-maps.json")
    motion = response.json()["radar"]["data"]["motion"]
    assert motion == {
        "url_template": "/v2/radar/data/v1/motion/{frame0}/{frame1}/{z}/{x}/{y}.png",
        "tile_size": MOTION_TILE_SIZE,
        "unit_tile_size": 256,
        "encoding": "int8-rg",
        "scale": 0.25,
        "bias": 128,
        "minimum": -31.75,
        "maximum": 31.75,
        "nodata": "alpha-zero",
        "components": ["dx", "dy"],
    }
    monkeypatch.setattr(settings, "radar_motion_ring_size", 0)
    response = motion_api["client"].get("/public/weather-maps.json")
    assert response.json()["radar"]["data"]["motion"] is None
    _assert_error(motion_api["client"].get(_motion_url(*_frames(motion_api)[:2], *KENTUCKY)), 404)


def test_past_pair_is_immutable_and_scaled_by_its_interval(motion_api):
    frames = _frames(motion_api)
    assert len(frames) == 4  # three past, one nowcast
    response = motion_api["client"].get(_motion_url(frames[1], frames[2], *KENTUCKY))
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == IMMUTABLE
    assert response.headers["etag"]
    rgba = _rgba(response.content)
    assert rgba.shape == (MOTION_TILE_SIZE, MOTION_TILE_SIZE, 4)
    assert (rgba[..., 3] == 255).all()
    dx, dy = _decode(rgba)
    # Region flow (+4 col, -2 row per interval): east and north in the tile.
    assert (dx > 0).all() and (dy < 0).all()
    again = motion_api["client"].get(
        _motion_url(frames[1], frames[2], *KENTUCKY),
        headers={"If-None-Match": response.headers["etag"]},
    )
    assert again.status_code == 304


def test_nowcast_pair_uses_the_anchor_flow(motion_api):
    frames = _frames(motion_api)
    past = motion_api["client"].get(_motion_url(frames[1], frames[2], *KENTUCKY))
    future = motion_api["client"].get(_motion_url(frames[2], frames[3], *KENTUCKY))
    assert future.status_code == 200, future.text
    np.testing.assert_array_equal(_rgba(future.content), _rgba(past.content))


def test_pairs_must_be_neighbours_and_within_zoom(motion_api):
    frames = _frames(motion_api)
    client = motion_api["client"]
    _assert_error(client.get(_motion_url(frames[0], frames[2], *KENTUCKY)), 404)
    _assert_error(client.get(_motion_url(frames[2], frames[1], *KENTUCKY)), 404)
    _assert_error(client.get(_motion_url(frames[1], frames[2], 8, 66, 98)), 404)
    _assert_error(client.get(_motion_url(frames[1], frames[2], 7, 128, 0)), 404)
    _assert_error(client.get(_motion_url("nope", frames[2], *KENTUCKY)), 404)


def test_pairs_outside_the_ring(motion_api):
    frames = _frames(motion_api)
    client = motion_api["client"]
    # Ring entries end at ts - 300 and ts: the oldest pair is there until
    # its entry leaves the ring, then it is older than the ring.
    assert client.get(_motion_url(frames[0], frames[1], *KENTUCKY)).status_code == 200
    nowcast = motion_api["nowcast"]
    nowcast._motion_ring = {
        t: e for t, e in nowcast._motion_ring.items() if t == motion_api["ts"]
    }
    routes.tile_cache.clear()
    _assert_error(client.get(_motion_url(frames[0], frames[1], *KENTUCKY)), 404)
    # The newest pair before the pipeline recorded it: retry.
    nowcast._motion_ring = {}
    _assert_error(client.get(_motion_url(frames[1], frames[2], *KENTUCKY)), 503)


def test_other_content_of_the_newest_frame_asks_to_retry(motion_api):
    frames = _frames(motion_api)
    _record(motion_api["nowcast"], motion_api["ts"], version=2)
    _assert_error(
        motion_api["client"].get(_motion_url(frames[1], frames[2], *KENTUCKY)), 503,
    )


def test_merge_into_an_older_frame_keeps_its_motion(motion_api):
    # A region filled in after the cycle bumps the frame's token; the
    # pipeline never records that frame again, so its entry serves the new
    # token (before the fix every such pair was 503 until it left the ring).
    client = motion_api["client"]
    before = _frames(motion_api)
    body = client.get(_motion_url(before[0], before[1], *KENTUCKY)).content
    merged = _radar()
    merged[100:110, 100:110] = 64
    t1 = motion_api["times"][1]
    asyncio.run(routes.frame_store.add_frame(RadarFrame(timestamp=t1, regions={"USCOMP": merged})))
    after = _frames(motion_api)
    assert after[1] != before[1] and after[0] == before[0]
    assert motion_api["nowcast"].motion_entry(t1).version == 1
    response = client.get(_motion_url(after[0], after[1], *KENTUCKY))
    assert response.status_code == 200, response.text
    assert response.content == body
    # The pair ending there keeps its motion too.
    assert client.get(_motion_url(after[1], after[2], *KENTUCKY)).status_code == 200


def test_merge_while_the_ring_lags_the_frames(motion_api):
    # The dump with a cycle's frames can come before the one with its ring
    # entry: the ring still ends at the previous frame, which the cycle
    # merged into. That entry is final (a newer frame exists), so it serves;
    # the newest pair is not recorded yet.
    client = motion_api["client"]
    nowcast = motion_api["nowcast"]
    ts, t1 = motion_api["ts"], motion_api["times"][1]
    nowcast._motion_ring = {t: e for t, e in nowcast._motion_ring.items() if t != ts}
    merged = _radar()
    merged[100:110, 100:110] = 64
    asyncio.run(routes.frame_store.add_frame(RadarFrame(timestamp=t1, regions={"USCOMP": merged})))
    frames = _frames(motion_api)
    assert frames[1].startswith(f"{t1}-k2r2")
    assert nowcast.motion_timestamps()[-1] == t1
    response = client.get(_motion_url(frames[0], frames[1], *KENTUCKY))
    assert response.status_code == 200, response.text
    _assert_error(client.get(_motion_url(frames[1], frames[2], *KENTUCKY)), 503)


# --- observation times: RRQPE scans every 600 s, OPERA every 300 s ---------

# z5 tile over eastern Poland (OPERA) and Belarus (RRQPE).
SCAN_TILE = (5, 18, 10)
SCAN_FLOWS = {"OPERA": (4.0, -2.0), "RRQPE": (0.5, 0.25)}


@contextlib.contextmanager
def _scan_api(monkeypatch, rrqpe_observed):
    """Three past OPERA + RRQPE frames and one nowcast frame.

    OPERA frames are dated at their slots; ``rrqpe_observed(slot)`` dates
    the RRQPE scan of each past slot. OPERA covers 200 km around its real
    stations, as in production, so RRQPE claims the east of the tile. The
    route reads only region names, so the region arrays are tiny; the ring
    carries the full grid shapes.
    """
    from librewxr.data import coverage
    from librewxr.sources.regional.europe.radar.opera.stations import (
        RANGE_OVERRIDES,
        STATION_MAP,
    )

    monkeypatch.setattr(coverage, "_COVERAGE_MASKS", dict(coverage._COVERAGE_MASKS))
    coverage.build_coverage_masks(
        {"OPERA": STATION_MAP["OPERA"]}, range_overrides=dict(RANGE_OVERRIDES),
    )
    frames = FrameStore(max_frames=12)
    # A whole 600 s scan slot, so the first past slot starts a new scan.
    ts = int(time.time()) // 600 * 600
    times = [ts - 2 * INTERVAL, ts - INTERVAL, ts]
    tiny = {name: np.zeros((4, 4), dtype=np.uint8) for name in SCAN_FLOWS}
    for t in times:
        asyncio.run(frames.add_frame(RadarFrame(
            timestamp=t, regions=dict(tiny),
            observed_at={"OPERA": t, "RRQPE": rrqpe_observed(t)},
        )))
    nowcast = NowcastStore()
    asyncio.run(nowcast.replace_all(
        [NowcastFrame(timestamp=ts + INTERVAL, regions=dict(tiny))], anchor=(ts, 1),
    ))
    shapes = {name: (REGIONS[name].height, REGIONS[name].width) for name in SCAN_FLOWS}
    for t in times[1:]:
        asyncio.run(nowcast.record_motion(
            t, 1, INTERVAL,
            {name: _uniform_flow(*flow) for name, flow in SCAN_FLOWS.items()}, shapes,
        ))
    monkeypatch.setattr(settings, "nowcast_enabled", True)
    for name, value in {
        "frame_store": frames, "tile_cache": TileCache(max_mb=20), "ecmwf_grid": None,
        "nwp_chain": None, "nowcast_store": nowcast,
        "enabled_regions": list(SCAN_FLOWS), "precip_mask": None, "satellite_grids": {},
    }.items():
        monkeypatch.setattr(routes, name, value)
    clear_radar_provenance_cache()
    app = FastAPI()
    app.include_router(routes.router)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            yield {"client": client, "ts": ts}
    finally:
        nowcast.cleanup()
        clear_radar_provenance_cache()


def _scan_tiles(monkeypatch, rrqpe_observed) -> list[bytes]:
    """Motion tiles of both past pairs."""
    with _scan_api(monkeypatch, rrqpe_observed) as api:
        frames = _frames(api)
        bodies = []
        for frame0, frame1 in zip(frames[:2], frames[1:3]):
            response = api["client"].get(_motion_url(frame0, frame1, *SCAN_TILE))
            assert response.status_code == 200, response.text
            bodies.append(response.content)
        return bodies


def _scan_tile(opera: float, rrqpe: float) -> bytes:
    """The tile of uniform flows moved by ``opera``/``rrqpe`` ring intervals."""
    factors = {"OPERA": opera, "RRQPE": rrqpe}
    regions = [
        (region, RegionMotion(
            flow=_uniform_flow(*SCAN_FLOWS[region.name]),
            shape=(region.height, region.width), factor=factors[region.name],
        ))
        for region in routes.overlapping_regions(*SCAN_TILE, list(SCAN_FLOWS))
    ]
    assert [region.name for region, _ in regions] == ["OPERA", "RRQPE"]
    return render_radar_motion_tile(regions, *SCAN_TILE)


def test_a_repeated_scan_stays_and_a_new_scan_moves_its_whole_span(monkeypatch):
    # RRQPE: slot t0 has scan A, t0 + 300 repeats A, t0 + 600 has scan B.
    repeat, change = _scan_tiles(monkeypatch, lambda t: t - t % 600)
    assert repeat == _scan_tile(1.0, 0.0)
    assert change == _scan_tile(1.0, 2.0)
    # The repeat stops only the RRQPE pixels; OPERA keeps its bytes. Every
    # pixel is known (A = 255): the client draws a still RRQPE field.
    still, slotted = _rgba(repeat), _rgba(_scan_tile(1.0, 1.0))
    assert (still[..., 3] == 255).all()
    zero = (still[..., 0] == MOTION_CODEC.bias) & (still[..., 1] == MOTION_CODEC.bias)
    same = (still == slotted).all(axis=-1)
    assert (zero | same).all()
    assert (zero & ~same).any() and (same & ~zero).any()
    dx, dy = _decode(_rgba(change))
    dx1, dy1 = _decode(slotted)
    moved = zero & ~same
    np.testing.assert_allclose(dx[moved], 2 * dx1[moved], atol=MOTION_STEP)
    np.testing.assert_allclose(dy[moved], 2 * dy1[moved], atol=MOTION_STEP)


@pytest.mark.parametrize("rrqpe_observed", [lambda t: t, lambda t: None])
def test_slot_dated_and_undated_scans_keep_the_slot_motion(monkeypatch, rrqpe_observed):
    # Before RRQPE named its scans every pair moved one slot interval; an
    # unknown observation time still does.
    assert _scan_tiles(monkeypatch, rrqpe_observed) == [_scan_tile(1.0, 1.0)] * 2


def test_rrqpe_slot_times_reach_the_motion_route_through_the_state(tmp_path, monkeypatch):
    """Pipeline: the RRQPE source rebuilds each 300 s slot between its
    600 s scans and dates it at the slot.  Render worker: ``state.json``
    brings those times with the frames and the ring, and the route moves
    every pair by one slot interval (no repeated scan, no double step)."""
    from datetime import datetime, timezone

    from librewxr.data.master_state import apply_state, dump_state, load_state
    from librewxr.sources.world.rrqpe.grid import RRQPE_LAG_SECONDS, RRQPEGrid
    from librewxr.sources.world.rrqpe.source import RRQPESource

    grid = RRQPEGrid(downsample=4)
    # Slots whose content times are scan labels (multiples of 600 s).
    t2 = (int(time.time()) - RRQPE_LAG_SECONDS) // 600 * 600 + RRQPE_LAG_SECONDS
    t0 = t2 - 600
    for scan, value in ((t0, 99), (t2, 101)):
        grid._timesteps[scan - RRQPE_LAG_SECONDS] = np.full(
            grid.effective_shape, value, np.uint8,
        )
    grid._sorted_timestamps = sorted(grid._timesteps)
    source = RRQPESource(grid)
    region = REGIONS["RRQPE"]
    shape = (region.height, region.width)

    cache = tmp_path / "cache"
    frames = FrameStore(max_frames=12, cache_dir=cache)
    nowcast = NowcastStore(cache_dir=cache)
    worker_frames, worker_nowcast = FrameStore(), NowcastStore()
    try:
        for slot in (t0, t0 + INTERVAL, t2):
            when = datetime.fromtimestamp(slot, tz=timezone.utc)
            scan = asyncio.run(source.fetch_archive_frame(region, when))
            asyncio.run(frames.add_frame(RadarFrame(
                slot, {"RRQPE": scan.data}, {"RRQPE": scan.observed_at},
            )))
            if slot > t0:
                asyncio.run(nowcast.record_motion(
                    slot, frames.frame_version(slot), INTERVAL,
                    {"RRQPE": _uniform_flow(0.5, 0.25)}, {"RRQPE": shape},
                ))
        asyncio.run(nowcast.replace_all(
            [NowcastFrame(t2 + INTERVAL, {"RRQPE": np.zeros((4, 4), np.uint8)})],
            anchor=(t2, frames.frame_version(t2)),
        ))
        dump_state({"frame_store": frames, "nowcast_store": nowcast}, cache)
        assert sorted(apply_state(load_state(cache), {
            "frame_store": worker_frames, "nowcast_store": worker_nowcast,
        })) == ["frame_store", "nowcast_store"]
        observed = [
            asyncio.run(worker_frames.get_frame(slot)).observation_time("RRQPE")
            for slot in (t0, t0 + INTERVAL, t2)
        ]
        assert observed == [t0, t0 + INTERVAL, t2]
        values = [
            int(asyncio.run(worker_frames.get_frame(slot)).regions["RRQPE"].flat[0])
            for slot in (t0, t0 + INTERVAL, t2)
        ]
        assert values == [99, 100, 101]

        monkeypatch.setattr(settings, "nowcast_enabled", True)
        for name, value in {
            "frame_store": worker_frames, "tile_cache": TileCache(max_mb=20),
            "ecmwf_grid": None, "nwp_chain": None, "nowcast_store": worker_nowcast,
            "enabled_regions": ["RRQPE"], "precip_mask": None, "satellite_grids": {},
        }.items():
            monkeypatch.setattr(routes, name, value)
        clear_radar_provenance_cache()
        app = FastAPI()
        app.include_router(routes.router)
        tile = (5, 19, 10)  # central Russia: RRQPE only
        with TestClient(app, raise_server_exceptions=False) as client:
            tokens = _frames({"client": client})
            first = client.get(_motion_url(tokens[0], tokens[1], *tile))
            second = client.get(_motion_url(tokens[1], tokens[2], *tile))
        assert first.status_code == 200 and second.status_code == 200
        one_slot = render_radar_motion_tile(
            [(region, RegionMotion(_uniform_flow(0.5, 0.25), shape, 1.0))], *tile,
        )
        assert first.content == one_slot
        assert second.content == one_slot
    finally:
        for store in (worker_nowcast, nowcast):
            store.cleanup()
        clear_radar_provenance_cache()


def test_kentucky_tile_is_in_uscomp():
    lon, lat = _tile_lonlat(*KENTUCKY, np.array(128.0), np.array(128.0))
    assert -90 < float(lon) < -82 and 35 < float(lat) < 40


# --- a region merged into an older frame after its entry ------------------


def test_extend_motion_adds_only_the_missing_regions(store):
    shapes = {name: (REGIONS[name].height, REGIONS[name].width) for name in SCAN_FLOWS}
    assert asyncio.run(store.record_motion(
        1000, 1, INTERVAL, {"RRQPE": _uniform_flow(0.5, 0.25)}, {"RRQPE": shapes["RRQPE"]},
    ))
    rrqpe = store.motion_entry(1000).flows["RRQPE"]
    flows = {"OPERA": _uniform_flow(4.0, -2.0), "RRQPE": _uniform_flow(9.0, 9.0)}
    # A cycle that measured over twice the entry's interval.
    assert asyncio.run(store.extend_motion(1000, 2, 2 * INTERVAL, flows, shapes))
    entry = store.motion_entry(1000)
    assert entry.version == 2 and entry.interval == INTERVAL
    assert entry.flows["RRQPE"] is rrqpe
    np.testing.assert_allclose(entry.flows["OPERA"][..., 0], 2.0)
    np.testing.assert_allclose(entry.flows["OPERA"][..., 1], -1.0)
    assert entry.shapes["OPERA"] == shapes["OPERA"]
    assert not asyncio.run(store.extend_motion(1000, 2, INTERVAL, flows, shapes))
    assert not asyncio.run(store.extend_motion(1300, 1, INTERVAL, flows, shapes))


def test_pipeline_extends_entries_of_frames_a_late_region_reached(store):
    from librewxr.data.nowcast import NowcastGenerator

    frames = FrameStore(max_frames=12)
    t0, t1, t2 = 1200, 1500, 1800
    tiny = np.zeros((4, 4), dtype=np.uint8)
    shapes = {name: (REGIONS[name].height, REGIONS[name].width) for name in SCAN_FLOWS}
    both = {name: _uniform_flow(*flow) for name, flow in SCAN_FLOWS.items()}
    for t in (t0, t1):
        asyncio.run(frames.add_frame(RadarFrame(timestamp=t, regions={"RRQPE": tiny})))
    generator = NowcastGenerator(frames, store, cache=None, nowcast_contributions=[])
    # OPERA is late: the cycle of t1 has no OPERA flow and no OPERA data.
    asyncio.run(generator._record_motion(
        [t0, t1], t1, INTERVAL, {"RRQPE": both["RRQPE"]}, {"RRQPE": shapes["RRQPE"]},
    ))
    assert set(store.motion_entry(t1).flows) == {"RRQPE"}
    rrqpe = store.motion_entry(t1).flows["RRQPE"]
    # OPERA is back: its late product of t1 is merged with the new slot.
    for t in (t1, t2):
        asyncio.run(frames.add_frame(RadarFrame(
            timestamp=t, regions={"OPERA": tiny, "RRQPE": tiny},
        )))
    assert frames.frame_version(t1) == 2
    asyncio.run(generator._record_motion([t0, t1, t2], t2, INTERVAL, both, shapes))
    entry = store.motion_entry(t1)
    assert entry.version == 2 and set(entry.flows) == {"OPERA", "RRQPE"}
    assert entry.flows["RRQPE"] is rrqpe
    np.testing.assert_allclose(entry.flows["OPERA"][..., 0], 4.0)
    assert set(store.motion_entry(t2).flows) == {"OPERA", "RRQPE"}
    # A merge that brings no new region leaves the entry alone.
    asyncio.run(frames.add_frame(RadarFrame(
        timestamp=t1, regions={"RRQPE": np.ones((4, 4), dtype=np.uint8)},
    )))
    asyncio.run(generator._record_motion([t0, t1, t2], t2, INTERVAL, both, shapes))
    assert store.motion_entry(t1).version == 2


def test_a_late_region_asks_to_retry_until_its_entry_is_extended(monkeypatch):
    with _scan_api(monkeypatch, lambda t: t) as api:
        client, ts = api["client"], api["ts"]
        t1 = ts - INTERVAL
        nowcast = routes.nowcast_store
        shapes = {name: (REGIONS[name].height, REGIONS[name].width) for name in SCAN_FLOWS}
        flows = {name: _uniform_flow(*flow) for name, flow in SCAN_FLOWS.items()}
        # The entry of t1 was recorded while OPERA was late.
        nowcast._motion_ring = {t: e for t, e in nowcast._motion_ring.items() if t != t1}
        asyncio.run(nowcast.record_motion(
            t1, 1, INTERVAL, {"RRQPE": flows["RRQPE"]}, {"RRQPE": shapes["RRQPE"]},
        ))
        asyncio.run(routes.frame_store.add_frame(RadarFrame(
            timestamp=t1, regions={"OPERA": np.ones((4, 4), dtype=np.uint8)},
            observed_at={"OPERA": t1},
        )))
        version = routes.frame_store.frame_version(t1)
        assert version == 2
        frames = _frames(api)
        url = _motion_url(frames[0], frames[1], *SCAN_TILE)
        _assert_error(client.get(url), 503)
        # The pair after it names t1 as its older frame: its entry is whole.
        assert client.get(_motion_url(frames[1], frames[2], *SCAN_TILE)).status_code == 200
        assert asyncio.run(nowcast.extend_motion(t1, version, INTERVAL, flows, shapes))
        response = client.get(url)
        assert response.status_code == 200, response.text
        assert response.headers["cache-control"] == IMMUTABLE
        assert response.content == _scan_tile(1.0, 1.0)
