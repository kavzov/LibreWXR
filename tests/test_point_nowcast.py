# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey

import asyncio
import time
from dataclasses import replace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from librewxr.api import routes
from librewxr.data.nowcast import NowcastFrame, NowcastStore
from librewxr.data.point_nowcast import build_point_nowcast, sample_neighborhood
from librewxr.data.regions import REGIONS, RegionDef
from librewxr.data.store import FrameStore, RadarFrame

pytestmark = pytest.mark.api


def _region() -> RegionDef:
    return RegionDef(
        name="TEST_POINT",
        west=0.0,
        east=0.1,
        south=0.0,
        north=0.1,
        pixel_size=0.01,
        group="TEST",
    )


def _encoded(dbz: float) -> np.uint8:
    return np.uint8(round((dbz + 32.0) * 2.0))


def _stores(latest: int) -> tuple[FrameStore, NowcastStore]:
    observed = FrameStore(max_frames=4)
    nowcast = NowcastStore()

    old = np.zeros((10, 10), dtype=np.uint8)
    old[5, 5] = _encoded(20.0)
    current = np.zeros((10, 10), dtype=np.uint8)
    forecast_5 = np.zeros((10, 10), dtype=np.uint8)
    forecast_5[5, 5] = _encoded(25.0)
    forecast_10 = np.zeros((10, 10), dtype=np.uint8)
    forecast_10[5, 5] = _encoded(30.0)

    asyncio.run(observed.add_frame(RadarFrame(latest - 600, {"TEST_POINT": old})))
    asyncio.run(observed.add_frame(RadarFrame(latest, {"TEST_POINT": current})))
    asyncio.run(nowcast.replace_all([
        NowcastFrame(latest + 300, {"TEST_POINT": forecast_5}, blend_weight=0.8),
        NowcastFrame(latest + 600, {"TEST_POINT": forecast_10}, blend_weight=0.6),
    ]))
    return observed, nowcast


def _enable_test_region(monkeypatch) -> RegionDef:
    region = _region()
    monkeypatch.setitem(REGIONS, region.name, region)
    monkeypatch.setattr(
        "librewxr.mcp.sampling.sample_coverage",
        lambda _name, lat, _lon: np.ones(lat.shape, dtype=bool),
    )
    return region


def test_sample_neighborhood_uses_noise_floor() -> None:
    region = _region()
    frame = np.zeros((10, 10), dtype=np.uint8)
    frame[5, 5] = _encoded(20.0)
    frame[5, 6] = _encoded(5.0)

    sample = sample_neighborhood(
        region,
        lat=0.05,
        lon=0.05,
        radius_km=1.2,
        frame_array=frame,
        noise_floor_dbz=10.0,
    )

    assert sample.coverage == "in_range"
    assert sample.sample_count == 5
    assert sample.wet_pixel_count == 1
    assert sample.wet_fraction == pytest.approx(0.2)
    assert sample.max_dbz == 20.0
    assert sample.max_rate_mmh is not None
    assert sample.max_rate_mmh > 0.0


def test_sample_neighborhood_outside_array() -> None:
    sample = sample_neighborhood(
        _region(),
        lat=1.0,
        lon=1.0,
        radius_km=2.0,
        frame_array=np.zeros((10, 10), dtype=np.uint8),
        noise_floor_dbz=10.0,
    )

    assert sample.coverage == "out_of_range"
    assert sample.sample_count == 0
    assert sample.wet_fraction is None


def test_build_point_nowcast_returns_observed_and_forecast(monkeypatch) -> None:
    _enable_test_region(monkeypatch)
    latest = int(time.time() // 300) * 300
    observed, nowcast = _stores(latest)

    result = asyncio.run(build_point_nowcast(
        frame_store=observed,
        nowcast_store=nowcast,
        enabled_regions=["TEST_POINT"],
        lat=0.05,
        lon=0.05,
        radius_km=1.2,
        past_minutes=30,
        future_minutes=60,
        noise_floor_dbz=10.0,
        fetch_interval=300,
    ))

    assert result["latest_observation_time"] == latest
    assert result["history_minutes_available"] == 10
    assert result["forecast_minutes_available"] == 10
    assert result["stale"] is False
    assert [frame["minutes_offset"] for frame in result["frames"]] == [-10, 0, 5, 10]
    assert [frame["period"] for frame in result["frames"]] == [
        "observed", "observed", "forecast", "forecast",
    ]
    assert result["frames"][1]["wet_fraction"] == 0.0
    assert result["frames"][2]["wet_fraction"] > 0.0
    assert result["frames"][2]["blend_weight"] == 0.8

    bounded = asyncio.run(build_point_nowcast(
        frame_store=observed,
        nowcast_store=nowcast,
        enabled_regions=["TEST_POINT"],
        lat=0.05,
        lon=0.05,
        radius_km=1.2,
        past_minutes=5,
        future_minutes=5,
        noise_floor_dbz=10.0,
        fetch_interval=300,
    ))
    assert [frame["minutes_offset"] for frame in bounded["frames"]] == [0, 5]


def test_build_point_nowcast_reports_stale_and_no_coverage(monkeypatch) -> None:
    region = _region()
    monkeypatch.setitem(REGIONS, region.name, region)
    monkeypatch.setattr(
        "librewxr.mcp.sampling.sample_coverage",
        lambda _name, lat, _lon: np.zeros(lat.shape, dtype=bool),
    )
    latest = int(time.time()) - 1_200
    observed, nowcast = _stores(latest)

    result = asyncio.run(build_point_nowcast(
        frame_store=observed,
        nowcast_store=nowcast,
        enabled_regions=[region.name],
        lat=0.05,
        lon=0.05,
        radius_km=2.0,
        past_minutes=30,
        future_minutes=60,
        noise_floor_dbz=10.0,
        fetch_interval=300,
    ))

    assert result["stale"] is True
    assert result["latest_age_seconds"] is None
    assert result["latest_observation_time"] is None
    assert all(frame["coverage"] == "out_of_range" for frame in result["frames"])
    assert all(frame["region"] is None for frame in result["frames"])
    assert result["source"] is None


def test_point_nowcast_endpoint_and_query_validation(monkeypatch) -> None:
    _enable_test_region(monkeypatch)
    latest = int(time.time() // 300) * 300
    observed, nowcast = _stores(latest)
    monkeypatch.setattr(routes, "frame_store", observed)
    monkeypatch.setattr(routes, "nowcast_store", nowcast)
    monkeypatch.setattr(routes, "enabled_regions", ["TEST_POINT"])

    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        response = client.get(
            "/v2/radar/point-nowcast.json",
            params={"lat": 0.05, "lon": 0.05, "radius_km": 1.2},
        )
        invalid_radius = client.get(
            "/v2/radar/point-nowcast.json",
            params={"lat": 0.05, "lon": 0.05, "radius_km": 20},
        )
        invalid_horizon = client.get(
            "/v2/radar/point-nowcast.json",
            params={"lat": 0.05, "lon": 0.05, "future_minutes": 61},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["radius_km"] == 1.2
    assert data["source"]["region"] == "TEST_POINT"
    assert data["source"]["type"] == "radar"
    assert data["forecast_minutes_available"] == 10
    assert data["frames"][-1]["period"] == "forecast"
    assert response.headers["cache-control"] == "private, max-age=60"
    assert invalid_radius.status_code == 422
    assert invalid_horizon.status_code == 422


@pytest.mark.parametrize("age", [300, 1800, None])
def test_point_freshness_uses_selected_region_not_slot_or_other_region(monkeypatch, age):
    _enable_test_region(monkeypatch)
    latest = int(time.time() // 300) * 300
    origin = latest - age if age is not None else None
    observed = FrameStore()
    pixels = np.zeros((10, 10), dtype=np.uint8)
    for slot in (latest - 300, latest):
        asyncio.run(observed.add_frame(RadarFrame(
            slot, {"TEST_POINT": pixels, "OTHER": pixels},
            observed_at={"TEST_POINT": origin, "OTHER": slot},
        )))
    # Exercise snapshot + HTTP response serialization, including unknown age.
    worker = FrameStore()
    worker.__setstate__(observed.__getstate__())
    monkeypatch.setattr(routes, "frame_store", worker)
    monkeypatch.setattr(routes, "nowcast_store", None)
    monkeypatch.setattr(routes, "enabled_regions", ["TEST_POINT"])
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        response = client.get("/v2/radar/point-nowcast.json", params={"lat": .05, "lon": .05})
    assert response.status_code == 200
    data = response.json()
    assert data["latest_observation_time"] == origin
    assert data["stale"] is (age is None or age == 1800)
    assert data["frames"][-1]["time"] == latest
    assert data["frames"][-1]["observation_time"] == origin
    if age is None:
        assert data["latest_age_seconds"] is None
    else:
        assert data["latest_age_seconds"] >= age


def test_legacy_snapshot_has_unknown_age(monkeypatch):
    _enable_test_region(monkeypatch)
    latest = int(time.time())
    observed, _ = _stores(latest)
    state = observed.__getstate__()
    for frame in state["frames"]:
        del frame["observed_at"]
    worker = FrameStore()
    worker.__setstate__(state)
    assert asyncio.run(worker.get_latest_frame()).observation_time("TEST_POINT") is None


def test_point_nowcast_endpoint_without_observations(monkeypatch) -> None:
    monkeypatch.setattr(routes, "frame_store", FrameStore(max_frames=1))
    monkeypatch.setattr(routes, "nowcast_store", None)
    monkeypatch.setattr(routes, "enabled_regions", [])
    app = FastAPI()
    app.include_router(routes.router)

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get(
            "/v2/radar/point-nowcast.json",
            params={"lat": 54.6872, "lon": 25.2797},
        )

    assert response.status_code == 503
    assert response.json()["detail"] == "Radar observations not available"


def test_station_cell_distance_dry_wet_and_subpixel() -> None:
    region = _region()
    grid = np.zeros((10, 10), dtype=np.uint8)
    dry = sample_neighborhood(region, 0.05, 0.05, 1.2, grid, 10.0)
    assert dry.coverage == "in_range"
    assert dry.sample_cell_distance_km == pytest.approx(0.0)
    assert dry.max_rate_mmh is None

    grid[5, 6] = _encoded(30.0)
    wet = sample_neighborhood(region, 0.05, 0.05, 1.2, grid, 10.0)
    assert wet.sample_cell_distance_km == pytest.approx(1.1132, abs=0.001)
    assert wet.max_rate_mmh > 0
    from librewxr.api.models import RadarPointNowcastFrame
    from librewxr.data.point_nowcast import _frame_payload
    model = RadarPointNowcastFrame(**_frame_payload(1, 0, "observed", wet, 1.0))
    assert model.model_dump()["sample_cell_distance_km"] == wet.sample_cell_distance_km

    nearest = sample_neighborhood(region, 0.055, 0.055, 0.01, grid, 10.0)
    assert nearest.sample_count == 1
    assert nearest.sample_cell_distance_km > 0.7

    missing = sample_neighborhood(region, 5.0, 5.0, 0.5, grid, 10.0)
    assert missing.coverage == "out_of_range"
    assert missing.sample_cell_distance_km is None


@pytest.mark.parametrize(("lag", "stale"), [(0, True), (320, False)])
def test_stale_threshold_includes_the_fetch_lag(monkeypatch, lag, stale) -> None:
    """``fetch_lag`` delays every newest frame, so a 700 s old observation
    is stale without a lag and fresh with a 320 s lag."""
    _enable_test_region(monkeypatch)
    latest = int(time.time() // 300) * 300
    observed, nowcast = _stores(latest)
    monkeypatch.setattr(
        "librewxr.data.point_nowcast.time.time", lambda: float(latest + 700),
    )
    result = asyncio.run(build_point_nowcast(
        frame_store=observed,
        nowcast_store=nowcast,
        enabled_regions=["TEST_POINT"],
        lat=0.05,
        lon=0.05,
        radius_km=1.2,
        past_minutes=30,
        future_minutes=60,
        noise_floor_dbz=10.0,
        fetch_interval=300,
        fetch_lag=lag,
    ))
    assert result["latest_age_seconds"] == 700
    assert result["stale"] is stale


@pytest.mark.parametrize(("native", "age", "stale"), [
    (0, 1100, True), (600, 1100, False), (600, 1300, True),
])
def test_stale_threshold_covers_two_source_intervals(monkeypatch, native, age, stale) -> None:
    """A source scanning every 600 s under 300 s frames (RRQPE) repeats its
    scan across frames: its observation may be up to two scans old."""
    region = _enable_test_region(monkeypatch)
    monkeypatch.setitem(
        REGIONS, region.name, replace(region, native_interval_seconds=native),
    )
    latest = int(time.time() // 300) * 300
    observed, nowcast = _stores(latest)
    monkeypatch.setattr(
        "librewxr.data.point_nowcast.time.time", lambda: float(latest + age),
    )
    result = asyncio.run(build_point_nowcast(
        frame_store=observed,
        nowcast_store=nowcast,
        enabled_regions=["TEST_POINT"],
        lat=0.05,
        lon=0.05,
        radius_km=1.2,
        past_minutes=30,
        future_minutes=60,
        noise_floor_dbz=10.0,
        fetch_interval=300,
    ))
    assert result["latest_age_seconds"] == age
    assert result["stale"] is stale
