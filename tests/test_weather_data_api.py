# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Numeric weather data tile endpoints, metadata, cache and run semantics."""

from __future__ import annotations

import io
import struct
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from librewxr.api import routes
from librewxr.data.nwp_source import NWPChain
from librewxr.data.store import FrameStore
from librewxr.data.weather_fields import (
    WeatherField,
    encode_field,
    relative_humidity_from_temperature_dewpoint,
)
from librewxr.data.weather_sampling import clear_sampling_plan_cache
from librewxr.sources.world.ifs import grid as ifs_module
from librewxr.sources.world.ifs.grid import ECMWFGrid
from librewxr.sources.world.ifs.models import WeatherFrame
from librewxr.tiles.cache import TileCache
from librewxr.tiles.weather_data import (
    SCALAR_DATA_CODECS,
    WEATHER_DATA_GLOBAL_HEIGHT,
    WEATHER_DATA_GLOBAL_WIDTH,
    WEATHER_DATA_IDS,
    WEATHER_DATA_MAX_ZOOM,
    WIND_UV_CODEC,
    WIND_UV_ID,
    weather_data_run_id,
)

pytestmark = pytest.mark.api

IMMUTABLE = "public, max-age=31536000, immutable"


def _fields(temperature, dewpoint, pressure, u=3.0, v=4.0):
    shape = (3, 4)
    return {
        WeatherField.PRECIPITATION: np.full(shape, 96, dtype=np.uint8),
        WeatherField.TEMPERATURE_2M: encode_field(
            WeatherField.TEMPERATURE_2M, np.full(shape, temperature)
        ),
        WeatherField.DEWPOINT_2M: encode_field(
            WeatherField.DEWPOINT_2M, np.full(shape, dewpoint)
        ),
        WeatherField.PRESSURE_MSL: encode_field(
            WeatherField.PRESSURE_MSL, np.full(shape, pressure)
        ),
        WeatherField.WIND_U_10M: encode_field(WeatherField.WIND_U_10M, np.full(shape, u)),
        WeatherField.WIND_V_10M: encode_field(WeatherField.WIND_V_10M, np.full(shape, v)),
    }


@pytest.fixture
def data_api(tmp_path, monkeypatch):
    monkeypatch.setattr(ifs_module, "PIXEL_SIZE", 90.0)
    monkeypatch.setattr(ifs_module, "GRID_WIDTH", 4)
    monkeypatch.setattr(ifs_module, "GRID_HEIGHT", 3)
    monkeypatch.setattr(ifs_module, "GRID_SHAPE", (3, 4))
    clear_sampling_plan_cache()

    t0 = int(time.time() // 3600) * 3600
    t1 = t0 + 3600
    grid = ECMWFGrid(cache_dir=tmp_path)
    grid._timesteps[t0] = WeatherFrame(t0, _fields(12.0, 7.0, 1000.0))
    grid._timesteps[t1] = WeatherFrame(t1, _fields(22.0, 17.0, 1010.0, -30.0, 40.0))
    # A synthetic precipitation-only frame between native valid times.
    grid._timesteps[t0 + 1800] = WeatherFrame(
        t0 + 1800, {WeatherField.PRECIPITATION: np.full((3, 4), 96, dtype=np.uint8)}
    )
    reference = datetime.fromtimestamp(t0, timezone.utc)
    grid._reference_time = reference.isoformat()
    cache = TileCache(max_mb=10)

    previous = (
        routes.ecmwf_grid,
        routes.nwp_chain,
        routes.tile_cache,
        routes.frame_store,
        routes.nowcast_store,
        routes.satellite_grids,
    )
    routes.ecmwf_grid = grid
    routes.nwp_chain = NWPChain([grid])
    routes.tile_cache = cache
    routes.frame_store = FrameStore(max_frames=1)
    routes.nowcast_store = None
    routes.satellite_grids = {}
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield {
            "client": client,
            "grid": grid,
            "cache": cache,
            "t0": t0,
            "t1": t1,
            "reference": reference,
            "run": weather_data_run_id(grid._reference_time),
        }
    (
        routes.ecmwf_grid,
        routes.nwp_chain,
        routes.tile_cache,
        routes.frame_store,
        routes.nowcast_store,
        routes.satellite_grids,
    ) = previous
    clear_sampling_plan_cache()


def _tile_url(run, field, timestamp, z=0, x=0, y=0):
    return f"/v2/weather/data/v1/{run}/{field}/{timestamp}/{z}/{x}/{y}.png"


def _global_url(run, field, timestamp):
    return f"/v2/weather/data/v1/{run}/{field}/{timestamp}/global.png"


def _rgba(body: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(body))
    assert image.format == "PNG"
    assert image.mode == "RGBA"
    return np.asarray(image)


def _png_chunks(body: bytes) -> list[bytes]:
    assert body[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, offset = [], 8
    while offset < len(body):
        (length,) = struct.unpack(">I", body[offset : offset + 4])
        chunks.append(body[offset + 4 : offset + 8])
        offset += 12 + length
    return chunks


# --- metadata ---------------------------------------------------------------


def test_metadata_adds_data_fields_without_changing_existing_ones(data_api):
    body = data_api["client"].get("/v2/weather/metadata.json").json()

    # Existing contract is untouched.
    assert body["active_model_run"] == data_api["grid"].reference_time
    assert body["tile_url_template"].endswith(
        "/v2/weather/{field}/{timestamp}/{size}/{z}/{x}/{y}/{palette}.{ext}"
    )

    assert body["data_format_version"] == 1
    assert body["data_run"] == data_api["run"]
    assert body["data_url_template"].endswith(
        "/v2/weather/data/v1/{run}/{field}/{timestamp}/{z}/{x}/{y}.png"
    )
    assert body["data_tile_size"] == 256
    assert body["data_min_zoom"] == 0
    assert body["data_max_zoom"] == WEATHER_DATA_MAX_ZOOM
    # Native valid times only: the synthetic precipitation frame is excluded.
    assert body["data_timestamps"] == [data_api["t0"], data_api["t1"]]
    fields = {item["id"]: item for item in body["data_fields"]}
    assert list(fields) == list(WEATHER_DATA_IDS)
    assert fields["temperature_2m"] == {
        "id": "temperature_2m",
        "unit": "°C",
        "kind": "scalar",
        "encoding": "uint16-rg",
        "scale": pytest.approx(0.1),
        "offset": 0.0,
        "bias": 32768,
        "minimum": -100.0,
        "maximum": 60.0,
        "nodata": "alpha-zero",
        "components": [],
    }
    assert fields["pressure_msl"]["bias"] == 0
    assert fields[WIND_UV_ID]["encoding"] == "int8-rg"
    assert fields[WIND_UV_ID]["components"] == ["u", "v"]
    assert fields[WIND_UV_ID]["maximum"] == pytest.approx(WIND_UV_CODEC.limit)
    assert body["data_global"]["url_template"].endswith(
        "/v2/weather/data/v1/{run}/{field}/{timestamp}/global.png"
    )
    assert body["data_global"]["width"] == WEATHER_DATA_GLOBAL_WIDTH
    assert body["data_global"]["height"] == WEATHER_DATA_GLOBAL_HEIGHT
    assert body["data_global"]["pixel_registration"] == "area"


def test_metadata_template_resolves_to_a_working_tile(data_api):
    body = data_api["client"].get("/v2/weather/metadata.json").json()
    url = (
        body["data_url_template"]
        .replace("{run}", body["data_run"])
        .replace("{field}", "temperature_2m")
        .replace("{timestamp}", str(body["data_timestamps"][0]))
        .replace("{z}", "0")
        .replace("{x}", "0")
        .replace("{y}", "0")
    )
    path = url[url.index("/v2/") :]

    assert data_api["client"].get(path).status_code == 200


def test_metadata_without_grid_keeps_data_fields_empty(data_api):
    routes.ecmwf_grid = None
    body = data_api["client"].get("/v2/weather/metadata.json").json()

    assert body["data_run"] is None
    assert body["data_timestamps"] == []
    assert body["data_fields"] == []


# --- endpoints --------------------------------------------------------------


def _field_tile(data_api, field, timestamp, **coords):
    response = data_api["client"].get(
        _tile_url(data_api["run"], field, timestamp, **coords)
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/png"
    rgba = _rgba(response.content)
    assert rgba.shape == (256, 256, 4)
    return response, rgba


@pytest.mark.parametrize(
    ("field", "at_t0", "at_t1"),
    [
        ("temperature_2m", 12.0, 22.0),
        ("dewpoint_2m", 7.0, 17.0),
        ("pressure_msl", 1000.0, 1010.0),
        ("wind_speed_10m", 5.0, 50.0),
    ],
)
def test_scalar_tile_decodes_to_native_values(data_api, field, at_t0, at_t1):
    codec = SCALAR_DATA_CODECS[field]
    for timestamp, expected in ((data_api["t0"], at_t0), (data_api["t1"], at_t1)):
        _response, rgba = _field_tile(data_api, field, timestamp)
        values = codec.decode(rgba)
        assert np.all(rgba[..., 3] == 255)
        assert np.allclose(values, expected, atol=codec.scale / 2 + 1e-4)


def test_relative_humidity_tile_uses_fine_step(data_api):
    codec = SCALAR_DATA_CODECS["relative_humidity_2m"]
    expected = float(relative_humidity_from_temperature_dewpoint(12.0, 7.0))

    _response, rgba = _field_tile(data_api, "relative_humidity_2m", data_api["t0"])

    assert np.allclose(codec.decode(rgba), expected, atol=0.06)


def test_wind_uv_tile_decodes_components(data_api):
    _response, rgba = _field_tile(data_api, WIND_UV_ID, data_api["t0"], z=1, x=1, y=0)
    u, v = WIND_UV_CODEC.decode(rgba)
    assert np.allclose(u, 3.0, atol=0.2) and np.allclose(v, 4.0, atol=0.2)

    _response, rgba = _field_tile(data_api, WIND_UV_ID, data_api["t1"])
    u, v = WIND_UV_CODEC.decode(rgba)
    assert np.allclose(u, -30.0, atol=0.2) and np.allclose(v, 40.0, atol=0.2)


def test_data_tile_is_immutable_with_etag_and_304(data_api):
    response, _rgba_values = _field_tile(data_api, "temperature_2m", data_api["t0"])

    assert response.headers["cache-control"] == IMMUTABLE
    etag = response.headers["etag"]
    assert etag.startswith('"') and etag.endswith('"')
    assert set(_png_chunks(response.content)).isdisjoint({b"gAMA", b"sRGB", b"iCCP"})

    again = data_api["client"].get(
        _tile_url(data_api["run"], "temperature_2m", data_api["t0"]),
        headers={"If-None-Match": etag},
    )
    assert again.status_code == 304
    assert again.headers["etag"] == etag
    assert again.headers["cache-control"] == IMMUTABLE


def test_data_tile_reuses_tile_cache(data_api, monkeypatch):
    _field_tile(data_api, "temperature_2m", data_api["t0"])
    keys = [key for key in data_api["cache"]._cache if key[0] == "weather-data"]
    assert keys == [
        ("weather-data", 1, data_api["run"], "temperature_2m", data_api["t0"], 0, 0, 0)
    ]

    def _fail(*_args, **_kwargs):
        raise AssertionError("cached tile must not be rendered again")

    monkeypatch.setattr(routes, "render_weather_data_tile", _fail)
    _field_tile(data_api, "temperature_2m", data_api["t0"])


def test_global_texture_covers_the_globe(data_api):
    response = data_api["client"].get(
        _global_url(data_api["run"], "temperature_2m", data_api["t1"])
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == IMMUTABLE
    rgba = _rgba(response.content)
    assert rgba.shape == (WEATHER_DATA_GLOBAL_HEIGHT, WEATHER_DATA_GLOBAL_WIDTH, 4)
    values = SCALAR_DATA_CODECS["temperature_2m"].decode(rgba)
    assert np.allclose(values, 22.0, atol=0.05)


def _assert_error(response, status):
    assert response.status_code == status, response.text
    assert response.headers["cache-control"] == "no-store"
    assert "detail" in response.json()


def test_old_run_is_gone(data_api):
    older = weather_data_run_id(
        (data_api["reference"] - timedelta(hours=6)).isoformat()
    )
    response = data_api["client"].get(_tile_url(older, "temperature_2m", data_api["t0"]))

    _assert_error(response, 410)


def test_newer_run_asks_to_retry(data_api):
    newer = weather_data_run_id(
        (data_api["reference"] + timedelta(hours=6)).isoformat()
    )
    response = data_api["client"].get(_tile_url(newer, "temperature_2m", data_api["t0"]))

    _assert_error(response, 503)
    assert int(response.headers["retry-after"]) > 0


@pytest.mark.parametrize(
    "path",
    [
        _tile_url("2026-12-04T06:00Z", "temperature_2m", 0),
        _tile_url("latest", "temperature_2m", 0),
        _global_url("20261340T0600Z", "temperature_2m", 0),
    ],
)
def test_malformed_run_is_not_found(data_api, path):
    _assert_error(data_api["client"].get(path), 404)


def test_unknown_or_precipitation_field_is_not_found(data_api):
    for field in ("snow_depth", "precipitation"):
        response = data_api["client"].get(
            _tile_url(data_api["run"], field, data_api["t0"])
        )
        _assert_error(response, 404)


def test_interpolated_or_missing_timestamp_is_not_found(data_api):
    for timestamp in (data_api["t0"] + 1800, data_api["t1"] + 3600):
        response = data_api["client"].get(
            _tile_url(data_api["run"], "temperature_2m", timestamp)
        )
        _assert_error(response, 404)


def test_zoom_above_data_max_and_bad_coordinates_are_not_found(data_api):
    run, t0 = data_api["run"], data_api["t0"]
    for path in (
        _tile_url(run, "temperature_2m", t0, z=WEATHER_DATA_MAX_ZOOM + 1),
        _tile_url(run, "temperature_2m", t0, z=1, x=2, y=0),
        _tile_url(run, "temperature_2m", t0, z=2, x=0, y=4),
    ):
        _assert_error(data_api["client"].get(path), 404)


def test_no_weather_grid_is_unavailable(data_api):
    routes.ecmwf_grid = None
    response = data_api["client"].get(
        _tile_url(data_api["run"], "temperature_2m", data_api["t0"])
    )

    _assert_error(response, 503)


# --- run snapshot consistency -----------------------------------------------


def _persisted_frames(grid, reference_time, timestamp):
    frame = WeatherFrame(timestamp, _fields(12.0, 7.0, 1000.0))
    return {timestamp: grid._persist_frame(reference_time, frame)}


def test_snapshot_accepts_frames_of_the_active_run(data_api):
    grid = data_api["grid"]
    reference_time = grid._reference_time
    frames = _persisted_frames(grid, reference_time, data_api["t0"])
    grid._timesteps = frames

    assert grid.weather_snapshot() == (reference_time, frames)


def test_snapshot_rejects_frames_published_under_another_run(data_api):
    grid = data_api["grid"]
    other = (data_api["reference"] - timedelta(hours=6)).isoformat()
    grid._timesteps = _persisted_frames(grid, other, data_api["t0"])

    with pytest.raises(RuntimeError):
        grid.weather_snapshot()
    response = data_api["client"].get(
        _tile_url(data_api["run"], "temperature_2m", data_api["t0"])
    )
    _assert_error(response, 503)
    assert "retry-after" in response.headers
    # Metadata stays available and simply advertises no data run.
    body = data_api["client"].get("/v2/weather/metadata.json").json()
    assert body["data_run"] is None
    assert body["data_timestamps"] == []
