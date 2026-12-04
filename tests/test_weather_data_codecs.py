# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Numeric weather data tiles: byte codecs, PNG container, and run tokens."""

from __future__ import annotations

import io
import struct
from datetime import datetime, timezone

import numpy as np
import pytest
from PIL import Image

from librewxr.data.weather_fields import (
    WeatherField,
    decode_field,
    encode_field,
    field_spec,
)
from librewxr.tiles.weather_data import (
    SCALAR_DATA_CODECS,
    WIND_UV_CODEC,
    encode_data_png,
    parse_weather_data_run_id,
    weather_data_run_id,
)

pytestmark = pytest.mark.tiles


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



@pytest.mark.parametrize("data_id", list(SCALAR_DATA_CODECS))
def test_scalar_codec_round_trip_within_half_step(data_id):
    codec = SCALAR_DATA_CODECS[data_id]
    rng = np.random.default_rng(7)
    values = rng.uniform(codec.minimum, codec.maximum, size=(64, 64))
    values[0, :2] = (codec.minimum, codec.maximum)

    decoded = codec.decode(codec.encode(values))

    assert np.all(np.isfinite(decoded))
    assert np.max(np.abs(decoded - values)) <= codec.scale / 2 + 1e-4


@pytest.mark.parametrize("data_id", list(SCALAR_DATA_CODECS))
def test_scalar_codec_is_lossless_for_stored_values(data_id):
    codec = SCALAR_DATA_CODECS[data_id]
    spec = field_spec(codec.field)
    if spec.derived:
        steps = np.arange(0, 1001, dtype=np.float64) * codec.scale + codec.minimum
        physical = steps[steps <= codec.maximum]
    else:
        info = np.iinfo(np.dtype(spec.storage_dtype))
        stored = np.arange(info.min, info.max + 1, dtype=np.int64)
        stored = stored[stored != spec.nodata].astype(spec.storage_dtype)
        physical = decode_field(codec.field, stored).astype(np.float64)
        physical = physical[
            np.isfinite(physical)
            & (physical >= codec.minimum - 1e-6)
            & (physical <= codec.maximum + 1e-6)
        ]

    packed = codec.encode(physical)
    decoded = codec.decode(packed)

    # Exactly one 16-bit code per storage step: same step, same code.
    codes = packed[..., 0].astype(np.int64) * 256 + packed[..., 1]
    expected = np.rint((physical - codec.offset) / codec.scale).astype(np.int64)
    assert np.array_equal(codes, expected + codec.bias)
    assert np.max(np.abs(decoded - physical)) <= 1e-3 * max(1.0, codec.scale * 10)


def test_scalar_codec_marks_nodata_with_zero_alpha():
    codec = SCALAR_DATA_CODECS["temperature_2m"]
    values = np.array([[np.nan, 12.3], [np.inf, -5.0]])

    packed = codec.encode(values)
    decoded = codec.decode(packed)

    assert packed[0, 0].tolist() == [0, 0, 0, 0]
    assert packed[1, 0].tolist() == [0, 0, 0, 0]
    assert packed[0, 1, 3] == 255 and packed[0, 1, 2] == 0
    assert np.isnan(decoded[0, 0]) and np.isnan(decoded[1, 0])
    assert decoded[0, 1] == pytest.approx(12.3, abs=0.05)


def test_temperature_encoding_matches_int16_plus_32768():
    codec = SCALAR_DATA_CODECS["temperature_2m"]
    packed = codec.encode(np.array([-12.3, 0.0, 25.7]))
    codes = packed[..., 0].astype(np.int64) * 256 + packed[..., 1]
    stored = encode_field(WeatherField.TEMPERATURE_2M, np.array([-12.3, 0.0, 25.7]))

    assert codes.tolist() == (stored.astype(np.int64) + 32768).tolist()


def test_scalar_codec_clips_to_documented_range():
    codec = SCALAR_DATA_CODECS["relative_humidity_2m"]
    decoded = codec.decode(codec.encode(np.array([-4.0, 104.0])))

    assert decoded.tolist() == [0.0, 100.0]


def test_wind_uv_round_trip_within_half_step():
    rng = np.random.default_rng(11)
    u = rng.uniform(-WIND_UV_CODEC.limit, WIND_UV_CODEC.limit, size=(64, 64))
    v = rng.uniform(-WIND_UV_CODEC.limit, WIND_UV_CODEC.limit, size=(64, 64))

    packed = WIND_UV_CODEC.encode(u, v)
    du, dv = WIND_UV_CODEC.decode(packed)

    assert np.all(packed[..., 2] == 0) and np.all(packed[..., 3] == 255)
    assert np.max(np.abs(du - u)) <= WIND_UV_CODEC.scale / 2 + 1e-5
    assert np.max(np.abs(dv - v)) <= WIND_UV_CODEC.scale / 2 + 1e-5


def test_wind_uv_keeps_direction_of_out_of_range_vectors():
    packed = WIND_UV_CODEC.encode(np.array([80.0, -3.0]), np.array([-40.0, np.nan]))
    u, v = WIND_UV_CODEC.decode(packed)

    assert u[0] == pytest.approx(WIND_UV_CODEC.limit)
    assert v[0] == pytest.approx(-WIND_UV_CODEC.limit / 2, abs=WIND_UV_CODEC.scale)
    assert packed[1].tolist() == [128, 128, 0, 0]
    assert np.isnan(u[1]) and np.isnan(v[1])


def test_data_png_is_lossless_without_colour_management_chunks():
    rng = np.random.default_rng(3)
    rgba = rng.integers(0, 256, size=(256, 256, 4), dtype=np.uint8)
    rgba[..., 3] = np.where(rgba[..., 3] > 30, 255, 0)

    body = encode_data_png(rgba)

    assert np.array_equal(_rgba(body), rgba)
    chunks = set(_png_chunks(body))
    assert not chunks & {b"gAMA", b"sRGB", b"iCCP", b"cHRM"}


def test_run_id_round_trip():
    run = weather_data_run_id("2026-12-04T06:00:00+00:00")

    assert run == "20261204T0600Z"
    assert parse_weather_data_run_id(run) == datetime(2026, 12, 4, 6, tzinfo=timezone.utc)
    assert parse_weather_data_run_id("2026-12-04T06:00Z") is None
    assert parse_weather_data_run_id("20261304T0600Z") is None
    assert weather_data_run_id(None) is None
