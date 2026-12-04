# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Numeric weather data tiles for client-side colouring and animation.

Palette tiles are finished pictures. Data tiles carry the sampled numbers
themselves, losslessly packed into RGBA PNG bytes, so a WebGL client can
colour, interpolate between native valid times, and draw wind particles
without asking the server again. The model run is part of every URL, which
makes each response immutable.

Scalar fields (one value per pixel)::

    u16      = R * 256 + G
    physical = (u16 - bias) * scale + offset
    A == 0   -> nodata (R = G = B = 0), otherwise A == 255; B is always 0

``wind_uv`` (two 8-bit components per pixel)::

    u = (R - 128) * scale    eastward, m/s
    v = (G - 128) * scale    northward, m/s
    A == 0   -> nodata (R = G = 128), otherwise A == 255; B is always 0

Tiles are 256 px XYZ Web Mercator tiles up to :data:`WEATHER_DATA_MAX_ZOOM`;
the global texture is a 0.25-degree equirectangular image covering the whole
globe in one request. Both reuse the IFS sampling plans and native sampler of
the palette tiles and only ever read native valid times.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Mapping

import numpy as np
from PIL import Image

from librewxr.colors.weather_palettes import PUBLIC_WEATHER_FIELDS
from librewxr.data.weather_fields import WeatherField, field_spec

# Bump on any change to the byte layout, the codecs, the tile/texture
# geometry, or the IFS grid geometry: the URLs are cached as immutable.
WEATHER_DATA_FORMAT_VERSION = 1
WEATHER_DATA_TILE_SIZE = 256
WEATHER_DATA_MIN_ZOOM = 0
# A z6 pixel is ~0.022 degrees, already 4.5x finer than the 0.1-degree grid.
# Measured on real IFS fields, client bilinear overzoom from z6 stays within
# about one storage step (p99 0.09 degC / 0.08 hPa) of exact deeper
# sampling; from z5 the worst pixels double (max 0.7 degC). Deeper tiles
# would add bytes, not information. Not part of the byte format: changing
# it needs no format version bump, clients read data_max_zoom.
WEATHER_DATA_MAX_ZOOM = 6
WEATHER_DATA_GLOBAL_PIXEL_SIZE = 0.25
WEATHER_DATA_GLOBAL_WIDTH = 1440
WEATHER_DATA_GLOBAL_HEIGHT = 720
# Map zoom (512 px MapLibre convention) up to which one global texture is
# sharper than or equal to the screen: 2048 px world width at z2 against
# 1440 texels.
WEATHER_DATA_GLOBAL_MAX_ZOOM = 2
WIND_UV_ID = "wind_uv"
WEATHER_DATA_RUN_PATTERN = r"^\d{8}T\d{4}Z$"

# Rows per sampling band of the global texture. A full-texture plan would be
# about 26 MB per request; 90-row bands keep the peak near 3 MB.
_GLOBAL_BAND_ROWS = 90
# Level 9 saves 5-10% on real IFS tiles but takes 7-10x longer to encode.
_PNG_COMPRESS_LEVEL = 6
_RUN_RE = re.compile(WEATHER_DATA_RUN_PATTERN)


@dataclass(frozen=True)
class ScalarDataCodec:
    """Lossless 16-bit packing of one scalar field.

    ``physical = (u16 - bias) * scale + offset``. Values are first clipped
    to ``[minimum, maximum]`` and rounded to one ``scale`` step.
    """

    field: WeatherField
    scale: float
    offset: float
    bias: int
    minimum: float
    maximum: float

    def __post_init__(self) -> None:
        for bound in (self.minimum, self.maximum):
            packed = round((bound - self.offset) / self.scale) + self.bias
            if not 0 <= packed <= 0xFFFF:
                raise ValueError(
                    f"{self.field.value} range does not fit 16 bits"
                )

    def encode(self, values: np.ndarray) -> np.ndarray:
        """Pack physical float values (NaN = nodata) into an RGBA array."""

        physical = np.asarray(values, dtype=np.float64)
        finite = np.isfinite(physical)
        steps = np.clip(physical, self.minimum, self.maximum)
        steps -= self.offset
        steps /= self.scale
        np.rint(steps, out=steps)
        steps += self.bias
        packed = np.where(finite, steps, 0.0).astype(np.uint16)
        rgba = np.zeros(physical.shape + (4,), dtype=np.uint8)
        rgba[..., 0] = packed >> 8
        rgba[..., 1] = packed & 0xFF
        rgba[..., 3] = np.where(finite, 255, 0)
        return rgba

    def decode(self, rgba: np.ndarray) -> np.ndarray:
        """Unpack an RGBA array back to float32 physical values."""

        rgba = np.asarray(rgba)
        packed = rgba[..., 0].astype(np.float64) * 256.0 + rgba[..., 1]
        physical = (packed - self.bias) * self.scale + self.offset
        return np.where(rgba[..., 3] == 0, np.nan, physical).astype(np.float32)


@dataclass(frozen=True)
class VectorDataCodec:
    """Two signed 8-bit components in R and G with a shared step.

    A vector longer than the representable range keeps its direction: both
    components shrink by the same factor.
    """

    scale: float
    bias: int = 128
    max_steps: int = 127

    @property
    def limit(self) -> float:
        return self.max_steps * self.scale

    def encode(self, u_values: np.ndarray, v_values: np.ndarray) -> np.ndarray:
        u = np.asarray(u_values, dtype=np.float64)
        v = np.asarray(v_values, dtype=np.float64)
        if u.shape != v.shape:
            raise ValueError("vector components must have the same shape")
        finite = np.isfinite(u) & np.isfinite(v)
        u = np.where(finite, u, 0.0)
        v = np.where(finite, v, 0.0)
        largest = np.maximum(np.abs(u), np.abs(v))
        shrink = np.ones_like(largest)
        np.divide(self.limit, largest, out=shrink, where=largest > self.limit)
        rgba = np.zeros(u.shape + (4,), dtype=np.uint8)
        for channel, component in ((0, u), (1, v)):
            steps = np.rint(component * shrink / self.scale)
            np.clip(steps, -self.max_steps, self.max_steps, out=steps)
            rgba[..., channel] = (steps + self.bias).astype(np.uint8)
        rgba[..., 3] = np.where(finite, 255, 0)
        return rgba

    def decode(self, rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rgba = np.asarray(rgba)
        nodata = rgba[..., 3] == 0
        u = (rgba[..., 0].astype(np.float32) - self.bias) * np.float32(self.scale)
        v = (rgba[..., 1].astype(np.float32) - self.bias) * np.float32(self.scale)
        return (
            np.where(nodata, np.nan, u).astype(np.float32),
            np.where(nodata, np.nan, v).astype(np.float32),
        )


def _codec_from_storage(field: WeatherField) -> ScalarDataCodec:
    """Reuse the field's storage step; int16 storage is shifted by 32768."""

    spec = field_spec(field)
    dtype = np.dtype(spec.storage_dtype)
    if dtype == np.dtype(np.int16):
        bias = 32768
    elif dtype in (np.dtype(np.uint16), np.dtype(np.uint8)):
        bias = 0
    else:
        raise ValueError(f"{field.value} storage {dtype} has no data codec")
    minimum, maximum = spec.valid_range
    return ScalarDataCodec(field, spec.scale, spec.offset, bias, minimum, maximum)


# Relative humidity is derived and never stored; its nominal 1% uint8 step
# would band visibly in a client-side gradient, so data tiles use 0.1%.
_SCALAR_CODECS: dict[WeatherField, ScalarDataCodec] = {
    WeatherField.TEMPERATURE_2M: _codec_from_storage(WeatherField.TEMPERATURE_2M),
    WeatherField.DEWPOINT_2M: _codec_from_storage(WeatherField.DEWPOINT_2M),
    WeatherField.PRESSURE_MSL: _codec_from_storage(WeatherField.PRESSURE_MSL),
    WeatherField.RELATIVE_HUMIDITY_2M: ScalarDataCodec(
        WeatherField.RELATIVE_HUMIDITY_2M, 0.1, 0.0, 0, 0.0, 100.0
    ),
    WeatherField.WIND_SPEED_10M: _codec_from_storage(WeatherField.WIND_SPEED_10M),
}

SCALAR_DATA_CODECS: Mapping[str, ScalarDataCodec] = MappingProxyType(
    {
        public_id: _SCALAR_CODECS[field]
        for public_id, field in PUBLIC_WEATHER_FIELDS.items()
        if field in _SCALAR_CODECS
    }
)

# 0.4 m/s steps cover +/-50.8 m/s, above IFS 10 m winds outside the strongest
# tropical cyclones; exact speed stays available as wind_speed_10m.
WIND_UV_CODEC = VectorDataCodec(scale=0.4)

WEATHER_DATA_IDS: tuple[str, ...] = (*SCALAR_DATA_CODECS, WIND_UV_ID)


def native_fields_for(data_id: str) -> tuple[WeatherField, ...]:
    """Stored IFS components a data id is sampled from."""

    if data_id == WIND_UV_ID:
        return (WeatherField.WIND_U_10M, WeatherField.WIND_V_10M)
    spec = field_spec(SCALAR_DATA_CODECS[data_id].field)
    return spec.dependencies if spec.derived else (spec.field,)


def available_data_ids(source) -> list[str]:
    """Data ids whose components ``source`` provides, in metadata order."""

    has_field = getattr(source, "has_field", None)
    if has_field is None:
        return []
    return [
        data_id
        for data_id in WEATHER_DATA_IDS
        if all(has_field(field) for field in native_fields_for(data_id))
    ]


def weather_data_run_id(reference_time: str | None) -> str | None:
    """URL token of a model run, e.g. ``20261204T0600Z``."""

    moment = _parse_reference_time(reference_time)
    return None if moment is None else moment.strftime("%Y%m%dT%H%MZ")


def parse_weather_data_run_id(run: str) -> datetime | None:
    if not _RUN_RE.match(run):
        return None
    try:
        return datetime.strptime(run, "%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _parse_reference_time(reference_time: str | None) -> datetime | None:
    if not reference_time:
        return None
    try:
        moment = datetime.fromisoformat(reference_time.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _encode_with_plan(grid, frames, data_id: str, timestamp: int, plan) -> np.ndarray:
    if data_id == WIND_UV_ID:
        u = grid.sample_native_plan(WeatherField.WIND_U_10M, plan, timestamp, frames)
        v = grid.sample_native_plan(WeatherField.WIND_V_10M, plan, timestamp, frames)
        return WIND_UV_CODEC.encode(u, v)
    codec = SCALAR_DATA_CODECS[data_id]
    values = grid.sample_native_plan(codec.field, plan, timestamp, frames)
    return codec.encode(values)


def encode_data_png(rgba: np.ndarray) -> bytes:
    """Lossless RGBA PNG without colour-management chunks."""

    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgba), "RGBA").save(
        buffer, format="PNG", compress_level=_PNG_COMPRESS_LEVEL
    )
    return buffer.getvalue()


def sample_weather_data_tile(
    grid, frames, data_id: str, timestamp: int, z: int, x: int, y: int
) -> np.ndarray:
    plan = grid.sampling_plan(z, x, y, WEATHER_DATA_TILE_SIZE, 0)
    return _encode_with_plan(grid, frames, data_id, timestamp, plan)


def render_weather_data_tile(
    grid, frames, data_id: str, timestamp: int, z: int, x: int, y: int
) -> bytes:
    """Sample one native valid time into a lossless 256 px data tile."""

    return encode_data_png(
        sample_weather_data_tile(grid, frames, data_id, timestamp, z, x, y)
    )


def global_texture_coordinates() -> tuple[np.ndarray, np.ndarray]:
    """Cell-centre latitudes (north to south) and longitudes (west to east)."""

    step = WEATHER_DATA_GLOBAL_PIXEL_SIZE
    lat = 90.0 - (np.arange(WEATHER_DATA_GLOBAL_HEIGHT, dtype=np.float64) + 0.5) * step
    lon = -180.0 + (np.arange(WEATHER_DATA_GLOBAL_WIDTH, dtype=np.float64) + 0.5) * step
    return lat, lon


def sample_weather_data_global(
    grid, frames, data_id: str, timestamp: int
) -> np.ndarray:
    lat, lon = global_texture_coordinates()
    rgba = np.empty(
        (WEATHER_DATA_GLOBAL_HEIGHT, WEATHER_DATA_GLOBAL_WIDTH, 4), dtype=np.uint8
    )
    for start in range(0, WEATHER_DATA_GLOBAL_HEIGHT, _GLOBAL_BAND_ROWS):
        stop = min(start + _GLOBAL_BAND_ROWS, WEATHER_DATA_GLOBAL_HEIGHT)
        lon_grid, lat_grid = np.meshgrid(lon, lat[start:stop])
        plan = grid.latlon_sampling_plan(lat_grid, lon_grid)
        rgba[start:stop] = _encode_with_plan(grid, frames, data_id, timestamp, plan)
    return rgba


def render_weather_data_global(grid, frames, data_id: str, timestamp: int) -> bytes:
    """Sample one native valid time into the 0.25-degree global texture."""

    return encode_data_png(sample_weather_data_global(grid, frames, data_id, timestamp))
