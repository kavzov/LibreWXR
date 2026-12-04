# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Standalone benchmark for scalar weather-tile sampling and encoding.

The benchmark deliberately has no pytest-benchmark dependency. It exercises
the real NWPChain -> ECMWF sampling -> palette -> PNG/WebP path against a
deterministic synthetic global model, and reports JSON suitable for comparing
two revisions::

    .venv/bin/python scripts/benchmark_weather_tiles.py \
        --iterations 5 --parallel 8 --native-render off \
        --output /tmp/weather-before.json

``--mode data`` measures the numeric data tiles and the global data texture
instead (render time, PNG bytes next to the palette tile of the same tile,
client-overzoom error). ``--fields-dir`` loads real encoded 0.1-degree IFS
arrays named ``<timestamp>_<field>.npy`` instead of the synthetic model::

    .venv/bin/python scripts/benchmark_weather_tiles.py --mode data \
        --fields-dir /tmp/ifs --output /tmp/weather-data.json

Run it on an otherwise idle machine. Absolute timings are machine-specific;
the case keys, fixtures, encoded sizes, and decoded pixels are deterministic.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

# Complete source discovery through the same deferred path used at application
# startup before importing the IFS subpackage directly. This avoids benchmark-
# only circular-import warnings from ``sources._base -> data.regions``.
import librewxr.data.regions  # noqa: F401

from librewxr.colors.weather_palettes import WEATHER_PALETTES, WeatherPalette
from librewxr.config import settings
from librewxr.data.nwp_source import NWPChain
from librewxr.data.weather_fields import WeatherField, encode_field
from librewxr.data.weather_sampling import clear_sampling_plan_cache
from librewxr.native_weather import active_implementation, native_available
from librewxr.sources.world.ifs import grid as ifs_module
from librewxr.sources.world.ifs.grid import ECMWFGrid
from librewxr.sources.world.ifs.models import WeatherFrame
from librewxr.tiles.cache import CachedRender, TileCache
from librewxr.tiles.weather_data import (
    SCALAR_DATA_CODECS,
    WEATHER_DATA_IDS,
    WIND_UV_CODEC,
    WIND_UV_ID,
    encode_data_png,
    render_weather_data_global,
    sample_weather_data_global,
    sample_weather_data_tile,
)
from librewxr.tiles.weather_renderer import (
    WEATHER_RENDERER_VERSION,
    render_scalar_weather_tile,
)


FIELD_CASES: tuple[tuple[WeatherField, str], ...] = (
    (WeatherField.TEMPERATURE_2M, "temperature"),
    (WeatherField.PRESSURE_MSL, "pressure"),
    (WeatherField.RELATIVE_HUMIDITY_2M, "humidity"),
    (WeatherField.WIND_SPEED_10M, "wind_speed"),
)
SIZES = (256, 512)
FORMATS = ("png", "webp")
ZOOMS = (3, 6, 10)
# Production IFS geometry, captured before the synthetic source shrinks it.
_PRODUCTION_GEOMETRY = (
    ifs_module.PIXEL_SIZE,
    ifs_module.GRID_WIDTH,
    ifs_module.GRID_HEIGHT,
    ifs_module.GRID_SHAPE,
)
DATA_ZOOMS = (0, 2, 3, 4, 5, 6)
# Tile blocks around these points; the Alps add sharp terrain gradients.
DATA_ANCHORS = (("europe", 52.0, 15.0), ("alps", 46.5, 10.0))
OVERZOOM_SOURCES = (4, 5, 6)
DATA_PALETTES = {
    "temperature_2m": "temperature",
    "dewpoint_2m": "dewpoint",
    "relative_humidity_2m": "humidity",
    "pressure_msl": "pressure",
    "wind_speed_10m": "wind_speed",
}
T0 = 1_700_000_000
T1 = T0 + 3_600
TIMESTAMP = T0 + 1_800


def _percentile(samples: list[float], percentile: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _timed(call: Callable[[], object]) -> tuple[object, float]:
    started = time.perf_counter_ns()
    result = call()
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
    return result, elapsed_ms


def _measure_peak(call: Callable[[], bytes]) -> tuple[bytes, float, float]:
    gc.collect()
    tracemalloc.start()
    started = time.perf_counter_ns()
    result = call()
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed_ms, peak / (1024.0 * 1024.0)


def _encoded_fields(step: float) -> dict[WeatherField, np.ndarray]:
    """Build smooth deterministic fields on a compact 0.5-degree grid."""

    latitude = np.linspace(90.0, -90.0, 361, dtype=np.float32)[:, None]
    longitude = np.linspace(-180.0, 180.0, 720, endpoint=False, dtype=np.float32)[
        None, :
    ]
    lat_radians = np.deg2rad(latitude)
    lon_radians = np.deg2rad(longitude)
    temperature = (
        14.0
        + 24.0 * np.sin(lat_radians)
        + 7.0 * np.cos(2.0 * lon_radians)
        + step * 2.0
    )
    dewpoint = temperature - (
        4.0 + 10.0 * (0.5 + 0.5 * np.cos(lat_radians + lon_radians))
    )
    pressure = (
        1005.0
        + 23.0 * np.cos(lat_radians) * np.sin(2.0 * lon_radians)
        + step * 3.0
    )
    wind_u = 8.0 * np.cos(lat_radians) * np.cos(lon_radians) + step
    wind_v = 6.0 * np.sin(lat_radians) * np.sin(2.0 * lon_radians) - step
    return {
        WeatherField.TEMPERATURE_2M: encode_field(
            WeatherField.TEMPERATURE_2M,
            np.broadcast_to(temperature, (361, 720)),
        ),
        WeatherField.DEWPOINT_2M: encode_field(
            WeatherField.DEWPOINT_2M,
            np.broadcast_to(dewpoint, (361, 720)),
        ),
        WeatherField.PRESSURE_MSL: encode_field(
            WeatherField.PRESSURE_MSL,
            np.broadcast_to(pressure, (361, 720)),
        ),
        WeatherField.WIND_U_10M: encode_field(
            WeatherField.WIND_U_10M,
            np.broadcast_to(wind_u, (361, 720)),
        ),
        WeatherField.WIND_V_10M: encode_field(
            WeatherField.WIND_V_10M,
            np.broadcast_to(wind_v, (361, 720)),
        ),
    }


def _build_source() -> tuple[ECMWFGrid, NWPChain]:
    # A compact grid keeps the benchmark cheap to set up while exercising the
    # same bilinear/temporal/derived-field code as the 0.1-degree production
    # grid. Sampling-plan keys include this geometry.
    ifs_module.PIXEL_SIZE = 0.5
    ifs_module.GRID_WIDTH = 720
    ifs_module.GRID_HEIGHT = 361
    ifs_module.GRID_SHAPE = (361, 720)
    grid = ECMWFGrid()
    grid._timesteps[T0] = WeatherFrame(T0, _encoded_fields(0.0))
    grid._timesteps[T1] = WeatherFrame(T1, _encoded_fields(1.0))
    grid._reference_time = "2023-11-14T22:13:20Z"
    grid._content_version = 1
    return grid, NWPChain([grid])


def _render(
    source: NWPChain,
    field: WeatherField,
    palette: WeatherPalette,
    size: int,
    fmt: str,
    z: int,
    x: int,
    y: int,
) -> bytes:
    return render_scalar_weather_tile(
        source=source,
        field=field,
        palette=palette,
        timestamp=TIMESTAMP,
        z=z,
        x=x,
        y=y,
        tile_size=size,
        fmt=fmt,
    )


def _cache_key(
    grid: ECMWFGrid,
    field: WeatherField,
    palette: WeatherPalette,
    size: int,
    fmt: str,
    z: int,
    x: int,
    y: int,
) -> tuple:
    return (
        "weather",
        field.value,
        grid.model_version,
        TIMESTAMP,
        z,
        x,
        y,
        size,
        palette.id,
        fmt,
        (
            settings.webp_quality
            if fmt == "webp"
            else (
                settings.weather_png_mode,
                settings.weather_png_colors,
                settings.weather_png_dither,
            )
        ),
        WEATHER_RENDERER_VERSION,
    )


def _benchmark_case(
    grid: ECMWFGrid,
    source: NWPChain,
    field: WeatherField,
    palette: WeatherPalette,
    size: int,
    fmt: str,
    z: int,
    iterations: int,
    parallel: int,
) -> dict[str, float | int | str]:
    n = 2**z
    x = n // 2
    y = n // 2
    render = lambda: _render(source, field, palette, size, fmt, z, x, y)

    clear_sampling_plan_cache()
    cold_bytes, cold_plan_ms, cold_peak_mb = _measure_peak(render)
    warm_bytes, warm_plan_ms, warm_peak_mb = _measure_peak(render)
    if cold_bytes != warm_bytes:
        raise RuntimeError("non-deterministic renderer output")

    cache = TileCache(max_mb=64)
    key = _cache_key(grid, field, palette, size, fmt, z, x, y)

    def cached_request() -> bytes:
        cached = cache.get(key)
        if isinstance(cached, CachedRender):
            return cached.data
        data = render()
        cache.put(key, CachedRender(data, "benchmark"))
        return data

    _cold_cache_bytes, cold_tile_cache_ms = _timed(cached_request)
    warm_cache_times: list[float] = []
    for _ in range(max(iterations, 1)):
        _value, elapsed = _timed(cached_request)
        warm_cache_times.append(elapsed)

    def parallel_render(index: int) -> float:
        request_x = (x + index) % n
        started = time.perf_counter_ns()
        _render(source, field, palette, size, fmt, z, request_x, y)
        return (time.perf_counter_ns() - started) / 1_000_000.0

    task_count = max(parallel, 1)
    with ThreadPoolExecutor(max_workers=task_count) as executor:
        cold_parallel = list(executor.map(parallel_render, range(task_count)))

    def parallel_cached(_index: int) -> float:
        started = time.perf_counter_ns()
        value = cache.get(key)
        if value is None:
            raise RuntimeError("warm benchmark cache unexpectedly missed")
        return (time.perf_counter_ns() - started) / 1_000_000.0

    warm_task_count = max(task_count * max(iterations, 1), task_count)
    with ThreadPoolExecutor(max_workers=task_count) as executor:
        warm_parallel = list(executor.map(parallel_cached, range(warm_task_count)))

    return {
        "field": field.value,
        "palette": palette.id,
        "size": size,
        "format": fmt,
        "z": z,
        "encoded_bytes": len(cold_bytes),
        "cold_plan_render_ms": round(cold_plan_ms, 3),
        "warm_plan_render_ms": round(warm_plan_ms, 3),
        "cold_tile_cache_ms": round(cold_tile_cache_ms, 3),
        "warm_tile_cache_p50_ms": round(_percentile(warm_cache_times, 0.50), 4),
        "warm_tile_cache_p95_ms": round(_percentile(warm_cache_times, 0.95), 4),
        "parallel_cold_p50_ms": round(_percentile(cold_parallel, 0.50), 3),
        "parallel_cold_p95_ms": round(_percentile(cold_parallel, 0.95), 3),
        "parallel_warm_p50_ms": round(_percentile(warm_parallel, 0.50), 4),
        "parallel_warm_p95_ms": round(_percentile(warm_parallel, 0.95), 4),
        "cold_peak_tracemalloc_mb": round(cold_peak_mb, 3),
        "warm_peak_tracemalloc_mb": round(warm_peak_mb, 3),
    }


def run_benchmark(iterations: int, parallel: int, native_render: str = "auto") -> dict:
    settings.native_render = native_render
    grid, source = _build_source()
    cases = []
    started = time.time()
    try:
        for field, palette_id in FIELD_CASES:
            palette = WEATHER_PALETTES[palette_id]
            for size in SIZES:
                for fmt in FORMATS:
                    for z in ZOOMS:
                        cases.append(
                            _benchmark_case(
                                grid,
                                source,
                                field,
                                palette,
                                size,
                                fmt,
                                z,
                                iterations,
                                parallel,
                            )
                        )
    finally:
        import asyncio

        asyncio.run(grid.close())
        clear_sampling_plan_cache()
    return {
        "schema_version": 1,
        "iterations": iterations,
        "parallel": parallel,
        "native_render": native_render,
        "active_implementation": active_implementation(),
        "native_available": native_available(),
        "case_count": len(cases),
        "elapsed_seconds": round(time.time() - started, 3),
        "cases": cases,
    }


# --- numeric data tiles -------------------------------------------------------


def _set_geometry(geometry: tuple) -> None:
    (
        ifs_module.PIXEL_SIZE,
        ifs_module.GRID_WIDTH,
        ifs_module.GRID_HEIGHT,
        ifs_module.GRID_SHAPE,
    ) = geometry


def _build_real_source(fields_dir: Path) -> tuple[ECMWFGrid, NWPChain, int]:
    """Load real encoded IFS arrays ``<timestamp>_<field>.npy`` (0.1 degree)."""

    _set_geometry(_PRODUCTION_GEOMETRY)
    needed = (
        WeatherField.TEMPERATURE_2M,
        WeatherField.DEWPOINT_2M,
        WeatherField.PRESSURE_MSL,
        WeatherField.WIND_U_10M,
        WeatherField.WIND_V_10M,
    )
    timestamps = sorted(
        {int(path.name.split("_", 1)[0]) for path in fields_dir.glob("*.npy")}
    )
    grid = ECMWFGrid()
    for timestamp in timestamps:
        paths = {field: fields_dir / f"{timestamp}_{field.value}.npy" for field in needed}
        if all(path.exists() for path in paths.values()):
            fields = {field: np.load(path) for field, path in paths.items()}
            grid._timesteps[timestamp] = WeatherFrame(timestamp, fields)
    if not grid._timesteps:
        raise SystemExit(f"no complete IFS timestep in {fields_dir}")
    meta = fields_dir / "meta.json"
    reference = (
        json.loads(meta.read_text())["reference_time"]
        if meta.exists()
        else "2026-01-01T00:00:00Z"
    )
    grid._reference_time = reference
    grid._content_version = 1
    return grid, NWPChain([grid]), min(grid._timesteps)


def _anchor_tiles(z: int, lat: float, lon: float, span: int = 3) -> list[tuple[int, int]]:
    n = 2**z
    cx = int((lon + 180.0) / 360.0 * n) % n
    lat_radians = np.deg2rad(lat)
    cy = int((1.0 - np.arcsinh(np.tan(lat_radians)) / np.pi) / 2.0 * n)
    half = span // 2
    return sorted(
        {
            ((cx + dx) % n, min(max(cy + dy, 0), n - 1))
            for dx in range(-half, half + 1)
            for dy in range(-half, half + 1)
        }
    )


def _png_level9(rgba: np.ndarray) -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgba), "RGBA").save(
        buffer, format="PNG", compress_level=9
    )
    return buffer.getvalue()


def _decode(data_id: str, rgba: np.ndarray) -> np.ndarray:
    if data_id == WIND_UV_ID:
        u, v = WIND_UV_CODEC.decode(rgba)
        return np.hypot(u, v)
    return SCALAR_DATA_CODECS[data_id].decode(rgba)


def _data_tile_case(
    grid: ECMWFGrid,
    source: NWPChain,
    frames: dict,
    data_id: str,
    timestamp: int,
    z: int,
    anchor: tuple[str, float, float],
    iterations: int,
) -> dict:
    name, lat, lon = anchor
    tiles = _anchor_tiles(z, lat, lon)
    sample = lambda x, y: sample_weather_data_tile(grid, frames, data_id, timestamp, z, x, y)

    clear_sampling_plan_cache()
    cold_ms = []
    for x, y in tiles:
        rgba, elapsed = _timed(lambda: sample(x, y))
        _body, encode_ms = _timed(lambda: encode_data_png(rgba))
        cold_ms.append(elapsed + encode_ms)
    sample_ms, encode_ms, level6, level9, level9_ms = [], [], [], [], []
    for _ in range(max(iterations, 1)):
        for x, y in tiles:
            rgba, elapsed = _timed(lambda: sample(x, y))
            sample_ms.append(elapsed)
            body, elapsed = _timed(lambda: encode_data_png(rgba))
            encode_ms.append(elapsed)
    for x, y in tiles:
        rgba = sample(x, y)
        level6.append(len(encode_data_png(rgba)))
        body9, elapsed = _timed(lambda: _png_level9(rgba))
        level9.append(len(body9))
        level9_ms.append(elapsed)

    palette_bytes: list[int] = []
    palette_id = DATA_PALETTES.get(data_id)
    if palette_id is not None:
        field = SCALAR_DATA_CODECS[data_id].field
        for x, y in tiles:
            palette_bytes.append(
                len(
                    render_scalar_weather_tile(
                        source=source,
                        field=field,
                        palette=WEATHER_PALETTES[palette_id],
                        timestamp=timestamp,
                        z=z,
                        x=x,
                        y=y,
                        tile_size=256,
                        fmt="png",
                    )
                )
            )
    warm_total = [a + b for a, b in zip(sample_ms, encode_ms)]
    return {
        "kind": "tile",
        "field": data_id,
        "anchor": name,
        "z": z,
        "tiles": len(tiles),
        "mean_bytes": round(statistics.fmean(level6)),
        "mean_bytes_level9": round(statistics.fmean(level9)),
        "mean_palette_png_bytes": (
            round(statistics.fmean(palette_bytes)) if palette_bytes else None
        ),
        "cold_render_p50_ms": round(_percentile(cold_ms, 0.50), 3),
        "warm_render_p50_ms": round(_percentile(warm_total, 0.50), 3),
        "warm_render_p95_ms": round(_percentile(warm_total, 0.95), 3),
        "warm_sample_p50_ms": round(_percentile(sample_ms, 0.50), 3),
        "warm_png_p50_ms": round(_percentile(encode_ms, 0.50), 3),
        "png_level9_p50_ms": round(_percentile(level9_ms, 0.50), 3),
    }


def _data_global_case(
    grid: ECMWFGrid,
    frames: dict,
    data_id: str,
    timestamp: int,
    iterations: int,
) -> dict:
    body, cold_ms, peak_mb = _measure_peak(
        lambda: render_weather_data_global(grid, frames, data_id, timestamp)
    )
    warm = []
    for _ in range(max(iterations // 2, 1)):
        _value, elapsed = _timed(
            lambda: render_weather_data_global(grid, frames, data_id, timestamp)
        )
        warm.append(elapsed)
    rgba = sample_weather_data_global(grid, frames, data_id, timestamp)
    return {
        "kind": "global",
        "field": data_id,
        "bytes": len(body),
        "bytes_level9": len(_png_level9(rgba)),
        "cold_render_ms": round(cold_ms, 1),
        "warm_render_p50_ms": round(_percentile(warm, 0.50), 1),
        "peak_tracemalloc_mb": round(peak_mb, 1),
    }


def _bilinear_upsample(parent: np.ndarray, offset_x: int, offset_y: int, factor: int) -> np.ndarray:
    """What a GPU does when it magnifies a parent tile block (texel centres)."""

    size = parent.shape[0]
    block = size // factor
    centres = (np.arange(size, dtype=np.float64) + 0.5) / factor - 0.5
    px = np.clip(offset_x * block + centres, 0, size - 1)
    py = np.clip(offset_y * block + centres, 0, size - 1)
    x0 = np.floor(px).astype(int)
    y0 = np.floor(py).astype(int)
    x1 = np.minimum(x0 + 1, size - 1)
    y1 = np.minimum(y0 + 1, size - 1)
    fx = (px - x0)[None, :]
    fy = (py - y0)[:, None]
    top = parent[np.ix_(y0, x0)] * (1 - fx) + parent[np.ix_(y0, x1)] * fx
    bottom = parent[np.ix_(y1, x0)] * (1 - fx) + parent[np.ix_(y1, x1)] * fx
    return top * (1 - fy) + bottom * fy


def _overzoom_case(
    grid: ECMWFGrid,
    frames: dict,
    data_id: str,
    timestamp: int,
    source_z: int,
    anchor: tuple[str, float, float],
    levels: int = 2,
) -> dict:
    """Error of client overzoom from ``source_z`` against exact deeper sampling."""

    name, lat, lon = anchor
    factor = 2**levels
    target_z = source_z + levels
    errors = []
    for parent_x, parent_y in _anchor_tiles(source_z, lat, lon):
        parent = _decode(
            data_id,
            sample_weather_data_tile(
                grid, frames, data_id, timestamp, source_z, parent_x, parent_y
            ),
        ).astype(np.float64)
        # Interior children only: their parent texels have neighbours inside
        # the same parent tile, as a client stitching tiles would have.
        for offset_y in range(1, factor - 1):
            for offset_x in range(1, factor - 1):
                exact = _decode(
                    data_id,
                    sample_weather_data_tile(
                        grid,
                        frames,
                        data_id,
                        timestamp,
                        target_z,
                        parent_x * factor + offset_x,
                        parent_y * factor + offset_y,
                    ),
                ).astype(np.float64)
                magnified = _bilinear_upsample(parent, offset_x, offset_y, factor)
                difference = np.abs(magnified - exact)
                errors.append(difference[np.isfinite(difference)])
    flat = np.concatenate(errors)
    return {
        "kind": "overzoom",
        "field": data_id,
        "anchor": name,
        "source_z": source_z,
        "target_z": target_z,
        "mean_abs_error": round(float(flat.mean()), 4),
        "p99_abs_error": round(float(np.percentile(flat, 99)), 4),
        "max_abs_error": round(float(flat.max()), 4),
    }


def _wind_range(frames: dict) -> dict:
    largest = 0.0
    clipped = 0
    total = 0
    for frame in frames.values():
        if not frame.has_field(WeatherField.WIND_U_10M):
            continue
        from librewxr.data.weather_fields import decode_field

        u = decode_field(WeatherField.WIND_U_10M, frame.field(WeatherField.WIND_U_10M))
        v = decode_field(WeatherField.WIND_V_10M, frame.field(WeatherField.WIND_V_10M))
        component = np.maximum(np.abs(u), np.abs(v))
        largest = max(largest, float(np.nanmax(component)))
        clipped += int(np.count_nonzero(component > WIND_UV_CODEC.limit))
        total += int(component.size)
    return {
        "max_abs_component_ms": round(largest, 2),
        "wind_uv_limit_ms": WIND_UV_CODEC.limit,
        "clipped_fraction": clipped / total if total else 0.0,
    }


def run_data_benchmark(
    iterations: int,
    native_render: str = "auto",
    fields_dir: Path | None = None,
) -> dict:
    settings.native_render = native_render
    if fields_dir is not None:
        grid, source, timestamp = _build_real_source(fields_dir)
    else:
        grid, source = _build_source()
        timestamp = T0
    frames = dict(grid._timesteps)
    cases: list[dict] = []
    started = time.time()
    try:
        for data_id in WEATHER_DATA_IDS:
            for anchor in DATA_ANCHORS:
                for z in DATA_ZOOMS:
                    cases.append(
                        _data_tile_case(
                            grid, source, frames, data_id, timestamp, z, anchor, iterations
                        )
                    )
                for source_z in OVERZOOM_SOURCES:
                    cases.append(
                        _overzoom_case(grid, frames, data_id, timestamp, source_z, anchor)
                    )
            cases.append(_data_global_case(grid, frames, data_id, timestamp, iterations))
    finally:
        import asyncio

        asyncio.run(grid.close())
        clear_sampling_plan_cache()
        _set_geometry(_PRODUCTION_GEOMETRY)
    return {
        "schema_version": 1,
        "mode": "data",
        "fixture": "ifs" if fields_dir is not None else "synthetic",
        "reference_time": grid._reference_time,
        "timestamp": timestamp,
        "iterations": iterations,
        "native_render": native_render,
        "active_implementation": active_implementation(),
        "native_available": native_available(),
        "wind": _wind_range(frames),
        "case_count": len(cases),
        "elapsed_seconds": round(time.time() - started, 3),
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument(
        "--native-render",
        choices=("auto", "on", "off"),
        default="auto",
    )
    parser.add_argument("--mode", choices=("palette", "data"), default="palette")
    parser.add_argument(
        "--fields-dir",
        type=Path,
        help="data mode: real encoded IFS arrays <timestamp>_<field>.npy",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "data":
        result = run_data_benchmark(args.iterations, args.native_render, args.fields_dir)
    else:
        result = run_benchmark(args.iterations, args.parallel, args.native_render)
    encoded = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
