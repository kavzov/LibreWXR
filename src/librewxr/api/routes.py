# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
import asyncio
import json
import logging
import math
import os
import pathlib
import re
import time
from collections.abc import Awaitable, Callable

import psutil
from PIL import Image

from fastapi import APIRouter, HTTPException, Path, Query, Request, Response
from fastapi.responses import JSONResponse

from datetime import datetime

from librewxr.api.models import (
    AlertProperties,
    AlertsResponse,
    ColorScheme,
    GeoJSONFeature,
    LightningFeature,
    LightningProperties,
    LightningResponse,
    RadarData,
    RadarAnimationData,
    RadarDataFrame,
    RadarDataMotion,
    RadarDataTiles,
    RadarDataValue,
    RadarMotionData,
    RadarPointNowcastResponse,
    RadarTimestamp,
    SatelliteData,
    WeatherFieldInfo,
    StormCellFeature,
    StormCellProperties,
    StormCellsData,
    StormCellsResponse,
    WeatherDataFieldEncoding,
    WeatherDataGlobalTexture,
    WeatherMapsResponse,
    WeatherMetadataResponse,
    WeatherPaletteInfo,
    WeatherPaletteStop,
    WeatherPointResponse,
)
from librewxr.api.conditional import compute_etag, conditional_response
from librewxr.colors.schemes import SCHEME_NAMES
from librewxr.colors.weather_palettes import (
    PUBLIC_WEATHER_FIELDS,
    WEATHER_PALETTES,
    palettes_for_field,
)
from librewxr.config import settings
from librewxr.data.alerts_store import ensure_valid_polygon
from librewxr.data.pagecache import coord_pagecache_prime_stats
from librewxr.data.point_nowcast import build_point_nowcast
from librewxr.data.lightning_store import LightningStore
from librewxr.data.nwp_source import NWPChain
from librewxr.data.store import FrameStore
from librewxr.data.weather_fields import WeatherField, field_spec
from librewxr.data.worker_pulse import (
    read_pipeline_pulse,
    read_pss_mb,
    read_worker_pulses,
    worker_identity,
)
from librewxr.mcp.discovery import build_ai_catalog
from librewxr.memory import detect_memory_limit_mb
from librewxr.tiles import window
from librewxr.tiles.cache import CachedRender, TileCache
from librewxr.tiles.coordinates import (
    coord_cache_bytes,
    coord_cache_stats,
    overlapping_regions,
    tile_bounds,
    window_origin,
)
from librewxr.tiles.renderer import (
    RADAR_BLUR_REVISION,
    _encode_image,
    _transparent_tile,
    compute_coverage_rgba,
    compute_tile_geometry,
    present_tile,
    render_coverage_tile,
    tile_coverage_snow,
    TileGeometry,
    transparent_fast_path_label,
)
from librewxr.tiles.coordinates import tile_pixel_latlons
from librewxr.sources.regional.europe.nwp.icon_eu.grid import precip_rate_to_dbz_encoded
from librewxr.tiles.motion_renderer import (
    MOTION_ENCODING,
    MOTION_RENDERER_VERSION,
    MOTION_VECTOR_OFFSET,
    MOTION_VECTOR_SCALE,
    render_motion_tile,
)
from librewxr.tiles.radar_data import (
    RADAR_DATA_CONTENT_REVISION,
    RADAR_DATA_DBZ_OFFSET,
    RADAR_DATA_DBZ_SCALE,
    RADAR_DATA_FLAGS,
    RADAR_DATA_FORMAT_VERSION,
    RADAR_DATA_MAX_ZOOM,
    RADAR_DATA_MIN_ZOOM,
    RADAR_DATA_SCHEMES,
    RADAR_DATA_TILE_SIZE,
    chain_model_token,
    model_token,
    nowcast_frame_token,
    parse_frame_token,
    past_frame_token,
    past_model_token,
    radar_palette_revision,
    radar_provenance,
    render_radar_data_tile,
    render_radar_palette,
)
from librewxr.tiles.radar_motion import (
    MOTION_CODEC,
    MOTION_TILE_SIZE,
    RegionMotion,
    render_radar_motion_tile,
)
from librewxr.tiles.request_tracker import RENDER_STAGE_NAMES, TileRequestTracker
from librewxr.tiles.render_queue import BoundedRenderQueue
from librewxr.tiles.satellite_renderer import (
    render_gmgsi_composite_tile,
    render_gmgsi_tile,
)
from librewxr.tiles.weather_data import (
    SCALAR_DATA_CODECS,
    WEATHER_DATA_FORMAT_VERSION,
    WEATHER_DATA_GLOBAL_HEIGHT,
    WEATHER_DATA_GLOBAL_MAX_ZOOM,
    WEATHER_DATA_GLOBAL_PIXEL_SIZE,
    WEATHER_DATA_GLOBAL_WIDTH,
    WEATHER_DATA_MAX_ZOOM,
    WEATHER_DATA_MIN_ZOOM,
    WEATHER_DATA_TILE_SIZE,
    WIND_UV_CODEC,
    WIND_UV_ID,
    available_data_ids,
    native_fields_for,
    parse_weather_data_run_id,
    render_weather_data_global,
    render_weather_data_tile,
    weather_data_run_id,
)
from librewxr.tiles.weather_renderer import (
    WEATHER_RENDERER_VERSION,
    render_scalar_weather_tile,
    sample_scalar_weather_point,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# These get set by main.py during startup
frame_store: FrameStore | None = None
tile_cache: TileCache | None = None
# All NWP grids live in a single dict keyed by slug
# (``hrrr_grid``, ``arome_antilles_grid``, ``ecmwf_grid``, etc.) —
# generated from ``NWPContribution.name`` via ``nwp_grid_slug``.  The
# ``/health`` endpoint iterates this dict so adding a new NWP source
# requires no edits here.  ``ecmwf_grid`` is also bound as an attribute
# below for the radar tile arrow path that still treats IFS specially.
nwp_grids: dict[str, object] = {}
ecmwf_grid = None  # ECMWFGrid | None — special-cased by /v2/radar arrows
nwp_chain = None  # NWPChain | None
precip_mask = None  # PrecipMaskStore | None — set by main.py (multi mode only)
# GMGSI satellite sources keyed by slug (gmgsi_lw_grid, gmgsi_vis_grid).
# Routes index by slug so the /health endpoint and tile dispatcher
# auto-pick up new channels without per-source plumbing.
satellite_grids: dict[str, object] = {}
nowcast_store = None  # NowcastStore | None
storm_cell_store = None  # StormCellStore | None
# GOES GLM flash points — set by main.py during startup.  Unlike the
# other stores this has no state.json section: render workers read the
# pipeline's on-disk artifact directly (see data/lightning_store.py).
lightning_store: LightningStore | None = None
lightning_enabled: bool = False
radar_cache = None  # RadarFrameCache | None
radar_fetcher = None  # RadarFetcher | None
tile_request_tracker: TileRequestTracker | None = None
start_time: float = 0.0
enabled_regions: list[str] | None = None
# Memory monitor — set by main.py in both lifespans.  Provides the cgroup
# anon/file/shmem split for the /health ``cluster`` section.
memory_monitor = None  # MemoryMonitor | None

# Tile present pool - set by main.py.  Multi-mode render workers get a
# dedicated executor for the cheap ``present_tile`` tail (colorize/encode)
# so those jobs never queue behind long geometry computes on the shared
# default executor under a cold-tile burst.  Single mode leaves this None
# and the tile endpoints fall back to ``asyncio.to_thread`` (the loop
# default executor), byte-identical to the pre-split behaviour.
present_executor = None  # ThreadPoolExecutor | None

# Shared-store I/O pool - set by main.py in multi mode only.  Dedicated
# executor for shared-tile-store reads/publishes so they never queue
# behind geometry computes on the default executor.  Single mode leaves
# this None and the shared-store call sites fall back to
# ``asyncio.to_thread`` (the loop default executor).
io_executor = None  # ThreadPoolExecutor | None

# Multi-mode admission control in front of the compute executor.  The
# executor itself has an unbounded work queue; this object limits submitted
# jobs while excess request coroutines wait cheaply on the event loop.
render_queue: BoundedRenderQueue | None = None

# Shared on-disk encoded-tile store - set by main.py in multi mode only.
# A ``radar_tile`` hit skips frame fetch + geometry compute + present
# entirely; plain present misses publish their fresh encode for the other
# workers.
shared_tile_store = None  # SharedTileStore | None

# Holds fire-and-forget shared-store publish tasks so they can't be GC'd
# mid-flight; each task discards itself on completion.
_pending_shared_publishes: set = set()

# Memoized encoded bytes + ETag for fully transparent (ocean/clear-sky)
# tiles: (tile_size, ext) -> (tile_bytes, etag).  These are the dominant
# global request class; their bytes are process constants per
# (tile_size, ext).  settings.webp_quality is process-static so it is
# deliberately not part of the key (a quality change requires a restart
# anyway).
_TRANSPARENT_RENDER_MEMO: dict[tuple[int, str], tuple[bytes, str]] = {}

# Latest-timestamp TTL cache for the radar tile hot path:
# (monotonic time, timestamp list).  ``radar_tile`` only needs the latest
# frame to pick the Cache-Control ``max_age`` bucket (300 s vs 7200 s), so
# re-querying the store lock on every request is wasted contention; 5 s of
# staleness is immaterial next to those buckets.
_latest_ts_cache: tuple[float, list[int]] | None = None
_LATEST_TS_TTL = 5.0

# Radar frame cadence used to slice GOES GLM strikes into per-frame slots
# (internal, not config): a requested frame T draws the half-open window
# (T - _LIGHTNING_SLOT_S, T] of flash points.
_LIGHTNING_SLOT_S = 600

# WMO alerts — set by main.py during startup
alerts_store = None  # AlertsStore | None
alerts_fetcher = None  # WMOAlertsFetcher | None
alerts_enabled: bool = False

# MCP server — set by main.py during startup (only when settings.mcp_enabled
# is True AND the [mcp] extra successfully imported + mounted).  ``mcp_mounted``
# distinguishes "config asked for MCP but the build/import failed" (False)
# from "MCP endpoint is live and answering" (True).
mcp_mounted: bool = False
mcp_path: str = "/mcp"
mcp_tools: list[str] = []

# Per-process cold-render singleflight. Render workers do not share an event
# loop or byte cache, so each worker owns its own in-flight task map.
_weather_tile_flights: dict[tuple, asyncio.Task[CachedRender]] = {}
_geometry_flights: dict[tuple, asyncio.Task] = {}


async def _singleflight(
    flights: dict[tuple, asyncio.Task],
    key: tuple,
    factory: Callable[[], Awaitable],
) -> tuple[object, bool]:
    """Return one shared task result and whether this caller created it."""

    task = flights.get(key)
    leader = task is None
    if task is None:
        task = asyncio.create_task(factory())
        flights[key] = task

        def _remove(done: asyncio.Task) -> None:
            if flights.get(key) is done:
                flights.pop(key, None)

        task.add_done_callback(_remove)
    # A cancelled client must not cancel the shared render needed by peers.
    return await asyncio.shield(task), leader


async def _weather_tile_singleflight(
    key: tuple,
    factory: Callable[[], Awaitable[CachedRender]],
) -> CachedRender:
    """Share one cold weather render among concurrent identical requests."""

    result, _leader = await _singleflight(_weather_tile_flights, key, factory)
    return result


def _nwp_grid_health_blocks() -> dict[str, dict]:
    """Build per-grid ``/health`` blocks for every entry in ``nwp_grids``.

    IFS reports a different shape (``reference_time`` + ``timesteps``)
    than the chain-source grids (``latest_run`` + ``frames``).  Detect
    by attribute presence rather than slug — keeps the shape stable if
    a future provider adopts either pattern.
    """
    blocks: dict[str, dict] = {}
    for slug, grid in nwp_grids.items():
        if grid is None:
            blocks[slug] = {"enabled": False, "loaded": False}
            continue
        if hasattr(grid, "reference_time") and hasattr(grid, "timestep_count"):
            block = {
                "loaded": getattr(grid, "data", None) is not None,
                "reference_time": grid.reference_time,
                "timesteps": grid.timestep_count,
            }
            health_status = getattr(grid, "health_status", None)
            if health_status is not None:
                block.update(health_status())
            blocks[slug] = block
        else:
            blocks[slug] = {
                "enabled": True,
                "loaded": grid.has_data(),
                "latest_run": grid.latest_run_iso,
                "frames": grid.frame_count,
            }
    return blocks


def _avg_ms(total_ns: int, count: int) -> float:
    """Mean latency in milliseconds from ns totals; 0.0 when empty."""
    if count == 0:
        return 0.0
    return round(total_ns / count / 1e6, 2)


def collect_worker_pulse() -> dict:
    """Compact per-process payload for the cluster worker-pulse files.

    Every field is derived from the module-level singletons with None
    guards — render workers leave several unset (``radar_cache``,
    ``radar_fetcher``, ``alerts_fetcher``).  The payload is deliberately
    small (< 2 KB) so a /health scan of 16 tiny JSON files stays cheap.
    """
    payload = {
        "worker_id": worker_identity(),
        "role": "render",
        "pss_mb": read_pss_mb(),
        "pid": os.getpid(),
        "written_at": int(time.time()),
        "rss_bytes": psutil.Process().memory_info().rss,
    }

    if tile_cache is not None:
        payload["tile_cache"] = {
            "entries": tile_cache.size,
            "total_bytes": tile_cache.total_bytes,
            "max_bytes": tile_cache.max_bytes,
        }

    coord: dict = {"caches": {}}
    try:
        coord_stats = coord_cache_stats()
    except Exception:
        coord_stats = None
    if coord_stats is not None:
        for name, info in coord_stats.get("caches", {}).items():
            coord["caches"][name] = {
                "entries": info["entries"],
                "heap_held": info.get("heap_held", 0),
                "hits": info["hits"],
                "misses": info["misses"],
            }
        coord["store"] = None
        store_stats = coord_stats.get("store")
        if store_stats is not None:
            coord["store"] = {
                "hits": store_stats["hits"],
                "misses": store_stats["misses"],
                "publishes": store_stats["publishes"],
                "async_pending": store_stats.get("async_pending", 0),
                "async_skipped": store_stats.get("async_skipped", 0),
            }
    payload["coord"] = coord

    requests = {"enabled": False}
    if tile_request_tracker is not None:
        try:
            tracker_stats = tile_request_tracker.stats()
        except Exception:
            tracker_stats = None
        if tracker_stats is not None:
            requests = {
                "enabled": True,
                "total_requests": tracker_stats["total_requests"],
                "hot_tiles": tracker_stats["hot_tiles"],
                "fast_path_total": tracker_stats["fast_path"]["total"],
                "cache_hits": tracker_stats["cache"]["hits"],
                "cache_misses": tracker_stats["cache"]["misses"],
            }
    payload["requests"] = requests

    if render_queue is not None:
        payload["render_queue"] = render_queue.snapshot()

    # Tile-latency accumulators, additive across workers: ns totals and
    # stage counts.  Old pulses that predate these fields are tolerated
    # by the aggregator via .get(..., 0).
    if tile_request_tracker is not None:
        try:
            lat = tile_request_tracker.latency_snapshot()
        except Exception:
            lat = None
        if lat is not None:
            payload["tile_latency"] = {
                "request_ns_total": lat["request_ns_total"],
                "request_count": lat["request_count"],
                "compute_ns_total": lat["compute_ns_total"],
                "compute_count": lat["compute_count"],
                "present_ns_total": lat["present_ns_total"],
                "present_count": lat["present_count"],
                "stages": lat["stages"],
            }

    return payload


def _cluster_health_section() -> dict:
    """Aggregate the live worker pulses into the /health ``cluster`` block.

    Reads the pid-unique pulse files the worker pulse loops write under
    ``<cache_dir>/workers/`` (mtime-filtered, no locks — see
    ``librewxr.data.worker_pulse``), then unions in THIS process's live
    payload by container + pid so a worker reports even before its first pulse write
    lands on disk.  Per-process counters (RSS, tile-cache bytes, tracker
    counts, coord-cache hits) are summed across workers; the coord store
    ``entries``/``bytes`` describe the single global on-disk store and
    come from this worker's live stats instead.

    Every read here is a tiny file scan; the caller wraps this in
    try/except so a scan failure degrades the section to None rather
    than breaking /health.
    """
    cache_dir = (
        pathlib.Path(settings.cache_dir) if settings.cache_dir else None
    )
    pulses = read_worker_pulses(cache_dir) if cache_dir is not None else []
    by_worker: dict[str, dict] = {}
    for pulse in pulses:
        if not isinstance(pulse, dict) or not isinstance(pulse.get("pid"), int):
            continue
        identity = pulse.get("worker_id")
        key = identity if isinstance(identity, str) else f"legacy-pid-{pulse['pid']}"
        by_worker[key] = pulse
    # The live payload is strictly fresher than any on-disk file this
    # process left behind, so it wins the worker-id-keyed union.
    live_pulse = collect_worker_pulse()
    by_worker[live_pulse["worker_id"]] = live_pulse
    pulses = list(by_worker.values())

    rss_values = [
        pulse["rss_bytes"] for pulse in pulses if pulse.get("rss_bytes")
    ]
    workers_rss_mb = {
        "sum": round(sum(rss_values) / (1024 * 1024), 1),
        "min": round(min(rss_values) / (1024 * 1024), 1),
        "max": round(max(rss_values) / (1024 * 1024), 1),
    }
    memory_block = {
        # cgroup split is only meaningful inside a container; None there.
        "container": (
            memory_monitor.cgroup_memory_mb if memory_monitor is not None else None
        ),
        "workers_rss_mb": workers_rss_mb,
    }

    tile_entries = sum(
        pulse["tile_cache"]["entries"] for pulse in pulses if pulse.get("tile_cache")
    )
    tile_bytes = sum(
        pulse["tile_cache"]["total_bytes"] for pulse in pulses if pulse.get("tile_cache")
    )
    tile_cache_block = {
        "entries": tile_entries,
        "used_mb": round(tile_bytes / (1024 * 1024), 1),
    }

    # Per-cache counters sum across workers; hit_ratio is recomputed from
    # the SUMS (a per-worker ratio averaged arithmetically would weight
    # idle workers as strongly as busy ones).
    cache_sums: dict[str, dict] = {}
    for pulse in pulses:
        for name, info in pulse.get("coord", {}).get("caches", {}).items():
            agg = cache_sums.setdefault(
                name, {"entries": 0, "heap_held": 0, "hits": 0, "misses": 0},
            )
            agg["entries"] += info["entries"]
            # Pulses from older workers carry no heap_held.
            agg["heap_held"] += info.get("heap_held", 0)
            agg["hits"] += info["hits"]
            agg["misses"] += info["misses"]
    for name, agg in cache_sums.items():
        total = agg["hits"] + agg["misses"]
        agg["hit_ratio"] = round(agg["hits"] / total, 3) if total else None
    coord_block = {"caches": cache_sums, "store": None}

    # Shared store: hits/misses/publishes are per-process counters and sum
    # across workers, but entries/bytes are a scan of the ONE global on-disk
    # store — every worker sees the same values, so summing would over-count.
    # They come from this worker's live stats instead.
    store_sums = {
        "hits": 0,
        "misses": 0,
        "publishes": 0,
        "async_pending": 0,
        "async_skipped": 0,
    }
    for pulse in pulses:
        store_stats = pulse.get("coord", {}).get("store")
        if store_stats:
            for key in store_sums:
                store_sums[key] += store_stats.get(key, 0)
    try:
        live_store = coord_cache_stats().get("store")
    except Exception:
        live_store = None
    if live_store is not None:
        coord_block["store"] = {
            **store_sums,
            "entries": live_store["entries"],
            "bytes": live_store["bytes"],
            "budget_bytes": live_store.get("budget_bytes", 0),
            "over_budget": live_store.get("over_budget", False),
        }

    # Tracked tile counts: hot_tiles is summed and can double-count a tile
    # that several workers all served — it's a cross-worker activity proxy,
    # not a distinct-tile count.  hit_rate is recomputed from the summed
    # hits/misses (mirroring the per-worker format: 0.0 when idle).
    requests_block = {
        "total_requests": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "fast_path_total": 0,
        "hot_tiles": 0,
    }
    for pulse in pulses:
        req = pulse.get("requests") or {}
        if not req.get("enabled"):
            continue
        for key in requests_block:
            requests_block[key] += req.get(key, 0)
    hits = requests_block["cache_hits"]
    misses = requests_block["cache_misses"]
    requests_block["hit_rate"] = (
        hits / (hits + misses) if (hits + misses) > 0 else 0.0
    )

    # Tile-latency sums: additive ns totals/counts across workers; the
    # cluster-wide averages are recomputed from the SUMS (mirroring the
    # hit_rate recomputation above — an arithmetic mean of per-worker
    # averages would weight idle workers as strongly as busy ones).
    # Pulses written before this field existed are tolerated via
    # .get(..., 0).
    lat_sums = {
        "request_ns_total": 0,
        "request_count": 0,
        "compute_ns_total": 0,
        "compute_count": 0,
        "present_ns_total": 0,
        "present_count": 0,
    }
    stage_sums = {
        name: {"ns_total": 0, "count": 0}
        for name in RENDER_STAGE_NAMES
    }
    for pulse in pulses:
        lat = pulse.get("tile_latency") or {}
        for key in lat_sums:
            lat_sums[key] += lat.get(key, 0)
        for name, stage_sum in stage_sums.items():
            stage = (lat.get("stages") or {}).get(name) or {}
            stage_sum["ns_total"] += stage.get("ns_total", 0)
            stage_sum["count"] += stage.get("count", 0)
    tile_latency_block = {
        "avg_request_ms": _avg_ms(
            lat_sums["request_ns_total"], lat_sums["request_count"],
        ),
        "avg_compute_ms": _avg_ms(
            lat_sums["compute_ns_total"], lat_sums["compute_count"],
        ),
        "avg_present_ms": _avg_ms(
            lat_sums["present_ns_total"], lat_sums["present_count"],
        ),
        "stages": {
            name: {
                "avg_ms": _avg_ms(stage["ns_total"], stage["count"]),
                "count": stage["count"],
            }
            for name, stage in stage_sums.items()
        },
    }

    queue_keys = (
        "worker_slots", "queue_slots", "capacity", "inflight",
        "executor_queued", "waiting", "peak_waiting", "admitted_total",
    )
    render_queue_block = {key: 0 for key in queue_keys}
    for pulse in pulses:
        queue = pulse.get("render_queue") or {}
        for key in queue_keys:
            render_queue_block[key] += queue.get(key, 0)

    # Per-worker list (render workers only, the live serving worker
    # included), sorted by pid for stable output.  age_s comes from the
    # pulse file's mtime at scan time; the live payload (plain dict) is
    # age 0.  Older pulses without role/pss_mb default to render/null.
    workers_block: list[dict] = []
    for pulse in pulses:
        role = pulse.get("role") or "render"
        if role != "render":
            continue
        tile = pulse.get("tile_cache") or {}
        pss = pulse.get("pss_mb")
        pss_mb = (
            round(float(pss), 1)
            if isinstance(pss, (int, float)) and not isinstance(pss, bool)
            else None
        )
        rss_bytes = pulse.get("rss_bytes") or 0
        workers_block.append({
            "worker_id": pulse.get("worker_id") or f"legacy-pid-{pulse['pid']}",
            "pid": pulse["pid"],
            "role": "render",
            "rss_mb": round(rss_bytes / (1024 * 1024), 1),
            "pss_mb": pss_mb,
            "tile_cache_mb": round(
                tile.get("total_bytes", 0) / (1024 * 1024), 1
            ),
            "age_s": round(float(getattr(pulse, "age_s", 0.0)), 1),
        })
    workers_block.sort(key=lambda entry: (entry["pid"], entry["worker_id"]))
    pss_values = [
        entry["pss_mb"] for entry in workers_block if entry["pss_mb"] is not None
    ]
    workers_pss_block = (
        {
            "sum": round(sum(pss_values), 1),
            "min": round(min(pss_values), 1),
            "max": round(max(pss_values), 1),
        }
        if pss_values
        else None
    )

    # Pipeline pulse: one file written by data_pipeline.py on the same
    # cadence.  Absent (network-split render host: the pipeline runs
    # remotely) or stale -> reporting false.
    pipeline_block: dict = {"reporting": False}
    if cache_dir is not None:
        try:
            record = read_pipeline_pulse(cache_dir)
        except Exception:
            record = None
        if record is not None:
            pipeline_pulse, pipeline_age = record
            pipeline_pss = pipeline_pulse.get("pss_mb")
            pipeline_rss = pipeline_pulse.get("rss_mb")
            pipeline_pid = pipeline_pulse.get("pid")
            pipeline_block = {
                "reporting": True,
                "pid": (
                    pipeline_pid
                    if isinstance(pipeline_pid, int)
                    and not isinstance(pipeline_pid, bool)
                    else 0
                ),
                "rss_mb": (
                    round(float(pipeline_rss), 1)
                    if isinstance(pipeline_rss, (int, float))
                    and not isinstance(pipeline_rss, bool)
                    else 0.0
                ),
                "pss_mb": (
                    round(float(pipeline_pss), 1)
                    if isinstance(pipeline_pss, (int, float))
                    and not isinstance(pipeline_pss, bool)
                    else None
                ),
                "age_s": round(pipeline_age, 1),
            }

    return {
        "workers_reporting": len(pulses),
        "memory": memory_block,
        "tile_cache": tile_cache_block,
        "coord": coord_block,
        "requests": requests_block,
        "tile_latency": tile_latency_block,
        "render_queue": render_queue_block,
        "workers": workers_block,
        "workers_pss_mb": workers_pss_block,
        "pipeline": pipeline_block,
    }


@router.get("/.well-known/ai-catalog.json")
async def ai_catalog() -> Response:
    """AI Catalog (proposal) entry pointing at the MCP server card.

    Self-description directory entry that resolves to the SEP-2127
    (draft) server card at ``<mcp_path>/server-card``.  Draft proposal,
    not a ratified standard.  404s when MCP is disabled by config or the
    HTTP transport failed to mount (``mcp_mounted`` False).  CORS is
    handled by the parent app's CORSMiddleware.
    """
    if not settings.mcp_enabled or not mcp_mounted:
        raise HTTPException(status_code=404, detail="MCP not available")
    return Response(
        content=json.dumps(build_ai_catalog()),
        media_type="application/ai-catalog+json",
        headers={"Cache-Control": "public, max-age=3600"},
    )


# Present-tile cache key length: (timestamp, z, x, y, tile_size, smooth,
# snow, color, ext, webp_quality, display_min_dbz) -- see ``radar_tile``.
_PRESENT_KEY_LEN = 11
_LEGACY_BLUR_GEOMETRY = "legacy-blur"


def _tile_cache_kind(key: tuple) -> str | None:
    """Classify a tile-cache key for the /health breakdown.

    Shapes: satellite keys start with ``"sat"``; window present keys carry
    ``"win"`` as their second element; geometry keys are 7 elements, with
    an optional trailing legacy-blur marker for windows and motion;
    present keys are ``_PRESENT_KEY_LEN``; overlay keys extend a present
    key with style/version fields (arrows, cells, lightning).  Anything
    else (e.g. ``"cov"`` coverage entries) is left unclassified.
    """
    if not key:
        return None
    if key[0] == "sat":
        return "sat"
    if not isinstance(key[0], int):
        return None
    if len(key) > 1 and key[1] == "win":
        return "window"
    if len(key) == 7 or (len(key) == 8 and key[-1] == _LEGACY_BLUR_GEOMETRY):
        return "geometry"
    if len(key) == _PRESENT_KEY_LEN:
        return "present"
    if len(key) > _PRESENT_KEY_LEN:
        return "overlay"
    return None


@router.get("/health")
async def health():
    """Health and status endpoint."""
    now = int(time.time())
    uptime = now - int(start_time)
    mem_limit_mb = detect_memory_limit_mb(settings.memory_limit_mb)
    rss_bytes = psutil.Process().memory_info().rss
    rss_mb = rss_bytes / (1024 * 1024)
    ram_usage = round(rss_mb / mem_limit_mb * 100, 1)
    frame_count = await frame_store.frame_count()
    retained_frame_count = await frame_store.retained_frame_count()
    timestamps = await frame_store.get_timestamps()
    latest_ts = max(timestamps) if timestamps else None
    oldest_ts = min(timestamps) if timestamps else None

    # Per-region frame counts catch silent regional failures: if OPERA
    # falls behind while USCOMP keeps fetching, the totals diverge here.
    region_keys = await frame_store.get_region_keys()
    per_region_counts: dict[str, int] = {}
    for names in region_keys.values():
        for name in names:
            per_region_counts[name] = per_region_counts.get(name, 0) + 1
    for name in (enabled_regions or []):
        per_region_counts.setdefault(name, 0)

    # Per-component memory breakdown.  Every NWP grid is iterated from
    # ``nwp_grids``; the per-slug byte counts are folded into both
    # ``tracked_bytes`` and the ``breakdown`` dict below so adding a new
    # NWP source requires no edits here.
    radar_bytes = frame_store.data_bytes
    tile_cache_bytes = tile_cache.total_bytes
    nwp_bytes_by_slug: dict[str, int] = {
        slug: (grid.data_bytes if grid is not None else 0)
        for slug, grid in nwp_grids.items()
    }
    nowcast_bytes = nowcast_store.data_bytes if nowcast_store else 0
    satellite_bytes = sum(
        grid.data_bytes
        for grid in satellite_grids.values()
        if grid is not None
    )
    coord_stats = coord_cache_stats()
    store_stats = coord_stats.get("store")
    if store_stats is not None:
        # Store-backed: entries are shared read-only memmap pages, not private
        # heap - report the on-disk footprint separately, contribute 0 to RSS
        # reconciliation.
        coord_bytes = 0
    else:
        coord_bytes = coord_cache_bytes()
    tracked_bytes = (
        radar_bytes + tile_cache_bytes + sum(nwp_bytes_by_slug.values())
        + nowcast_bytes + satellite_bytes + coord_bytes
    )
    other_bytes = max(0, rss_bytes - tracked_bytes)

    breakdown = {
        "radar_frames_mb": round(radar_bytes / (1024 * 1024), 1),
        "tile_cache_mb": round(tile_cache_bytes / (1024 * 1024), 1),
    }
    for slug, nbytes in nwp_bytes_by_slug.items():
        breakdown[f"{slug}_mb"] = round(nbytes / (1024 * 1024), 1)
    breakdown.update({
        "nowcast_mb": round(nowcast_bytes / (1024 * 1024), 1),
        "satellite_mb": round(satellite_bytes / (1024 * 1024), 1),
        "coord_caches_mb": round(coord_bytes / (1024 * 1024), 1),
        "coord_store_mb": (
            round(store_stats["bytes"] / (1024 * 1024), 1)
            if store_stats else 0.0
        ),
        "coord_store_entries": store_stats["entries"] if store_stats else 0,
        "other_mb": round(other_bytes / (1024 * 1024), 1),
    })

    # Split the tile cache into its five entry kinds (satellite, geometry,
    # present, overlay, window); ``_tile_cache_kind`` documents the key
    # shapes.  Each kind is reported with its own count and byte total.
    cache_kind_geometry = 0
    cache_kind_geometry_bytes = 0
    cache_kind_present = 0
    cache_kind_present_bytes = 0
    cache_kind_overlay = 0
    cache_kind_overlay_bytes = 0
    cache_kind_window = 0
    cache_kind_window_bytes = 0
    cache_kind_satellite = 0
    cache_kind_satellite_bytes = 0
    for key, size in tile_cache.entries():
        kind = _tile_cache_kind(key)
        if kind == "sat":
            cache_kind_satellite += 1
            cache_kind_satellite_bytes += size
        elif kind == "geometry":
            cache_kind_geometry += 1
            cache_kind_geometry_bytes += size
        elif kind == "present":
            cache_kind_present += 1
            cache_kind_present_bytes += size
        elif kind == "overlay":
            cache_kind_overlay += 1
            cache_kind_overlay_bytes += size
        elif kind == "window":
            cache_kind_window += 1
            cache_kind_window_bytes += size

    # Cluster-wide aggregation: lock-free scan of the tiny per-worker pulse
    # files under the shared cache dir, unioned with this worker's live
    # payload.  Degrades to None on any failure — never an exception.
    try:
        # PSS walks process page tables; keep it and pulse-file I/O off
        # the event loop, just like periodic pulse collection.
        cluster = await asyncio.to_thread(_cluster_health_section)
    except Exception:
        logger.exception("Failed to assemble cluster health section")
        cluster = None

    # Lightning is reader-owned: refresh from the artifact (never raises)
    # so workers report what they currently hold.  Disabled / unwired
    # degrades to the small shape below, matching the storm-cells block.
    if settings.lightning_enabled and lightning_store is not None:
        await lightning_store.maybe_reload()
        lightning_health = {
            "enabled": True,
            "points": lightning_store.total_count,
            "version": lightning_store.version,
            "last_updated": lightning_store.last_updated,
            "window_start_s": lightning_store.window_start_s,
            "window_end_s": lightning_store.window_end_s,
            "ceiling_trimmed_total": lightning_store.ceiling_trimmed_total,
            "satellites": lightning_store.meta.get("satellites", {}),
        }
    else:
        lightning_health = {"enabled": False}

    return {
        "status": "ok" if frame_count > 0 else "degraded",
        "uptime_seconds": uptime,
        "cluster": cluster,
        "memory": {
            "resident_mb": round(rss_mb, 1),
            "limit_mb": round(mem_limit_mb, 1),
            "usage_pct": ram_usage,
            "breakdown": breakdown,
        },
        "frames": {
            "count": frame_count,
            "max": settings.max_frames,
            "retained_count": retained_frame_count,
            "grace_max": settings.frame_grace_frames,
            "latest": latest_ts,
            "oldest": oldest_ts,
            "latest_age_seconds": now - latest_ts if latest_ts else None,
            "per_region": per_region_counts,
        },
        "tile_cache": {
            "entries": tile_cache.size,
            "used_mb": round(tile_cache.total_bytes / (1024 * 1024), 1),
            "max_mb": settings.tile_cache_mb,
            "geometry_entries": cache_kind_geometry,
            "geometry_bytes": cache_kind_geometry_bytes,
            "present_entries": cache_kind_present,
            "present_bytes": cache_kind_present_bytes,
            "overlay_entries": cache_kind_overlay,
            "overlay_bytes": cache_kind_overlay_bytes,
            "window_entries": cache_kind_window,
            "window_bytes": cache_kind_window_bytes,
            "satellite_entries": cache_kind_satellite,
            "satellite_bytes": cache_kind_satellite_bytes,
        },
        **_nwp_grid_health_blocks(),
        "nwp_chain": {
            "sources": [s.name for s in nwp_chain.sources] if nwp_chain else [],
        },
        "nowcast": {
            "enabled": settings.nowcast_enabled,
            "arrow_flow_enabled": settings.arrow_flow_enabled,
            "arrow_flow_target_dim": settings.arrow_flow_target_dim,
            "arrow_nwp_flow_resolution_deg": settings.arrow_nwp_flow_resolution_deg,
            "flows": len(await nowcast_store.get_flows() or {}) if nowcast_store else 0,
            "nwp_flow": await nowcast_store.get_nwp_flow() is not None if nowcast_store else False,
            "frames": await nowcast_store.get_timestamps() if nowcast_store else [],
            "count": len(await nowcast_store.get_timestamps()) if nowcast_store else 0,
            "animation_frames": (
                await nowcast_store.get_animation_timestamps()
                if nowcast_store else []
            ),
        },
        "satellite": {
            "enabled": settings.satellite_enabled,
            "channels": {
                slug: {
                    "loaded": grid is not None and bool(grid.timestamps),
                    "frames": len(grid.timestamps) if grid is not None else 0,
                    "latest": (
                        grid.timestamps[-1]
                        if grid is not None and grid.timestamps
                        else None
                    ),
                }
                for slug, grid in satellite_grids.items()
            },
        },
        "enabled_regions": enabled_regions or [],
        "sources": {
            "na_source": settings.na_source,
            "ca_source": settings.ca_source,
            # CACOMP MSC blending state: True/False once observed,
            # None if blending isn't configured for this region set.
            "cacomp_msc_blending": (
                radar_fetcher._cacomp_msc_available
                if radar_fetcher is not None
                and radar_fetcher._cacomp_msc_source is not None
                else None
            ),
        },
        "radar_cache": (
            {"enabled": True, **radar_cache.stats()}
            if radar_cache is not None
            else {"enabled": False}
        ),
        "coord_caches": coord_cache_stats(),
        "coord_pagecache_prime": (
            coord_pagecache_prime_stats(settings.cache_dir)
            if settings.cache_dir else None
        ),
        "render_queue": render_queue.snapshot() if render_queue is not None else None,
        "tile_requests": (
            {"enabled": True, **tile_request_tracker.stats()}
            if tile_request_tracker is not None
            else {"enabled": False}
        ),
        "alerts": {
            "enabled": alerts_enabled,
            "count": alerts_store.count if alerts_store is not None else 0,
            "last_updated": int(alerts_store.last_updated) if alerts_store is not None else 0,
            "ingest_ok": alerts_store.fetch_success if alerts_store is not None else False,
        } if alerts_enabled else {"enabled": False},
        "mcp": {
            "enabled": settings.mcp_enabled,
            "mounted": mcp_mounted,
            "path": mcp_path,
            "tools": list(mcp_tools),
        } if settings.mcp_enabled else {"enabled": False},
        "storm_cells": {
            "enabled": settings.storm_cells_enabled,
            "count": storm_cell_store.total_count if storm_cell_store is not None else 0,
            "last_updated": int(storm_cell_store.last_updated) if storm_cell_store is not None else 0,
            "per_region": await storm_cell_store.get_counts() if storm_cell_store is not None else {},
        } if settings.storm_cells_enabled else {"enabled": False},
        "lightning": lightning_health,
    }


def _content_type(ext: str) -> str:
    return "image/webp" if ext == "webp" else "image/png"


_WEATHER_TILE_SIZES = (256, 512)
_WEATHER_TILE_FORMATS = ("png", "webp")
_WEATHER_TILE_MAX_AGE = 21_600
_WEATHER_ATTRIBUTION = "ECMWF IFS data via Open-Meteo"


def _weather_available_timestamps() -> list[int]:
    if ecmwf_grid is None:
        return []
    getter = getattr(ecmwf_grid, "available_timestamps", None)
    if getter is None:
        return []
    return sorted(int(timestamp) for timestamp in getter())


def _weather_model_version() -> str:
    if ecmwf_grid is None:
        return "unavailable"
    version = getattr(ecmwf_grid, "model_version", None)
    if version:
        return str(version)
    return f"{getattr(ecmwf_grid, 'reference_time', None)}:g{getattr(ecmwf_grid, 'grid_version', 0)}"


@router.get("/v2/weather/metadata.json", response_model=WeatherMetadataResponse)
async def weather_metadata(response: Response) -> WeatherMetadataResponse:
    """Metadata and legend definitions for scalar global weather tiles."""

    now = int(time.time())
    timestamps = _weather_available_timestamps()
    health = (
        ecmwf_grid.health_status(now)
        if ecmwf_grid is not None and hasattr(ecmwf_grid, "health_status")
        else {"stale": True}
    )
    default_timestamp = (
        ecmwf_grid.default_timestamp(now)
        if ecmwf_grid is not None and hasattr(ecmwf_grid, "default_timestamp")
        else (min(timestamps, key=lambda value: abs(value - now)) if timestamps else None)
    )
    fields = []
    for public_id, field in PUBLIC_WEATHER_FIELDS.items():
        if nwp_chain is not None and not nwp_chain.has_field(field):
            continue
        spec = field_spec(field)
        fields.append(
            WeatherFieldInfo(
                id=public_id,
                display_name=spec.public_name,
                unit=spec.unit,
                palette_ids=[palette.id for palette in palettes_for_field(field)],
            )
        )
    advertised_palette_ids = {
        palette_id for item in fields for palette_id in item.palette_ids
    }
    palettes = [
        WeatherPaletteInfo(
            id=palette.id,
            display_name=palette.display_name,
            unit=palette.unit,
            minimum=palette.minimum,
            maximum=palette.maximum,
            below_color=palette.below_color,
            above_color=palette.above_color,
            nodata_color=palette.nodata_color,
            opacity=palette.opacity,
            stops=[
                WeatherPaletteStop(value=stop.value, color=stop.color)
                for stop in palette.stops
            ],
        )
        for palette in WEATHER_PALETTES.values()
        if palette.id in advertised_palette_ids
    ]
    host = settings.public_url.rstrip("/")
    response.headers["Cache-Control"] = "public, max-age=60"
    return WeatherMetadataResponse(
        active_model_run=(
            ecmwf_grid.reference_time if ecmwf_grid is not None else None
        ),
        model_version=_weather_model_version(),
        generated=now,
        stale=bool(health.get("stale", True)),
        attribution=_WEATHER_ATTRIBUTION,
        fields=fields,
        available_timestamps=timestamps,
        default_timestamp=default_timestamp,
        palette_ids=[
            palette_id
            for palette_id in WEATHER_PALETTES
            if palette_id in advertised_palette_ids
        ],
        palettes=palettes,
        tile_url_template=(
            f"{host}/v2/weather/{{field}}/{{timestamp}}/{{size}}/"
            "{z}/{x}/{y}/{palette}.{ext}"
        ),
        point_url_template=(
            f"{host}/v2/weather/{{field}}/{{timestamp}}/point.json"
            "?lat={lat}&lon={lon}"
        ),
        sizes=list(_WEATHER_TILE_SIZES),
        formats=list(_WEATHER_TILE_FORMATS),
        min_zoom=0,
        max_zoom=settings.max_zoom,
        **_weather_data_metadata(host),
    )


def _weather_data_snapshot() -> tuple[str | None, dict]:
    """Active run token and frames, read as one consistent pair."""

    snapshot = getattr(ecmwf_grid, "weather_snapshot", None)
    if snapshot is None:
        return None, {}
    reference_time, frames = snapshot()
    return weather_data_run_id(reference_time), frames


def _weather_data_timestamps(frames: dict, data_ids: list[str]) -> list[int]:
    """Native valid times carrying every component of ``data_ids``."""

    required = {field for data_id in data_ids for field in native_fields_for(data_id)}
    return sorted(
        timestamp
        for timestamp, frame in frames.items()
        if required and all(frame.has_field(field) for field in required)
    )


def _weather_data_encoding(data_id: str) -> WeatherDataFieldEncoding:
    if data_id == WIND_UV_ID:
        return WeatherDataFieldEncoding(
            id=data_id,
            unit="m/s",
            kind="vector",
            encoding="int8-rg",
            scale=WIND_UV_CODEC.scale,
            offset=0.0,
            bias=WIND_UV_CODEC.bias,
            minimum=-WIND_UV_CODEC.limit,
            maximum=WIND_UV_CODEC.limit,
            components=["u", "v"],
        )
    codec = SCALAR_DATA_CODECS[data_id]
    return WeatherDataFieldEncoding(
        id=data_id,
        unit=field_spec(codec.field).unit,
        kind="scalar",
        encoding="uint16-rg",
        scale=codec.scale,
        offset=codec.offset,
        bias=codec.bias,
        minimum=codec.minimum,
        maximum=codec.maximum,
    )


def _weather_data_metadata(host: str) -> dict:
    """Additive metadata keys describing the numeric data tiles."""

    prefix = f"{host}/v2/weather/data/v{WEATHER_DATA_FORMAT_VERSION}/{{run}}/{{field}}/{{timestamp}}"
    data_ids = available_data_ids(ecmwf_grid)
    try:
        run, frames = _weather_data_snapshot()
    except RuntimeError:
        run, frames = None, {}
    timestamps = _weather_data_timestamps(frames, data_ids) if run else []
    return {
        "data_format_version": WEATHER_DATA_FORMAT_VERSION,
        "data_run": run if timestamps else None,
        "data_url_template": f"{prefix}/{{z}}/{{x}}/{{y}}.png",
        "data_tile_size": WEATHER_DATA_TILE_SIZE,
        "data_min_zoom": WEATHER_DATA_MIN_ZOOM,
        "data_max_zoom": WEATHER_DATA_MAX_ZOOM,
        "data_timestamps": timestamps,
        "data_fields": [_weather_data_encoding(data_id) for data_id in data_ids],
        "data_global": WeatherDataGlobalTexture(
            url_template=f"{prefix}/global.png",
            width=WEATHER_DATA_GLOBAL_WIDTH,
            height=WEATHER_DATA_GLOBAL_HEIGHT,
            pixel_size=WEATHER_DATA_GLOBAL_PIXEL_SIZE,
            west=-180.0,
            north=90.0,
            east=180.0,
            south=-90.0,
            max_zoom=WEATHER_DATA_GLOBAL_MAX_ZOOM,
        ),
    }


@router.get(
    "/v2/weather/{field}/{timestamp}/point.json",
    response_model=WeatherPointResponse,
)
async def weather_field_point(
    response: Response,
    field: str,
    timestamp: int,
    lat: float = Query(ge=-90.0, le=90.0),
    lon: float = Query(ge=-180.0, le=180.0),
) -> WeatherPointResponse:
    """Return the bilinearly interpolated physical value at one coordinate."""

    weather_field = PUBLIC_WEATHER_FIELDS.get(field)
    if weather_field is None:
        raise HTTPException(status_code=404, detail=f"Unknown weather field: {field}")
    timestamps = _weather_available_timestamps()
    if not timestamps or ecmwf_grid is None or nwp_chain is None:
        raise HTTPException(status_code=503, detail="Weather field data not available")
    if timestamp < timestamps[0] or timestamp > timestamps[-1]:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Timestamp {timestamp} outside available range "
                f"[{timestamps[0]}, {timestamps[-1]}]"
            ),
        )
    if not nwp_chain.has_field(weather_field):
        raise HTTPException(status_code=503, detail=f"Field {field} not available")

    try:
        value = await asyncio.to_thread(
            sample_scalar_weather_point,
            source=nwp_chain,
            field=weather_field,
            timestamp=timestamp,
            latitude=lat,
            longitude=lon,
        )
    except Exception as exc:
        logger.exception("Weather field point sampling failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Weather field point sampling failed",
        ) from exc
    now = int(time.time())
    health = (
        ecmwf_grid.health_status(now)
        if hasattr(ecmwf_grid, "health_status")
        else {"stale": True}
    )
    response.headers["Cache-Control"] = "no-store"
    return WeatherPointResponse(
        field=field,
        timestamp=timestamp,
        latitude=lat,
        longitude=lon,
        value=value,
        unit=field_spec(weather_field).unit,
        active_model_run=getattr(ecmwf_grid, "reference_time", None),
        stale=bool(health.get("stale", True)),
    )


@router.get(
    "/v2/weather/{field}/{timestamp}/{size}/{z}/{x}/{y}/{palette}.{ext}"
)
async def weather_field_tile(
    request: Request,
    field: str,
    timestamp: int,
    size: int,
    z: int = Path(ge=0),
    x: int = Path(ge=0),
    y: int = Path(ge=0),
    palette: str = Path(min_length=1),
    ext: str = Path(pattern=r"^(png|webp)$"),
    vectors: str = Query(default=""),
) -> Response:
    """Render a continuous global weather field without changing radar APIs."""

    weather_field = PUBLIC_WEATHER_FIELDS.get(field)
    if weather_field is None:
        raise HTTPException(status_code=404, detail=f"Unknown weather field: {field}")
    vector_style = ""
    if vectors in ("1", "true", "light"):
        vector_style = "light"
    elif vectors == "dark":
        vector_style = "dark"
    elif vectors:
        raise HTTPException(status_code=400, detail="Unsupported wind vector style")
    if vector_style and weather_field is not WeatherField.WIND_SPEED_10M:
        raise HTTPException(
            status_code=400,
            detail="Wind vectors are only supported for wind_speed_10m",
        )
    if size not in _WEATHER_TILE_SIZES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported tile size: {size}; use 256 or 512",
        )
    if z > settings.max_zoom:
        raise HTTPException(
            status_code=400,
            detail=f"Zoom {z} exceeds max {settings.max_zoom}",
        )
    max_tiles = 2**z
    if x >= max_tiles or y >= max_tiles:
        raise HTTPException(status_code=400, detail="Tile coordinates out of range")

    selected_palette = WEATHER_PALETTES.get(palette)
    if selected_palette is None or selected_palette.field is not weather_field:
        allowed = [item.id for item in palettes_for_field(weather_field)]
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported palette for {field}; allowed: {', '.join(allowed)}",
        )
    timestamps = _weather_available_timestamps()
    if not timestamps or ecmwf_grid is None or nwp_chain is None:
        raise HTTPException(status_code=503, detail="Weather field data not available")
    if timestamp < timestamps[0] or timestamp > timestamps[-1]:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Timestamp {timestamp} outside available range "
                f"[{timestamps[0]}, {timestamps[-1]}]"
            ),
        )
    if not nwp_chain.has_field(weather_field):
        raise HTTPException(status_code=503, detail=f"Field {field} not available")

    model_version = getattr(ecmwf_grid, "model_version", None)
    if model_version is None:
        model_version = (
            f"{getattr(ecmwf_grid, 'reference_time', None)}:"
            f"g{getattr(ecmwf_grid, 'grid_version', 0)}"
        )
    cache_key = (
        "weather",
        field,
        model_version,
        timestamp,
        z,
        x,
        y,
        size,
        palette,
        vector_style,
        ext,
        (
            settings.webp_quality
            if ext == "webp"
            else (
                settings.weather_png_mode,
                settings.weather_png_colors,
                settings.weather_png_dither,
            )
        ),
        WEATHER_RENDERER_VERSION,
    )
    cached = tile_cache.get(cache_key) if tile_cache is not None else None
    if isinstance(cached, CachedRender):
        tile_bytes = cached.data
        etag = cached.etag
    else:
        async def _render_once() -> CachedRender:
            tile_bytes = await asyncio.to_thread(
                render_scalar_weather_tile,
                source=nwp_chain,
                field=weather_field,
                palette=selected_palette,
                timestamp=timestamp,
                z=z,
                x=x,
                y=y,
                tile_size=size,
                fmt=ext,
                vector_style=vector_style,
            )
            rendered = CachedRender(tile_bytes, compute_etag(tile_bytes))
            if tile_cache is not None:
                tile_cache.put(cache_key, rendered)
            return rendered

        try:
            rendered = await _weather_tile_singleflight(
                cache_key,
                _render_once,
            )
        except Exception as exc:
            logger.exception("Weather field tile render failed: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="Weather field tile rendering failed",
            ) from exc
        tile_bytes = rendered.data
        etag = rendered.etag

    return conditional_response(
        request=request,
        body=tile_bytes,
        etag=etag,
        content_type=_content_type(ext),
        max_age=_WEATHER_TILE_MAX_AGE,
    )


_WEATHER_DATA_IMMUTABLE = "public, max-age=31536000, immutable"
_WEATHER_DATA_RETRY_AFTER_SECONDS = 30


class _WeatherDataError(Exception):
    """An error response for the data endpoints that keeps its headers.

    The app-wide HTTPException handler drops ``exc.headers``; data errors
    need ``no-store`` (never cache an error under an immutable URL) and
    sometimes ``Retry-After``.
    """

    def __init__(self, status_code: int, detail: str, retry_after: int | None = None):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.retry_after = retry_after

    def response(self) -> JSONResponse:
        headers = {"Cache-Control": "no-store"}
        if self.retry_after is not None:
            headers["Retry-After"] = str(self.retry_after)
        return JSONResponse(
            status_code=self.status_code,
            content={"detail": self.detail},
            headers=headers,
        )


def _weather_data_resolve(run: str, field: str, timestamp: int) -> dict:
    """Validate an immutable data URL against this worker's active run.

    Returns the frames snapshot to sample. Errors:
    unknown field, malformed run, or a valid time the run does not carry
    -> 404; a run older than the active one -> 410 (re-read metadata);
    a newer run (another worker already switched) or no data -> 503.
    """

    if ecmwf_grid is None:
        raise _WeatherDataError(503, "Weather field data not available")
    if field not in available_data_ids(ecmwf_grid):
        raise _WeatherDataError(404, f"Unknown weather data field: {field}")
    requested = parse_weather_data_run_id(run)
    if requested is None:
        raise _WeatherDataError(404, f"Malformed model run: {run}; expected YYYYMMDDTHHMMZ")
    try:
        active_run, frames = _weather_data_snapshot()
    except RuntimeError as exc:
        raise _WeatherDataError(
            503, "Weather model run is being published",
            _WEATHER_DATA_RETRY_AFTER_SECONDS,
        ) from exc
    active = parse_weather_data_run_id(active_run) if active_run else None
    if active is None:
        raise _WeatherDataError(503, "Weather field data not available")
    if requested < active:
        raise _WeatherDataError(
            410, f"Model run {run} was replaced by {active_run}; reload metadata"
        )
    if requested > active:
        raise _WeatherDataError(
            503, f"Model run {run} is not loaded here yet",
            _WEATHER_DATA_RETRY_AFTER_SECONDS,
        )
    if timestamp not in _weather_data_timestamps(frames, [field]):
        raise _WeatherDataError(
            404, f"Timestamp {timestamp} is not a native valid time of run {run}"
        )
    return frames


async def _weather_data_response(
    request: Request,
    cache_key: tuple,
    render: Callable[[], bytes],
) -> Response:
    cached = tile_cache.get(cache_key) if tile_cache is not None else None
    if isinstance(cached, CachedRender):
        rendered = cached
    else:
        async def _render_once() -> CachedRender:
            data = await asyncio.to_thread(render)
            result = CachedRender(data, compute_etag(data))
            if tile_cache is not None:
                tile_cache.put(cache_key, result)
            return result

        try:
            rendered = await _weather_tile_singleflight(cache_key, _render_once)
        except Exception as exc:
            logger.exception("Weather data render failed: %s", exc)
            return _WeatherDataError(503, "Weather data rendering failed").response()
    return conditional_response(
        request=request,
        body=rendered.data,
        etag=rendered.etag,
        content_type="image/png",
        max_age=_WEATHER_TILE_MAX_AGE,
        extra_headers={"Cache-Control": _WEATHER_DATA_IMMUTABLE},
    )


@router.get(
    f"/v2/weather/data/v{WEATHER_DATA_FORMAT_VERSION}"
    "/{run}/{field}/{timestamp}/{z}/{x}/{y}.png",
    responses={200: {"content": {"image/png": {}}}},
)
async def weather_data_tile(
    request: Request,
    run: str,
    field: str,
    timestamp: int,
    z: int = Path(ge=0),
    x: int = Path(ge=0),
    y: int = Path(ge=0),
) -> Response:
    """Lossless numeric field tile of one native valid time of one run."""

    try:
        if z > WEATHER_DATA_MAX_ZOOM:
            raise _WeatherDataError(
                404,
                f"Zoom {z} exceeds data max zoom {WEATHER_DATA_MAX_ZOOM}; "
                "overzoom the parent tile",
            )
        if x >= 2**z or y >= 2**z:
            raise _WeatherDataError(404, "Tile coordinates out of range")
        frames = _weather_data_resolve(run, field, timestamp)
    except _WeatherDataError as exc:
        return exc.response()
    grid = ecmwf_grid
    return await _weather_data_response(
        request,
        ("weather-data", WEATHER_DATA_FORMAT_VERSION, run, field, timestamp, z, x, y),
        lambda: render_weather_data_tile(grid, frames, field, timestamp, z, x, y),
    )


@router.get(
    f"/v2/weather/data/v{WEATHER_DATA_FORMAT_VERSION}"
    "/{run}/{field}/{timestamp}/global.png",
    responses={200: {"content": {"image/png": {}}}},
)
async def weather_data_global(
    request: Request,
    run: str,
    field: str,
    timestamp: int,
) -> Response:
    """Whole-globe 0.25-degree numeric texture for low zooms."""

    try:
        frames = _weather_data_resolve(run, field, timestamp)
    except _WeatherDataError as exc:
        return exc.response()
    grid = ecmwf_grid
    return await _weather_data_response(
        request,
        ("weather-data", WEATHER_DATA_FORMAT_VERSION, run, field, timestamp, "global"),
        lambda: render_weather_data_global(grid, frames, field, timestamp),
    )


# ---------------------------------------------------------------------------
# Numeric radar data tiles (docs/web-integration-guide.md)
# ---------------------------------------------------------------------------

_RADAR_DATA_PREFIX = f"/v2/radar/data/v{RADAR_DATA_FORMAT_VERSION}"
# Workers poll state.json every few seconds; a short retry is enough.
_RADAR_DATA_RETRY_AFTER_SECONDS = 5
_RADAR_PALETTE_REVISION_RE = re.compile(r"^[0-9a-f]{8}$")
_RADAR_SCHEME_RE = re.compile(r"^\d{1,2}$")


async def _radar_data_frames() -> dict[int, RadarDataFrame]:
    """Every radar frame this worker can render, with its content token.

    Past frames come from the FrameStore, nowcast frames from the
    NowcastStore once it knows the observation it was extrapolated from
    (slots at or before the newest past frame are dropped, as in
    ``radar.nowcast``). Animation midpoints have no data tiles.
    """

    if frame_store is None:
        return {}
    timestamps = sorted(await frame_store.get_timestamps())
    versions = await frame_store.get_frame_versions()
    # Pins count only where this worker can draw from them (IFS in the
    # chain); otherwise token and tile would name different models.
    get_models = getattr(frame_store, "get_frame_models", None)
    pins = await get_models() if get_models is not None and _ifs_pinnable() else {}
    live_ifs = model_token(_weather_model_version())
    # Past frames keep the IFS fill pinned when they were first built, so
    # an IFS update leaves their tokens alone; regional models are not
    # pinned and join the token live (docs/radar-data-tiles.md).
    regional = _unpinned_nwp_sources()
    frames = {}
    for ts in timestamps:
        pin = pins.get(ts)
        model = past_model_token(pin.token if pin is not None else live_ifs, regional)
        frames[ts] = RadarDataFrame(
            time=ts,
            frame=past_frame_token(ts, versions.get(ts, 0), model),
            period="past",
        )
    anchor = getattr(nowcast_store, "anchor", None) if nowcast_store is not None else None
    if anchor is not None:
        latest_past = timestamps[-1] if timestamps else None
        # A nowcast blends into every model of the chain, not just IFS.
        chain_model = chain_model_token(getattr(nwp_chain, "sources", None) or ())
        for ts in await nowcast_store.get_timestamps():
            if latest_past is not None and ts <= latest_past:
                continue
            frames[ts] = RadarDataFrame(
                time=ts,
                frame=nowcast_frame_token(ts, anchor[0], anchor[1], chain_model),
                period="nowcast",
            )
    return frames


def _unpinned_nwp_sources() -> list:
    """NWP chain members other than IFS (none in production today)."""

    return [
        source for source in (getattr(nwp_chain, "sources", None) or ())
        if source is not ecmwf_grid
    ]


def _ifs_pinnable() -> bool:
    return (
        ecmwf_grid is not None
        and hasattr(ecmwf_grid, "pinned_view")
        and any(source is ecmwf_grid for source in (getattr(nwp_chain, "sources", None) or ()))
    )


def _pinned_nwp_chain(frame):
    """The NWP chain with IFS replaced by the frame's pinned copy, or None.

    None when the frame has no pin (it renders from the live chain, and
    its token names the live IFS). Regional members stay live.
    """

    pin = getattr(frame, "model", None)
    if pin is None or not _ifs_pinnable():
        return None
    sources = list(nwp_chain.sources)
    try:
        view = ecmwf_grid.pinned_view(pin.source_time, pin.precip, pin.snow)
    except ValueError as exc:
        # Only after an IFS grid change: the token names the pin, so the
        # live model must not be drawn under it. The frame ages out.
        logger.warning("Radar frame %s: pinned IFS copy unusable: %s", frame.timestamp, exc)
        raise _WeatherDataError(
            503, f"Radar frame {frame.timestamp}: pinned model does not fit the grid",
        ) from exc
    return NWPChain([view if source is ecmwf_grid else source for source in sources])


async def _radar_data_tiles() -> RadarDataTiles:
    frames = await _radar_data_frames()
    return RadarDataTiles(
        format_version=RADAR_DATA_FORMAT_VERSION,
        url_template=f"{_RADAR_DATA_PREFIX}/{{frame}}/{{z}}/{{x}}/{{y}}.png",
        palette_url_template=(
            f"{_RADAR_DATA_PREFIX}/palette/{radar_palette_revision()}/{{scheme}}.png"
        ),
        tile_size=RADAR_DATA_TILE_SIZE,
        min_zoom=RADAR_DATA_MIN_ZOOM,
        max_zoom=RADAR_DATA_MAX_ZOOM,
        value=RadarDataValue(
            dbz_scale=RADAR_DATA_DBZ_SCALE,
            dbz_offset=RADAR_DATA_DBZ_OFFSET,
            noise_floor_dbz=settings.noise_floor_dbz,
        ),
        flags=dict(RADAR_DATA_FLAGS),
        content_revision=RADAR_DATA_CONTENT_REVISION,
        rrqpe_dbz_offset=settings.rrqpe_dbz_offset,
        frames=[frames[ts] for ts in sorted(frames)],
        motion=_radar_data_motion(),
    )


def _radar_data_motion() -> RadarDataMotion | None:
    """Motion tile metadata while the pipeline keeps a flow ring."""

    if nowcast_store is None or settings.radar_motion_ring_size <= 0:
        return None
    if not (settings.nowcast_enabled or settings.arrow_flow_enabled):
        return None
    return RadarDataMotion(
        url_template=f"{_RADAR_DATA_PREFIX}/motion/{{frame0}}/{{frame1}}/{{z}}/{{x}}/{{y}}.png",
        tile_size=MOTION_TILE_SIZE,
        unit_tile_size=RADAR_DATA_TILE_SIZE,
        scale=MOTION_CODEC.scale,
        bias=MOTION_CODEC.bias,
        minimum=-MOTION_CODEC.limit,
        maximum=MOTION_CODEC.limit,
    )


async def _radar_data_resolve(token: str) -> tuple[int, str]:
    """Validate a frame token against this worker's frames.

    Returns ``(timestamp, period)``. Malformed tokens and timestamps that
    were never frames -> 404; content this worker has replaced (a merge, a
    newer nowcast, a model update, an observation replacing a forecast) or
    a frame that left the window -> 410; content this worker has not
    loaded yet -> 503 with ``Retry-After``.
    """

    requested = parse_frame_token(token)
    if requested is None:
        raise _WeatherDataError(404, f"Malformed radar frame token: {token}")
    frames = await _radar_data_frames()
    current = frames.get(requested.time)
    if current is None:
        known = sorted(frames)
        if known and requested.time < known[0]:
            raise _WeatherDataError(
                410, f"Radar frame {requested.time} left the window; reload metadata"
            )
        if not known or requested.time > known[-1]:
            raise _WeatherDataError(
                503, f"Radar frame {requested.time} is not loaded here yet",
                _RADAR_DATA_RETRY_AFTER_SECONDS,
            )
        raise _WeatherDataError(404, f"No radar frame at {requested.time}")
    if current.frame == token:
        return requested.time, current.period
    replaced = _WeatherDataError(
        410, f"Radar frame {token} was replaced by {current.frame}; reload metadata"
    )
    not_yet = _WeatherDataError(
        503, f"Radar frame {token} is not loaded here yet",
        _RADAR_DATA_RETRY_AFTER_SECONDS,
    )
    if requested.period != current.period:
        # An observation replaces a forecast slot, never the other way round.
        raise replaced if requested.period == "nowcast" else not_yet
    known = parse_frame_token(current.frame)
    if (requested.revision, requested.order) < (known.revision, known.order):
        raise replaced
    raise not_yet


async def _radar_data_source(timestamp: int, period: str):
    """The radar frame and nowcast blend weight behind a data tile."""

    if period == "past":
        frame = await frame_store.get_frame(timestamp)
        blend = None
    else:
        frame, blend = await nowcast_store.get_frame(timestamp)
    if frame is None:
        raise _WeatherDataError(
            503, f"Radar frame {timestamp} is being replaced",
            _RADAR_DATA_RETRY_AFTER_SECONDS,
        )
    return frame, blend


async def _radar_data_geometry(
    timestamp: int, frame, nowcast_blend, z: int, x: int, y: int,
    pinned_chain=None,
):
    """256 px smooth+snow geometry, shared with ``.../256/z/x/y/c/1_1`` tiles.

    Same cache key and the same singleflight map as ``radar_tile``, so a
    data tile and a palette tile of one frame never compute it twice. The
    flight result keeps ``radar_tile``'s ``(geometry, ns, timings)`` shape.

    A past frame with a pinned IFS copy (``pinned_chain``) is not shared:
    its geometry is keyed by the pin and skips the precipitation mask,
    which describes the live model.
    """

    size = RADAR_DATA_TILE_SIZE
    chain, mask = nwp_chain, precip_mask
    geom_key = (timestamp, z, x, y, size, True, True)
    if pinned_chain is not None:
        chain, mask = pinned_chain, None
        geom_key += ("ifs-pin", frame.model.token, frame.model.source_time)
    geom = tile_cache.get(geom_key) if tile_cache is not None else None
    if geom is not None:
        return geom
    label = transparent_fast_path_label(
        frame.regions, z, x, y, enabled_regions, chain, mask,
        timestamp, nowcast_blend,
    )
    if label is not None:
        geom = TileGeometry.transparent(size, fast_path=label)
        if tile_cache is not None:
            tile_cache.put(geom_key, geom)
        return geom

    async def _compute_once():
        started = time.perf_counter_ns()

        def _run():
            return compute_tile_geometry(
                frame_regions=frame.regions,
                z=z, x=x, y=y,
                tile_size=size,
                smooth=True,
                snow=True,
                nwp_chain=chain,
                enabled_regions=enabled_regions,
                frame_timestamp=timestamp,
                nowcast_blend=nowcast_blend,
                precip_mask=mask,
            )

        if render_queue is not None:
            async with render_queue:
                computed = await asyncio.to_thread(_run)
        else:
            computed = await asyncio.to_thread(_run)
        if tile_cache is not None:
            tile_cache.put(geom_key, computed)
        return computed, time.perf_counter_ns() - started, {}

    result, _leader = await _singleflight(_geometry_flights, geom_key, _compute_once)
    return result[0]


@router.get(
    _RADAR_DATA_PREFIX + "/palette/{revision}/{scheme}.png",
    responses={200: {"content": {"image/png": {}}}},
)
async def radar_data_palette(request: Request, revision: str, scheme: str) -> Response:
    """256x2 colour table of one scheme: row 0 rain, row 1 snow."""

    if not _RADAR_SCHEME_RE.match(scheme) or int(scheme) not in RADAR_DATA_SCHEMES:
        return _WeatherDataError(404, f"Unknown colour scheme: {scheme}").response()
    if revision != radar_palette_revision():
        if _RADAR_PALETTE_REVISION_RE.match(revision):
            return _WeatherDataError(
                410, f"Palette revision {revision} was replaced; reload metadata"
            ).response()
        return _WeatherDataError(404, f"Malformed palette revision: {revision}").response()
    body = render_radar_palette(int(scheme))
    return conditional_response(
        request=request,
        body=body,
        etag=compute_etag(body),
        content_type="image/png",
        max_age=_WEATHER_TILE_MAX_AGE,
        extra_headers={"Cache-Control": _WEATHER_DATA_IMMUTABLE},
    )


async def _radar_motion_regions(
    frame0: str, frame1: str, z: int, x: int, y: int,
) -> list:
    """Regions of a motion tile with their flows (see ``motion_vectors``).

    The pair must be neighbours in this worker's frame list. A past pair
    takes the ring entry of its newer frame, scaled by the observation
    times when both frames carry them (a repeated scan does not move); a
    pair ending in a nowcast frame takes the flow the nowcast was
    extrapolated with. A ring without the pair -> 404 when it is older than
    the ring, 503 while the pipeline has not recorded it yet.

    The pipeline records a frame while it is the newest (a cycle that
    catches up several slots records each of them, and a restart restores
    the previous ring), so the entry of a frame that is no longer the
    newest past frame is final for the regions it has: a later merge into
    that frame (new data of a region it has) bumps the token but not the
    motion, and the entry serves every version of the frame. A region the
    entry lacks that the merge brought (a late source filled in) gets the
    next cycle's flow with the new version; until then -> 503 on tiles
    that region covers. The newest frame's entry can still be replaced;
    another version of it -> 503 until the next cycle. (The state dump
    that brings a cycle's frames may come minutes before the one that
    brings its ring entry.)
    """

    t0, period0 = await _radar_data_resolve(frame0)
    t1, period1 = await _radar_data_resolve(frame1)
    listed = await _radar_data_frames()
    times = sorted(listed)
    index = times.index(t0)
    if index + 1 >= len(times) or times[index + 1] != t1:
        raise _WeatherDataError(404, f"Radar frames {t0} and {t1} are not neighbours")
    token1 = parse_frame_token(frame1)
    if period1 == "past":
        key, version = t1, token1.order[0]
    else:
        # Nowcast tokens name their anchor: the flow they were extrapolated with.
        key, version = token1.order[0], token1.order[1]
    entry = nowcast_store.motion_entry(key) if nowcast_store is not None else None
    ring = nowcast_store.motion_timestamps() if nowcast_store is not None else []
    newest_past = max((t for t, f in listed.items() if f.period == "past"), default=key)
    if entry is not None and entry.version != version and key >= newest_past:
        # The entry holds the flow of other content of the newest frame;
        # the token is valid (resolved above), so the next cycle replaces it.
        raise _WeatherDataError(
            503, f"Radar motion for frame {t1} is not recorded yet",
            _RADAR_DATA_RETRY_AFTER_SECONDS,
        )
    if entry is None:
        if not ring or key > ring[-1]:
            raise _WeatherDataError(
                503, f"Radar motion for frame {t1} is not recorded yet",
                _RADAR_DATA_RETRY_AFTER_SECONDS,
            )
        raise _WeatherDataError(404, f"No radar motion for frames {t0}-{t1}")

    source1, _ = await _radar_data_source(t1, period1)
    tile_regions = overlapping_regions(z, x, y, enabled_regions)
    if period1 == "past" and entry.version != version and any(
        region.name in source1.regions and region.name not in entry.flows
        for region in tile_regions
    ):
        # A region merged into the frame after its entry was recorded (a
        # late source back from an outage): the pipeline gives the entry
        # that region's flow with this version in its next cycle. Served
        # now, the pair would stay without motion there for good.
        raise _WeatherDataError(
            503, f"Radar motion for frame {t1} is being extended",
            _RADAR_DATA_RETRY_AFTER_SECONDS,
        )
    source0 = None
    if period0 == "past" and period1 == "past":
        source0, _ = await _radar_data_source(t0, period0)
    regions = []
    for region in tile_regions:
        if region.name not in source1.regions:
            continue
        flow = entry.flows.get(region.name)
        if flow is None:
            regions.append((region, None))
            continue
        seconds = t1 - t0
        if source0 is not None:
            observed0 = source0.observation_time(region.name)
            observed1 = source1.observation_time(region.name)
            if observed0 is not None and observed1 is not None:
                seconds = max(0, observed1 - observed0)
        regions.append((region, RegionMotion(
            flow=flow, shape=entry.shapes[region.name],
            factor=seconds / entry.interval if entry.interval > 0 else 0.0,
        )))
    return regions


@router.get(
    _RADAR_DATA_PREFIX + "/motion/{frame0}/{frame1}/{z}/{x}/{y}.png",
    responses={200: {"content": {"image/png": {}}}},
)
async def radar_data_motion_tile(
    request: Request,
    frame0: str,
    frame1: str,
    z: int = Path(ge=0),
    x: int = Path(ge=0),
    y: int = Path(ge=0),
) -> Response:
    """Displacement between two neighbouring radar data frames."""

    try:
        if _radar_data_motion() is None:
            raise _WeatherDataError(404, "Radar motion tiles are disabled")
        if z > RADAR_DATA_MAX_ZOOM:
            raise _WeatherDataError(
                404,
                f"Zoom {z} exceeds radar data max zoom {RADAR_DATA_MAX_ZOOM}; "
                "overzoom the parent tile",
            )
        if x >= 2**z or y >= 2**z:
            raise _WeatherDataError(404, "Tile coordinates out of range")
    except _WeatherDataError as exc:
        return exc.response()

    cache_key = ("radar-motion", RADAR_DATA_FORMAT_VERSION, frame0, frame1, z, x, y)
    cached = tile_cache.get(cache_key) if tile_cache is not None else None
    if isinstance(cached, CachedRender):
        rendered = cached
    else:
        async def _render_once() -> CachedRender:
            regions = await _radar_motion_regions(frame0, frame1, z, x, y)

            def _encode() -> CachedRender:
                data = render_radar_motion_tile(regions, z, x, y)
                return CachedRender(data, compute_etag(data))

            if present_executor is not None:
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(present_executor, _encode)
            else:
                result = await asyncio.to_thread(_encode)
            if tile_cache is not None:
                tile_cache.put(cache_key, result)
            return result

        try:
            rendered = await _weather_tile_singleflight(cache_key, _render_once)
        except _WeatherDataError as exc:
            return exc.response()
        except Exception as exc:
            logger.exception("Radar motion render failed: %s", exc)
            return _WeatherDataError(503, "Radar motion rendering failed").response()
    return conditional_response(
        request=request,
        body=rendered.data,
        etag=rendered.etag,
        content_type="image/png",
        max_age=_WEATHER_TILE_MAX_AGE,
        extra_headers={"Cache-Control": _WEATHER_DATA_IMMUTABLE},
    )


@router.get(
    _RADAR_DATA_PREFIX + "/{frame}/{z}/{x}/{y}.png",
    responses={200: {"content": {"image/png": {}}}},
)
async def radar_data_tile(
    request: Request,
    frame: str,
    z: int = Path(ge=0),
    x: int = Path(ge=0),
    y: int = Path(ge=0),
) -> Response:
    """Lossless reflectivity codes and flags of one radar frame version."""

    try:
        if z > RADAR_DATA_MAX_ZOOM:
            raise _WeatherDataError(
                404,
                f"Zoom {z} exceeds radar data max zoom {RADAR_DATA_MAX_ZOOM}; "
                "overzoom the parent tile",
            )
        if x >= 2**z or y >= 2**z:
            raise _WeatherDataError(404, "Tile coordinates out of range")
        timestamp, period = await _radar_data_resolve(frame)
    except _WeatherDataError as exc:
        return exc.response()

    cache_key = ("radar-data", RADAR_DATA_FORMAT_VERSION, frame, z, x, y)
    cached = tile_cache.get(cache_key) if tile_cache is not None else None
    if isinstance(cached, CachedRender):
        rendered = cached
    else:
        async def _render_once() -> CachedRender:
            source, blend = await _radar_data_source(timestamp, period)
            nowcast_blend = blend if period == "nowcast" else None
            pinned_chain = _pinned_nwp_chain(source) if period == "past" else None
            geom = await _radar_data_geometry(
                timestamp, source, nowcast_blend, z, x, y, pinned_chain,
            )
            chain = pinned_chain if pinned_chain is not None else nwp_chain
            has_nwp = chain is not None and chain.has_data()
            names = tuple(
                region.name
                for region in overlapping_regions(z, x, y, enabled_regions)
                if region.name in source.regions
            )

            def _encode() -> CachedRender:
                # The compositor's snow mask, so the flags match the
                # values in a region's snow ring (None outside it).
                snow = tile_coverage_snow(
                    names, chain, z, x, y, RADAR_DATA_TILE_SIZE, 0, timestamp,
                )
                # Dry tiles too: they carry the coverage flags.
                data = render_radar_data_tile(
                    geom,
                    radar_provenance(names, z, x, y, snow),
                    forecast=period == "nowcast",
                    has_nwp=has_nwp,
                )
                return CachedRender(data, compute_etag(data))

            if present_executor is not None:
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(present_executor, _encode)
            else:
                result = await asyncio.to_thread(_encode)
            if tile_cache is not None:
                tile_cache.put(cache_key, result)
            return result

        try:
            rendered = await _weather_tile_singleflight(cache_key, _render_once)
        except _WeatherDataError as exc:
            return exc.response()
        except Exception as exc:
            logger.exception("Radar data render failed: %s", exc)
            return _WeatherDataError(503, "Radar data rendering failed").response()
    return conditional_response(
        request=request,
        body=rendered.data,
        etag=rendered.etag,
        content_type="image/png",
        max_age=_WEATHER_TILE_MAX_AGE,
        extra_headers={
            "Cache-Control": _WEATHER_DATA_IMMUTABLE,
            "X-Frame-Timestamp": str(timestamp),
        },
    )


@router.get("/public/weather-maps.json")
async def weather_maps() -> WeatherMapsResponse:
    """Rain Viewer-compatible metadata endpoint."""
    timestamps = await frame_store.get_timestamps()
    frame_versions = await frame_store.get_frame_versions()
    host = settings.public_url.rstrip("/")

    past = [
        RadarTimestamp(
            time=ts,
            path=f"/v2/radar/{ts}",
            version=f"r{ts}.{frame_versions.get(ts, 0)}.{RADAR_BLUR_REVISION}",
        )
        for ts in sorted(timestamps)
    ]

    nowcast = []
    animation = None
    latest_observation = max(timestamps) if timestamps else 0
    nowcast_version = f"n{latest_observation}.{_weather_model_version()}.{RADAR_BLUR_REVISION}"
    if nowcast_store is not None:
        nc_timestamps = await nowcast_store.get_timestamps()
        # Drop nowcast slots that duplicate the newest past frame: during
        # the nowcast-regeneration window the store is still anchored to
        # the previous cycle, so its first slot repeats the latest past
        # timestamp.
        latest_past = max(timestamps) if timestamps else None
        nowcast = [
            RadarTimestamp(
                time=ts,
                path=f"/v2/radar/{ts}",
                version=nowcast_version,
            )
            for ts in nc_timestamps
            if latest_past is None or ts > latest_past
        ]
        animation_frames = await nowcast_store.get_animation_frames()
        if animation_frames:
            animation = RadarAnimationData(
                substeps=settings.radar_animation_substeps,
                past=[
                    RadarTimestamp(
                        time=frame.timestamp,
                        path=f"/v2/radar/{frame.timestamp}",
                        version=f"a{frame.timestamp}.{RADAR_BLUR_REVISION}",
                    )
                    for frame in animation_frames
                    if frame.period == "past"
                ],
                nowcast=[
                    RadarTimestamp(
                        time=frame.timestamp,
                        path=f"/v2/radar/{frame.timestamp}",
                        version=nowcast_version,
                    )
                    for frame in animation_frames
                    if frame.period == "forecast"
                ],
            )

    infrared = []
    # Catalog timestamps come from GMGSI LW since LW is the always-on
    # 24/7 baseline (VIS only carries the daytime half of the day).
    # When the satellite layer is disabled or unloaded the array is
    # empty and the tile endpoint returns 503.
    gmgsi_lw = satellite_grids.get("gmgsi_lw_grid") if satellite_grids else None
    if gmgsi_lw is not None and gmgsi_lw.timestamps:
        infrared = [
            RadarTimestamp(
                time=ts,
                path=f"/v2/satellite/{ts}",
                version=f"s{ts}",
            )
            for ts in gmgsi_lw.timestamps
        ]

    color_schemes = [
        ColorScheme(id=sid, name=name)
        for sid, name in SCHEME_NAMES.items()
    ]

    return WeatherMapsResponse(
        version="2.0",
        generated=int(time.time()),
        host=host,
        radar=RadarData(
            past=past,
            nowcast=nowcast,
            animation=animation,
            motion=RadarMotionData(
                path_template=(
                    "/v2/radar/motion/{from}/{to}/{size}/{z}/{x}/{y}.png"
                ),
                encoding=MOTION_ENCODING,
                vector_scale=MOTION_VECTOR_SCALE,
                vector_offset=MOTION_VECTOR_OFFSET,
                max_interval_seconds=settings.fetch_interval,
            ),
            data=await _radar_data_tiles(),
            colorSchemes=color_schemes,
        ),
        satellite=SatelliteData(infrared=infrared, lw_exact="LW01" if infrared else None),
    )


@router.get(
    "/v2/radar/point-nowcast.json",
    response_model=RadarPointNowcastResponse,
)
async def radar_point_nowcast(
    response: Response,
    lat: float = Query(ge=-90.0, le=90.0),
    lon: float = Query(ge=-180.0, le=180.0),
    radius_km: float = Query(default=2.0, gt=0.0, le=10.0),
    past_minutes: int = Query(default=30, ge=0, le=120),
    future_minutes: int = Query(default=60, ge=0, le=60),
) -> RadarPointNowcastResponse:
    """Return observed and forecast radar summaries around one coordinate.

    Offsets are relative to the latest observed radar frame rather than wall
    clock time.  This keeps a delayed ingest visible through
    ``latest_age_seconds``/``stale`` instead of silently shortening or
    lengthening the advertised forecast horizon.
    """

    try:
        payload = await build_point_nowcast(
            frame_store=frame_store,
            nowcast_store=nowcast_store,
            enabled_regions=enabled_regions or [],
            lat=lat,
            lon=lon,
            radius_km=radius_km,
            past_minutes=past_minutes,
            future_minutes=future_minutes,
            noise_floor_dbz=settings.noise_floor_dbz,
            fetch_interval=settings.fetch_interval,
            fetch_lag=settings.fetch_lag,
        )
    except LookupError as exc:
        raise HTTPException(
            status_code=503,
            detail="Radar observations not available",
        ) from exc
    # Exact coordinates may represent a user's location.  Keep the short cache
    # browser-private so shared intermediaries do not retain query URLs.
    response.headers["Cache-Control"] = "private, max-age=60"
    return RadarPointNowcastResponse(**payload)


async def _latest_timestamps_cached() -> list[int]:
    """Latest radar timestamps with a 5 s TTL.

    The tile hot path only needs the latest frame to pick the Cache-Control
    ``max_age`` bucket, so re-querying the store lock on every request is
    wasted contention.  Degrades to ``[]`` when the store isn't wired
    (``frame_store`` None -> no frames -> ``latest_ts`` None -> 300 s
    bucket), matching the single-mode no-store behaviour.
    """
    global _latest_ts_cache
    now = time.monotonic()
    if _latest_ts_cache is not None and now - _latest_ts_cache[0] < _LATEST_TS_TTL:
        return _latest_ts_cache[1]
    if frame_store is None:
        _latest_ts_cache = (now, [])
        return []
    timestamps = await frame_store.get_timestamps()
    _latest_ts_cache = (now, timestamps)
    return timestamps


async def _resolve_radar_timestamp(timestamp: int) -> int:
    """Resolve the ``0`` = "latest past frame" alias to a real timestamp.

    The coverage endpoint already hardcodes ``0`` in the timestamp slot
    to mean "latest" (RainViewer's own convention); this extends the same
    convention to the radar tile/window routes.  Resolution happens at
    route entry so every downstream consumer (cache keys, shared-store
    keys, the max-age bucket, NWP/snow sampling) sees the resolved
    timestamp.  Raises 404 when the store holds no frames, matching the
    endpoint's unknown-timestamp behaviour.
    """
    if timestamp != 0:
        return timestamp
    if frame_store is None:
        raise HTTPException(status_code=404, detail="Frame not found")
    latest = await frame_store.get_latest_frame()
    if latest is None:
        raise HTTPException(status_code=404, detail="Frame not found")
    return latest.timestamp


def _present_and_hash(geom, **kwargs) -> tuple[bytes, str]:
    """Run ``present_tile`` and hash the result into an ETag.

    Kept together so both run off the event loop: the SHA-256 of a tile
    is a per-request cost that would otherwise stall every miss on the
    loop.
    """
    tile_bytes = present_tile(geom, **kwargs)
    return tile_bytes, compute_etag(tile_bytes)


def _shared_tile_key(
    timestamp, version, z, x, y, tile_size, smooth, snow, color, ext,
    display_min_dbz=None,
) -> str:
    """Shared-store key for an encoded radar tile.

    Folds every input that determines the encoded bytes (including the
    frame's content version) so a merge/eviction or config change re-keys
    the tile instead of serving stale bytes.
    """
    return (
        f"{timestamp}-v{version}-{z}-{x}-{y}-{tile_size}-"
        f"{int(smooth)}{int(snow)}-{color}-{ext}-q{settings.webp_quality}"
        f"-m{display_min_dbz}"
    ) + (f"-{RADAR_BLUR_REVISION}" if smooth else "")


def _shared_overlay_key(
    timestamp, frame_version, flow_version, cells_version, z, x, y,
    tile_size, smooth, snow, color, ext, arrow_style, cell_style,
    lightning_fingerprint: str = "0", lightning_style: str = "",
    display_min_dbz=None,
) -> str:
    """Shared-store key for an encoded overlay tile.

    Same content-versioning principle as ``_shared_tile_key`` extended
    with flow/cells versions so a pipeline regeneration re-keys overlay
    tiles instead of serving stale bytes; the leading timestamp keeps
    ``_ts_of`` sharding and ``invalidate_timestamp`` prefix sweeps
    working.

    The lightning segment is a CONTENT fingerprint of the tile's slot
    strikes (count + newest ``time_s``), not the store's version: it is
    deterministic, so a recompute yields identical bytes and a slot that
    later gains late-fetched strikes re-keys exactly once.  The live
    store version is deliberately NOT folded in - a reload with identical
    content must stay a cache hit.
    """
    return (
        f"{timestamp}-v{frame_version}-f{flow_version}-c{cells_version}-"
        f"{z}-{x}-{y}-{tile_size}-{int(smooth)}{int(snow)}-{color}-{ext}-"
        f"q{settings.webp_quality}-a{arrow_style}-k{cell_style}-"
        f"g{lightning_fingerprint}-G{lightning_style or '-'}"
        f"-m{display_min_dbz}"
    ) + (f"-{RADAR_BLUR_REVISION}" if smooth else "")


_INT_RE = re.compile(r"^-?\d+$")


def _parse_tile_or_window_coords(x: str, y: str) -> tuple[str, int, int, float, float]:
    """RainViewer-style tile/window coordinate discrimination.

    Both strings containing a dot -> ("window", 0, 0, lat, lon) with
    float(x)/float(y) as (lat, lon); both must be finite and the latitude
    must lie within [-90.0, 90.0] (the longitude may be any finite value,
    it is normalized downstream).  Both matching a plain integer
    (``_INT_RE``) -> ("tile", int(x), int(y), 0.0, 0.0); either negative
    is rejected, restoring the lower bound the old ``Path(ge=0)`` typing
    enforced.  Anything else (mixed dot/int, unparseable, non-finite) is
    invalid.

    NOTE: RainViewer parity - a coordinate without a dot is an integer
    tile index even if it names a latitude ("55" is tile x=55, not lat
    55).
    """
    if "." in x and "." in y:
        try:
            lat = float(x)
            lon = float(y)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid tile coordinates")
        if not math.isfinite(lat) or not math.isfinite(lon):
            raise HTTPException(status_code=400, detail="Invalid tile coordinates")
        if not -90.0 <= lat <= 90.0:
            raise HTTPException(status_code=400, detail="Latitude out of range")
        return "window", 0, 0, lat, lon
    if _INT_RE.match(x) and _INT_RE.match(y):
        xi = int(x)
        yi = int(y)
        if xi < 0 or yi < 0:
            raise HTTPException(
                status_code=400, detail="Tile coordinates out of range",
            )
        return "tile", xi, yi, 0.0, 0.0
    raise HTTPException(status_code=400, detail="Invalid tile coordinates")


def _shared_get_and_hash(store, key: str):
    """Read a shared tile and hash it off the event loop; None on miss."""
    data = store.get(key)
    if data is None:
        return None
    return data, compute_etag(data)


async def _present_tile_async(geom, **kwargs) -> tuple[bytes, str]:
    """Run ``present_tile`` + ETag hash off the event loop.

    Multi-mode render workers get a dedicated present pool
    (``routes.present_executor``) so cheap colorize/encode jobs never queue
    behind long geometry computes on the shared default executor.  Single
    mode leaves ``present_executor`` None and falls back to
    ``asyncio.to_thread`` - byte-identical to the pre-split behaviour.
    """
    submitted_ns = time.perf_counter_ns()

    def _run_present() -> tuple[bytes, str]:
        started_ns = time.perf_counter_ns()
        stage_timings = kwargs.get("stage_timings")
        if stage_timings is not None:
            stage_timings["present_queue"] = max(0, started_ns - submitted_ns)
        return _present_and_hash(geom, **kwargs)

    if present_executor is not None:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(present_executor, _run_present)
    return await asyncio.to_thread(_run_present)


async def _radar_window(
    request: Request,
    timestamp: int,
    size: int,
    z: int,
    lat: float,
    lon: float,
    color: int,
    smooth_snow: str,
    ext: str,
) -> Response:
    """Lat/lon-centered window mode for the radar tile route.

    Triggered when both ``/v2/radar`` ``x``/``y`` path segments contain a
    dot: the request names a (lat, lon) point and the response is a
    ``tile_size`` x ``tile_size`` canvas centered on that point (see
    ``coordinates.window_origin`` / ``window.compute_window_geometry``),
    stitched from ordinary integer-tile geometry at the same zoom.

    Deliberate differences from tile mode: overlay query params are
    silently ignored, and the shared tile store and the request tracker's
    per-tile counters are never touched.
    """
    t0 = time.perf_counter_ns()

    parts = smooth_snow.split("_")
    smooth = parts[0] == "1"
    snow = parts[1] == "1" if len(parts) > 1 else False

    tile_size = 512 if size >= 512 else 256
    px0, py0 = window_origin(lat, lon, z, tile_size)

    present_key = (
        timestamp, "win", z, px0, py0, tile_size, smooth, snow,
        color, ext, settings.webp_quality,
    )
    cached = tile_cache.get(present_key)
    if isinstance(cached, CachedRender):
        tile_bytes = cached.data
        etag = cached.etag
    else:
        # Frame resolution identical to tile mode: radar store first,
        # nowcast store fallback, 404 when neither has the timestamp.
        frame = await frame_store.get_frame(timestamp)
        nowcast_blend = None
        if frame is None and nowcast_store is not None:
            nc_frame, nowcast_blend = await nowcast_store.get_frame(timestamp)
            if nc_frame is not None:
                frame = nc_frame
        if frame is None and nowcast_store is not None:
            animation_frame = await nowcast_store.get_animation_frame(timestamp)
            if animation_frame is not None:
                frame = animation_frame
                if animation_frame.period == "forecast":
                    nowcast_blend = animation_frame.blend_weight
        if frame is None:
            raise HTTPException(status_code=404, detail="Frame not found")

        async def get_component(tx: int, ty: int) -> TileGeometry:
            geom_key = (timestamp, z, tx, ty, tile_size, smooth, snow)
            if smooth:
                # The stitched canvas applies the largest component blur
                # radius to the entire window. Keep its original donor.
                geom_key += (_LEGACY_BLUR_GEOMETRY,)
            geom = tile_cache.get(geom_key)
            if geom is not None:
                return geom
            label = transparent_fast_path_label(
                frame.regions, z, tx, ty, enabled_regions, nwp_chain,
                precip_mask, timestamp, nowcast_blend,
            )
            if label is not None:
                geom = TileGeometry.transparent(tile_size, fast_path=label)
            else:
                geom = await asyncio.to_thread(
                    compute_tile_geometry,
                    frame_regions=frame.regions,
                    z=z, x=tx, y=ty,
                    tile_size=tile_size,
                    smooth=smooth,
                    snow=snow,
                    nwp_chain=nwp_chain,
                    enabled_regions=enabled_regions,
                    frame_timestamp=timestamp,
                    nowcast_blend=nowcast_blend,
                    precip_mask=precip_mask,
                    legacy_blur_donor=True,
                )
            tile_cache.put(geom_key, geom)
            return geom

        geom = await window.compute_window_geometry(
            get_component, z, px0, py0, tile_size,
        )

        if geom.is_transparent:
            # Same inline constant serve as tile mode: the transparent
            # window's encoded bytes are a process constant per
            # (tile_size, ext); the present entry is primed so repeats
            # hit the present cache.
            memo_key = (tile_size, ext)
            memoized = _TRANSPARENT_RENDER_MEMO.get(memo_key)
            if memoized is None:
                tile_bytes = _transparent_tile(tile_size, ext)
                etag = compute_etag(tile_bytes)
                _TRANSPARENT_RENDER_MEMO[memo_key] = (tile_bytes, etag)
            else:
                tile_bytes, etag = memoized
            tile_cache.put(present_key, CachedRender(data=tile_bytes, etag=etag))
        else:
            tile_bytes, etag = await _present_tile_async(
                geom,
                color_scheme=color,
                fmt=ext,
                arrow_style="",
            )
            tile_cache.put(present_key, CachedRender(data=tile_bytes, etag=etag))

    # Historical frames are immutable once backfill is complete - cache
    # them for their full 2-hour lifetime.  Latest and nowcast frames
    # still evolve (mirror of the tile-mode tail).
    timestamps = await _latest_timestamps_cached()
    latest_ts = max(timestamps) if timestamps else None
    max_age = 7200 if (latest_ts is not None and timestamp < latest_ts) else 300

    # Request latency: request-total-only form (no compute/present stages
    # are tracked separately in window mode).
    if tile_request_tracker is not None:
        tile_request_tracker.record_latency(
            time.perf_counter_ns() - t0, None, None,
        )

    return conditional_response(
        request=request,
        body=tile_bytes,
        etag=etag,
        content_type=_content_type(ext),
        max_age=max_age,
        extra_headers={"X-Frame-Timestamp": str(timestamp)},
    )


async def _motion_geometry(
    timestamp: int,
    *,
    z: int,
    x: int,
    y: int,
    tile_size: int,
):
    """Load one cached post-composite geometry for the motion endpoint."""
    # Keep the original overlap padding for existing motion tile URLs.
    geom_key = (timestamp, z, x, y, tile_size, True, True, _LEGACY_BLUR_GEOMETRY)
    geometry = tile_cache.get(geom_key)
    if geometry is not None:
        return geometry

    async def _compute_once():
        frame = await frame_store.get_frame(timestamp)
        nowcast_blend = None
        if frame is None and nowcast_store is not None:
            frame, nowcast_blend = await nowcast_store.get_frame(timestamp)
        if frame is None and nowcast_store is not None:
            animation_frame = await nowcast_store.get_animation_frame(timestamp)
            if animation_frame is not None:
                frame = animation_frame
                if animation_frame.period == "forecast":
                    nowcast_blend = animation_frame.blend_weight
        if frame is None:
            raise HTTPException(status_code=404, detail="Frame not found")

        computed = await asyncio.to_thread(
            compute_tile_geometry,
            frame_regions=frame.regions,
            z=z,
            x=x,
            y=y,
            tile_size=tile_size,
            smooth=True,
            snow=True,
            nwp_chain=nwp_chain,
            enabled_regions=enabled_regions,
            frame_timestamp=timestamp,
            nowcast_blend=nowcast_blend,
            precip_mask=precip_mask,
            legacy_blur_donor=True,
        )
        tile_cache.put(geom_key, computed)
        return computed

    geometry, _leader = await _singleflight(
        _geometry_flights, geom_key, _compute_once,
    )
    return geometry


@router.get("/v2/radar/motion/{previous}/{following}/{size}/{z}/{x}/{y}.png")
async def radar_motion_tile(
    request: Request,
    previous: int = Path(ge=1_000_000_000, le=9_999_999_999),
    following: int = Path(ge=1_000_000_000, le=9_999_999_999),
    size: int = Path(ge=256, le=512),
    z: int = Path(ge=0),
    x: int = Path(ge=0),
    y: int = Path(ge=0),
) -> Response:
    """Return signed pixel displacement between two adjacent radar frames."""
    if following <= previous:
        raise HTTPException(status_code=400, detail="Motion timestamps out of order")
    if following - previous > settings.fetch_interval:
        raise HTTPException(status_code=400, detail="Motion interval is too large")
    if z > settings.max_zoom:
        raise HTTPException(status_code=400, detail=f"Zoom {z} exceeds max {settings.max_zoom}")
    max_tiles = 2**z
    if x >= max_tiles or y >= max_tiles:
        raise HTTPException(status_code=400, detail="Tile coordinates out of range")

    tile_size = 512 if size >= 512 else 256
    cache_key = (
        "radar-motion",
        MOTION_RENDERER_VERSION,
        previous,
        following,
        z,
        x,
        y,
        tile_size,
    )
    cached = tile_cache.get(cache_key)
    if isinstance(cached, CachedRender):
        rendered = cached
    else:
        previous_geometry, following_geometry = await asyncio.gather(
            _motion_geometry(previous, z=z, x=x, y=y, tile_size=tile_size),
            _motion_geometry(following, z=z, x=x, y=y, tile_size=tile_size),
        )
        tile_bytes = await asyncio.to_thread(
            render_motion_tile,
            previous_geometry,
            following_geometry,
        )
        rendered = CachedRender(data=tile_bytes, etag=compute_etag(tile_bytes))
        tile_cache.put(cache_key, rendered)

    timestamps = await _latest_timestamps_cached()
    latest_ts = max(timestamps) if timestamps else None
    max_age = 7200 if latest_ts is not None and following < latest_ts else 300
    return conditional_response(
        request=request,
        body=rendered.data,
        etag=rendered.etag,
        content_type="image/png",
        max_age=max_age,
    )


@router.get("/v2/weather/icon-eu-precipitation/metadata.json")
async def icon_eu_precipitation_metadata() -> Response:
    grid = nwp_grids.get("icon_eu_grid")
    if not settings.icon_eu_precipitation_layer or grid is None:
        raise HTTPException(status_code=503, detail="ICON-EU precipitation unavailable")
    hours = grid.precipitation_hours(int(time.time()))
    if not hours:
        raise HTTPException(status_code=503, detail="ICON-EU forecast is not ready")
    return JSONResponse(
        {"run": hours[0][0], "valid_times": [valid for _, valid in hours]},
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/v2/weather/icon-eu-precipitation/point.json")
async def icon_eu_precipitation_point(
    lat: float = Query(ge=-90, le=90),
    lon: float = Query(ge=-180, le=180),
) -> Response:
    grid = nwp_grids.get("icon_eu_grid")
    if not settings.icon_eu_precipitation_layer or grid is None:
        raise HTTPException(status_code=503, detail="ICON-EU precipitation unavailable")
    data = await asyncio.to_thread(grid.precipitation_point, int(time.time()), lat, lon)
    return JSONResponse(data, headers={"Cache-Control": "no-cache"})


@router.get("/v2/weather/icon-eu-precipitation/{run}/{valid}/{size}/{z}/{x}/{y}/{color}.png")
async def icon_eu_precipitation_tile(
    request: Request,
    run: int,
    valid: int,
    size: int = Path(ge=256, le=512),
    z: int = Path(ge=0, le=10),
    x: int = Path(ge=0),
    y: int = Path(ge=0),
    color: int = Path(ge=0, le=max(SCHEME_NAMES)),
) -> Response:
    if size not in _WEATHER_TILE_SIZES or x >= 2 ** z or y >= 2 ** z:
        raise HTTPException(status_code=400, detail="Invalid ICON-EU tile coordinates")
    grid = nwp_grids.get("icon_eu_grid")
    if not settings.icon_eu_precipitation_layer or grid is None:
        raise HTTPException(status_code=503, detail="ICON-EU precipitation unavailable")
    def render():
        lat, lon = tile_pixel_latlons(z, x, y, size)
        amounts = grid.sample_precipitation_hour(run, valid, lat, lon)
        if amounts is None:
            return None
        values = precip_rate_to_dbz_encoded(amounts, dbz_offset=settings.icon_eu_dbz_offset)
        geometry = TileGeometry(values=values, snow_mask=None, tile_size=size, pad=0, blur_radius=0.0)
        return present_tile(geometry, color, "png", display_min_dbz=settings.noise_floor_dbz)

    body = await asyncio.get_running_loop().run_in_executor(present_executor, render)
    if body is None:
        raise HTTPException(status_code=404, detail="Unknown ICON-EU forecast hour")
    return conditional_response(request=request, body=body, etag=compute_etag(body),
                                content_type="image/png", max_age=3600)


@router.get("/v2/radar/{timestamp}/{size}/{z}/{x}/{y}/{color}/{smooth_snow}.{ext}")
async def radar_tile(
    request: Request,
    timestamp: int,
    size: int = Path(ge=256, le=512),
    z: int = Path(ge=0),
    x: str = Path(...),
    y: str = Path(...),
    color: int = Path(ge=0, le=255),
    smooth_snow: str = Path(pattern=r"^\d+_\d+$"),
    ext: str = Path(pattern=r"^(png|webp)$"),
    arrows: str = Query(default=""),
    cells: str = Query(default=""),
    min_dbz: float | None = Query(default=None, ge=-32.0, le=95.5),
    lightning: str = Query(
        default="",
        description="Lightning overlay: 1/true/dots for dot glyphs, bolts for bolt icons, empty for off",
    ),
) -> Response:
    """Rain Viewer-compatible tile endpoint."""
    t0 = time.perf_counter_ns()
    logger.debug("Tile request: z=%d x=%s y=%s color=%d smooth_snow=%s ext=%s", z, x, y, color, smooth_snow, ext)
    if z > settings.max_zoom:
        raise HTTPException(status_code=400, detail=f"Zoom {z} exceeds max {settings.max_zoom}")

    timestamp = await _resolve_radar_timestamp(timestamp)

    mode, xi, yi, lat, lon = _parse_tile_or_window_coords(x, y)
    if mode == "window":
        return await _radar_window(
            request, timestamp, size, z, lat, lon, color, smooth_snow, ext,
        )

    max_tiles = 2**z
    if xi >= max_tiles or yi >= max_tiles:
        raise HTTPException(status_code=400, detail="Tile coordinates out of range")

    parts = smooth_snow.split("_")
    smooth = parts[0] == "1"
    snow = parts[1] == "1" if len(parts) > 1 else False

    tile_size = 512 if size >= 512 else 256

    arrow_style = ""
    if arrows in ("1", "true", "light"):
        arrow_style = "light"
    elif arrows == "dark":
        arrow_style = "dark"

    cell_style = ""
    if cells in ("1", "true", "light"):
        cell_style = "light"
    elif cells == "dark":
        cell_style = "dark"

    display_min_dbz = (
        max(settings.noise_floor_dbz, min_dbz)
        if min_dbz is not None else None
    )
    # Lightning style: "dots" (default) or "bolts".  Unknown values fall
    # back to off silently, mirroring arrows/cells.
    eff_lightning = ""
    if lightning in ("1", "true", "dots"):
        eff_lightning = "dots"
    elif lightning == "bolts":
        eff_lightning = "bolts"

    # Plain tile: no overlays requested.  Computed here (before the frame
    # fetch) because the shared-store lookup only serves plain tiles and
    # needs the flag for its guard.
    is_plain = not arrows and not cells and not lightning

    # Geometry cache: keyed only on inputs that affect the sampled values
    # (radar source + viewport + smoothing + snow-mask presence).  Color
    # scheme, output format, and arrow style apply per-request in
    # ``present_tile`` so a single cached entry serves every visual
    # variant of the same viewport.
    geom_key = (timestamp, z, xi, yi, tile_size, smooth, snow)
    geom = tile_cache.get(geom_key)

    # Present-stage cache key: one entry per visual variant of the same
    # geometry.  Stores the encoded bytes plus the ETag so a present
    # cache hit skips both ``present_tile`` and the ETag hash.  Hoisted
    # here (before the shared-store lookup) so the early-serve fast path
    # below can use it without recomputing the tuple.
    present_key = (
        timestamp, z, xi, yi, tile_size, smooth, snow,
        color, ext, settings.webp_quality, display_min_dbz,
    )

    # Geometry-stage cache outcome: this is the meaningful hit/miss for
    # "is the fast path helping".  Batched with the (z, x, y) counter so
    # one lock acquisition covers both.
    if tile_request_tracker is not None:
        tile_request_tracker.record_request(z, xi, yi, cache_hit=geom is not None)

    # Early-serve fast path: a plain request whose geometry is already in
    # memory and whose encoded bytes are present-cached skips the shared-
    # store lookup, frame fetch, geometry compute, and present entirely.
    # The ``geom is not None`` gate is required: it keeps the nowcast-
    # timestamp edge case on the existing path (with a geom hit,
    # ``need_frame`` is False).
    present_cache_hit = False
    if is_plain and geom is not None:
        cached = tile_cache.get(present_key)
        if isinstance(cached, CachedRender):
            tile_bytes = cached.data
            etag = cached.etag
            present_cache_hit = True

    need_frame = geom is None or bool(arrow_style) or bool(cell_style)
    compute_ns = None
    present_ns = None
    stage_timings: dict[str, int] = {}
    if not present_cache_hit:
        # Shared-store lookup: plain past-frame tiles only.  A hit here still
        # counts as a geometry miss in ``record_request`` above (accepted -
        # it avoided the compute, not the lookup).  The key folds the frame's
        # content version so a merge/eviction re-keys the tile.
        shared_hit = None
        if shared_tile_store is not None and is_plain and frame_store is not None:
            version = frame_store.frame_version(timestamp)
            if version is not None:  # past frames only; nowcast ts has no version
                shared_key = _shared_tile_key(
                    timestamp, version, z, xi, yi, tile_size, smooth, snow,
                    color, ext, display_min_dbz,
                )
                if io_executor is not None:
                    loop = asyncio.get_running_loop()
                    shared_hit = await loop.run_in_executor(
                        io_executor, _shared_get_and_hash, shared_tile_store, shared_key,
                    )
                else:
                    shared_hit = await asyncio.to_thread(_shared_get_and_hash, shared_tile_store, shared_key)

        if shared_hit is not None:
            # Shared hit: the published bytes (and ETag) are byte-identical to
            # a fresh render, so skip frame fetch, geometry compute, overlays,
            # and present entirely.  Prime the in-memory present cache so
            # same-worker repeats hit RAM instead of the shared volume.
            tile_bytes, etag = shared_hit
            tile_cache.put(present_key, CachedRender(data=tile_bytes, etag=etag))
        else:
            # We need the radar frame whenever geometry must be computed AND
            # whenever an overlay is requested: arrows need live frame data +
            # flow fields, and cells need ``frame.regions`` to decide which
            # regions actually carry data on this tile (without it
            # ``_draw_storm_cells`` sees an empty region list and draws
            # nothing).  Skip the fetch on pure cache hits without overlays -
            # that's the hot path Merry Sky-style clients exercise.
            frame = None
            nowcast_blend = None
            if need_frame:
                frame = await frame_store.get_frame(timestamp)
                if frame is None and nowcast_store is not None:
                    nc_frame, nowcast_blend = await nowcast_store.get_frame(timestamp)
                    if nc_frame is not None:
                        frame = nc_frame
                if frame is None and nowcast_store is not None:
                    animation_frame = await nowcast_store.get_animation_frame(timestamp)
                    if animation_frame is not None:
                        frame = animation_frame
                        is_nowcast = animation_frame.period == "forecast"
                        nowcast_blend = (
                            animation_frame.blend_weight if is_nowcast else None
                        )
                if frame is None:
                    raise HTTPException(status_code=404, detail="Frame not found")

            if geom is None:
                # Transparent fast-path gate: microsecond-scale pure reads
                # (region-overlap math, dict membership, a memmap slice +
                # any()), safe on the event loop, and keeps the compute
                # pool clear of no-op ocean tiles.
                label = transparent_fast_path_label(
                    frame.regions, z, xi, yi, enabled_regions, nwp_chain,
                    precip_mask, timestamp, nowcast_blend,
                )
                if label is not None:
                    # Cold-compute-equivalent: the request paid for the
                    # empty-tile decision here (no pool compute ran, so
                    # compute_ns stays None).
                    geom = TileGeometry.transparent(tile_size, fast_path=label)
                    tile_cache.put(geom_key, geom)
                    if tile_request_tracker is not None and geom.fast_path is not None:
                        tile_request_tracker.record_fast_path(geom.fast_path)
                else:
                    async def _compute_once():
                        local_timings: dict[str, int] = {}
                        compute_start = time.perf_counter_ns()
                        def _run_compute():
                            started_ns = time.perf_counter_ns()
                            local_timings["compute_queue"] = max(
                                0, started_ns - compute_start,
                            )
                            return compute_tile_geometry(
                                frame_regions=frame.regions,
                                z=z, x=xi, y=yi,
                                tile_size=tile_size,
                                smooth=smooth,
                                snow=snow,
                                nwp_chain=nwp_chain,
                                enabled_regions=enabled_regions,
                                frame_timestamp=timestamp,
                                nowcast_blend=nowcast_blend,
                                precip_mask=precip_mask,
                                stage_timings=local_timings,
                            )

                        if render_queue is not None:
                            async with render_queue:
                                computed = await asyncio.to_thread(_run_compute)
                        else:
                            computed = await asyncio.to_thread(_run_compute)
                        elapsed_ns = time.perf_counter_ns() - compute_start
                        tile_cache.put(geom_key, computed)
                        return computed, elapsed_ns, local_timings

                    result, flight_leader = await _singleflight(
                        _geometry_flights, geom_key, _compute_once,
                    )
                    geom, flight_compute_ns, flight_timings = result
                    if flight_leader:
                        compute_ns = flight_compute_ns
                        stage_timings.update(flight_timings)
                    # Only fire on the cold-compute path: a fast-path label here means
                    # this request actually paid for the empty-tile work (cache hits
                    # of a previously-computed transparent geometry are already counted
                    # by ``record_request`` above, not a fast-path firing now).
                    if tile_request_tracker is not None and geom.fast_path is not None:
                        tile_request_tracker.record_fast_path(geom.fast_path)

            # Versions are read before the flow/cell fetches so a mid-flight
            # pipeline swap keys the rendered tile conservatively; lookups
            # always use the current version, so stale entries become
            # unreachable on the next request.
            flow_v = nowcast_store.flow_version if nowcast_store is not None else 0
            cells_v = storm_cell_store.cells_version if storm_cell_store is not None else 0
            lightning_fp = "0"
            if eff_lightning and lightning_store is not None:
                # Reader-side refresh from the pipeline's on-disk artifact
                # (stat-guarded; never raises).  The overlay key below folds a
                # CONTENT fingerprint of this tile's slot strikes, not the live
                # store version - see the attach block.
                await lightning_store.maybe_reload()

            flow_regions = None
            nwp_flow = None
            if arrow_style:
                if nowcast_store is not None:
                    flow_regions = await nowcast_store.get_flows() or None
                    nwp_flow = await nowcast_store.get_nwp_flow()

            cells_by_region = None
            cell_counts = None
            if cell_style and storm_cell_store is not None:
                # Only show cells on the frame the detection actually ran on --
                # showing current-detected cells on past or nowcast frames is
                # misleading (the cells represent "what storms are detected RIGHT
                # NOW", not historical positions).
                if timestamp == storm_cell_store.detected_at_timestamp:
                    cells_by_region = await storm_cell_store.get_cells() or None
                    cell_counts = await storm_cell_store.get_counts() or None

            flash_points = None
            if eff_lightning and lightning_store is not None:
                # Ruling 4: strikes appear in the frames they happened in.
                # Frame ``timestamp`` draws its own 10-minute slot
                # ``(T-600, T]`` - the lower edge is exclusive so a strike
                # exactly on a frame boundary belongs to the earlier frame
                # only (no double-show), the upper edge inclusive.  Slots
                # older than MAX_AGE age out of the store and the frame
                # renders plain; late-fetched strikes bump the fingerprint
                # below so the tile re-renders once with the complete slot.
                west, south, east, north = tile_bounds(z, xi, yi)
                flash_points = lightning_store.points_in(
                    south, north, west, east,
                    since_s=timestamp - _LIGHTNING_SLOT_S + 1,
                    until_s=timestamp,
                )

            # Effective overlay styles as actually passed to ``present_tile``:
            # an arrows/cells/lightning request degrades to plain when no
            # flow/cell/flash data is available for this request.
            eff_arrow = arrow_style if (flow_regions or nwp_flow is not None) else ""
            eff_cells = cell_style if cells_by_region else ""
            eff_lightning = (
                eff_lightning
                if (flash_points is not None and len(flash_points))
                else ""
            )
            # Deterministic content fingerprint of this tile's slot strikes:
            # folds into the overlay cache keys below so a slot re-renders
            # only when its strike content changes.  Identical points always
            # yield identical bytes; a reload with the same content stays a
            # cache hit (unlike a live store-version key).
            lightning_fp = (
                f"{len(flash_points)}-{int(flash_points['time_s'].max())}"
                if eff_lightning and flash_points is not None and len(flash_points)
                else "0"
            )

            if is_plain or not (eff_arrow or eff_cells or eff_lightning):
                # An overlay request with no flow/cell data available also lands
                # here - it falls through to the exact plain present path (same
                # present_key, same cache entry) rather than creating a duplicate.
                if geom.fast_path is not None:
                    # Inline serve: a fully transparent tile's encoded bytes are
                    # a process constant per (tile_size, ext), so skip the
                    # present-pool thread hop and the per-request SHA-256 (the
                    # dominant global request class).  The entry is primed into
                    # the present cache so repeats hit the early-serve path
                    # above.  present_ns stays None - no present stage ran - and
                    # the shared-store publish is skipped too: a transparent
                    # constant costs nothing for any worker to regenerate
                    # locally, so publishing it would only churn the shared
                    # volume.
                    memo_key = (tile_size, ext)
                    memoized = _TRANSPARENT_RENDER_MEMO.get(memo_key)
                    if memoized is None:
                        tile_bytes = _transparent_tile(tile_size, ext)
                        etag = compute_etag(tile_bytes)
                        _TRANSPARENT_RENDER_MEMO[memo_key] = (tile_bytes, etag)
                    else:
                        tile_bytes, etag = memoized
                    tile_cache.put(present_key, CachedRender(data=tile_bytes, etag=etag))
                else:
                    cached = tile_cache.get(present_key)
                    if isinstance(cached, CachedRender):
                        tile_bytes = cached.data
                        etag = cached.etag
                    else:
                        present_start = time.perf_counter_ns()
                        tile_bytes, etag = await _present_tile_async(
                            geom,
                            color_scheme=color,
                            fmt=ext,
                            display_min_dbz=display_min_dbz,
                            arrow_style=eff_arrow,
                            flow_regions=flow_regions,
                            frame_regions=frame.regions if frame is not None else None,
                            enabled_regions=enabled_regions,
                            nwp_flow=nwp_flow,
                            nwp_chain=nwp_chain,
                            frame_timestamp=timestamp,
                            z=z, x=xi, y=yi,
                            cell_style=eff_cells,
                            cells_by_region=cells_by_region,
                            cell_counts=cell_counts,
                            stage_timings=stage_timings,
                            lightning_style=eff_lightning,
                            flash_points=flash_points,
                        )
                        present_ns = time.perf_counter_ns() - present_start
                        tile_cache.put(present_key, CachedRender(data=tile_bytes, etag=etag))
                        # Publish the fresh encode to the shared store for the other
                        # workers, fire-and-forget so the response never waits on the
                        # shared-volume write; the set holds references so tasks
                        # can't be GC'd mid-flight.  Never fires for nowcast tiles
                        # (their timestamp has no frame version).  A version bump
                        # between lookup and publish writes a stale entry, but the
                        # render worker's poller detects the bump within one poll
                        # interval (~1 s) and ``invalidate_timestamp`` sweeps every
                        # key for that timestamp, so the stale window is bounded by
                        # the poll cadence (pruning covers orphaned entries after
                        # eviction).
                        if shared_tile_store is not None and frame_store is not None:
                            version = frame_store.frame_version(timestamp)
                            if version is not None:
                                key = _shared_tile_key(
                                    timestamp, version, z, xi, yi, tile_size,
                                    smooth, snow, color, ext, display_min_dbz,
                                )
                                if io_executor is not None:
                                    loop = asyncio.get_running_loop()
                                    task = asyncio.ensure_future(
                                        loop.run_in_executor(io_executor, shared_tile_store.publish, key, tile_bytes)
                                    )
                                else:
                                    task = asyncio.ensure_future(
                                        asyncio.to_thread(shared_tile_store.publish, key, tile_bytes)
                                    )
                                _pending_shared_publishes.add(task)
                                task.add_done_callback(_pending_shared_publishes.discard)
            else:
                # Overlay tiles are cached and shared under flow/cells-
                # versioned keys, so staleness is bounded by the state poll
                # interval (~1 s) plus publish lag - the same guarantee the
                # nowcast overlay cache already had.  The flow/cells
                # versions re-key the entry when the pipeline regenerates
                # flows/detections (the poller still sweeps nowcast
                # timestamps per cycle as before), and past-frame overlay
                # tiles are now cached too - previously re-rendered per
                # request.
                overlay_key = present_key + (
                    eff_arrow, eff_cells, flow_v, cells_v, eff_lightning, lightning_fp,
                )
                cached = tile_cache.get(overlay_key)
                if isinstance(cached, CachedRender):
                    tile_bytes = cached.data
                    etag = cached.etag
                else:
                    # Shared-store lookup: past-frame overlays only (a
                    # nowcast timestamp has no frame version and keeps the
                    # in-worker-only cache).  Same executor pattern as the
                    # plain path.
                    ov_hit = None
                    if shared_tile_store is not None and frame_store is not None:
                        version = frame_store.frame_version(timestamp)
                        if version is not None:
                            ov_key = _shared_overlay_key(
                                timestamp, version, flow_v, cells_v, z, xi, yi,
                                tile_size, smooth, snow, color, ext,
                                eff_arrow, eff_cells, lightning_fp, eff_lightning,
                                display_min_dbz=display_min_dbz,
                            )
                            if io_executor is not None:
                                loop = asyncio.get_running_loop()
                                ov_hit = await loop.run_in_executor(
                                    io_executor, _shared_get_and_hash, shared_tile_store, ov_key,
                                )
                            else:
                                ov_hit = await asyncio.to_thread(_shared_get_and_hash, shared_tile_store, ov_key)
                    if ov_hit is not None:
                        tile_bytes, etag = ov_hit
                        tile_cache.put(overlay_key, CachedRender(data=tile_bytes, etag=etag))
                    else:
                        present_start = time.perf_counter_ns()
                        tile_bytes, etag = await _present_tile_async(
                            geom,
                            color_scheme=color,
                            fmt=ext,
                            display_min_dbz=display_min_dbz,
                            arrow_style=eff_arrow,
                            flow_regions=flow_regions,
                            frame_regions=frame.regions if frame is not None else None,
                            enabled_regions=enabled_regions,
                            nwp_flow=nwp_flow,
                            nwp_chain=nwp_chain,
                            frame_timestamp=timestamp,
                            z=z, x=xi, y=yi,
                            cell_style=eff_cells,
                            cells_by_region=cells_by_region,
                            cell_counts=cell_counts,
                            stage_timings=stage_timings,
                            lightning_style=eff_lightning,
                            flash_points=flash_points,
                        )
                        present_ns = time.perf_counter_ns() - present_start
                        tile_cache.put(overlay_key, CachedRender(data=tile_bytes, etag=etag))
                        # Publish the fresh encode to the shared store for the
                        # other workers, fire-and-forget so the response never
                        # waits on the shared-volume write; the set holds
                        # references so tasks can't be GC'd mid-flight.  Past
                        # frames only (a nowcast timestamp has no frame
                        # version).  A version bump between lookup and publish
                        # writes a stale entry, but the flow/cells versions in
                        # the key make it unreachable as soon as the next
                        # request reads the current versions.
                        if shared_tile_store is not None and frame_store is not None:
                            version = frame_store.frame_version(timestamp)
                            if version is not None:
                                ov_key = _shared_overlay_key(
                                    timestamp, version, flow_v, cells_v, z, xi, yi,
                                    tile_size, smooth, snow, color, ext,
                                    eff_arrow, eff_cells, lightning_fp, eff_lightning,
                                    display_min_dbz=display_min_dbz,
                                )
                                if io_executor is not None:
                                    loop = asyncio.get_running_loop()
                                    task = asyncio.ensure_future(
                                        loop.run_in_executor(io_executor, shared_tile_store.publish, ov_key, tile_bytes)
                                    )
                                else:
                                    task = asyncio.ensure_future(
                                        asyncio.to_thread(shared_tile_store.publish, ov_key, tile_bytes)
                                    )
                                _pending_shared_publishes.add(task)
                                task.add_done_callback(_pending_shared_publishes.discard)

    # Historical frames are immutable once backfill is complete — cache them
    # for their full 2-hour lifetime.  Latest and nowcast frames still evolve.
    timestamps = await _latest_timestamps_cached()
    latest_ts = max(timestamps) if timestamps else None
    max_age = 7200 if (latest_ts is not None and timestamp < latest_ts) else 300

    # Request latency: the request is always counted; compute/present only
    # when that stage actually ran (None on cache hits).
    if tile_request_tracker is not None:
        tile_request_tracker.record_latency(
            time.perf_counter_ns() - t0, compute_ns, present_ns,
            stages_ns=stage_timings,
        )

    return conditional_response(
        request=request,
        body=tile_bytes,
        etag=etag,
        content_type=_content_type(ext),
        max_age=max_age,
        extra_headers={"X-Frame-Timestamp": str(timestamp)},
    )


async def _coverage_window(
    request: Request, size: int, z: int, lat: float, lon: float,
) -> Response:
    """Lat/lon-centered window variant of the coverage route.

    Stitches per-tile coverage RGBA arrays (``compute_coverage_rgba``)
    onto a ``tile_size`` x ``tile_size`` canvas centered on the given
    lat/lon point.  No component-level caching in v1 - the window is
    recomputed per unique origin and cached whole under a ``"cov"``
    namespaced key.
    """
    tile_size = 512 if size >= 512 else 256
    px0, py0 = window_origin(lat, lon, z, tile_size)

    frame = await frame_store.get_latest_frame()
    if frame is None:
        raise HTTPException(status_code=503, detail="No radar data available")

    cache_key = ("cov", frame.timestamp, "win", z, px0, py0, tile_size)
    cached = tile_cache.get(cache_key)
    if cached is not None:
        if isinstance(cached, CachedRender):
            tile_bytes = cached.data
            etag = cached.etag
        else:
            # Legacy raw-bytes entry (pre-ETag cache format).
            tile_bytes = cached
            etag = compute_etag(cached)
        return conditional_response(
            request=request,
            body=tile_bytes,
            etag=etag,
            content_type="image/png",
            max_age=300,
        )

    keys: list[tuple[int, int]] = list(dict.fromkeys(
        (s.tx, s.ty)
        for s in window.covered_tiles(z, px0, py0, tile_size, tile_size)
    ))
    rgbas = await asyncio.gather(*[
        asyncio.to_thread(
            compute_coverage_rgba,
            frame_regions=frame.regions,
            z=z, x=tx, y=ty,
            tile_size=tile_size,
            enabled_regions=enabled_regions,
        )
        for tx, ty in keys
    ])
    canvas = window.stitch_coverage(dict(zip(keys, rgbas)), z, px0, py0, tile_size)

    if not canvas.any():
        tile_bytes = _transparent_tile(tile_size, "png")
    else:
        img = Image.fromarray(canvas, "RGBA")
        tile_bytes = _encode_image(img, "png")
    etag = compute_etag(tile_bytes)
    tile_cache.put(cache_key, CachedRender(data=tile_bytes, etag=etag))

    return conditional_response(
        request=request,
        body=tile_bytes,
        etag=etag,
        content_type="image/png",
        max_age=300,
    )


@router.get("/v2/coverage/0/{size}/{z}/{x}/{y}/0/0_0.png")
async def coverage_tile(
    request: Request,
    size: int = Path(ge=256, le=512),
    z: int = Path(ge=0),
    x: str = Path(...),
    y: str = Path(...),
) -> Response:
    """Coverage tile showing where radar data exists."""
    if z > settings.max_zoom:
        raise HTTPException(status_code=400, detail=f"Zoom {z} exceeds max {settings.max_zoom}")

    mode, xi, yi, lat, lon = _parse_tile_or_window_coords(x, y)
    if mode == "window":
        return await _coverage_window(request, size, z, lat, lon)

    max_tiles = 2**z
    if xi >= max_tiles or yi >= max_tiles:
        raise HTTPException(status_code=400, detail="Tile coordinates out of range")

    tile_size = 512 if size >= 512 else 256

    frame = await frame_store.get_latest_frame()
    if frame is None:
        raise HTTPException(status_code=503, detail="No radar data available")

    # Cache the encoded coverage tile bytes keyed on the content that
    # determines them: the latest frame's timestamp + viewport.  The
    # endpoint is always PNG (fixed URL), so the format is constant and
    # needs no key element.  The "cov" namespace prefix mirrors the
    # satellite endpoint's "sat" keys - it can't collide with the radar
    # geometry/present keys (which start with the int timestamp), and it
    # deliberately sits outside ``invalidate_timestamp`` (which sweeps
    # by ``key[0] == timestamp``): coverage tracks only the latest frame,
    # so a new frame re-keys the entries and the old ones age out through
    # the LRU, same as satellite.  ``enabled_regions`` is fixed at
    # startup, so it's not in the key (the radar geometry path treats it
    # the same way).
    cache_key = ("cov", frame.timestamp, z, xi, yi, tile_size)
    cached = tile_cache.get(cache_key)
    if cached is not None:
        if isinstance(cached, CachedRender):
            tile_bytes = cached.data
            etag = cached.etag
        else:
            # Legacy raw-bytes entry (pre-ETag cache format).
            tile_bytes = cached
            etag = compute_etag(cached)
        return conditional_response(
            request=request,
            body=tile_bytes,
            etag=etag,
            content_type="image/png",
            max_age=300,
        )

    tile_bytes = await asyncio.to_thread(
        render_coverage_tile,
        frame_regions=frame.regions,
        z=z, x=xi, y=yi,
        tile_size=tile_size,
        enabled_regions=enabled_regions,
    )

    etag = compute_etag(tile_bytes)
    tile_cache.put(cache_key, CachedRender(data=tile_bytes, etag=etag))

    return conditional_response(
        request=request,
        body=tile_bytes,
        etag=etag,
        content_type="image/png",
        max_age=300,
    )


@router.get("/v2/satellite-lw/{timestamp}/512/{z}/{x}/{y}.deflate")
async def satellite_lw_tile(
    timestamp: int, z: int = Path(ge=0, le=3), x: int = Path(ge=0), y: int = Path(ge=0),
) -> Response:
    """Return one nominal GMGSI LW hour. Never use VIS or a nearby hour."""
    if not 0 < timestamp <= 0xFFFFFFFF or timestamp % 3600 or max(x, y) >= 2**z:
        raise HTTPException(status_code=400, detail="Invalid GMGSI hour or tile")
    lw = satellite_grids.get("gmgsi_lw_grid") if satellite_grids else None
    if lw is None:
        raise HTTPException(status_code=503, detail="GMGSI LW unavailable")
    body = await asyncio.to_thread(lw.exact_tile, timestamp, z, x, y)
    if body is None:
        raise HTTPException(status_code=410, detail="Missing GMGSI LW hour")
    return Response(
        content=body, media_type="application/octet-stream",
        headers={"Cache-Control": "private, max-age=300"},
    )


@router.get("/v2/satellite/{timestamp}/{size}/{z}/{x}/{y}/0/0_0.{ext}")
async def satellite_tile(
    request: Request,
    timestamp: int,
    size: int = Path(ge=256, le=512),
    z: int = Path(ge=0),
    x: int = Path(ge=0),
    y: int = Path(ge=0),
    ext: str = Path(pattern=r"^(png|webp)$"),
) -> Response:
    """Real satellite imagery tile, backed by NOAA GMGSI.

    Backing renderer is picked per request: the VIS-over-LW composite
    when both channels have ingested frames (the production path during
    Phase 2+), or the stand-alone LW renderer when only longwave IR is
    loaded.  When the satellite layer is disabled or neither channel has
    any frames yet, returns 503.
    """
    if z > settings.max_zoom:
        raise HTTPException(status_code=400, detail=f"Zoom {z} exceeds max {settings.max_zoom}")

    max_tiles = 2**z
    if x >= max_tiles or y >= max_tiles:
        raise HTTPException(status_code=400, detail="Tile coordinates out of range")

    tile_size = 512 if size >= 512 else 256

    # Backing selection: composite when both channels loaded, LW-only
    # otherwise, 503 if nothing's ready.
    gmgsi_lw = satellite_grids.get("gmgsi_lw_grid") if satellite_grids else None
    gmgsi_vis = satellite_grids.get("gmgsi_vis_grid") if satellite_grids else None
    has_lw = gmgsi_lw is not None and bool(gmgsi_lw.timestamps)
    has_vis = gmgsi_vis is not None and bool(gmgsi_vis.timestamps)

    if has_lw and has_vis:
        backing = "gmgsi_composite"
    elif has_lw:
        backing = "gmgsi_lw"
    else:
        raise HTTPException(status_code=503, detail="Satellite data not available")

    if timestamp == 0:
        # Same "0 = latest" alias as the radar route: resolve before the
        # cache-key construction and max-age bucket below so alias
        # requests key and cache exactly like the canonical URL.
        timestamp = max(gmgsi_lw.timestamps)

    # Older-than-latest frames are immutable; give them a long max-age.
    # Computed before the lookup so cache hits get the same semantics.
    sat_timestamps = gmgsi_lw.timestamps
    latest_sat_ts = max(sat_timestamps) if sat_timestamps else None
    max_age = 7200 if (latest_sat_ts is not None and timestamp < latest_sat_ts) else 300

    # Distinct cache keys per backing so a runtime swap (e.g. VIS ingest
    # catching up after restart) doesn't serve stale composites.
    cache_key = ("sat", backing, timestamp, z, x, y, tile_size, ext)
    cached = tile_cache.get(cache_key)
    if cached is not None:
        if isinstance(cached, CachedRender):
            tile_bytes = cached.data
            etag = cached.etag
        else:
            # Legacy raw-bytes entry (pre-ETag cache format).
            tile_bytes = cached
            etag = compute_etag(cached)
        return conditional_response(
            request=request,
            body=tile_bytes,
            etag=etag,
            content_type=_content_type(ext),
            max_age=max_age,
            extra_headers={"X-Frame-Timestamp": str(timestamp)},
        )

    if backing == "gmgsi_composite":
        tile_bytes = await asyncio.to_thread(
            render_gmgsi_composite_tile,
            lw_source=gmgsi_lw,
            vis_source=gmgsi_vis,
            z=z, x=x, y=y,
            tile_size=tile_size,
            timestamp=timestamp,
            fmt=ext,
        )
    else:
        tile_bytes = await asyncio.to_thread(
            render_gmgsi_tile,
            source=gmgsi_lw,
            z=z, x=x, y=y,
            tile_size=tile_size,
            timestamp=timestamp,
            fmt=ext,
        )
    etag = compute_etag(tile_bytes)

    tile_cache.put(cache_key, CachedRender(data=tile_bytes, etag=etag))

    return conditional_response(
        request=request,
        body=tile_bytes,
        etag=etag,
        content_type=_content_type(ext),
        max_age=max_age,
        extra_headers={"X-Frame-Timestamp": str(timestamp)},
    )


# ---------------------------------------------------------------------------
# Alert helpers
# ---------------------------------------------------------------------------

def _parse_cap_time(value: str) -> int | None:
    """Parse CAP ISO 8601 time string to Unix epoch."""
    if not value:
        return None
    try:
        return int(datetime.fromisoformat(value).timestamp())
    except (ValueError, TypeError):
        return None


def _alert_not_expired(alert, now_utc: int) -> bool:
    """Check if alert has not expired. Returns True for alerts without expires field."""
    expires = _parse_cap_time(alert.expires)
    return expires is None or expires > now_utc


@router.get("/v2/alerts", response_model=AlertsResponse)
async def get_alerts(
    lat: float | None = Query(None, ge=-90, le=90, description="Latitude for point lookup"),
    lon: float | None = Query(None, ge=-180, le=180, description="Longitude for point lookup"),
    bbox: str | None = Query(None, description="Bounding box: west,south,east,north"),
    simplify: float = Query(1000.0, ge=0, description="Polygon simplification tolerance in meters (0=off)"),
):
    """Weather alerts as GeoJSON FeatureCollection.

    - No params: all active alerts worldwide.
    - lat+lon: alerts containing that point.  Zone-based alerts (e.g.
      Tornado Watches) are resolved to zone polygons at ingest, so every
      alert is visible in point lookups without any per-request NWS query.
    - bbox: alerts intersecting the bounding box (polygon-only).
    """
    if not alerts_enabled or alerts_store is None:
        raise HTTPException(status_code=503, detail="Alerts not available")

    alerts = alerts_store.alerts

    # Filter by point
    if lat is not None and lon is not None:
        from shapely.geometry import Point
        point = Point(lon, lat)
        alerts = [a for a in alerts if a.polygon is not None and a.polygon.intersects(point)]
    # Filter by bbox
    elif bbox is not None:
        parts = bbox.split(",")
        if len(parts) != 4:
            raise HTTPException(status_code=400, detail="bbox must be: west,south,east,north")
        try:
            w, s, e, n = map(float, parts)
        except ValueError:
            raise HTTPException(status_code=400, detail="bbox values must be numeric")
        if w < -180 or e > 180 or s < -90 or n > 90 or w > e or s > n:
            raise HTTPException(status_code=400, detail="bbox values out of range")
        from shapely.geometry import box
        bbox_poly = box(w, s, e, n)
        alerts = [a for a in alerts if a.polygon is not None and a.polygon.intersects(bbox_poly)]

    # Expiry filter
    now_utc = int(time.time())
    alerts = [a for a in alerts if _alert_not_expired(a, now_utc)]

    # Build GeoJSON features from WMO alerts
    deg_per_meter = simplify / 111_000.0 if simplify > 0 else 0.0
    from shapely.geometry import mapping
    from shapely.ops import unary_union
    from shapely.errors import GEOSException
    features: list[GeoJSONFeature] = []

    # Multi-area CAP alerts (Bulgaria, Romania, France, ...) arrive as many
    # AlertEntry objects sharing one url, each with its own region polygon.
    # Group by url and union the group's polygons so one feature carries the
    # full footprint instead of only the first region's polygon.
    by_uri: dict[str, list] = {}
    for alert in alerts:
        by_uri.setdefault(alert.url, []).append(alert)

    for group in by_uri.values():
        first = group[0]
        # Repair at the request boundary: an invalid polygon reaching the
        # union raises GEOSException (TopologyException) and 500s the whole
        # endpoint. The store enforces validity at insert/snapshot load;
        # this guards any geometry that slips past those chokepoints.
        polygons = [
            p for p in (
                ensure_valid_polygon(a.polygon)
                for a in group
                if a.polygon is not None
            )
            if p is not None
        ]
        geom = None
        if polygons:
            try:
                geom = unary_union(polygons)
            except GEOSException:
                geom = polygons[0]
            if deg_per_meter > 0 and geom is not None:
                try:
                    geom = geom.simplify(deg_per_meter, preserve_topology=True)
                except GEOSException:
                    pass  # ship unsimplified rather than fail the request

        regions: list[str] = []
        for a in group:
            if a.area_desc and a.area_desc not in regions:
                regions.append(a.area_desc)

        features.append(
            GeoJSONFeature(
                type="Feature",
                properties=AlertProperties(
                    title=first.event,
                    severity=first.severity,
                    time=_parse_cap_time(first.effective),
                    expires=_parse_cap_time(first.expires),
                    description=first.description,
                    regions=regions,
                    uri=first.url,
                ),
                geometry=mapping(geom) if geom is not None else None,
            )
        )

    return AlertsResponse(type="FeatureCollection", features=features)


# ---------------------------------------------------------------------------
# Storm-cell helpers
# ---------------------------------------------------------------------------

@router.get("/v2/storm-cells")
async def get_storm_cells_rest(
    lat: float | None = Query(None, ge=-90, le=90, description="Latitude for point lookup"),
    lon: float | None = Query(None, ge=-180, le=180, description="Longitude for point lookup"),
    radius_km: float = Query(100.0, ge=0, le=2000, description="Search radius in kilometres (used only with lat/lon)"),
    format: str = Query("geojson", pattern="^(geojson|json)$", description="Response format"),
):
    """Detected storm cells as a GeoJSON FeatureCollection (or raw JSON).

    - No lat/lon: all detected cells worldwide.
    - lat + lon: cells within ``radius_km`` of the point (both must be
      provided together, otherwise ``400``).
    - ``format=json``: raw cell dicts plus the store's ``generated_at``.

    Reuses the MCP ``get_storm_cells`` query logic (pixel->lat/lon
    conversion, NaN motion -> null).  The import is deferred inside the
    body on purpose: a top-level import would create a cycle
    (routes -> mcp.tools -> mcp.alerts_query -> routes).
    """
    if storm_cell_store is None:
        raise HTTPException(status_code=503, detail="Storm cells not available")

    if (lat is None) != (lon is None):
        raise HTTPException(status_code=400, detail="lat and lon must be provided together")

    # Deferred import: routes -> mcp.tools -> mcp.alerts_query -> routes
    # would be a cycle at module level.
    from librewxr.mcp.tools import get_storm_cells as query_storm_cells

    snapshot = await storm_cell_store.snapshot()
    cells = await query_storm_cells(snapshot, lat, lon, radius_km)
    timing = {
        "generated_at": int(snapshot.last_updated) or None,
        "detected_at": snapshot.detected_at_timestamp or None,
    }

    if format == "json":
        return StormCellsData(
            **timing,
            cells=cells,
        )

    features: list[StormCellFeature] = []
    for cell in cells:
        features.append(
            StormCellFeature(
                type="Feature",
                properties=StormCellProperties(**{
                    key: value
                    for key, value in cell.items()
                    if key not in ("lat", "lon")
                }),
                geometry={
                    "type": "Point",
                    "coordinates": [cell["lon"], cell["lat"]],
                },
            )
        )

    return StormCellsResponse(type="FeatureCollection", features=features, **timing)


# ---------------------------------------------------------------------------
# Lightning
# ---------------------------------------------------------------------------

@router.get("/v2/lightning", response_model=LightningResponse)
async def get_lightning(
    lat: float | None = Query(None, ge=-90, le=90, description="Latitude for point lookup"),
    lon: float | None = Query(None, ge=-180, le=180, description="Longitude for point lookup"),
    radius_km: float = Query(25.0, ge=0, le=2000, description="Search radius in kilometres (used only with lat/lon)"),
    bbox: str | None = Query(None, description="Bounding box: west,south,east,north"),
    minutes: float = Query(30.0, ge=0, description="Look-back window in minutes (clamped to LIBREWXR_LIGHTNING_MAX_AGE)"),
    limit: int | None = Query(None, ge=0, description="Maximum strikes to return, newest first (default: full window)"),
) -> LightningResponse:
    """Recent GOES GLM lightning strikes as a GeoJSON FeatureCollection.

    - No params: every strike in the held window (see the size note below).
    - lat + lon: strikes within ``radius_km`` of the point (both must be
      provided together, otherwise ``400``).  ``bbox`` is ignored when a
      point is supplied.
    - bbox: strikes inside ``west,south,east,north``.

    ``minutes`` is clamped to ``LIBREWXR_LIGHTNING_MAX_AGE`` (the store's
    retention).  ``limit`` returns the newest strikes first.

    Response-size note: during severe outbreaks the no-args mode can be
    very large -- prefer ``bbox`` or ``lat``+``lon``+``radius_km`` (with
    ``minutes``) to narrow the query, and use ``limit`` to cap a large
    window.

    Reuses the MCP ``get_recent_lightning`` pure query function.  The
    import is deferred inside the body on purpose: a top-level import would
    create a cycle (routes -> mcp.tools -> mcp.alerts_query -> routes).
    """
    if not settings.lightning_enabled or lightning_store is None:
        raise HTTPException(status_code=503, detail="Lightning not available")

    if (lat is None) != (lon is None):
        raise HTTPException(status_code=400, detail="lat and lon must be provided together")

    # Parse/validate bbox exactly like /v2/alerts -- and only when the point
    # filter is not in effect, so a supplied lat+lon silently wins.
    bbox_tuple: tuple[float, float, float, float] | None = None
    if bbox is not None and not (lat is not None and lon is not None):
        parts = bbox.split(",")
        if len(parts) != 4:
            raise HTTPException(status_code=400, detail="bbox must be: west,south,east,north")
        try:
            w, s, e, n = map(float, parts)
        except ValueError:
            raise HTTPException(status_code=400, detail="bbox values must be numeric")
        if w < -180 or e > 180 or s < -90 or n > 90 or w > e or s > n:
            raise HTTPException(status_code=400, detail="bbox values out of range")
        bbox_tuple = (w, s, e, n)

    # Deferred import: routes -> mcp.tools -> mcp.alerts_query -> routes
    # would be a cycle at module level.
    from librewxr.mcp.tools import get_recent_lightning as query_lightning

    strikes = await query_lightning(
        lightning_store, lat, lon, radius_km, bbox_tuple, minutes, limit,
    )

    features: list[LightningFeature] = []
    for s in strikes:
        features.append(
            LightningFeature(
                type="Feature",
                properties=LightningProperties(
                    utc=s["utc"],
                    energy=s["energy"],
                    satellite=s["satellite"],
                ),
                geometry={
                    "type": "Point",
                    "coordinates": [s["lon"], s["lat"]],
                },
            )
        )

    return LightningResponse(type="FeatureCollection", features=features)
