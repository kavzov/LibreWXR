"""Motion tiles for radar data clients (docs/radar-data-tiles.md, "Motion").

A motion tile tells a WebGL client how far each point of a radar data tile
moves between two neighbouring frames, so the client can advect both frames
towards each other instead of cross-fading two copies of a moving cell.

The vectors are the pipeline's own per-region optical flows (the flows the
nowcast extrapolates with), kept per frame pair in ``NowcastStore``'s motion
ring. No optical flow runs per request: a tile only maps the stored region
flow into Web Mercator tile pixels.

Layout: ``MOTION_TILE_SIZE`` px square RGBA PNG covering the same ground as
the data tile ``z/x/y``. R and G hold the displacement from the older to the
newer frame in pixels of a 256 px data tile of the same zoom (R: +x east,
G: +y south), ``int8-rg`` with a 0.25 px step and bias 128, like
``wind_uv``. Longer vectors keep their direction (``VectorDataCodec``).
A = 255 where the motion is known (zero outside radar regions: model fill
does not move), A = 0 where a radar region has no flow for this pair.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from librewxr.data.coverage import sample_coverage
from librewxr.data.regions import RegionDef
from librewxr.tiles.coordinates import _laea_forward, _tmerc_forward
from librewxr.tiles.radar_data import RADAR_DATA_TILE_SIZE, encode_data_png
from librewxr.tiles.weather_data import VectorDataCodec

MOTION_TILE_SIZE = 64
MOTION_STEP = 0.25
MOTION_CODEC = VectorDataCodec(scale=MOTION_STEP)
# Finite-difference offset for the region-grid Jacobian, in data tile px.
_JACOBIAN_STEP = 0.5
# Below this |det| (region px² per tile px²) the map is degenerate.
_MIN_DETERMINANT = 1e-9


@dataclass(frozen=True)
class RegionMotion:
    """One region's flow for one frame pair.

    ``flow`` is the ring's reduced field (``(h, w, 2)``: column, row) in
    full-resolution region pixels per ring interval; ``shape`` is the full
    region grid; ``factor`` the number of intervals the pair spans.
    """

    flow: np.ndarray
    shape: tuple[int, int]
    factor: float


def _tile_lonlat(z: int, x: int, y: int, px: np.ndarray, py: np.ndarray):
    """Longitude/latitude of data tile pixel coordinates (256 px tile)."""
    n = 2**z
    lon = (x + px / RADAR_DATA_TILE_SIZE) / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * (y + py / RADAR_DATA_TILE_SIZE) / n))))
    return lon, lat


def _region_coords(region: RegionDef, lon: np.ndarray, lat: np.ndarray):
    """Fractional (column, row) of points in a region's grid, unclipped."""
    if region.proj == "laea":
        gx, gy = _laea_forward(lon, lat, region)
    elif region.proj == "tmerc":
        gx, gy = _tmerc_forward(lon, lat, region)
    else:
        ps_y = region.pixel_size_y if region.pixel_size_y > 0 else region.pixel_size
        return (lon - region.west) / region.pixel_size, (region.north - lat) / ps_y
    return (gx - region.grid_x_min) / region.grid_scale, (region.grid_y_max - gy) / region.grid_scale


def _sample_flow(motion: RegionMotion, col: np.ndarray, row: np.ndarray):
    """Bilinear flow at full-resolution region coordinates (as cv2.resize maps)."""
    flow = np.asarray(motion.flow, dtype=np.float32)
    fh, fw = flow.shape[:2]
    full_h, full_w = motion.shape
    map_x = ((col + 0.5) * fw / full_w - 0.5).astype(np.float32)
    map_y = ((row + 0.5) * fh / full_h - 0.5).astype(np.float32)
    sampled = cv2.remap(
        flow, map_x, map_y, interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return sampled[..., 0].astype(np.float64), sampled[..., 1].astype(np.float64)


def motion_vectors(
    regions: list[tuple[RegionDef, RegionMotion | None]],
    z: int, x: int, y: int,
    size: int = MOTION_TILE_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Displacement (dx, dy) in data tile px and the known mask of a tile.

    ``regions`` is in compositing priority order (finest first, as
    ``overlapping_regions`` returns them) and lists only regions with data
    in the newer frame; ``None`` marks a region without a flow for the pair.
    A pixel belongs to the first region whose coverage covers it, like the
    compositor; pixels no region covers keep zero motion.
    """
    centres = (np.arange(size, dtype=np.float64) + 0.5) * (RADAR_DATA_TILE_SIZE / size)
    px, py = np.meshgrid(centres, centres)
    dx = np.zeros((size, size), dtype=np.float64)
    dy = np.zeros((size, size), dtype=np.float64)
    known = np.ones((size, size), dtype=bool)
    if not regions:
        return dx, dy, known
    lon, lat = _tile_lonlat(z, x, y, px, py)
    lon_x, lat_x = _tile_lonlat(z, x, y, px + _JACOBIAN_STEP, py)
    lon_y, lat_y = _tile_lonlat(z, x, y, px, py + _JACOBIAN_STEP)
    claimed = np.zeros((size, size), dtype=bool)
    for region, motion in regions:
        mine = sample_coverage(region.name, lat, lon) & ~claimed
        if not mine.any():
            continue
        claimed |= mine
        if motion is None or motion.factor == 0.0:
            known[mine] = motion is not None
            continue
        col, row = _region_coords(region, lon, lat)
        col_x, row_x = _region_coords(region, lon_x, lat_x)
        col_y, row_y = _region_coords(region, lon_y, lat_y)
        # Region pixels per data tile pixel: [[dcol/dx, dcol/dy], [drow/dx, drow/dy]].
        a = (col_x - col) / _JACOBIAN_STEP
        b = (col_y - col) / _JACOBIAN_STEP
        c = (row_x - row) / _JACOBIAN_STEP
        d = (row_y - row) / _JACOBIAN_STEP
        det = a * d - b * c
        fx, fy = _sample_flow(motion, col, row)
        fx *= motion.factor
        fy *= motion.factor
        good = mine & (np.abs(det) > _MIN_DETERMINANT) & np.isfinite(fx) & np.isfinite(fy)
        safe = np.where(good, det, 1.0)
        dx = np.where(good, (d * fx - b * fy) / safe, dx)
        dy = np.where(good, (a * fy - c * fx) / safe, dy)
        known[mine & ~good] = False
    return dx, dy, known


def encode_motion_png(dx: np.ndarray, dy: np.ndarray, known: np.ndarray) -> bytes:
    rgba = MOTION_CODEC.encode(np.where(known, dx, 0.0), np.where(known, dy, 0.0))
    rgba[..., 3] = np.where(known, 255, 0).astype(np.uint8)
    return encode_data_png(rgba)


def render_radar_motion_tile(
    regions: list[tuple[RegionDef, RegionMotion | None]],
    z: int, x: int, y: int,
) -> bytes:
    return encode_motion_png(*motion_vectors(regions, z, x, y))
