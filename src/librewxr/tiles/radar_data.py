# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Numeric radar data tiles for client-side colouring and animation.

Palette radar tiles are finished, blurred pictures. A radar data tile
carries the stored reflectivity code of every pixel instead, so a WebGL
client can interpolate frames in dBZ and colour them itself::

    R = v       dBZ = v * 0.5 - 32 (the N0Q code of TileGeometry.values,
                after compositing, NWP fill / nowcast blend and the noise
                floor; v = 0 is dry), no RGBA blur
    G = flags   1 snow, 2 satellite estimate, 4 model fill, 8 nowcast;
                only set where v > 0
    B = 0
    A = 255     data (dry included); A = 0 -> no data at all, R = G = 0

Alpha is only ever 0 or 255: browsers un-premultiply canvas pixels, so any
other alpha would corrupt R and G on decode.

A frame token in the URL names the content version, which makes every
successful response immutable. Past frames are keyed by their FrameStore
content version, nowcast frames by the newest observation they were
extrapolated from; both carry the IFS model version, because pixels outside
radar coverage and the nowcast blend are sampled from the model::

    {time}-r{frame_version}m{model}          past
    {time}-n{latest}v{latest_version}m{model} nowcast

The components are ordered, so a server can tell an outdated token (410,
re-read metadata) from one it has not loaded yet (503, retry).
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
from PIL import Image

from librewxr.colors.schemes import SCHEME_NAMES, get_lut
from librewxr.data.coverage import sample_coverage
from librewxr.data.regions import REGIONS
from librewxr.tiles.coordinates import tile_pixel_latlons

# Bump on any change to the byte layout, the flags, the token grammar or the
# geometry inputs: the URLs are cached as immutable.
RADAR_DATA_FORMAT_VERSION = 1
# Content rules inside format v1 that v1 clients can ignore. Every frame
# token names it (``k{revision}``), so tiles of two revisions never share a
# URL. 1: satellite and model flags on every valid pixel, dry ones included
# (radar coverage mask). 2: smooth coverage edge (bilinear coverage margin)
# and the shorter OPERA range where the model expects snow.
RADAR_DATA_CONTENT_REVISION = 2
RADAR_DATA_TILE_SIZE = 256
RADAR_DATA_MIN_ZOOM = 0
# A z7 pixel is ~0.75 km at 52 N, finer than the 1 km OPERA grid. Clients
# overzoom z7. No z8, USCOMP included (owner, 2026-12-04): revisit only
# if US traffic becomes significant.
RADAR_DATA_MAX_ZOOM = 7
RADAR_DATA_VALUE_ENCODING = "uint8-n0q"
RADAR_DATA_DBZ_SCALE = 0.5
RADAR_DATA_DBZ_OFFSET = -32.0

FLAG_SNOW = 1
FLAG_SATELLITE = 2
FLAG_MODEL = 4
FLAG_FORECAST = 8
# Flags that say where no radar region covers a pixel; the only flags a dry
# pixel carries (content revision 1).
COVERAGE_FLAGS = FLAG_SATELLITE | FLAG_MODEL
RADAR_DATA_FLAGS = {
    "snow": FLAG_SNOW,
    "satellite": FLAG_SATELLITE,
    "model": FLAG_MODEL,
    "forecast": FLAG_FORECAST,
}

# 10-digit unix time, content revision (absent: 0), period letter, ordered
# version parts, model token.
RADAR_DATA_FRAME_PATTERN = (
    r"^\d{10}-(?:k\d{1,3})?(?:r\d{1,9}|n\d{10}v\d{1,9})"
    r"m(?:0|\d{12}g\d{1,6}c\d{1,9}|\d{12}h[0-9a-f]{8})$"
)
_FRAME_RE = re.compile(
    r"^(?P<time>\d{10})-(?:k(?P<revision>\d{1,3}))?"
    r"(?:r(?P<version>\d{1,9})|n(?P<latest>\d{10})v(?P<latest_version>\d{1,9}))"
    r"m(?:(?P<nomodel>0)"
    r"|(?P<ref>\d{12})g(?P<grid>\d{1,6})c(?P<content>\d{1,9})"
    r"|(?P<chain_ref>\d{12})h(?P<digest>[0-9a-f]{8}))$"
)
_MODEL_RE = re.compile(r"^(?P<ref>.+):g(?P<grid>\d+):c(?P<content>\d+)$")

_PNG_COMPRESS_LEVEL = 6


@dataclass(frozen=True)
class FrameToken:
    """Parsed frame token; ``order`` compares content age within a period.

    ``revision`` is the content revision (0 for tokens without ``k``); a
    lower revision is older content whatever ``order`` says.
    """

    period: str  # "past" or "nowcast"
    order: tuple[int, ...]
    time: int
    text: str
    revision: int = 0


def model_token(model_version: str | None) -> str:
    """Compact, ordered form of ``ECMWFGrid.model_version``.

    ``2026-12-04T06:00:00+00:00:g1:c3`` -> ``m202612040600g1c3``; anything
    unpublished or unparseable -> ``m0`` (sorts before every real run).
    """

    match = _MODEL_RE.match(model_version or "")
    if match is None:
        return "m0"
    digits = re.sub(r"\D", "", match["ref"])[:12]
    if len(digits) != 12:
        return "m0"
    return f"m{digits}g{int(match['grid'])}c{int(match['content'])}"


def _run_digits(value) -> str | None:
    """``YYYYMMDDHHMM`` of an ISO time / ``ECMWFGrid.model_version`` prefix."""

    if not isinstance(value, str):
        return None
    match = _MODEL_RE.match(value)
    text = match["ref"] if match is not None else value
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc)
    return parsed.strftime("%Y%m%d%H%M")


def _source_version(source) -> tuple[str, str | None, tuple]:
    """``(name, newest run, identity)`` of one NWP chain member.

    IFS carries an explicit ``model_version`` (run, grid, content); the
    regional grids are identified by their newest run and frame count,
    which changes whenever a (run, lead) frame is added or dropped.
    """

    name = type(source).__name__
    version = getattr(source, "model_version", None)
    if isinstance(version, str):
        return name, _run_digits(version), (version,)
    run = getattr(source, "latest_run_iso", None)
    count = getattr(source, "frame_count", None)
    return name, _run_digits(run), (run, count)


def chain_model_token(sources) -> str:
    """Model part of a nowcast token: every NWP source that may fill it.

    ``m{newest run YYYYMMDDHHMM}h{digest}``: the newest run of any source
    orders tokens, the digest of every source's version tells equal-order
    tokens apart. ``m0`` when no source has a run.
    """

    versions = [_source_version(source) for source in sources or ()]
    runs = [run for _name, run, _identity in versions if run is not None]
    if not runs:
        return "m0"
    digest = hashlib.sha256(
        repr(sorted((name, identity) for name, _run, identity in versions)).encode()
    ).hexdigest()[:8]
    return f"m{max(runs)}h{digest}"


_IFS_TOKEN_RE = re.compile(r"^m(?P<ref>\d{12})g(?P<grid>\d+)c(?P<content>\d+)$")


class _PinnedIFSVersion:
    """Chain member standing for a pinned IFS copy, known by its token."""

    def __init__(self, token: str):
        match = _IFS_TOKEN_RE.match(token)
        self.model_version = None
        if match is not None:
            ref = match["ref"]
            self.model_version = (
                f"{ref[:4]}-{ref[4:6]}-{ref[6:8]}T{ref[8:10]}:{ref[10:12]}:00+00:00"
                f":g{int(match['grid'])}:c{int(match['content'])}"
            )


def past_model_token(ifs_token: str, other_sources=()) -> str:
    """Model part of a past token.

    ``ifs_token`` is the IFS fill of the frame: its pinned copy
    (``RadarFrame.model.token``) or, for a frame not pinned yet, the live
    IFS. With IFS alone in the NWP chain that is the whole model part.
    Regional models (``other_sources``) are not pinned: they join the token
    with their live versions, as in ``chain_model_token``.
    """

    others = list(other_sources or ())
    if not others:
        return ifs_token
    return chain_model_token([_PinnedIFSVersion(ifs_token), *others])


def _revision_part(revision: int) -> str:
    return f"k{int(revision)}" if revision else ""


def past_frame_token(
    timestamp: int, frame_version: int, model: str,
    revision: int = RADAR_DATA_CONTENT_REVISION,
) -> str:
    return f"{timestamp}-{_revision_part(revision)}r{int(frame_version)}{model}"


def nowcast_frame_token(
    timestamp: int, latest_observation: int, latest_version: int, model: str,
    revision: int = RADAR_DATA_CONTENT_REVISION,
) -> str:
    return (
        f"{timestamp}-{_revision_part(revision)}"
        f"n{int(latest_observation)}v{int(latest_version)}{model}"
    )


def parse_frame_token(token: str) -> FrameToken | None:
    match = _FRAME_RE.match(token)
    if match is None:
        return None
    if match["nomodel"] is not None:
        model = (0, 0, 0)
    elif match["chain_ref"] is not None:
        # The digest only distinguishes; equal order + other digest -> 503.
        model = (int(match["chain_ref"]), 0, 0)
    else:
        model = (int(match["ref"]), int(match["grid"]), int(match["content"]))
    revision = int(match["revision"]) if match["revision"] is not None else 0
    if match["version"] is not None:
        return FrameToken(
            "past", (int(match["version"]), *model), int(match["time"]), token, revision
        )
    return FrameToken(
        "nowcast",
        (int(match["latest"]), int(match["latest_version"]), *model),
        int(match["time"]),
        token,
        revision,
    )


# ---------------------------------------------------------------------------
# Static per-tile provenance
# ---------------------------------------------------------------------------


def radar_provenance(
    region_names: tuple[str, ...], z: int, x: int, y: int,
    snow: np.ndarray | None = None,
) -> np.ndarray:
    """Satellite / model flag bits of a tile for the regions that have data.

    ``region_names`` must be in compositing priority order (finest first,
    as ``overlapping_regions`` returns them). A pixel belongs to the first
    region whose coverage mask covers it, exactly like the compositor's
    ``claimed`` mask; pixels no region covers are filled from the model.
    ``snow`` is the frame's coverage snow mask on the tile grid (see
    ``renderer.tile_coverage_snow``); it shrinks regions with a snow
    range, as in the compositor.  Without it the result is read-only and
    shared between frames (64 KB per tile).
    """

    if snow is None:
        return _static_radar_provenance(region_names, z, x, y)
    flags = _radar_provenance(region_names, z, x, y, snow)
    flags.setflags(write=False)
    return flags


@lru_cache(maxsize=128)
def _static_radar_provenance(
    region_names: tuple[str, ...], z: int, x: int, y: int,
) -> np.ndarray:
    flags = _radar_provenance(region_names, z, x, y, None)
    flags.setflags(write=False)
    return flags


def _radar_provenance(
    region_names: tuple[str, ...], z: int, x: int, y: int,
    snow: np.ndarray | None,
) -> np.ndarray:
    size = RADAR_DATA_TILE_SIZE
    flags = np.zeros((size, size), dtype=np.uint8)
    if region_names:
        lat, lon = tile_pixel_latlons(z, x, y, size)
        claimed = np.zeros((size, size), dtype=bool)
        for name in region_names:
            covered = sample_coverage(name, lat, lon, snow)
            region = REGIONS.get(name)
            if region is not None and region.observation_type == "satellite":
                flags[covered & ~claimed] |= FLAG_SATELLITE
            claimed |= covered
        flags[~claimed] |= FLAG_MODEL
    else:
        flags[:] = FLAG_MODEL
    return flags


def clear_radar_provenance_cache() -> None:
    _static_radar_provenance.cache_clear()


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


def _core(array: np.ndarray, pad: int, size: int) -> np.ndarray:
    if pad <= 0:
        return array
    return array[pad:pad + size, pad:pad + size]


def encode_radar_data(
    values: np.ndarray,
    snow_mask: np.ndarray | None,
    provenance: np.ndarray,
    *,
    forecast: bool,
    valid: np.ndarray | bool = True,
) -> np.ndarray:
    """Pack post-composite N0Q codes and flags into an RGBA array.

    Wet pixels carry every flag; dry pixels only the coverage flags
    (satellite, model) of their provenance.
    """

    values = np.asarray(values, dtype=np.uint8)
    rgba = np.zeros(values.shape + (4,), dtype=np.uint8)
    wet = values > 0
    flags = provenance.copy()
    if snow_mask is not None:
        flags[snow_mask] |= FLAG_SNOW
    if forecast:
        flags |= FLAG_FORECAST
    flags[~wet] &= COVERAGE_FLAGS
    valid_mask = np.broadcast_to(np.asarray(valid, dtype=bool), values.shape)
    rgba[..., 0] = np.where(valid_mask, values, 0)
    rgba[..., 1] = np.where(valid_mask, flags, 0)
    rgba[..., 3] = np.where(valid_mask, 255, 0)
    return rgba


def encode_data_png(rgba: np.ndarray) -> bytes:
    """Lossless RGBA PNG without colour-management chunks."""

    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgba), "RGBA").save(
        buffer, format="PNG", compress_level=_PNG_COMPRESS_LEVEL
    )
    return buffer.getvalue()


def constant_radar_data_png(valid: bool, flags: int = 0) -> bytes:
    """A uniformly dry tile (A = 255, G = ``flags``) or the no-data tile
    (A = 0), encoded once."""

    return _constant_radar_data_png(bool(valid), int(flags) if valid else 0)


@lru_cache(maxsize=8)
def _constant_radar_data_png(valid: bool, flags: int) -> bytes:
    size = RADAR_DATA_TILE_SIZE
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    if valid:
        rgba[..., 1] = flags
        rgba[..., 3] = 255
    return encode_data_png(rgba)


def radar_data_rgba(
    geometry,
    provenance: np.ndarray,
    *,
    forecast: bool,
    has_nwp: bool,
) -> np.ndarray | None:
    """RGBA of one geometry, or None when the tile is uniformly dry/no-data.

    ``geometry`` is a ``TileGeometry`` of size ``RADAR_DATA_TILE_SIZE``
    (computed with ``smooth=True, snow=True`` so it is shared with the
    palette tiles); its blur padding is cropped, its blur is not applied.
    """

    size = RADAR_DATA_TILE_SIZE
    if geometry.tile_size != size:
        raise ValueError(f"radar data tiles are {size} px, got {geometry.tile_size}")
    valid: np.ndarray | bool = True if has_nwp else (provenance & FLAG_MODEL) == 0
    if geometry.is_transparent:
        return None
    values = _core(geometry.values, geometry.pad, size)
    if not values.any():
        return None
    snow = None
    if geometry.snow_mask is not None:
        snow = _core(geometry.snow_mask, geometry.pad, size)
    return encode_radar_data(values, snow, provenance, forecast=forecast, valid=valid)


def render_radar_data_tile(
    geometry,
    provenance: np.ndarray,
    *,
    forecast: bool,
    has_nwp: bool,
) -> bytes:
    """Encode one geometry into a radar data PNG (constants memoised)."""

    rgba = radar_data_rgba(geometry, provenance, forecast=forecast, has_nwp=has_nwp)
    if rgba is not None:
        return encode_data_png(rgba)
    # Uniformly dry: only the coverage flags remain. Without a model the
    # model pixels are no data and carry no flags.
    coverage = provenance & COVERAGE_FLAGS
    valid = np.ones(provenance.shape, dtype=bool)
    if not has_nwp:
        valid = (provenance & FLAG_MODEL) == 0
        coverage = np.where(valid, coverage, 0).astype(np.uint8)
    if not valid.any():
        return constant_radar_data_png(False)
    first = int(coverage.flat[0])
    if valid.all() and (coverage == first).all():
        return constant_radar_data_png(True, first)
    rgba = np.zeros((RADAR_DATA_TILE_SIZE, RADAR_DATA_TILE_SIZE, 4), dtype=np.uint8)
    rgba[..., 1] = coverage
    rgba[..., 3] = np.where(valid, 255, 0)
    return encode_data_png(rgba)


# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------


RADAR_DATA_SCHEMES: tuple[int, ...] = tuple(SCHEME_NAMES)


@lru_cache(maxsize=1)
def radar_palette_revision() -> str:
    """Short content hash of every rain and snow LUT.

    Part of the palette URL, so an edit to ``color_table.csv`` changes the
    URL instead of serving new colours under an immutable old one.
    """

    digest = hashlib.sha256()
    for scheme in RADAR_DATA_SCHEMES:
        digest.update(get_lut(scheme, snow=False).tobytes())
        digest.update(get_lut(scheme, snow=True).tobytes())
    return digest.hexdigest()[:8]


@lru_cache(maxsize=len(SCHEME_NAMES))
def render_radar_palette(scheme: int) -> bytes:
    """256x2 RGBA PNG: row 0 rain, row 1 snow, column = code ``v``."""

    rgba = np.stack([get_lut(scheme, snow=False), get_lut(scheme, snow=True)])
    return encode_data_png(rgba)
