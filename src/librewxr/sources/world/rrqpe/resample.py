# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Rebuild RRQPE frames between scans, so neighbouring frames never repeat.

RRQPE scans every 600 s, frames come every 300 s, and in the Meteosat part
of the blend (MSG 0° and IODC, roughly 20° W to 80° E) the content itself
changes only every 15 minutes: the labels :10 and :40 repeat the previous
scan byte for byte, and :00/:20/:30/:50 carry the scans of :00/:15/:30/:45.
Serving a scan per frame therefore shows stands of 5 to 20 minutes and then
a double step.

Here every frame is built for its content time ``tau`` (the slot minus
``RRQPE_LAG_SECONDS``) from the two scans around it, per 1° band of
longitude:

* A band repeats when the scans of a :10/:40 label and the one before,
  both with precipitation in it, are byte-identical there (the phase
  observed in the product).  Such bands date a scan by its label floored
  to 15 minutes; bands whose :10/:40 scans changed, bands with a repeat on
  another label, and the longitudes in
  ``settings.rrqpe_label_time_longitudes`` date it by the label.  Bands
  without precipitation in those scans take the answer of the nearest
  band that has it.  No
  satellite table is kept: if NOAA moves the zone to a 10-min satellite,
  the repeats and the 15-min dating go away by themselves.
* A repeated scan is not an observation of its band: it never becomes
  A or B there.
* A is the newest scan dated at or before ``tau``, B the next one.  The
  frame is the rain-rate blend of A moved forward and B moved back along
  the optical flow from A to B (``_compute_region_flow``, the nowcast's
  own flow on the region's ``flow_target_dim`` grid), weighted by where
  ``tau`` lies between their dates.  Codes below the encoder's 0.01 mm/h
  floor become 0.
* Without B (the newest slot when the scan is late, or a NOAA gap longer
  than ``rrqpe_match_tolerance_seconds`` + 900 s) the band holds A: a
  repeat, not an extrapolation.  The frame is final either way.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from librewxr.config import settings

from .grid import SCAN_INTERVAL_SECONDS, ZR_A_RAIN, ZR_B_RAIN

logger = logging.getLogger(__name__)

# Width of the bands that are dated separately, in degrees of longitude.
BAND_DEGREES = 1.0
# Content period of the repeating (Meteosat) bands and the label phase of
# their repeats: a repeat lands on labels with ``label % 1800 == 600``
# (:10 and :40), so flooring a label to 900 s gives its scan time.
REPEAT_CADENCE_SECONDS = 900
REPEAT_PERIOD_SECONDS = 1800
REPEAT_PHASE_SECONDS = 600
# Scan pairs used to tell repeating bands from the others: labels in
# ``[tau - BEFORE, tau + AFTER]``.  Any 40 minutes hold a repeat.
CLASSIFY_BEFORE_SECONDS = 2400
CLASSIFY_AFTER_SECONDS = 1800
# Precipitation a band needs in both scans of a pair to tell anything:
# dry bands are identical anyway, and a few pixels can match by chance.
MIN_WET_PX = 20
# Rows per rendering block (bounds the transient memory: ~0.4 GB at most
# on the 3250 x 9000 grid together with the flow).
ROW_BLOCK = 400
_FLOW_CACHE_SIZE = 3


def _code_rates() -> np.ndarray:
    """Rain rate of each uint8 code at the middle of its 0.5 dB bin.

    The encoder truncates ``(dBZ + 32) * 2``; a middle-of-bin rate
    re-encodes to the same code.  The dBZ offset scales every rate by the
    same factor, so it cancels out of a blend.
    """
    codes = np.arange(256, dtype=np.float64)
    dbz = (codes + 0.5) / 2.0 - 32.0
    rates = (10.0 ** (dbz / 10.0) / ZR_A_RAIN) ** (1.0 / ZR_B_RAIN)
    rates[0] = 0.0
    return rates.astype(np.float32)


_RATES = _code_rates()


def _min_code(dbz_offset: float) -> int:
    """Lowest code the encoder writes (its 0.01 mm/h floor)."""
    dbz = 10.0 * math.log10(ZR_A_RAIN * 0.01 ** ZR_B_RAIN) + dbz_offset
    return int(min(max((dbz + 32.0) * 2.0, 0.0), 255.0))


def rates_to_codes(rates: np.ndarray, min_code: int) -> np.ndarray:
    """Encode blended rates back to uint8 codes (truncating, like the encoder)."""
    with np.errstate(divide="ignore"):
        dbz = 10.0 * math.log10(ZR_A_RAIN) + 10.0 * ZR_B_RAIN * np.log10(rates)
    codes = np.clip(np.floor((dbz + 32.0) * 2.0), 0, 255).astype(np.uint8)
    codes[codes < min_code] = 0
    return codes


def parse_longitude_ranges(spec: str) -> list[tuple[float, float]]:
    """``"45:75,100:110"`` -> ``[(45, 75), (100, 110)]``; blank -> ``[]``."""
    ranges = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        west, east = (float(v) for v in part.split(":"))
        ranges.append((west, east))
    return ranges


@dataclass(frozen=True)
class PairFlags:
    """Per-band facts about one pair of consecutive scans."""

    equal: np.ndarray  # the band is byte-identical in both scans
    wet: np.ndarray    # both scans have at least MIN_WET_PX wet pixels in it


@dataclass
class BuildReport:
    """What the last build did (for logs and tests)."""

    tau: int
    floor: np.ndarray | None = None  # per band: dated by the 15-min floor
    floor_bands: int = 0
    hold_bands: int = 0
    groups: int = 0
    seconds: float = 0.0


def pair_flags(a: np.ndarray, b: np.ndarray, starts: np.ndarray) -> PairFlags:
    """Band equality and wetness of two scans, in row blocks."""
    width = a.shape[1]
    col_diff = np.zeros(width, dtype=bool)
    wet_a = np.zeros(width, dtype=np.int64)
    wet_b = np.zeros(width, dtype=np.int64)
    for r0 in range(0, a.shape[0], ROW_BLOCK):
        block_a = np.asarray(a[r0:r0 + ROW_BLOCK])
        block_b = np.asarray(b[r0:r0 + ROW_BLOCK])
        col_diff |= (block_a != block_b).any(axis=0)
        wet_a += np.count_nonzero(block_a, axis=0)
        wet_b += np.count_nonzero(block_b, axis=0)
    equal = ~np.logical_or.reduceat(col_diff, starts)
    wet = (
        (np.add.reduceat(wet_a, starts) >= MIN_WET_PX)
        & (np.add.reduceat(wet_b, starts) >= MIN_WET_PX)
    )
    return PairFlags(equal=equal, wet=wet)


def floor_bands(
    flags: dict[int, PairFlags], n_bands: int, label_time: np.ndarray,
) -> np.ndarray:
    """Which bands date scans by the label floored to 15 minutes.

    ``flags`` maps the later label of each consecutive pair to its flags.
    Only pairs ending on the :10/:40 phase tell the classes apart (every
    other pair changes in both): a band floors when such a pair, wet in
    both scans, is byte-identical there, and keeps the label when it
    changed.  A wet repeat on any other label means the phase differs, and
    the band keeps the label.  A band with no wet phase pair takes the
    answer of the nearest band that has one (longitude wraps).  Bands in
    ``label_time`` keep the label and pass that on to their neighbours.
    """
    informative = np.zeros(n_bands, dtype=bool)
    repeat = np.zeros(n_bands, dtype=bool)
    off_phase = np.zeros(n_bands, dtype=bool)
    for later, f in flags.items():
        repeats = f.wet & f.equal
        if later % REPEAT_PERIOD_SECONDS == REPEAT_PHASE_SECONDS:
            informative |= f.wet
            repeat |= repeats
        else:
            informative |= repeats
            off_phase |= repeats
    known = np.flatnonzero(informative)
    if known.size == 0:
        return np.zeros(n_bands, dtype=bool)
    floor = repeat & ~off_phase & ~label_time
    bands = np.arange(n_bands)
    distance = np.abs(bands[:, None] - known[None, :])
    distance = np.minimum(distance, n_bands - distance)
    nearest = known[np.argmin(distance, axis=1)]
    return floor[nearest] & ~label_time


class RRQPEResampler:
    """Builds the RRQPE frame of a content time from the stored scans.

    ``scans`` returns the sorted stored scan labels, ``scan_at`` one scan.
    Per-pair band flags and the last few flows are cached (scans never
    change once stored); everything else is rebuilt per call.
    """

    def __init__(
        self,
        scans: Callable[[], list[int]],
        scan_at: Callable[[int], np.ndarray | None],
        pixel_deg: float,
        region_name: str = "RRQPE",
        flow_target_dim: int | None = None,
    ):
        self._scans = scans
        self._scan_at = scan_at
        self._pixel_deg = pixel_deg
        self._region_name = region_name
        self._flow_target_dim = flow_target_dim
        self._band_cols = max(1, int(round(BAND_DEGREES / pixel_deg)))
        self._flags: dict[int, PairFlags] = {}
        self._flows: OrderedDict[tuple[int, int], np.ndarray | None] = OrderedDict()
        self._lock = threading.Lock()
        self.last_report: BuildReport | None = None

    # ── helpers ──────────────────────────────────────────────────────

    def _band_starts(self, width: int) -> np.ndarray:
        return np.arange(0, width, self._band_cols)

    def _label_time_mask(self, starts: np.ndarray, width: int) -> np.ndarray:
        mask = np.zeros(starts.size, dtype=bool)
        ranges = parse_longitude_ranges(settings.rrqpe_label_time_longitudes)
        if not ranges:
            return mask
        ends = np.minimum(starts + self._band_cols, width)
        centre = -180.0 + (starts + ends) / 2.0 * self._pixel_deg
        for west, east in ranges:
            mask |= (centre >= west) & (centre < east)
        return mask

    def _pair(self, later: int, labels: set[int], starts: np.ndarray) -> PairFlags | None:
        earlier = later - SCAN_INTERVAL_SECONDS
        if earlier not in labels:
            return None
        cached = self._flags.get(later)
        if cached is not None:
            return cached
        a, b = self._scan_at(earlier), self._scan_at(later)
        if a is None or b is None:
            return None
        flags = pair_flags(a, b, starts)
        self._flags[later] = flags
        return flags

    def _flow(self, a_label: int, b_label: int, a: np.ndarray, b: np.ndarray):
        key = (a_label, b_label)
        if key in self._flows:
            self._flows.move_to_end(key)
            return self._flows[key]
        # Local import: nowcast imports the region registry, which imports
        # the source packages.
        from librewxr.data.nowcast import _TARGET_FLOW_DIM, _compute_region_flow

        dim = self._flow_target_dim or _TARGET_FLOW_DIM
        result = _compute_region_flow(
            self._region_name, a, b, dim, b_label - a_label,
        )
        flow = None if result is None else np.asarray(result[1], dtype=np.float32)
        self._flows[key] = flow
        while len(self._flows) > _FLOW_CACHE_SIZE:
            self._flows.popitem(last=False)
        return flow

    # ── build ────────────────────────────────────────────────────────

    def build(self, tau: int) -> np.ndarray | None:
        """The uint8 frame for content time ``tau``, or None without a scan."""
        with self._lock:
            return self._build(int(tau))

    def _build(self, tau: int) -> np.ndarray | None:
        t0 = time.monotonic()
        tolerance = settings.rrqpe_match_tolerance_seconds
        labels = [
            ts for ts in self._scans()
            if tau - tolerance - CLASSIFY_BEFORE_SECONDS <= ts
            <= tau + tolerance + REPEAT_CADENCE_SECONDS
        ]
        older = [ts for ts in labels if tau - tolerance <= ts <= tau]
        if not older:
            return None
        first = self._scan_at(older[-1])
        if first is None:
            return None
        height, width = first.shape
        starts = self._band_starts(width)
        n_bands = starts.size
        label_set = set(labels)
        # Drop flags of scans that left the store.
        stored = set(self._scans())
        for later in [k for k in self._flags if k not in stored]:
            del self._flags[later]

        flags = {
            later: f for later in labels
            if tau - CLASSIFY_BEFORE_SECONDS <= later <= tau + CLASSIFY_AFTER_SECONDS
            and (f := self._pair(later, label_set, starts)) is not None
        }
        floor = floor_bands(flags, n_bands, self._label_time_mask(starts, width))

        # Per band: A = newest dated <= tau, B = next; repeats are skipped
        # and equal dates keep the earliest label (the original scan).
        a_label = np.full(n_bands, -1, dtype=np.int64)
        a_time = np.full(n_bands, -(1 << 62), dtype=np.int64)
        b_label = np.full(n_bands, -1, dtype=np.int64)
        b_time = np.zeros(n_bands, dtype=np.int64)
        for label in labels:
            f = flags.get(label) or self._pair(label, label_set, starts)
            skip = (f.wet & f.equal) if f is not None else np.zeros(n_bands, bool)
            dated = np.where(floor, label - label % REPEAT_CADENCE_SECONDS, label)
            take_a = ~skip & (dated <= tau) & (dated > a_time)
            a_label[take_a] = label
            a_time[take_a] = dated[take_a]
            take_b = ~skip & (dated > tau) & (b_label < 0)
            b_label[take_b] = label
            b_time[take_b] = dated[take_b]
        # Too old an A is no A; a band without one holds the newest scan.
        no_a = (a_label < 0) | (tau - a_time > tolerance)
        a_label[no_a] = older[-1]
        a_time[no_a] = older[-1]
        no_b = (
            no_a | (b_label < 0)
            | (b_time - a_time > tolerance + REPEAT_CADENCE_SECONDS)
        )
        b_label[no_b] = -1
        weight = np.zeros(n_bands, dtype=np.float32)
        span = (b_time - a_time).astype(np.float64)
        has_b = ~no_b
        weight[has_b] = ((tau - a_time[has_b]) / span[has_b]).astype(np.float32)

        out = np.empty((height, width), dtype=np.uint8)
        report = BuildReport(tau=tau, floor=floor, floor_bands=int(floor.sum()))
        band_of_col = np.minimum(np.arange(width) // self._band_cols, n_bands - 1)
        groups: dict[tuple[int, int], list[int]] = {}
        for band in range(n_bands):
            key = (int(a_label[band]), int(b_label[band]))
            groups.setdefault(key, []).append(band)
        min_code = _min_code(settings.rrqpe_dbz_offset)
        for (a_lbl, b_lbl), bands in groups.items():
            report.groups += 1
            cols = np.flatnonzero(np.isin(band_of_col, bands))
            a = self._scan_at(a_lbl)
            col_weight = weight[band_of_col[cols]]
            moving = col_weight > 0
            b = self._scan_at(b_lbl) if b_lbl >= 0 else None
            flow = (
                self._flow(a_lbl, b_lbl, a, b)
                if b is not None and moving.any() else None
            )
            if flow is None:
                # No B, or the flow guard refused the pair: hold A.  A band
                # dated exactly at A (weight 0) is A itself, not a hold.
                if b_lbl < 0 or moving.any():
                    report.hold_bands += len(bands)
                out[:, cols] = np.asarray(a)[:, cols]
                continue
            still = cols[~moving]
            if still.size:
                out[:, still] = np.asarray(a)[:, still]
            move_cols = cols[moving]
            move_w = col_weight[moving]
            for r0 in range(0, height, ROW_BLOCK):
                r1 = min(height, r0 + ROW_BLOCK)
                out[r0:r1, move_cols] = _blend_block(
                    a, b, flow, r0, r1, move_cols, move_w, min_code,
                )
        report.seconds = time.monotonic() - t0
        self.last_report = report
        logger.info(
            "RRQPE rebuild %s: %d floor band(s), %d held, %d group(s), %.2fs",
            time.strftime("%H:%M", time.gmtime(tau)), report.floor_bands,
            report.hold_bands, report.groups, report.seconds,
        )
        return out


def _sample_rates(
    src: np.ndarray, map_x: np.ndarray, map_y: np.ndarray,
) -> np.ndarray:
    """Bilinear rain rate of ``src`` codes at the given pixel coordinates.

    Longitude wraps; latitude is clamped to the grid.  Only the source rows
    the maps reach are converted to rates.
    """
    height, width = src.shape
    map_y = np.clip(map_y, 0.0, height - 1.0)
    lo = int(math.floor(float(map_y.min())))
    hi = min(height, int(math.ceil(float(map_y.max()))) + 1)
    rows = np.asarray(src[lo:hi])
    if not rows.any():
        return np.zeros(map_x.shape, dtype=np.float32)
    rates = _RATES[rows]
    return cv2.remap(
        rates,
        np.mod(map_x, width).astype(np.float32),
        (map_y - lo).astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )


def _blend_block(
    a: np.ndarray, b: np.ndarray, flow: np.ndarray,
    r0: int, r1: int, cols: np.ndarray, weight: np.ndarray, min_code: int,
) -> np.ndarray:
    """Rows ``r0:r1`` of columns ``cols`` of the frame between A and B.

    ``flow`` is the low-resolution A -> B flow in full-resolution pixels
    (sampled here the way ``cv2.resize`` upscales it); ``weight`` is each
    column's position between A (0) and B (1).
    """
    height, width = a.shape
    fh, fw = flow.shape[:2]
    ys = np.arange(r0, r1, dtype=np.float32)
    xs = cols.astype(np.float32)
    grid_x = np.broadcast_to(xs[None, :], (ys.size, xs.size))
    grid_y = np.broadcast_to(ys[:, None], (ys.size, xs.size))
    vectors = cv2.remap(
        flow,
        np.ascontiguousarray((grid_x + 0.5) * (fw / width) - 0.5, dtype=np.float32),
        np.ascontiguousarray((grid_y + 0.5) * (fh / height) - 0.5, dtype=np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    fx, fy = vectors[..., 0], vectors[..., 1]
    w = weight[None, :].astype(np.float32)
    rate_a = _sample_rates(a, grid_x - w * fx, grid_y - w * fy)
    rate_b = _sample_rates(b, grid_x + (1.0 - w) * fx, grid_y + (1.0 - w) * fy)
    return rates_to_codes((1.0 - w) * rate_a + w * rate_b, min_code)
