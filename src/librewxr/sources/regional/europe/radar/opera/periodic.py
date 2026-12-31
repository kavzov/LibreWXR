# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Rebuild OPERA frames around radars that scan every 15 minutes.

A composite holds the sweeps of the last 10 minutes and comes every 5.  A
radar that scans every 15 minutes (Vilnius, ``ltvil``, in December 2026) is
therefore in two composites out of three: full in the slot after its scan,
repeated or partial in the next one, absent in the third.  Its rain blinks,
and the optical flow between a full and an empty frame is noise.

Such a station is recognised by the composites' own node lists, never by
name: over the last hour it is missing from every slot of one 15-minute
phase and present in the others.  When it returns to a 5-minute cadence the
rebuild ends by itself.

Terms, for a station whose gaps fall on phase ``g`` (``slot % 900 == g``):

* a *cycle* starts at a gap slot, when the station scans;
* its *anchor* is the first composite that has the scan, normally the slot
  5 minutes later.  An anchor slot is served as it came;
* the other two slots of the cycle are rebuilt between the anchors A and B
  of this cycle and the next: A moved forward and B moved back along the
  flow from A to B, blended as rain rates.  A pixel stays wet when scans
  of at least half the weight have rain there; otherwise the faint edges of
  both scans add up and the rain area swells by a fifth between anchors.

While B does not exist yet, A is moved forward along the previous cycle's
flow, and the frame is *provisional*: the fetcher asks for it again until B
arrives.  Without a new scan the extrapolation ends 20 minutes after the
last one; later slots show the composite as it came.

Only the station's cell changes: the pixels within ``CELL_RADIUS_KM`` that
are nearer to it than to any other working station, with a soft edge.  All
other pixels keep their exact codes.
"""
from __future__ import annotations

import logging
import threading
import time
import zlib
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

import cv2
import numpy as np

from librewxr.data.regions import RegionDef
from librewxr.sources._rain_rates import CODE_RATES, rates_to_codes

logger = logging.getLogger(__name__)

SLOT_SECONDS = 300
CYCLE_SECONDS = 900
# Node lists that decide whether a station is periodic.
HISTORY_SECONDS = 3600
# Slots after the rebuilt one that can hold the next anchor.
LOOKAHEAD_SECONDS = 900
# Gaps of one phase that make a station periodic (two full cycles), and the
# share of the other slots that must have it.
MIN_GAPS = 3
MIN_PRESENT_SHARE = 0.75
# How long after its last scan a station's rain is still moved forward.
MAX_EXTRAPOLATION_SECONDS = 1200
# Composites kept, the least recently used go first: the hour of slots still
# revised, an hour of history, and room for a backfill of several slots at a
# time.  About 2 MB each.
MAX_COMPOSITES = 40

CELL_RADIUS_KM = 250.0
CELL_EDGE_KM = 20.0
# Pixels around the cell that the flow and the warp may read.
CROP_MARGIN_KM = 60.0
# Resolution of the flow; Farneback's window is then 30 km.
FLOW_PIXEL_KM = 2.0
MAX_SPEED_KMH = 200.0

_FLOW_CACHE_SIZE = 12
_CELL_CACHE_SIZE = 8


@dataclass(frozen=True)
class Composite:
    """One decoded composite: its stations and the packed uint8 pixels."""

    nodes: frozenset[str] | None
    packed: bytes = field(repr=False)
    shape: tuple[int, int]

    @classmethod
    def pack(cls, pixels: np.ndarray, nodes: frozenset[str] | None) -> Composite:
        # Mostly zeros: 16.7 MB packs to about 2 MB in 40 ms.
        data = zlib.compress(np.ascontiguousarray(pixels), 1)
        return cls(nodes, data, pixels.shape)

    def pixels(self) -> np.ndarray:
        flat = np.frombuffer(zlib.decompress(self.packed), dtype=np.uint8)
        return flat.reshape(self.shape)


@dataclass(frozen=True)
class _Cell:
    rows: slice
    cols: slice
    weight: np.ndarray  # 0 = the composite as it came, 1 = rebuilt


def gap_phase(presence: dict[int, bool]) -> int | None:
    """Phase (``slot % 900``) of a periodic station's gaps, else ``None``.

    ``presence`` maps each known slot to whether the station is in it.
    """
    absent = Counter(slot % CYCLE_SECONDS for slot, there in presence.items() if not there)
    if not absent:
        return None
    phase, gaps = absent.most_common(1)[0]
    if gaps < MIN_GAPS:
        return None
    others = []
    for slot, there in presence.items():
        if slot % CYCLE_SECONDS != phase:
            others.append(there)
        elif there:
            return None
    if not others or sum(others) < MIN_PRESENT_SHARE * len(others):
        return None
    return phase


def _warp(rates: np.ndarray, flow: np.ndarray, share: float) -> np.ndarray:
    """``rates`` moved by ``share`` of ``flow`` (inverse warp)."""
    height, width = rates.shape
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
    return cv2.remap(
        rates,
        grid_x - np.float32(share) * flow[..., 0],
        grid_y - np.float32(share) * flow[..., 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _blend(parts: list[tuple[float, np.ndarray, float]], flow: np.ndarray) -> np.ndarray:
    """Rain rate of ``(weight, codes, share of the flow to move by)`` parts."""
    rates = np.zeros(flow.shape[:2], dtype=np.float32)
    wet = np.zeros(flow.shape[:2], dtype=np.float32)
    for weight, codes, share in parts:
        rates += weight * _warp(CODE_RATES[codes], flow, share)
        wet += weight * _warp((codes > 0).astype(np.float32), flow, share)
    rates[wet < 0.5] = 0.0
    return rates


class PeriodicStations:
    """Keeps recent composites and rebuilds frames from them.

    Thread-safe: the source runs ``add`` and ``rebuild`` in worker threads.
    """

    def __init__(self, region: RegionDef, stations: dict[str, tuple[float, float]]):
        from librewxr.tiles.coordinates import _laea_forward

        codes = list(stations)
        lat = np.array([stations[c][0] for c in codes])
        lon = np.array([stations[c][1] for c in codes])
        x, y = _laea_forward(lon, lat, region)
        cols = (x - region.grid_x_min) / region.grid_scale
        rows = (region.grid_y_max - y) / region.grid_scale
        self._km = region.grid_scale / 1000.0
        self._position = {
            c: (float(r), float(k)) for c, r, k in zip(codes, rows, cols)
        }
        self._composites: OrderedDict[int, Composite] = OrderedDict()
        self._flows: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._cells: OrderedDict[tuple, _Cell] = OrderedDict()
        self._active: frozenset[str] = frozenset()
        self._lock = threading.Lock()

    # ── composites ───────────────────────────────────────────────────

    def __contains__(self, slot: int) -> bool:
        return slot in self._composites

    def add(self, slot: int, composite: Composite) -> None:
        with self._lock:
            self._composites[slot] = composite
            self._composites.move_to_end(slot)
            while len(self._composites) > MAX_COMPOSITES:
                self._composites.popitem(last=False)

    def get(self, slot: int) -> Composite | None:
        return self._composites.get(slot)

    @staticmethod
    def needed(slot: int, newest: int) -> list[int]:
        """Slots whose composites ``rebuild(slot)`` reads, newest first."""
        last = min(slot + LOOKAHEAD_SECONDS, max(newest, slot))
        return list(range(last, slot - HISTORY_SECONDS - 1, -SLOT_SECONDS))

    # ── rebuild ──────────────────────────────────────────────────────

    def rebuild(self, slot: int) -> tuple[np.ndarray, bool]:
        """``(pixels, provisional)`` of a stored composite's slot."""
        with self._lock:
            composite = self._composites[slot]
            pixels = composite.pixels()
            if composite.nodes is None:
                return pixels, False
            started = time.monotonic()
            phases = self._periodic(slot)
            working = composite.nodes | phases.keys()
            provisional = False
            rebuilt = []
            for station in sorted(phases):
                cell = self._cell(station, working, composite.shape)
                rates, waits = self._station_rates(slot, station, phases[station], cell)
                provisional |= waits
                if rates is None:
                    continue
                if not rebuilt:
                    pixels = pixels.copy()
                self._paste(pixels, rates, cell)
                rebuilt.append(station)
            if phases.keys() != self._active:
                logger.info(
                    "OPERA stations with a 15-minute scan: %s",
                    ", ".join(sorted(phases)) or "none",
                )
                self._active = frozenset(phases)
            if rebuilt:
                logger.info(
                    "OPERA rebuild %s: %s%s, %.2fs",
                    time.strftime("%H:%M", time.gmtime(slot)), ", ".join(rebuilt),
                    " (provisional)" if provisional else "", time.monotonic() - started,
                )
            return pixels, provisional

    def _periodic(self, slot: int) -> dict[str, int]:
        """Periodic stations around ``slot`` and their gap phases."""
        window = [
            s for s in self._composites
            if slot - HISTORY_SECONDS <= s <= slot + LOOKAHEAD_SECONDS
        ]
        for s in window:
            self._composites.move_to_end(s)
        nodes = {
            s: there for s in window
            if (there := self._composites[s].nodes) is not None
        }
        everywhere = frozenset.intersection(*nodes.values())
        phases = {}
        for station in frozenset.union(*nodes.values()) - everywhere:
            if station not in self._position:
                continue
            phase = gap_phase({s: station in there for s, there in nodes.items()})
            if phase is not None:
                phases[station] = phase
        return phases

    def _anchor(self, station: str, cycle: int) -> tuple[int | None, bool]:
        """The cycle's anchor slot, and whether a better one may still come.

        A composite that has not arrived may hold the scan; one that came
        without the station does not.
        """
        waits = False
        for slot in (cycle + SLOT_SECONDS, cycle + 2 * SLOT_SECONDS):
            composite = self._composites.get(slot)
            if composite is None:
                waits = True
            elif composite.nodes is not None and station in composite.nodes:
                return slot, waits
        return None, waits

    def _station_rates(
        self, slot: int, station: str, phase: int, cell: _Cell,
    ) -> tuple[np.ndarray | None, bool]:
        """Rain rates of the station's crop at ``slot``, and "provisional".

        ``None`` rates leave the composite as it came.
        """
        scan = slot - SLOT_SECONDS
        cycle = scan - (scan - phase) % CYCLE_SECONDS
        share = (scan - cycle) / CYCLE_SECONDS
        a, a_waits = self._anchor(station, cycle)
        if a == slot:
            return None, a_waits
        if a is not None and share > 0:
            b, b_waits = self._anchor(station, cycle + CYCLE_SECONDS)
            if b is not None:
                flow = self._flow(station, a, b, cell)
                parts = [
                    (1.0 - share, self._codes(a, cell), share),
                    (share, self._codes(b, cell), share - 1.0),
                ]
                return _blend(parts, flow), a_waits or b_waits
            waits = a_waits or b_waits
            source, source_cycle = a, cycle
        elif a is not None:
            # The scan's first composite lacks the station, the next has it.
            return CODE_RATES[self._codes(a, cell)], a_waits
        else:
            waits = a_waits
            source_cycle = cycle - CYCLE_SECONDS
            source, _ = self._anchor(station, source_cycle)
        if source is None or slot - source_cycle > MAX_EXTRAPOLATION_SECONDS:
            return None, waits
        codes = self._codes(source, cell)
        before, _ = self._anchor(station, source_cycle - CYCLE_SECONDS)
        if before is None:
            return CODE_RATES[codes], waits
        flow = self._flow(station, before, source, cell)
        ahead = (scan - source_cycle) / CYCLE_SECONDS
        return _blend([(1.0, codes, ahead)], flow), waits

    # ── pieces ───────────────────────────────────────────────────────

    def _cell(self, station: str, working: frozenset[str], shape: tuple[int, int]) -> _Cell:
        row, col = self._position[station]
        near = tuple(sorted(
            c for c in working
            if c != station and c in self._position
            and np.hypot(self._position[c][0] - row, self._position[c][1] - col) * self._km
            < 2 * CELL_RADIUS_KM
        ))
        key = (station, near, shape)
        if key in self._cells:
            self._cells.move_to_end(key)
            return self._cells[key]
        half = (CELL_RADIUS_KM + CROP_MARGIN_KM) / self._km
        rows = slice(max(0, int(row - half)), min(shape[0], int(row + half) + 1))
        cols = slice(max(0, int(col - half)), min(shape[1], int(col + half) + 1))
        grid_y, grid_x = np.mgrid[rows, cols].astype(np.float32) + 0.5
        own = np.hypot(grid_y - row, grid_x - col) * self._km
        weight = (CELL_RADIUS_KM - own) / CELL_EDGE_KM
        for other in near:
            r, c = self._position[other]
            distance = np.hypot(grid_y - r, grid_x - c) * self._km
            np.minimum(weight, (distance - own) / CELL_EDGE_KM, out=weight)
        cell = _Cell(rows, cols, np.clip(weight, 0.0, 1.0).astype(np.float32))
        self._cells[key] = cell
        while len(self._cells) > _CELL_CACHE_SIZE:
            self._cells.popitem(last=False)
        return cell

    def _codes(self, slot: int, cell: _Cell) -> np.ndarray:
        return self._composites[slot].pixels()[cell.rows, cell.cols]

    def _flow(self, station: str, a: int, b: int, cell: _Cell) -> np.ndarray:
        """Motion from anchor ``a`` to anchor ``b``, in pixels of the crop."""
        key = (station, a, b)
        if key in self._flows:
            self._flows.move_to_end(key)
            return self._flows[key]
        # Local import: nowcast imports the region registry, which imports
        # the source packages.
        from librewxr.data.nowcast import _clamp_flow, _compute_flow

        codes_a, codes_b = self._codes(a, cell), self._codes(b, cell)
        if codes_a.any() and codes_b.any():
            dim = max(1, int(max(codes_a.shape) * self._km / FLOW_PIXEL_KM))
            flow = _compute_flow(codes_a, codes_b, target_dim=dim)
            flow = _clamp_flow(
                flow, MAX_SPEED_KMH * CYCLE_SECONDS / 3600.0 / self._km,
            ).astype(np.float32, copy=False)
        else:
            # Rain that starts or ends has nothing to follow.
            flow = np.zeros((*codes_a.shape, 2), dtype=np.float32)
        self._flows[key] = flow
        while len(self._flows) > _FLOW_CACHE_SIZE:
            self._flows.popitem(last=False)
        return flow

    @staticmethod
    def _paste(pixels: np.ndarray, rates: np.ndarray, cell: _Cell) -> None:
        crop = pixels[cell.rows, cell.cols]
        inside = cell.weight > 0
        weight = cell.weight[inside]
        mixed = weight * rates[inside] + (1.0 - weight) * CODE_RATES[crop[inside]]
        crop[inside] = rates_to_codes(mixed, 1)
