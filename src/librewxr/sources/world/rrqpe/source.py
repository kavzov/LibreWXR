# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""RRQPE radar source — serves the GLB-5 scan store as radar frames.

Implements the RadarSource fetch protocol over the scan store in
``grid.RRQPEGrid``.  Every past frame shows the content time
``RRQPE_LAG_SECONDS`` (35 min) before its slot, rebuilt between the scans
around that time (``resample.RRQPEResampler``), so neighbouring frames
never repeat a scan and client animations step smoothly.  ``None`` is
returned when the store has no scan near that time — the region is simply
absent from that frame, so the fetcher's carry-forward covers up to two
intervals and tiles then fall through to NWP fill, the correct
degradation for a stale store.

Each served frame is a ``RadarObservation`` dated at its own slot: the
content is the slot's, on the frame timeline, so radar motion tiles move
every pair by its 300 s and the nowcast measures motion between real
times.  A frame built without the later scan holds the earlier one and is
final all the same (it is not re-fetched).

The scan store is refreshed lazily on the newest-slot request of each
fetch cycle: the fetch protocol is per (region, ts), but the scan store
is a bulk S3 download that must only run once per cycle (the grid's own
throttle collapses the startup double-call into one pass).
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone

from librewxr.config import settings
from librewxr.data import fetch_slots
from librewxr.data.regions import RegionDef
from librewxr.sources._base import RadarObservation

from .grid import RRQPE_LAG_SECONDS, RRQPEGrid, _history_seconds
from .regions import RRQPE
from .resample import RRQPEResampler

logger = logging.getLogger(__name__)


class RRQPESource:
    """NOAA Enterprise Rain Rate GLB-5 blend as a radar source."""

    name = "rrqpe"

    def __init__(self, grid: RRQPEGrid):
        self._grid = grid
        self._resampler = RRQPEResampler(
            lambda: grid.timestamps, grid.frame_at, grid.pixel_size,
            region_name=RRQPE.name, flow_target_dim=RRQPE.flow_target_dim,
        )

    async def fetch_frame(
        self, region: RegionDef, minutes_ago: int,
    ) -> RadarObservation | None:
        """Serve the rebuilt frame for the slot ``minutes_ago`` back.

        The newest-slot request (``minutes_ago == 0``, or the lagged
        newest slot when ``fetch_lag`` is set) triggers the scan-store
        refresh for this cycle first, so newly published scans become
        available before any slot is matched.
        """
        now = time.time()
        newest = fetch_slots.newest_minutes_ago(
            now, settings.fetch_interval, settings.fetch_lag,
        )
        if minutes_ago <= newest:
            await self._refresh_scans()
        now_aligned = (
            int(now) // settings.fetch_interval
        ) * settings.fetch_interval
        target_ts = now_aligned - minutes_ago * 60
        return await asyncio.to_thread(self._serve, region, target_ts)

    async def fetch_archive_frame(
        self, region: RegionDef, when: datetime,
    ) -> RadarObservation | None:
        """Serve the rebuilt frame for an archive frame timestamp."""
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return await asyncio.to_thread(self._serve, region, int(when.timestamp()))

    async def _refresh_scans(self) -> None:
        """Pull any newly published scans into the store.

        The history window (``grid._history_seconds``) reaches the content
        time of the oldest frame of one cycle and the scans the rebuild
        looks at before it.
        """
        try:
            await self._grid.fetch(history_seconds=_history_seconds())
        except Exception:
            logger.exception("RRQPE scan-store refresh failed")

    def _serve(self, region: RegionDef, ts: int) -> RadarObservation | None:
        """The uint8 dBZ-encoded frame of slot ``ts``, or None (blocking).

        Hard observed-only gate first: nowcast slots are future-dated and
        past slots never are, so anything beyond a small clock-skew slack
        is not answered (this is what keeps RRQPE out of nowcast tiles).
        """
        if ts > int(time.time()) + 120:
            return None
        frame = self._resampler.build(ts - RRQPE_LAG_SECONDS)
        if frame is None:
            return None
        return RadarObservation(frame, int(ts))

    async def close(self) -> None:
        """Release the scan store (memmaps + HTTP client)."""
        await self._grid.close()
