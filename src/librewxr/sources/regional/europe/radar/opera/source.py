# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""OPERA pan-European CIRRUS composite source.

Downloads the CIRRUS MAX reflectivity composite (DBZH) as ODIM HDF5
directly from Cloudferro S3.  Rolling 24-hour archive, 5-minute cadence.

URL pattern:
    s3://openradar-24h/YYYY/MM/DD/OPERA/COMP/OPERA@YYYYMMDDTHHMM@0@DBZH.h5
HTTP:
    https://s3.waw3-1.cloudferro.com/openradar-24h/...

License: data is published under the EUMETNET OPERA data policy
(open, gratis, anonymous).  See README and ``docs/coverage.md`` for the
attribution block.
"""
from __future__ import annotations

import asyncio
import io
import logging
import re
import time
from datetime import datetime, timezone

import h5py
import httpx
import numpy as np

from librewxr.data.regions import RegionDef
from librewxr.data.retry import retry_get
from librewxr.sources._base import RadarObservation
from librewxr.sources._helpers import HDF5_LOCK, _dbz_float_to_uint8

from .periodic import Composite, PeriodicStations
from .regions import OPERA
from .stations import STATIONS_BY_CODE

logger = logging.getLogger(__name__)


class OperaSource:
    """OPERA pan-European radar composite from MeteoGate S3.

    Downloads the CIRRUS MAX reflectivity composite (DBZH) as ODIM HDF5
    directly from Cloudferro S3.  Rolling 24-hour archive, 5-minute cadence.
    """

    _S3_PATH = "/openradar-24h"
    # OPERA files are published with a ~5-10 minute delay; try up to
    # 3 older 5-minute slots if the target timestamp 404s.
    _MAX_FALLBACK_STEPS = 3
    _BACKUP_ROOT = "https://object-store.os-api.cci1.ecmwf.int/openradar-24h-backup"
    # Composites read only to rebuild another slot: how long a fetch waits
    # for them, and how soon an absent one is asked for again.
    _HISTORY_TIMEOUT_SECONDS = 60.0
    _HISTORY_CONCURRENCY = 4
    _MISSING_RETRY_SECONDS = 120.0

    def __init__(
        self, base_url: str = "https://s3.waw3-1.cloudferro.com", *,
        backup_root: str | None = _BACKUP_ROOT,
        periodic_rebuild: bool = False,
    ):
        self._base_url = base_url.rstrip("/")
        self._backup_root = backup_root.rstrip("/") if backup_root else None
        self._client: httpx.AsyncClient | None = None
        self._periodic = (
            PeriodicStations(OPERA, STATIONS_BY_CODE) if periodic_rebuild else None
        )
        self._newest = 0
        self._loads: dict[int, asyncio.Task[Composite | None]] = {}
        self._missing_until: dict[int, float] = {}
        self._decode_lock = asyncio.Lock()
        self._history_slots = asyncio.Semaphore(self._HISTORY_CONCURRENCY)

    @property
    def revision_window_seconds(self) -> int:
        """Age of the oldest stored slot that a restart may have left provisional."""
        return 1800 if self._periodic is not None else 0

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(90.0, connect=15.0),
                follow_redirects=True,
            )
        return self._client

    def _url_for_timestamp(self, ts: int, root: str | None = None) -> str:
        """Build S3 URL for a unix timestamp (rounded to 5-min cadence)."""
        rounded = (ts // 300) * 300
        dt = datetime.fromtimestamp(rounded, tz=timezone.utc)
        fname = dt.strftime("OPERA@%Y%m%dT%H%M@0@DBZH.h5")
        path = dt.strftime(f"%Y/%m/%d/OPERA/COMP/{fname}")
        return f"{root or self._base_url + self._S3_PATH}/{path}"

    async def fetch_frame(
        self, region: RegionDef, minutes_ago: int
    ) -> RadarObservation | None:
        # OPERA composites are published every 5 minutes; round to nearest
        # 5-min slot so the fallback chain finds the right file.
        now_rounded = int(time.time() // 300) * 300
        target_ts = now_rounded - minutes_ago * 60
        # Snap to the nearest 5-min slot for the target as well
        target_ts = int(target_ts // 300) * 300
        return await self._fetch_hdf5(target_ts)

    async def fetch_archive_frame(
        self, region: RegionDef, dt: datetime
    ) -> RadarObservation | None:
        return await self._fetch_hdf5(int(dt.timestamp()))

    async def _fetch_hdf5(self, ts: int) -> RadarObservation | None:
        """Try both ORD endpoints at each time before looking for older data.

        At most eight GETs (plus retry_get's bounded transport retries).
        A missing, broken or unreachable primary must not hide the backup.
        """
        target = ts // 300 * 300
        if self._periodic is not None:
            self._newest = max(self._newest, target)
        for step in range(self._MAX_FALLBACK_STEPS + 1):
            candidate = target - step * 300
            if self._periodic is not None:
                composite = await self._load(candidate)
                if composite is not None:
                    return await self._rebuilt(candidate, composite)
                continue
            product = await self._download(candidate)
            if product is not None:
                return RadarObservation(product[0], candidate)
        logger.warning("OPERA fetch failed on all endpoints for ts=%d", target)
        return None

    async def _download(
        self, slot: int,
    ) -> tuple[np.ndarray, frozenset[str] | None] | None:
        """Pixels and stations of one product, from the first endpoint that has it."""
        client = await self._get_client()
        roots = [self._base_url + self._S3_PATH]
        if self._backup_root and self._backup_root not in roots:
            roots.append(self._backup_root)
        for root in roots:
            url = self._url_for_timestamp(slot, root)
            resp = await retry_get(client, url, log_name="OPERA")
            if resp is None or resp.status_code != 200:
                continue
            try:
                # Reject a misdated/misrouted object, including an old
                # product served under a current key. Do not relabel it.
                if _observation_time(resp.content) != slot:
                    logger.warning("OPERA source time differs from key: %s", url)
                    continue
                if self._periodic is None:
                    pixels, nodes = _parse_opera_hdf5(resp.content), None
                else:
                    # One at a time: a decode takes a few hundred MB.
                    async with self._decode_lock:
                        pixels, nodes = await asyncio.to_thread(
                            _parse_with_nodes, resp.content,
                        )
                if pixels is not None:
                    return pixels, nodes
            except (KeyError, ValueError, OSError):
                logger.warning("Invalid OPERA observation metadata: %s", url)
        return None

    # ── stations with a 15-minute scan (see ``periodic``) ────────────

    async def _load(self, slot: int) -> Composite | None:
        """The slot's composite, from memory or a download that callers share.

        The download outlives a cancelled caller, so a missed fetch
        deadline does not throw the bytes away.
        """
        composite = self._periodic.get(slot)
        if composite is not None:
            return composite
        task = self._loads.get(slot)
        if task is None:
            task = asyncio.create_task(self._load_composite(slot))
            self._loads[slot] = task
            task.add_done_callback(lambda _: self._loads.pop(slot, None))
        return await asyncio.shield(task)

    async def _load_composite(self, slot: int) -> Composite | None:
        product = await self._download(slot)
        if product is None:
            self._missing_until[slot] = time.monotonic() + self._MISSING_RETRY_SECONDS
            return None
        self._missing_until.pop(slot, None)
        composite = await asyncio.to_thread(Composite.pack, *product)
        self._periodic.add(slot, composite)
        return composite

    async def _load_history(self, slot: int) -> bool:
        """Load the composites a rebuild reads; False if some are still coming."""
        now = time.monotonic()
        self._missing_until = {
            s: until for s, until in self._missing_until.items() if until > now
        }
        wanted = [
            s for s in self._periodic.needed(slot, self._newest)
            if s not in self._periodic and s not in self._missing_until
        ]
        if not wanted:
            return True

        async def load(s: int) -> None:
            async with self._history_slots:
                await self._load(s)

        tasks = [asyncio.create_task(load(s)) for s in wanted]
        try:
            _, pending = await asyncio.wait(
                tasks, timeout=self._HISTORY_TIMEOUT_SECONDS,
            )
        finally:
            for task in tasks:
                task.cancel()
        for task in tasks:
            if task not in pending and not task.cancelled() and task.exception():
                logger.warning("OPERA history load failed: %r", task.exception())
        return not pending

    async def _rebuilt(self, slot: int, composite: Composite) -> RadarObservation:
        complete = await self._load_history(slot)
        # A long backfill may have pushed the slot out while its history loaded.
        self._periodic.add(slot, composite)
        pixels, provisional = await asyncio.to_thread(self._periodic.rebuild, slot)
        return RadarObservation(pixels, slot, provisional or not complete)

    async def close(self) -> None:
        for task in list(self._loads.values()):
            task.cancel()
        await asyncio.gather(*self._loads.values(), return_exceptions=True)
        if self._client and not self._client.is_closed:
            await self._client.aclose()


def _observation_time(data: bytes) -> int:
    """Read the ODIM product time; a slot/file name is not an observation."""
    with HDF5_LOCK, h5py.File(io.BytesIO(data), "r") as f:
        attrs = f["what"].attrs
        values = [attrs[key] for key in ("date", "time")]
        date, clock = [v.decode("ascii") if isinstance(v, bytes) else str(v) for v in values]
    return int(datetime.strptime(date + clock, "%Y%m%d%H%M%S")
               .replace(tzinfo=timezone.utc).timestamp())


def _parse_opera_hdf5(data: bytes) -> np.ndarray | None:
    """Parse an OPERA CIRRUS ODIM HDF5 file into a uint8 dBZ array.

    OPERA files use float64 with gain=1.0, offset=0.0 — the raw values
    ARE dBZ directly.  Sentinel values:
      nodata  = -9999000.0  (no radar coverage)
      undetect = -8888000.0 (coverage but below detection threshold)

    Both ``nodata`` and ``undetect`` are encoded as 0 — OPERA acts as a
    gap-filler that only contributes pixels with actual precipitation.
    Clear-sky areas fall through to ECMWF, avoiding the problem that
    OPERA marks inconsistent swaths of ocean as "undetect."
    """
    try:
        with HDF5_LOCK, h5py.File(io.BytesIO(data), "r") as f:
            raw = f["dataset1/data1/data"][:]
            what = f["dataset1/data1/what"]
            nodata_val = float(what.attrs["nodata"])
            undetect_val = float(what.attrs["undetect"])
            gain = float(what.attrs["gain"])
            offset = float(what.attrs["offset"])

        # Apply gain/offset (usually 1.0/0.0 for OPERA CIRRUS)
        dbz = raw.astype(np.float32) * gain + offset

        # Mark nodata and undetect as below threshold → 0 in uint8
        invalid = np.isclose(raw, nodata_val, atol=1.0) | np.isclose(
            raw, undetect_val, atol=1.0
        )
        dbz[invalid] = -33.0

        return _dbz_float_to_uint8(dbz)
    except Exception:
        logger.exception("Failed to parse OPERA HDF5")
        return None


def _parse_with_nodes(data: bytes) -> tuple[np.ndarray | None, frozenset[str] | None]:
    return _parse_opera_hdf5(data), _parse_nodes(data)


def _parse_nodes(data: bytes) -> frozenset[str] | None:
    """Station codes of a composite (ODIM ``how.nodes``), or None without them."""
    try:
        with HDF5_LOCK, h5py.File(io.BytesIO(data), "r") as f:
            nodes = f["how"].attrs["nodes"]
        text = nodes.decode("ascii") if isinstance(nodes, bytes) else str(nodes)
        return frozenset(re.findall(r"\b[a-z]{5}\b", text)) or None
    except (KeyError, ValueError, OSError):
        return None
