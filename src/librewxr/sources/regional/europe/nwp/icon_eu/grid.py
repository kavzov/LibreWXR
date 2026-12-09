# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""DWD ICON-EU regional precipitation source.

Implements the NWPSource Protocol for Deutscher Wetterdienst's ICON-EU
model — 6.5 km native, regridded to 0.0625° regular lat/lon, covering
Europe (29.5–70.5°N, 23.5°W–62.5°E).  Eight daily cycles
(00/03/06/09/12/15/18/21 UTC) give a ~3-hour effective freshness;
forecast steps are hourly out to +30 h (intermediate runs) or +120 h
(main runs).

ICON-EU does not publish a native composite reflectivity field — only
accumulated precipitation (``tot_prec``).  We difference consecutive
forecast steps to recover the hourly rate and apply the same
Marshall-Palmer Z-R conversion ECMWFGrid uses for IFS.

Distribution: free public access on DWD's open-data file server, no
auth, HTTPS. Native GRIB2 cells are mapped to a regular grid once per
forecast field using cached cell indices.

Data attribution: Deutscher Wetterdienst (DWD), CC-BY-4.0.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np

from librewxr.config import settings
from librewxr.data.memmap_guard import atomic_memmap_write
from librewxr.data.weather_fields import WeatherFieldSourceMixin
from .native import NativeGridRemapper
from librewxr.sources.regional.north_america.usa.nwp.hrrr.grid import compute_snow_mask

logger = logging.getLogger(__name__)


# ── ICON-EU regridded lat/lon grid parameters ─────────────────────────
#
# Source: cfgrib-decoded coordinates of a real DWD ICON-EU GRIB file.
# The output is on a regular lat/lon grid with 0.0625° spacing.  Lat
# increases with row index (row 0 is the SOUTHERN edge), opposite the
# image convention our grid_indices() uses, so decode flips the array
# vertically (same gotcha as HRRR via cfgrib).

ICON_EU_LAT_MIN = 29.5    # southern grid edge (deg N)
ICON_EU_LAT_MAX = 70.5    # northern grid edge (deg N)
ICON_EU_LON_MIN = -23.5   # western grid edge (deg E)
ICON_EU_LON_MAX = 62.5    # eastern grid edge (deg E)
ICON_EU_PIXEL_SIZE = 0.0625
PRECIPITATION_NO_DATA = 65535
ICON_EU_GRID_HEIGHT = int(round((ICON_EU_LAT_MAX - ICON_EU_LAT_MIN) / ICON_EU_PIXEL_SIZE)) + 1   # 657
ICON_EU_GRID_WIDTH  = int(round((ICON_EU_LON_MAX - ICON_EU_LON_MIN) / ICON_EU_PIXEL_SIZE)) + 1   # 1377


def grid_indices(
    lat: np.ndarray, lon: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return fractional ``(row, col)`` on the ICON-EU grid (north-up).

    After decode flips the array, row 0 is the NORTHERN edge.  Out-of-
    domain points still return values; callers should test
    ``domain_mask`` first.
    """
    row = (ICON_EU_LAT_MAX - lat) / ICON_EU_PIXEL_SIZE
    col = (lon - ICON_EU_LON_MIN) / ICON_EU_PIXEL_SIZE
    return row, col


def domain_mask(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """``True`` where (lat, lon) falls inside the ICON-EU output grid."""
    row, col = grid_indices(lat, lon)
    return (
        (row >= 0)
        & (row < ICON_EU_GRID_HEIGHT - 1)
        & (col >= 0)
        & (col < ICON_EU_GRID_WIDTH - 1)
    )


# ── Boundary feathering ───────────────────────────────────────────────

ICON_EU_FEATHER_DISTANCE_DEG = 1.0  # ~70-110 km depending on latitude


def feather_mask(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Soft taper to 0 at the ICON-EU domain edge (~1° in lat/lon space)."""
    # Distance to nearest edge in degrees
    lat_dist = np.minimum(lat - ICON_EU_LAT_MIN, ICON_EU_LAT_MAX - lat)
    lon_dist = np.minimum(lon - ICON_EU_LON_MIN, ICON_EU_LON_MAX - lon)
    dist_deg = np.minimum(lat_dist, lon_dist)
    weight = np.clip(dist_deg / ICON_EU_FEATHER_DISTANCE_DEG, 0.0, 1.0)
    return weight.astype(np.float32, copy=False)


# ── Z-R conversion (matches ECMWFGrid IFS path) ───────────────────────

ZR_A_RAIN = 200.0
ZR_B_RAIN = 1.6


def precip_rate_to_dbz_encoded(
    precip_mm_per_hour: np.ndarray,
    dbz_offset: float = 0.0,
) -> np.ndarray:
    """Convert mm/h precip rate → uint8 dBZ encoded (pixel = (dBZ+32)*2).

    Negative or non-finite values map to 0 (no precipitation).  Uses
    Marshall-Palmer rain Z-R: Z = 200 * R^1.6, dBZ = 10 * log10(Z).
    ``dbz_offset`` shifts the resulting dBZ uniformly to compensate for
    the model-vs-radar intensity bias (radar reads the brightest part
    of the storm column; the model gives surface rate).
    """
    rate = np.where(np.isfinite(precip_mm_per_hour), precip_mm_per_hour, 0.0)
    rate = np.maximum(rate, 0.0)
    # Z = a * R^b — guard log10 against zero rate
    eps = 1e-6
    z = ZR_A_RAIN * np.power(rate + eps, ZR_B_RAIN)
    dbz = 10.0 * np.log10(np.maximum(z, eps)) + dbz_offset
    encoded = np.clip((dbz + 32.0) * 2.0 + 0.5, 0, 255)
    # Zero-rate sentinel: clamp to 0 so the downstream noise floor and
    # both-zero blend logic both see "no precipitation" rather than the
    # ZR_A * eps^b artifact.
    encoded[rate <= 0.0] = 0
    return encoded.astype(np.uint8)


# ── Run / step timing ─────────────────────────────────────────────────

CYCLE_INTERVAL_SECONDS = 3 * 3600       # ICON-EU runs every 3 hours
SOURCE_STEP_SECONDS = 3600               # forecast steps are 1 hour apart in the source files
# Backwards-compatible alias — existing call sites and tests reference
# this name directly.  Prefer ``SOURCE_STEP_SECONDS`` in new code.
BRACKET_INTERVAL_SECONDS = SOURCE_STEP_SECONDS
# Post-interpolation stored cadence.  When ``LIBREWXR_REGIONAL_INTERPOLATION``
# is enabled, the fetch loop runs Farneback warping at the end to fill
# 10-minute synthetic frames between hourly originals; the bracket
# lookup then walks at this finer interval.
STORED_INTERVAL_SECONDS = 600
MAX_FORECAST_HOURS = 30                  # intermediate-run horizon (main runs go further)

# How far back to walk through run cycles when looking for a run that
# can serve a given valid time.  Two cycles (6 hours) is plenty: each
# run reaches +30 h forward, so the latest two cycles cover any active
# window comfortably.  Going further back means falling off the end of
# intermediate runs' published forecast horizons, which produces 404s
# at the request layer.
RUN_LOOKBACK_CYCLES = 2


def floor_cycle(ts: int) -> int:
    """Floor a Unix timestamp to the nearest 3-hour cycle boundary."""
    return (ts // CYCLE_INTERVAL_SECONDS) * CYCLE_INTERVAL_SECONDS


def latest_published_run(now_ts: int, publish_delay_seconds: int) -> int:
    """Most recent run we'd expect to be available given a publish delay."""
    return floor_cycle(now_ts - publish_delay_seconds)


def bracket_lead_seconds(
    lead_seconds: int,
    interval_seconds: int = SOURCE_STEP_SECONDS,
) -> tuple[int, int, float]:
    """For a desired lead, return ``(L0, L1, alpha)`` such that L0 ≤ L < L1.

    Both leads are exact multiples of ``interval_seconds``, ≥ 0.  Alpha
    is the lerp weight: 0 at L0, 1 at L1.

    Defaults to ``SOURCE_STEP_SECONDS`` (3600 s — the raw hourly source
    cadence).  Pass ``STORED_INTERVAL_SECONDS`` (600 s) to bracket
    against the post-interpolation cadence — that's what the
    ``ICONEUGrid`` class does internally when
    ``LIBREWXR_REGIONAL_INTERPOLATION`` is enabled.

    For ``lead_seconds < 0`` the bracket falls back; the caller selects
    an earlier run instead.
    """
    if lead_seconds < 0:
        return 0, 0, 0.0
    l0 = (lead_seconds // interval_seconds) * interval_seconds
    l1 = l0 + interval_seconds
    alpha = (lead_seconds - l0) / interval_seconds
    return l0, l1, alpha


# ── DWD opendata file URLs ────────────────────────────────────────────

def file_url(run: datetime, step_hour: int, param: str) -> str:
    """Build the opendata.dwd.de URL for a single (run, step, variable) file.

    The v1 directories use uppercase parameters and ISO 8601 run/step tokens.
    """
    base = settings.icon_eu_base_url.rstrip("/")
    cycle = run.strftime("%Y-%m-%dT%H%%3A00")
    return f"{base}/p/{param.upper()}/r/{cycle}/s/PT{step_hour:03d}H00M.grib2"


# ── ICONEUGrid: the public NWPSource implementation ──────────────────


class ICONEUGrid(WeatherFieldSourceMixin):
    """DWD ICON-EU as an NWPSource for the European chain slot."""

    name = "icon_eu"

    def __init__(self, cache_dir: Path | None = None, *, blended: bool = True):
        # (run_ts, lead_seconds) -> uint8 dBZ-encoded array on the lat/lon grid
        self._frames: dict[tuple[int, int], np.ndarray] = {}
        # Raw accumulated tp values keyed by (run_ts, step_hour).  Kept
        # only long enough to compute the rate at the next forecast step;
        # purged on eviction.
        self._accum: dict[tuple[int, int], np.ndarray] = {}
        # Per-frame snow mask (1 = snow, 0 = rain) keyed by the same
        # (run_ts, lead_seconds) as ``_frames``.  Derived from a
        # separate T_2M bz2 file at the DWD opendata URL pattern; one
        # extra HTTPS GET per leadtime, bandwidth-cheap.
        self._snow_masks: dict[tuple[int, int], np.ndarray] = {}
        self._client: httpx.AsyncClient | None = None
        self._latest_run_ts: int | None = None
        # run_ts -> frozenset of native hourly lead-times interpolated so
        # far.  Lets an unchanged run (same native lead set) skip the
        # Farneback warper after below-window synthetic frames are evicted.
        self._interpolated_runs: dict[int, frozenset[int]] = {}
        self._fetch_lock = asyncio.Lock()
        self._native_grid = NativeGridRemapper()
        self._blended = blended

        if cache_dir is not None:
            self._memmap_dir = Path(cache_dir) / "icon_eu_native"
            self._persistent = True
        else:
            self._memmap_dir = Path(tempfile.mkdtemp(prefix="librewxr_icon_eu_"))
            self._persistent = False
        self._memmap_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(
            "ICON-EU memmap directory: %s (persistent=%s)",
            self._memmap_dir, self._persistent,
        )
        # Render workers defer to apply_state (their single load path);
        # skip the constructor load so memmaps aren't re-opened twice.
        if self._persistent and not settings.render_only:
            self._load_cached_frames()

    # ── Cache management ──────────────────────────────────────────────

    def _frame_path(self, run_ts: int, lead_seconds: int) -> Path:
        return self._memmap_dir / f"r{run_ts}_l{lead_seconds}.dat"

    def _amount_path(self, run_ts: int, lead_seconds: int) -> Path:
        return self._memmap_dir / f"r{run_ts}_l{lead_seconds}_amount.dat"

    def _snow_frame_path(self, run_ts: int, lead_seconds: int) -> Path:
        return self._memmap_dir / f"r{run_ts}_l{lead_seconds}_snow.dat"

    def _to_memmap(self, name: str, data: np.ndarray) -> np.ndarray:
        return atomic_memmap_write(
            self._memmap_dir / f"{name}.dat",
            data,
            what=f"{type(self).__name__} {name}",
        )

    def _load_cached_frames(self) -> None:
        for path in self._memmap_dir.glob("*.tmp"):
            path.unlink(missing_ok=True)
        loaded = 0
        pat = re.compile(r"^r(\d+)_l(\d+)$")
        for path in self._memmap_dir.glob("r*_l*.dat"):
            m = pat.match(path.stem)
            if m is None:
                # Skip snow files ("rNNN_lNNN_snow"); they're loaded in
                # the second pass below alongside their precip parents.
                continue
            run_ts = int(m.group(1))
            lead_s = int(m.group(2))
            try:
                mm = np.memmap(
                    path, dtype=np.uint8, mode="r",
                    shape=(ICON_EU_GRID_HEIGHT, ICON_EU_GRID_WIDTH),
                )
            except Exception:
                logger.warning("Failed to memmap cached %s, removing", path)
                path.unlink(missing_ok=True)
                continue
            self._frames[(run_ts, lead_s)] = mm
            if self._latest_run_ts is None or run_ts > self._latest_run_ts:
                self._latest_run_ts = run_ts
            loaded += 1
        if loaded:
            logger.debug("ICON-EU: loaded %d cached frame(s) from disk", loaded)

        # Second pass: snow masks.  Orphans (no matching precip frame)
        # are removed so they don't accumulate across restarts.
        snow_pat = re.compile(r"^r(\d+)_l(\d+)_snow$")
        snow_loaded = 0
        for path in self._memmap_dir.glob("r*_l*_snow.dat"):
            m = snow_pat.match(path.stem)
            if m is None:
                continue
            run_ts = int(m.group(1))
            lead_s = int(m.group(2))
            if (run_ts, lead_s) not in self._frames:
                path.unlink(missing_ok=True)
                continue
            try:
                mm = np.memmap(
                    path, dtype=np.uint8, mode="r",
                    shape=(ICON_EU_GRID_HEIGHT, ICON_EU_GRID_WIDTH),
                )
            except Exception:
                logger.warning(
                    "Failed to memmap cached snow %s, removing", path,
                )
                path.unlink(missing_ok=True)
                continue
            self._snow_masks[(run_ts, lead_s)] = mm
            snow_loaded += 1
        if snow_loaded:
            logger.debug(
                "ICON-EU: loaded %d cached snow mask(s) from disk",
                snow_loaded,
            )

    def __getstate__(self) -> dict:
        """Serialize state for cross-process reload (multi-worker mode).

        The on-disk layout in ``_memmap_dir`` is the canonical state;
        ``__setstate__`` rebuilds the in-memory frame dict by rescanning
        disk via ``_load_cached_frames``.
        """
        return {
            "memmap_dir": str(self._memmap_dir),
            "latest_run_ts": self._latest_run_ts,
            "frame_keys": [[run, lead] for (run, lead) in self._frames.keys()],
        }

    def __setstate__(self, state: dict) -> None:
        """Restore state by rescanning ``memmap_dir`` from disk."""
        self._memmap_dir = Path(state["memmap_dir"])
        self._persistent = True
        self._client = None
        self._fetch_lock = asyncio.Lock()
        self._frames = {}
        self._accum = {}
        self._snow_masks = {}
        self._interpolated_runs = {}
        self._latest_run_ts = None
        self._load_cached_frames()

    @property
    def data_bytes(self) -> int:
        return (
            sum(arr.nbytes for arr in self._frames.values())
            + sum(arr.nbytes for arr in self._snow_masks.values())
        )

    @property
    def latest_run_iso(self) -> str | None:
        if self._latest_run_ts is None:
            return None
        return datetime.fromtimestamp(self._latest_run_ts, tz=timezone.utc).isoformat()

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    @property
    def snow_mask_count(self) -> int:
        return len(self._snow_masks)

    # ── NWPSource Protocol ────────────────────────────────────────────

    def domain_mask(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        return domain_mask(lat, lon)

    def feather_mask(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        return feather_mask(lat, lon)

    def has_data(self) -> bool:
        return bool(self._frames)

    def has_data_at(self, timestamp: int) -> bool:
        run = self._pick_run(timestamp)
        if run is None:
            return False
        lead = timestamp - run
        l0, l1, _ = bracket_lead_seconds(lead, self._bracket_interval())
        return ((run, l0) in self._frames) and ((run, l1) in self._frames)

    def _bracket_interval(self) -> int:
        """Stored frame spacing — finer when interpolation is enabled."""
        return (
            STORED_INTERVAL_SECONDS
            if settings.regional_interpolation
            else SOURCE_STEP_SECONDS
        )

    @property
    def supports_snow(self) -> bool:
        return True

    def get_snow_mask(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        timestamp: int | None = None,
    ) -> np.ndarray:
        """Sample the snow / rain classification at each (lat, lon, ts).

        Mirrors ``sample`` for the parallel T_2M-derived snow mask:
        same run picker, same bracket-lerp, then re-binarise at 0.5.
        Returns ``False`` everywhere if no snow mask is loaded for the
        bracket — the chain dispatcher then falls through to the next
        snow-capable source (IFS, globally) for those pixels.
        """
        if timestamp is None or not self._snow_masks:
            return np.zeros(lat.shape, dtype=bool)
        run = self._pick_run(timestamp)
        if run is None:
            return np.zeros(lat.shape, dtype=bool)
        lead = timestamp - run
        l0, l1, alpha = bracket_lead_seconds(lead, self._bracket_interval())
        s0 = self._snow_masks.get((run, l0))
        s1 = self._snow_masks.get((run, l1))
        if s0 is None or s1 is None:
            return np.zeros(lat.shape, dtype=bool)
        if alpha == 0.0:
            grid = s0
        elif alpha == 1.0:
            grid = s1
        else:
            lerped = (
                (1.0 - alpha) * s0.astype(np.float32)
                + alpha * s1.astype(np.float32)
            )
            grid = (lerped >= 0.5).astype(np.uint8)
        sampled = _sample_grid(grid, lat, lon, bilinear=False)
        return sampled.astype(bool)

    def sample(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        timestamp: int | None = None,
        bilinear: bool = False,
    ) -> np.ndarray:
        if timestamp is None or not self._frames:
            return np.zeros(lat.shape, dtype=np.uint8)
        run = self._pick_run(timestamp)
        if run is None:
            return np.zeros(lat.shape, dtype=np.uint8)
        lead = timestamp - run
        l0, l1, alpha = bracket_lead_seconds(lead, self._bracket_interval())
        f0 = self._frames.get((run, l0))
        f1 = self._frames.get((run, l1))
        if f0 is None or f1 is None:
            return np.zeros(lat.shape, dtype=np.uint8)
        if alpha == 0.0:
            grid = f0
        elif alpha == 1.0:
            grid = f1
        else:
            grid = (
                (1.0 - alpha) * f0.astype(np.float32)
                + alpha * f1.astype(np.float32)
                + 0.5
            ).astype(np.uint8)
        return _sample_grid(grid, lat, lon, bilinear=bilinear)

    # ── Run selection ─────────────────────────────────────────────────

    def _pick_run(self, timestamp: int) -> int | None:
        """Pick the freshest run whose bracket is loaded for ``timestamp``."""
        interval = self._bracket_interval()
        loaded_runs = sorted({r for (r, _) in self._frames}, reverse=True)
        for run in loaded_runs:
            lead = timestamp - run
            if not (0 <= lead <= MAX_FORECAST_HOURS * 3600):
                continue
            l0, l1, _ = bracket_lead_seconds(lead, interval)
            if (run, l0) in self._frames and (run, l1) in self._frames:
                return run
        return None

    # ── Fetch loop ────────────────────────────────────────────────────

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(60.0, connect=10.0),
                follow_redirects=True,
            )
        return self._client

    async def fetch(
        self,
        now_ts: int | None = None,
        history_seconds: int = 0,
        horizon_seconds: int = 60 * 60,
    ) -> None:
        """Refresh the in-memory window — same shape as HRRRGrid.fetch."""
        async with self._fetch_lock:
            if now_ts is None:
                now_ts = int(datetime.now(tz=timezone.utc).timestamp())

            publish_delay = settings.icon_eu_publish_delay_minutes * 60
            latest_run_ts = latest_published_run(now_ts, publish_delay)
            if self._latest_run_ts is None or latest_run_ts > self._latest_run_ts:
                self._latest_run_ts = latest_run_ts

            window_start = now_ts - history_seconds
            window_end = now_ts + horizon_seconds

            # Enumerate at most a handful of recent cycle boundaries
            # (latest, latest-3h, latest-6h).  Each run reaches +30 h
            # forward so two cycles is enough for any reasonable active
            # window; going further back falls off intermediate runs'
            # forecast horizons and yields 404s.
            earliest_run = max(
                floor_cycle(window_start - CYCLE_INTERVAL_SECONDS),
                latest_run_ts - RUN_LOOKBACK_CYCLES * CYCLE_INTERVAL_SECONDS,
            )
            runs_to_consider = list(range(
                earliest_run, latest_run_ts + 1, CYCLE_INTERVAL_SECONDS,
            ))
            if not runs_to_consider:
                logger.debug("ICON-EU fetch: no runs available for window")
                return

            client = await self._get_client()

            total_fetched = 0
            total_failed = 0
            for run_ts in runs_to_consider:
                run_dt = datetime.fromtimestamp(run_ts, tz=timezone.utc)
                # Bracket-interval slack on the past edge so the L0 frame
                # bracketing window_start is included (the future edge is
                # handled by the max_step comment below).
                min_lead = max(0, window_start - run_ts - BRACKET_INTERVAL_SECONDS)
                max_lead = min(
                    MAX_FORECAST_HOURS * 3600,
                    window_end - run_ts,
                )
                if max_lead < min_lead:
                    continue
                # Need step F-1 to compute the rate at step F via diff,
                # so always start one step earlier than we strictly need.
                min_step = max(0, (min_lead // BRACKET_INTERVAL_SECONDS) - 1)
                # The bracket native for the last partial hour of the
                # window is the hour at or above window_end, i.e.
                # (window_end - run) // 3600 + 1.  The old
                # "+ BRACKET_INTERVAL_SECONDS" ceil over-fetched one more
                # hour that is never sampled and (in unaligned phases)
                # landed above the eviction ceiling, churning a full
                # re-download every cycle.  At hour-aligned phases this
                # keeps the one native whose valid time == window_end +
                # 3600 == the eviction ceiling exactly (eviction is strict
                # '>', so it is kept); ceil((window_end - run) / 3600)
                # would drop that bracket native right at hour-aligned
                # phases and break bracket lookups at lead == window_end.
                max_step = min(
                    MAX_FORECAST_HOURS,
                    max_lead // BRACKET_INTERVAL_SECONDS + 1,
                )
                for step in range(int(min_step), int(max_step) + 1):
                    added = await self._fetch_one_step(run_dt, step, client)
                    if added > 0:
                        total_fetched += added
                    elif added < 0:
                        total_failed += 1

            # Phase 2: optical-flow interpolation per run.  Fills 10-min
            # synthetic frames between hourly originals so frontal
            # systems over Iberia, southern Italy, Greece, the Balkans,
            # and eastern Europe (the slice ICON-EU covers that DMI DINI
            # doesn't reach) translate smoothly between bracket frames
            # instead of cross-fading.  Idempotent.
            total_interpolated = 0
            if self._blended and settings.regional_interpolation:
                for run_ts in runs_to_consider:
                    total_interpolated += self._interpolate_run_frames(run_ts)

            self._evict_outside_window(window_start, window_end)

            if total_fetched:
                logger.debug(
                    "ICON-EU: %d hourly frame(s) ingested + %d interpolated "
                    "across %d run(s); store now holds %d frame(s)",
                    total_fetched, total_interpolated,
                    len(runs_to_consider), len(self._frames),
                )
            elif total_failed:
                logger.warning(
                    "ICON-EU: no frames ingested (%d file(s) failed)",
                    total_failed,
                )

    def _interpolate_run_frames(self, run_ts: int) -> int:
        """Fill 10-min synthetic frames between hourly originals for one run.

        Pulls this run's hourly precip + snow frames out of
        ``self._frames`` / ``self._snow_masks``, delegates to the shared
        Farneback warper, and memmap-writes synthetic frames (precip
        and snow side-by-side) back into the in-memory dicts at the
        new ``lead_seconds`` keys.

        Returns the number of synthetic precip frames added.  Memoized
        per run: a run whose native hourly lead set is unchanged since
        the last interpolation is skipped, so eviction of below-window
        synthetic frames no longer triggers re-interpolation of an
        unchanged run.
        """
        from librewxr.data.nwp_interpolation import interpolate_run

        frames_by_lead: dict[int, np.ndarray] = {
            lead: arr
            for (r, lead), arr in self._frames.items()
            if r == run_ts
        }
        if len(frames_by_lead) < 2:
            return 0
        native_leads = frozenset(
            lead for lead in frames_by_lead
            if lead % BRACKET_INTERVAL_SECONDS == 0
        )
        if self._interpolated_runs.get(run_ts) == native_leads:
            return 0
        # Output-presence gate: if every consecutive stored lead pair is
        # already at the stored cadence, another interpolate_run pass would
        # create nothing - skip the Farneback work entirely.  Robust to any
        # native-set wobble (failed-then-retried fetches, partial publishes)
        # and to warm restarts (frames on disk, memo empty).
        leads = sorted(frames_by_lead)
        if all(
            leads[i + 1] - leads[i] <= STORED_INTERVAL_SECONDS
            for i in range(len(leads) - 1)
        ):
            self._interpolated_runs[run_ts] = native_leads
            return 0
        snow_by_lead: dict[int, np.ndarray] | None = {
            lead: arr
            for (r, lead), arr in self._snow_masks.items()
            if r == run_ts
        }
        if not snow_by_lead:
            snow_by_lead = None

        aug_frames, aug_snow, _flow = interpolate_run(
            frames_by_lead,
            snow_masks_by_ts=snow_by_lead,
            target_interval_seconds=STORED_INTERVAL_SECONDS,
            log_label=f"ICON-EU interpolation (run {run_ts})",
        )

        added = 0
        for lead, arr in aug_frames.items():
            if (run_ts, lead) in self._frames:
                continue
            mm = self._to_memmap(f"r{run_ts}_l{lead}", arr)
            self._frames[(run_ts, lead)] = mm
            added += 1
        if aug_snow is not None:
            for lead, snow_arr in aug_snow.items():
                if (run_ts, lead) in self._snow_masks:
                    continue
                if (run_ts, lead) not in self._frames:
                    continue
                snow_uint8 = (
                    snow_arr.astype(np.uint8)
                    if snow_arr.dtype != np.uint8
                    else snow_arr
                )
                mm = self._to_memmap(
                    f"r{run_ts}_l{lead}_snow", snow_uint8,
                )
                self._snow_masks[(run_ts, lead)] = mm
        self._interpolated_runs[run_ts] = native_leads
        return added

    async def _fetch_one_step(
        self, run: datetime, step_hour: int, client: httpx.AsyncClient,
    ) -> int:
        """Fetch one step's tot_prec, difference against the previous step,
        encode, and store.  Returns 1 on success, 0 if already loaded,
        -1 on fetch error.
        """
        run_ts = int(run.timestamp())
        lead_seconds = step_hour * BRACKET_INTERVAL_SECONDS

        # Step 0: accumulated precip is zero everywhere (nothing has
        # rained yet at model init).  We still cache it so step 1's diff
        # is straightforward.
        if step_hour == 0:
            if (run_ts, 0) not in self._accum:
                self._accum[(run_ts, 0)] = np.zeros(
                    (ICON_EU_GRID_HEIGHT, ICON_EU_GRID_WIDTH),
                    dtype=np.float32,
                )
            return 0

        # Recover the amount sidecar on upgrades from tile-only snapshots.
        key = (run_ts, lead_seconds)
        amount_path = self._amount_path(*key)
        if key in self._frames and (not settings.icon_eu_precipitation_layer or amount_path.is_file()):
            return 0

        accum = await self._download_native(run, step_hour, "tot_prec", client)
        if accum is None:
            return -1

        # Ensure we have step F-1 cached for the diff.  If not, fetch it.
        prev_key = (run_ts, step_hour - 1)
        prev = self._accum.get(prev_key)
        if prev is None and step_hour - 1 >= 0:
            prev_frame_lead = (step_hour - 1) * BRACKET_INTERVAL_SECONDS
            if (run_ts, prev_frame_lead) in self._frames:
                # Warm restart: frame restored from disk but its accum
                # was not - rebuild just the accum without rewriting the
                # frame (the recursive full fetch would early-return on
                # the existing frame and never rebuild it).
                prev = await self._fetch_accum_only(run, step_hour - 1, client)
            else:
                # Recursive fetch of the previous step.  Step 0 is the
                # zero-baseline; everything else is a real download.
                await self._fetch_one_step(run, step_hour - 1, client)
                prev = self._accum.get(prev_key)
        if prev is None:
            # Couldn't establish a baseline — bail.
            return -1

        rate_mm_per_hour = accum - prev
        if settings.icon_eu_precipitation_layer and not amount_path.is_file():
            # Store hundredths of a millimetre. 65535 means outside the native grid.
            finite = np.isfinite(rate_mm_per_hour)
            amount = np.full(rate_mm_per_hour.shape, PRECIPITATION_NO_DATA, dtype=np.uint16)
            amount[finite] = np.rint(np.clip(rate_mm_per_hour[finite] * 100, 0, PRECIPITATION_NO_DATA - 1))
            atomic_memmap_write(amount_path, amount, what="ICON-EU hourly precipitation")
        if key not in self._frames:
            encoded = precip_rate_to_dbz_encoded(
                rate_mm_per_hour,
                dbz_offset=settings.icon_eu_dbz_offset,
            )
            self._frames[key] = self._to_memmap(f"r{run_ts}_l{lead_seconds}", encoded)
        self._accum[(run_ts, step_hour)] = accum

        # Snow side: a separate t_2m.bz2 file at the same DWD URL
        # pattern.  One extra HTTPS GET per leadtime, bandwidth-cheap
        # (T_2M bz2's compress well).  Decode failures are non-fatal:
        # the precip frame still lands and ``get_snow_mask`` falls
        # through to the next chain source for the affected bracket.
        if self._blended and (run_ts, lead_seconds) not in self._snow_masks:
            await self._fetch_and_store_snow(run, step_hour, client)

        return 1

    async def _fetch_accum_only(
        self, run: datetime, step_hour: int, client: httpx.AsyncClient,
    ) -> np.ndarray | None:
        """Rebuild one step's accum without touching its frame or snow files.

        Warm-restart path: ``_load_cached_frames`` restores frames but not
        ``_accum``, and the recursive prev-step fetch early-returns on an
        existing frame, so the diff baseline for a newly-fetched step
        could never be rebuilt.  This does the tot_prec download + decode
        only.
        """
        run_ts = int(run.timestamp())
        cached = self._accum.get((run_ts, step_hour))
        if cached is not None:
            return cached

        # Step 0 is the zero baseline; no HTTP needed.
        if step_hour == 0:
            baseline = np.zeros(
                (ICON_EU_GRID_HEIGHT, ICON_EU_GRID_WIDTH),
                dtype=np.float32,
            )
            self._accum[(run_ts, 0)] = baseline
            return baseline

        accum = await self._download_native(run, step_hour, "tot_prec", client)
        if accum is None:
            return None

        self._accum[(run_ts, step_hour)] = accum
        return accum

    async def _fetch_and_store_snow(
        self,
        run: datetime,
        step_hour: int,
        client: httpx.AsyncClient,
    ) -> None:
        """Fetch near-surface temperature for the step's snow mask."""

        run_ts = int(run.timestamp())
        lead_seconds = step_hour * BRACKET_INTERVAL_SECONDS
        t2_celsius = await self._download_native(run, step_hour, "t_2m", client)
        if t2_celsius is None:
            return
        threshold = settings.regional_snow_temp_threshold
        snow = compute_snow_mask(t2_celsius, threshold)
        mm = self._to_memmap(f"r{run_ts}_l{lead_seconds}_snow", snow)
        self._snow_masks[(run_ts, lead_seconds)] = mm

    async def _download_native(self, run, step, parameter, client):
        from librewxr.data.retry import retry_get

        async def download(field, lead):
            response = await retry_get(client, file_url(run, lead, field), log_name=f"ICON-EU {field}")
            if response is None or not response.is_success:
                return None
            return response.content

        content = await download(parameter, step)
        if content is None:
            return None
        latitudes = ICON_EU_LAT_MAX - ICON_EU_PIXEL_SIZE * np.arange(ICON_EU_GRID_HEIGHT)
        longitudes = ICON_EU_LON_MIN + ICON_EU_PIXEL_SIZE * np.arange(ICON_EU_GRID_WIDTH)
        values = await self._native_grid.remap(content, download, latitudes, longitudes)
        if values is not None and parameter == "t_2m":
            values -= 273.15
        return values

    def precipitation_hours(self, now: int) -> list[tuple[int, int]]:
        """Forecast hours from one run, starting with the hour containing now."""
        hour = now // 3600 * 3600 + 3600
        runs = sorted(
            {run for run, _ in self._frames if now - 12 * 3600 <= run <= now},
            reverse=True,
        )
        for run in runs:
            times = []
            for valid in range(hour, hour + 6 * 3600, 3600):
                key = (run, valid - run)
                if key not in self._frames or not self._amount_path(*key).is_file():
                    break
                times.append((run, valid))
            if len(times) >= 2:
                return times
        return []

    def _precipitation_amount(self, run: int, valid: int) -> np.ndarray | None:
        lead = valid - run
        if lead <= 0 or lead % 3600 or (run, lead) not in self._frames:
            return None
        try:
            return np.memmap(self._amount_path(run, lead), dtype=np.uint16, mode="r",
                             shape=(ICON_EU_GRID_HEIGHT, ICON_EU_GRID_WIDTH))
        except (OSError, ValueError):
            return None

    def sample_precipitation_hour(
        self, run: int, valid: int, lat: np.ndarray, lon: np.ndarray,
    ) -> np.ndarray | None:
        amount = self._precipitation_amount(run, valid)
        if amount is None:
            return None
        return _sample_precipitation_mm(amount, lat, lon)

    def precipitation_point(self, now: int, latitude: float, longitude: float) -> dict | None:
        row, col = map(round, grid_indices(latitude, longitude))
        if not (0 <= row < ICON_EU_GRID_HEIGHT and 0 <= col < ICON_EU_GRID_WIDTH):
            return None
        hours = []
        run_times = self.precipitation_hours(now)
        for run, valid in run_times:
            amount = self._precipitation_amount(run, valid)
            if amount is None or amount[row, col] == PRECIPITATION_NO_DATA:
                break
            hours.append({"valid": valid, "amount_mm": int(amount[row, col]) / 100})
        if not hours:
            return None
        return {"run": run_times[0][0], "hours": hours}

    # ── Eviction ──────────────────────────────────────────────────────

    def _evict_outside_window(self, window_start: int, window_end: int) -> None:
        # The bottom diff-baseline native (min_step) has worst-case valid
        # time window_start - 3 * BRACKET + 1, so a 3-bracket floor keeps
        # it resident (fetched once per run) instead of unlinked-and-
        # refetched every cycle.  The top needs only 1 bracket because the
        # corrected max_step tops out at window_end + BRACKET exactly
        # (strict '>' eviction keeps it).
        ws = window_start - 3 * BRACKET_INTERVAL_SECONDS
        we = window_end + BRACKET_INTERVAL_SECONDS
        stale_frames = []
        for key in self._frames:
            run_ts, lead = key
            valid_time = run_ts + lead
            if valid_time < ws or valid_time > we:
                stale_frames.append(key)
        for key in stale_frames:
            self._frames.pop(key, None)
            self._snow_masks.pop(key, None)
            try:
                self._frame_path(*key).unlink(missing_ok=True)
                self._amount_path(*key).unlink(missing_ok=True)
            except OSError:
                pass
            try:
                self._snow_frame_path(*key).unlink(missing_ok=True)
            except OSError:
                pass
        # Also evict orphan snow masks whose precip frame is gone — can
        # happen if T_2M decoded successfully but tp for the prior step
        # was never fetched (no precip frame at this lead got produced).
        stale_orphan_snow = []
        for key in self._snow_masks:
            run_ts, lead = key
            valid_time = run_ts + lead
            if valid_time < ws or valid_time > we:
                stale_orphan_snow.append(key)
        for key in stale_orphan_snow:
            self._snow_masks.pop(key, None)
            try:
                self._snow_frame_path(*key).unlink(missing_ok=True)
            except OSError:
                pass
        # Drop accumulated cache for runs whose entire window is outside.
        stale_accums = []
        for (run_ts, step_h) in self._accum:
            valid_time = run_ts + step_h * BRACKET_INTERVAL_SECONDS
            if valid_time < ws - BRACKET_INTERVAL_SECONDS or valid_time > we:
                stale_accums.append((run_ts, step_h))
        for k in stale_accums:
            self._accum.pop(k, None)
        # Drop interpolation memos for runs with no remaining frames.
        live_runs = {run for (run, _lead) in self._frames}
        for run_ts in list(self._interpolated_runs):
            if run_ts not in live_runs:
                del self._interpolated_runs[run_ts]
        if stale_frames:
            logger.info(
                "ICON-EU: evicted %d out-of-window frame(s)", len(stale_frames),
            )

    # ── Lifecycle ─────────────────────────────────────────────────────

    async def close(self) -> None:
        self._frames.clear()
        self._accum.clear()
        self._snow_masks.clear()
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        if not self._persistent:
            shutil.rmtree(self._memmap_dir, ignore_errors=True)
            logger.debug("ICON-EU memmap directory cleaned up")
        else:
            logger.info(
                "ICON-EU cache retained at %s for warm restart", self._memmap_dir,
            )


# ── Grid sampling ────────────────────────────────────────────────────


def _sample_precipitation_mm(amount: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Bilinear hourly amounts. The nearest cell still defines native coverage."""
    row, col = np.broadcast_arrays(*grid_indices(lat, lon))
    last_row, last_col = (size - 1 for size in amount.shape)
    inside = (row >= 0) & (row <= last_row) & (col >= 0) & (col <= last_col)
    if not inside.any():
        return np.full(row.shape, np.nan, dtype=np.float32)
    row = np.clip(row, 0, last_row)
    col = np.clip(col, 0, last_col)
    r0, c0 = row.astype(np.intp), col.astype(np.intp)
    r1, c1 = np.minimum(r0 + 1, last_row), np.minimum(c0 + 1, last_col)
    dr, dc = (row - r0).astype(np.float32), (col - c0).astype(np.float32)
    nearest = amount[np.rint(row).astype(np.intp), np.rint(col).astype(np.intp)]

    numerator = np.zeros(row.shape, dtype=np.float32)
    denominator = np.zeros_like(numerator)
    for rows, cols, weight in (
        (r0, c0, (1 - dr) * (1 - dc)),
        (r0, c1, (1 - dr) * dc),
        (r1, c0, dr * (1 - dc)),
        (r1, c1, dr * dc),
    ):
        values = amount[rows, cols]
        weight *= values != PRECIPITATION_NO_DATA
        numerator += values * weight
        denominator += weight
    valid = inside & (nearest != PRECIPITATION_NO_DATA) & (denominator > 0)
    return np.divide(numerator * np.float32(0.01), denominator,
                     out=np.full_like(numerator, np.nan), where=valid)


def _sample_grid(
    grid: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    bilinear: bool = False,
) -> np.ndarray:
    """Sample a uint8 lat/lon grid at (lat, lon) points."""
    row_f, col_f = grid_indices(lat, lon)

    if not bilinear:
        row = np.rint(row_f).astype(np.int32)
        col = np.rint(col_f).astype(np.int32)
        in_domain = (
            (row >= 0)
            & (row < ICON_EU_GRID_HEIGHT)
            & (col >= 0)
            & (col < ICON_EU_GRID_WIDTH)
        )
        out = np.zeros(lat.shape, dtype=np.uint8)
        if in_domain.any():
            out[in_domain] = grid[row[in_domain], col[in_domain]]
        return out

    r0 = np.floor(row_f).astype(np.int32)
    c0 = np.floor(col_f).astype(np.int32)
    r1 = r0 + 1
    c1 = c0 + 1
    in_domain = (
        (r0 >= 0)
        & (r1 < ICON_EU_GRID_HEIGHT)
        & (c0 >= 0)
        & (c1 < ICON_EU_GRID_WIDTH)
    )
    r0c = np.clip(r0, 0, ICON_EU_GRID_HEIGHT - 1)
    r1c = np.clip(r1, 0, ICON_EU_GRID_HEIGHT - 1)
    c0c = np.clip(c0, 0, ICON_EU_GRID_WIDTH - 1)
    c1c = np.clip(c1, 0, ICON_EU_GRID_WIDTH - 1)
    dr = np.clip(row_f - r0, 0.0, 1.0).astype(np.float32)
    dc = np.clip(col_f - c0, 0.0, 1.0).astype(np.float32)
    v00 = grid[r0c, c0c].astype(np.float32)
    v01 = grid[r0c, c1c].astype(np.float32)
    v10 = grid[r1c, c0c].astype(np.float32)
    v11 = grid[r1c, c1c].astype(np.float32)
    any_zero = (v00 == 0) | (v01 == 0) | (v10 == 0) | (v11 == 0)
    interp = (
        v00 * (1 - dr) * (1 - dc)
        + v01 * (1 - dr) * dc
        + v10 * dr * (1 - dc)
        + v11 * dr * dc
    )
    sampled = np.where(any_zero, v00, interp)
    out = np.clip(sampled + 0.5, 0, 255).astype(np.uint8)
    out[~in_domain] = 0
    return out
