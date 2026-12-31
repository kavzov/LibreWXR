# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""OPERA stations that scan every 15 minutes: detection, rebuild, revision."""
import io
from datetime import datetime, timezone

import h5py
import httpx
import numpy as np
import pytest

from librewxr.config import settings
from librewxr.data.fetcher import RadarFetcher
from librewxr.data.nowcast import _compute_flow
from librewxr.data.store import FrameStore
from librewxr.sources.regional.europe.radar.opera import (
    OperaSource,
    periodic,
    radar_provider,
)
from librewxr.sources.regional.europe.radar.opera.periodic import (
    MAX_COMPOSITES,
    Composite,
    PeriodicStations,
    gap_phase,
)
from librewxr.sources.regional.europe.radar.opera.regions import OPERA
from librewxr.sources.regional.europe.radar.opera.stations import (
    STATIONS,
    STATIONS_BY_CODE,
)
from librewxr.tiles.cache import TileCache

pytestmark = pytest.mark.sources

T0 = 1798740000  # 2026-12-31 18:00 UTC, a gap slot
SHAPE = (OPERA.height, OPERA.width)
ALL = frozenset({"ltvil", "ltlau", "essft"})
ROW, COL = 2036, 2917  # ltvil
SPEED = 12  # px east per 15 minutes


def scan_code(cycle: int) -> np.ndarray:
    """A smooth rain field around ltvil at the cycle's scan; plus far rain."""
    pixels = np.zeros(SHAPE, dtype=np.uint8)
    y, x = np.mgrid[-150:150, -150:150].astype(np.float32)
    centre = SPEED * cycle
    for dy, dx, peak in ((-40, -60, 60), (30, -20, 50), (-10, 40, 40)):
        blob = peak * np.exp(-((y - dy) ** 2 + (x - dx - centre) ** 2) / 500.0)
        crop = pixels[ROW - 150:ROW + 150, COL - 150:COL + 150]
        np.maximum(crop, np.where(blob > 5, 64 + blob, 0).astype(np.uint8), out=crop)
    pixels[3000:3050, 1000:1050] = 111  # another radar, far away
    return pixels


def composite_at(slot: int, *, absent=(), steady: bool = False):
    """What OPERA serves for a slot: ``(pixels, nodes)``."""
    step = (slot - T0) // 300
    cycle, phase = divmod(step, 3)
    gone = set(absent)
    if phase == 0 and not steady:
        gone.add("ltvil")
    if "ltvil" in gone:
        pixels = np.zeros(SHAPE, dtype=np.uint8)
        pixels[3000:3050, 1000:1050] = 111
    else:
        pixels = scan_code(cycle if phase else cycle - 1)
    return pixels, ALL - gone


def stations_with(slots, **kwargs) -> PeriodicStations:
    p = PeriodicStations(OPERA, STATIONS_BY_CODE)
    for slot in slots:
        p.add(slot, Composite.pack(*composite_at(slot, **kwargs)))
    return p


def centre_of(pixels: np.ndarray) -> float:
    """Column of the rain's centre, relative to ltvil."""
    crop = pixels[ROW - 150:ROW + 150, COL - 200:COL + 200].astype(np.float64)
    return float((crop.sum(axis=0) * (np.arange(400) - 200)).sum() / crop.sum())


def slots(first: int, last: int) -> list[int]:
    return [T0 + 300 * i for i in range(first, last + 1)]


# ── detection ────────────────────────────────────────────────────────


def test_station_codes_match_the_coverage_list():
    assert list(STATIONS_BY_CODE.values()) == STATIONS
    assert all(len(code) == 5 for code in STATIONS_BY_CODE)


def test_gap_phase_finds_a_fifteen_minute_station():
    assert gap_phase({s: s % 900 != 300 for s in slots(-12, 0)}) == 300


@pytest.mark.parametrize("missing", [
    [], [0], [0, 3], [0, 1, 2], [0, 3, 6, 7, 8, 10], list(range(13)),
])
def test_gap_phase_ignores_other_outages(missing):
    assert gap_phase({s: i not in missing for i, s in enumerate(slots(0, 12))}) is None


def test_gap_phase_survives_one_extra_absence_and_ends_with_a_return():
    presence = {s: (s - T0) % 900 != 0 for s in slots(0, 12)}
    presence[T0 + 300] = False
    assert gap_phase(presence) == T0 % 900
    presence[T0 + 12 * 300] = True
    assert gap_phase(presence) is None


# ── rebuild ──────────────────────────────────────────────────────────


def test_rain_moves_by_thirds_between_scans():
    p = stations_with(slots(-12, 4))
    frames = [p.rebuild(T0 + 300 * i) for i in (1, 2, 3, 4)]
    assert not any(provisional for _, provisional in frames)
    centres = [centre_of(pixels) for pixels, _ in frames]
    np.testing.assert_allclose(np.diff(centres), SPEED / 3, atol=1.0)
    # The anchors are the composites as they came.
    for (pixels, _), i in zip((frames[0], frames[3]), (1, 4)):
        np.testing.assert_array_equal(pixels, composite_at(T0 + 300 * i)[0])


def test_rain_area_does_not_swell_between_scans():
    p = stations_with(slots(-12, 4))
    areas = [np.count_nonzero(p.rebuild(T0 + 300 * i)[0]) for i in (1, 2, 3, 4)]
    assert max(areas) / min(areas) < 1.1


def test_measured_flow_is_a_third_of_the_scan_to_scan_motion():
    p = stations_with(slots(-12, 4))
    crop = np.s_[ROW - 150:ROW + 150, COL - 150:COL + 150]
    frames = [p.rebuild(T0 + 300 * i)[0] for i in (1, 2, 3, 4)]
    for a, b in zip(frames, frames[1:]):
        # The whole region at the nowcast's own resolution, as in the pipeline.
        flow = _compute_flow(a, b)[crop]
        assert np.median(flow[b[crop] > 74][:, 0]) == pytest.approx(SPEED / 3, abs=0.3)


def test_pixels_outside_the_cell_are_untouched():
    p = stations_with(slots(-12, 4))
    raw = composite_at(T0 + 900)[0]
    pixels, _ = p.rebuild(T0 + 900)
    rows, cols = np.nonzero(pixels != raw)
    assert rows.size
    assert np.hypot(rows - ROW, cols - COL).max() < 251
    # Nearer to Laukuva than to Vilnius: Laukuva's own data stays.
    lau_row, lau_col = p._position["ltlau"]
    own = np.hypot(rows + 0.5 - p._position["ltvil"][0], cols + 0.5 - p._position["ltvil"][1])
    assert (own < np.hypot(rows + 0.5 - lau_row, cols + 0.5 - lau_col)).all()


def test_newest_frames_are_extrapolated_and_provisional():
    p = stations_with(slots(-12, 3))
    ahead = {i: p.rebuild(T0 + 300 * i) for i in (1, 2, 3)}
    assert [ahead[i][1] for i in (1, 2, 3)] == [False, True, True]
    centres = [centre_of(ahead[i][0]) for i in (1, 2, 3)]
    np.testing.assert_allclose(np.diff(centres), SPEED / 3, atol=1.0)
    p.add(T0 + 1200, Composite.pack(*composite_at(T0 + 1200)))
    assert not p.rebuild(T0 + 600)[1] and not p.rebuild(T0 + 900)[1]


def test_a_lost_scan_ends_the_extrapolation():
    p = stations_with(slots(-12, 3))
    for i in (4, 5, 6):
        p.add(T0 + 300 * i, Composite.pack(*composite_at(T0 + 300 * i, absent={"ltvil"})))
    # 20 minutes after the last scan the rain still moves, later it does not.
    assert centre_of(p.rebuild(T0 + 1200)[0]) > centre_of(p.rebuild(T0 + 900)[0])
    pixels, provisional = p.rebuild(T0 + 1500)
    np.testing.assert_array_equal(pixels, composite_at(T0 + 1500, absent={"ltvil"})[0])
    assert not provisional


def test_a_late_scan_is_taken_from_the_next_composite():
    p = stations_with(slots(-12, 3))
    p.add(T0 + 1200, Composite.pack(*composite_at(T0 + 1200, absent={"ltvil"})))
    p.add(T0 + 1500, Composite.pack(*composite_at(T0 + 1500)))
    pixels, provisional = p.rebuild(T0 + 1200)
    assert not provisional
    assert centre_of(pixels) == pytest.approx(centre_of(composite_at(T0 + 1500)[0]), abs=0.5)


def test_a_five_minute_station_and_short_history_change_nothing():
    steady = stations_with(slots(-12, 3), steady=True)
    np.testing.assert_array_equal(
        steady.rebuild(T0 + 900)[0], composite_at(T0 + 900, steady=True)[0],
    )
    young = stations_with(slots(0, 3))
    np.testing.assert_array_equal(young.rebuild(T0 + 900)[0], composite_at(T0 + 900)[0])


def test_a_composite_without_nodes_is_served_as_it_came():
    p = stations_with(slots(-12, 3))
    raw = composite_at(T0 + 900)[0]
    p.add(T0 + 900, Composite.pack(raw, None))
    pixels, provisional = p.rebuild(T0 + 900)
    np.testing.assert_array_equal(pixels, raw)
    assert not provisional


def test_the_least_used_composites_are_dropped():
    p = PeriodicStations(OPERA, STATIONS_BY_CODE)
    empty = Composite.pack(np.zeros(SHAPE, dtype=np.uint8), ALL)
    for slot in reversed(slots(0, MAX_COMPOSITES)):
        p.add(slot, empty)
    assert len(p._composites) == MAX_COMPOSITES
    assert T0 in p and T0 + MAX_COMPOSITES * 300 not in p


# ── source and fetcher ───────────────────────────────────────────────


def product(slot: int, *, nodes: bool = True, **kwargs) -> bytes:
    codes, stations = composite_at(slot, **kwargs)
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        dt = datetime.fromtimestamp(slot, timezone.utc)
        what = f.create_group("what")
        what.attrs["date"] = dt.strftime("%Y%m%d").encode()
        what.attrs["time"] = dt.strftime("%H%M%S").encode()
        if nodes:
            f.create_group("how").attrs["nodes"] = np.bytes_(
                ", ".join(f"'{s}'" for s in sorted(stations)),
            )
        d = f.create_group("dataset1/data1")
        dbz = np.where(codes > 0, codes / 2.0 - 32.0 + 0.1, -8888000.0).astype(np.float32)
        d.create_dataset("data", data=dbz, compression="gzip", compression_opts=1)
        w = d.create_group("what")
        for key, value in {
            "gain": 1.0, "offset": 0.0, "nodata": -9999000.0, "undetect": -8888000.0,
        }.items():
            w.attrs[key] = value
    return buf.getvalue()


class Bucket:
    """The backup endpoint up to ``now``; the primary answers 404."""

    def __init__(self, monkeypatch, **kwargs):
        self.now = T0
        self.lost: set[int] = set()
        self.calls: list[int] = []
        self._kwargs = kwargs
        self._files: dict[int, bytes] = {}
        monkeypatch.setattr(
            "librewxr.sources.regional.europe.radar.opera.source.retry_get", self.get,
        )

    async def get(self, client, url, **kwargs):
        if "backup" not in url:
            return httpx.Response(404)
        stamp = url.split("OPERA@")[1][:13]
        slot = int(datetime.strptime(stamp, "%Y%m%dT%H%M")
                   .replace(tzinfo=timezone.utc).timestamp())
        self.calls.append(slot)
        if slot > self.now or slot in self.lost:
            return httpx.Response(404)
        if slot not in self._files:
            self._files[slot] = product(slot, **self._kwargs)
        return httpx.Response(200, content=self._files[slot])


@pytest.fixture
async def source():
    src = OperaSource(periodic_rebuild=True)
    yield src
    await src.close()


async def test_first_fetch_loads_the_history_once(monkeypatch, source):
    bucket = Bucket(monkeypatch)
    bucket.now = T0 + 900
    result = await source._fetch_hdf5(bucket.now)
    assert result.provisional and result.observed_at == bucket.now
    assert centre_of(result.data) > centre_of(composite_at(T0 + 600)[0])
    assert sorted(bucket.calls) == slots(-9, 3)
    # The next slot downloads only itself.
    bucket.calls.clear()
    bucket.now += 300
    assert not (await source._fetch_hdf5(bucket.now)).provisional
    assert bucket.calls == [bucket.now]


async def test_a_long_backfill_rebuilds_its_oldest_slots(monkeypatch, source):
    monkeypatch.setattr(periodic, "MAX_COMPOSITES", 20)
    bucket = Bucket(monkeypatch)
    bucket.now = T0
    wanted = [T0 - 900 * i - 300 * j for i in range(12) for j in (0, 1)]
    for slot in wanted:
        result = await source._fetch_hdf5(slot)
        if (slot - T0) % 900 == 0:  # a gap slot
            assert centre_of(result.data) > centre_of(composite_at(slot - 300)[0])


async def test_missing_history_is_not_asked_for_on_every_call(monkeypatch, source):
    bucket = Bucket(monkeypatch)
    bucket.now = T0 + 900
    bucket.lost = set(slots(-9, -4))
    await source._fetch_hdf5(bucket.now)
    bucket.calls.clear()
    await source._fetch_hdf5(bucket.now)
    assert bucket.calls == []


async def test_products_without_nodes_pass_through(monkeypatch, source):
    bucket = Bucket(monkeypatch, nodes=False)
    bucket.now = T0 + 900
    result = await source._fetch_hdf5(bucket.now)
    np.testing.assert_array_equal(result.data, composite_at(bucket.now)[0])
    assert not result.provisional


async def test_switched_off_the_source_serves_the_composite(monkeypatch):
    bucket = Bucket(monkeypatch)
    bucket.now = T0 + 900
    src = radar_provider(settings).instance
    try:
        result = await src._fetch_hdf5(bucket.now)
        np.testing.assert_array_equal(result.data, composite_at(bucket.now)[0])
        assert not result.provisional and bucket.calls == [bucket.now]
        assert src.revision_window_seconds == 0
    finally:
        await src.close()


@pytest.fixture
def pipeline(monkeypatch):
    """``cycle(slot)`` runs one fetch cycle of an OPERA-only fetcher."""
    monkeypatch.setattr(settings, "fetch_interval", 300)
    monkeypatch.setattr(settings, "fetch_lag", 0)
    monkeypatch.setattr(settings, "max_frames", 6)
    monkeypatch.setattr(settings, "despeckle_min_neighbors", 0)
    clock = {"now": 0.0}
    for module in ("librewxr.data.fetcher", "librewxr.sources.regional.europe.radar.opera.source"):
        monkeypatch.setattr(f"{module}.time.time", lambda: clock["now"])
    bucket = Bucket(monkeypatch)
    store = FrameStore(max_frames=20)

    def new_fetcher() -> RadarFetcher:
        fetcher = RadarFetcher(store, TileCache(max_mb=1))
        fetcher._enabled_regions = [OPERA]
        fetcher._sources = {"OPERA": OperaSource(periodic_rebuild=True)}
        return fetcher

    async def cycle(fetcher: RadarFetcher, slot: int) -> None:
        bucket.now = slot
        clock["now"] = float(slot)
        await fetcher._fetch_all_frames()

    return bucket, store, new_fetcher, cycle


async def test_provisional_frames_are_revised_once(pipeline):
    bucket, store, new_fetcher, cycle = pipeline
    fetcher = new_fetcher()
    await cycle(fetcher, T0 + 600)
    await cycle(fetcher, T0 + 900)
    before = {s: store.frame_version(s) for s in (T0 + 300, T0 + 600, T0 + 900)}
    first = (await store.get_frame(T0 + 900)).regions["OPERA"].copy()
    for slot in (T0 + 1200, T0 + 1500, T0 + 1800):
        await cycle(fetcher, slot)
    after = {s: store.frame_version(s) for s in before}
    assert [after[s] - before[s] for s in before] == [0, 1, 1]
    assert not np.array_equal(first, (await store.get_frame(T0 + 900)).regions["OPERA"])
    assert set(fetcher._carried_regions) == {T0 + 1500, T0 + 1800}
    await fetcher._sources["OPERA"].close()


async def test_a_restart_finishes_provisional_frames(pipeline):
    bucket, store, new_fetcher, cycle = pipeline
    old = new_fetcher()
    await cycle(old, T0 + 900)
    version = store.frame_version(T0 + 900)
    await old._sources["OPERA"].close()
    fetcher = new_fetcher()
    await cycle(fetcher, T0 + 1200)
    assert store.frame_version(T0 + 900) == version + 1
    assert T0 + 900 not in fetcher._carried_regions
    await fetcher._sources["OPERA"].close()
