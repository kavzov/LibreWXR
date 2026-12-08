# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Delayed source publications must not turn repeated slots into zero motion."""
import numpy as np
import pytest

from librewxr.config import settings
from librewxr.data.nowcast import NowcastGenerator, NowcastStore
from librewxr.data.regions import REGIONS, RegionDef
from librewxr.data.store import RadarFrame


class Store:
    def __init__(self, frames):
        self.frames = {f.timestamp: f for f in frames}

    async def get_timestamps(self):
        return sorted(self.frames)

    async def get_frame(self, ts):
        return self.frames.get(ts)


def scan(x):
    y, xx = np.ogrid[:120, :240]
    return np.where((xx-x)**2 + (y-60)**2 <= 400, 150, 0).astype(np.uint8)


def frame(slot, observed, x):
    return RadarFrame(slot, {'TEST': scan(x)}, {'TEST': observed})


async def pairs(frames):
    store = Store(frames)
    gen = NowcastGenerator(store, NowcastStore(), nowcast_contributions=[])
    previous = dict(frames[-2].regions)
    scales = await gen._observation_pairs(frames[-1], previous,
                                         await store.get_timestamps(), 300)
    return previous, scales


async def test_repeated_publication_uses_previous_distinct_scan():
    frames = [frame(1000, 1000, 100), frame(1300, 1300, 104),
              frame(1600, 1300, 104), frame(1900, 1300, 104)]
    previous, scales = await pairs(frames)
    assert previous['TEST'] is frames[0].regions['TEST']
    assert scales == {'TEST': 1.0}  # 300 s of real motion, not 900 s of slots


async def test_gap_is_scaled_by_source_time_not_slot_time():
    frames = [frame(1000, 1000, 100), frame(1300, 1000, 100),
              frame(1600, 1600, 108), frame(1900, 1600, 108)]
    previous, scales = await pairs(frames)
    assert previous['TEST'] is frames[1].regions['TEST']
    assert scales == {'TEST': 0.5}


@pytest.mark.parametrize('frames', [
    [frame(1000, None, 100), frame(1300, 1300, 104)],
    [frame(1000, 1000, 100), frame(1300, None, 104)],
    [frame(1000, 1000, 100), frame(1300, 1000, 100)],
    [frame(1000, 1000, 100), frame(1900, 1900, 104)],
    [frame(1000, 1000, 100), frame(2200, 1300, 104)],
    [frame(1000, 1300, 100), frame(1300, 1000, 104)],
])
async def test_unknown_repeated_stale_or_unbounded_pair_is_not_used(frames):
    previous, scales = await pairs(frames)
    assert previous == {}
    assert scales == {}


@pytest.fixture
def scan_cadence(monkeypatch):
    """TEST as a source that scans every 600 s under 300 s slots (RRQPE)."""
    monkeypatch.setitem(REGIONS, 'TEST', RegionDef(
        name='TEST', west=0.0, east=24.0, south=0.0, north=12.0,
        pixel_size=0.1, group='TEST', native_interval_seconds=600,
    ))


@pytest.mark.parametrize('frames, prior', [
    # The newest slot repeats the last scan.
    ([frame(1000, 1000, 100), frame(1300, 1000, 100), frame(1600, 1600, 108),
      frame(1900, 1600, 108)], 1),
    # A missing scan: the newest slot repeats a scan 900 s old.
    ([frame(400, 400, 92), frame(700, 400, 92), frame(1000, 1000, 100),
      frame(1300, 1000, 100), frame(1600, 1000, 100), frame(1900, 1000, 100)], 1),
    # A missing scan: the newest slot takes the newer neighbour scan.
    ([frame(1000, 1000, 100), frame(1300, 1000, 100), frame(1600, 1600, 108),
      frame(1900, 2200, 112)], 2),
])
async def test_slow_source_pairs_the_scans_around_repeated_slots(scan_cadence, frames, prior):
    previous, scales = await pairs(frames)
    assert previous['TEST'] is frames[prior].regions['TEST']
    assert scales == {'TEST': 0.5}  # 600 s between the scans, per 300 s


@pytest.mark.parametrize('frames', [
    [frame(0, 0, 96), frame(600, 600, 100), frame(1900, 600, 100)],  # 1300 s old
    [frame(1000, 1000, 100), frame(1300, 2000, 104)],  # 700 s ahead
])
async def test_slow_source_still_drops_stale_or_misdated_scans(scan_cadence, frames):
    previous, scales = await pairs(frames)
    assert previous == {}
    assert scales == {}


async def test_stationary_distinct_scans_remain_stationary():
    frames = [frame(1000, 1000, 100), frame(1300, 1300, 100)]
    previous, scales = await pairs(frames)
    assert np.array_equal(previous['TEST'], frames[-1].regions['TEST'])
    assert scales == {}


async def test_generate_moves_forecast_despite_repeated_latest_slots(monkeypatch):
    for key, value in {'fetch_interval': 300, 'nowcast_enabled': True,
                       'nowcast_frames': 2, 'nowcast_blend_mode': 'radar',
                       'radar_animation_substeps': 2, 'arrow_flow_enabled': False,
                       'nowcast_coarsen_enabled': False}.items():
        monkeypatch.setattr(settings, key, value)
    frames = [frame(1000, 1000, 100), frame(1300, 1300, 104),
              frame(1600, 1300, 104)]
    forecast = NowcastStore()
    gen = NowcastGenerator(Store(frames), forecast, nowcast_contributions=[])
    await gen.generate()
    for ts, expected_x in [(1900, 108), (2200, 112)]:
        result, _ = await forecast.get_frame(ts)
        yy, xx = np.nonzero(result.regions['TEST'] > 75)
        assert xx.mean() == pytest.approx(expected_x, abs=0.8)
    # Distinct source pairing must not smear the repeated observed interval.
    result = await forecast.get_animation_frame(1450)
    assert result is not None
    assert np.array_equal(result.regions['TEST'], frames[-1].regions['TEST'])


async def test_generate_records_the_pair_motion_for_radar_data_clients(monkeypatch):
    for key, value in {'fetch_interval': 300, 'nowcast_enabled': True,
                       'nowcast_frames': 2, 'nowcast_blend_mode': 'radar',
                       'radar_animation_substeps': 2, 'arrow_flow_enabled': False,
                       'nowcast_coarsen_enabled': False,
                       'radar_motion_ring_size': 4}.items():
        monkeypatch.setattr(settings, key, value)
    frames = [frame(1000, 1000, 100), frame(1300, 1300, 104)]
    forecast = NowcastStore()
    try:
        gen = NowcastGenerator(Store(frames), forecast, nowcast_contributions=[])
        await gen.generate()
        entry = forecast.motion_entry(1300)
        assert entry is not None
        assert (entry.version, entry.interval) == (0, 300)
        assert entry.shapes == {'TEST': (120, 240)}
        flow = np.asarray(entry.flows['TEST'], dtype=np.float32)
        # The cell moved 4 px east in one interval.
        yy, xx = np.nonzero(scan(104) > 0)
        assert flow[yy, xx, 0].mean() == pytest.approx(4, abs=0.8)
        assert abs(flow[yy, xx, 1].mean()) < 0.8
        # The next cycle of the same frame content keeps the entry.
        assert not await forecast.record_motion(1300, 0, 300, {}, {})
    finally:
        forecast.cleanup()


@pytest.mark.parametrize('recorded, expected', [
    # The ring stopped at 1300 (a restart, a late fetch): fill the gap.
    ([1300], [1300, 1600, 1900, 2200]),
    # An empty ring does not date the newest flow back over the window.
    ([], [2200]),
])
async def test_generate_records_motion_for_every_slot_it_caught_up(
    monkeypatch, recorded, expected,
):
    for key, value in {'fetch_interval': 300, 'nowcast_enabled': True,
                       'nowcast_frames': 2, 'nowcast_blend_mode': 'radar',
                       'radar_animation_substeps': 2, 'arrow_flow_enabled': False,
                       'nowcast_coarsen_enabled': False,
                       'radar_motion_ring_size': 12}.items():
        monkeypatch.setattr(settings, key, value)
    frames = [frame(ts, ts, 100 + (ts - 1000) // 75)
              for ts in (1000, 1300, 1600, 1900, 2200)]
    forecast = NowcastStore()
    try:
        flow = np.zeros((120, 240, 2), dtype=np.float32)
        for ts in recorded:
            await forecast.record_motion(ts, 0, 300, {'TEST': flow}, {'TEST': (120, 240)})
        gen = NowcastGenerator(Store(frames), forecast, nowcast_contributions=[])
        await gen.generate()
        assert forecast.motion_timestamps() == expected
        newest = np.asarray(forecast.motion_entry(2200).flows['TEST'], dtype=np.float32)
        for ts in expected[len(recorded):]:
            np.testing.assert_array_equal(
                np.asarray(forecast.motion_entry(ts).flows['TEST'], dtype=np.float32),
                newest,
            )
    finally:
        forecast.cleanup()
