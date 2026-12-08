# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""RRQPE frame rebuild between scans (``sources/world/rrqpe/resample.py``).

A synthetic two-zone blend: the west half changes every 10-min scan (GOES,
Himawari), the east half every 15 minutes with the :10/:40 labels repeating
the previous scan byte for byte (Meteosat).  A rain blob moves east at a
constant speed in each half.
"""
from __future__ import annotations

import numpy as np
import pytest

from librewxr.config import settings
from librewxr.sources.world.rrqpe.grid import precip_rate_to_dbz_encoded
from librewxr.sources.world.rrqpe.resample import (
    _RATES,
    RRQPEResampler,
    _min_code,
    parse_longitude_ranges,
    rates_to_codes,
)

PIXEL = 0.25          # 4 columns per 1° band
ROWS, COLS = 48, 160  # 40 bands; columns 0-79 west, 80-159 east
T0 = 1_800_000_000 // 1800 * 1800  # a :00 label
SPEED = 0.4           # px per minute
WEST_X0, EAST_X0 = 10.0, 90.0


def _floor15(ts: int) -> int:
    return ts - ts % 900


def _blob(x: float) -> np.ndarray:
    rows, cols = np.mgrid[0:ROWS, 0:COLS].astype(np.float64)
    rate = 10.0 * np.exp(-((cols - x) ** 2 / (2 * 3.0 ** 2) + (rows - 24) ** 2 / (2 * 5.0 ** 2)))
    return precip_rate_to_dbz_encoded(rate, dbz_offset=settings.rrqpe_dbz_offset)


def _scan(label: int) -> np.ndarray:
    west = _blob(WEST_X0 + SPEED * (label - T0) / 60)
    east = _blob(EAST_X0 + SPEED * (_floor15(label) - T0) / 60)
    return np.concatenate([west[:, :80], east[:, 80:]], axis=1)


def _resampler(labels: list[int], scans: dict[int, np.ndarray] | None = None) -> RRQPEResampler:
    scans = scans if scans is not None else {label: _scan(label) for label in labels}
    return RRQPEResampler(lambda: sorted(scans), scans.get, PIXEL, region_name="TEST")


def _centroid(frame: np.ndarray, c0: int, c1: int) -> float:
    rates = _RATES[frame[:, c0:c1]].astype(np.float64)
    cols = np.arange(c0, c1, dtype=np.float64)
    return float((rates.sum(axis=0) * cols).sum() / rates.sum())


LABELS = [T0 + k * 600 for k in range(10)]  # :00 .. +90 min


def test_repeat_labels_are_byte_identical_in_the_east_only():
    assert np.array_equal(_scan(T0 + 600)[:, 80:], _scan(T0)[:, 80:])
    assert not np.array_equal(_scan(T0 + 600)[:, :80], _scan(T0)[:, :80])
    assert not np.array_equal(_scan(T0 + 1200)[:, 80:], _scan(T0 + 600)[:, 80:])


def test_no_two_neighbouring_frames_repeat():
    resampler = _resampler(LABELS)
    frames = [resampler.build(tau) for tau in range(T0 + 600, T0 + 4800, 300)]
    for previous, frame in zip(frames, frames[1:]):
        assert not np.array_equal(previous[:, 80:], frame[:, 80:])
        assert not np.array_equal(previous[:, :80], frame[:, :80])


@pytest.mark.parametrize("c0, c1, x0", [(0, 80, WEST_X0), (80, 160, EAST_X0)])
def test_blob_moves_at_its_real_speed(c0, c1, x0):
    resampler = _resampler(LABELS)
    for tau in range(T0 + 600, T0 + 4800, 300):
        expected = x0 + SPEED * (tau - T0) / 60
        assert _centroid(resampler.build(tau), c0, c1) == pytest.approx(expected, abs=0.6)


def test_east_bands_floor_to_15_minutes_and_west_bands_keep_the_label():
    resampler = _resampler(LABELS)
    tau = T0 + 1500
    resampler.build(tau)
    floor = resampler.last_report.floor
    west = int((WEST_X0 + SPEED * (tau - T0) / 60) // 4)
    east = int((EAST_X0 + SPEED * (tau - T0) / 60) // 4)
    # The bands under each blob; dry bands follow the nearest wet one.
    assert not floor[west - 1:west + 2].any()
    assert floor[east - 1:east + 2].all()


def test_a_frame_at_a_scan_time_is_that_scan():
    resampler = _resampler(LABELS)
    # West: label :20 is its own time.  East: label :20 is dated :15.
    assert np.array_equal(resampler.build(T0 + 1200)[:, :80], _scan(T0 + 1200)[:, :80])
    assert np.array_equal(resampler.build(T0 + 900)[:, 80:], _scan(T0 + 1200)[:, 80:])


def test_without_the_next_scan_the_frame_holds_the_newest():
    resampler = _resampler(LABELS)
    newest = LABELS[-1]
    frame = resampler.build(newest + 300)
    assert np.array_equal(frame, _scan(newest))
    assert resampler.last_report.hold_bands == COLS // 4


def test_builds_are_deterministic():
    first = _resampler(LABELS).build(T0 + 2100)
    again = _resampler(LABELS)
    again.build(T0 + 3000)  # other cache contents
    assert np.array_equal(again.build(T0 + 2100), first)


def test_a_missing_scan_is_bridged():
    scans = {label: _scan(label) for label in LABELS if label != T0 + 1800}
    resampler = _resampler(LABELS, scans)
    frame = resampler.build(T0 + 1800)
    assert _centroid(frame, 0, 80) == pytest.approx(WEST_X0 + SPEED * 30, abs=0.6)
    assert _centroid(frame, 80, 160) == pytest.approx(EAST_X0 + SPEED * 30, abs=0.6)


def test_no_scan_near_the_content_time_declines():
    resampler = _resampler(LABELS)
    assert resampler.build(LABELS[0] - 600) is None
    assert resampler.build(LABELS[-1] + settings.rrqpe_match_tolerance_seconds + 600) is None


def test_label_time_longitudes_turn_off_the_floor(monkeypatch):
    # The east half spans longitudes -160..-140 on this grid.
    monkeypatch.setattr(settings, "rrqpe_label_time_longitudes", "-160:-140")
    resampler = _resampler(LABELS)
    frame = resampler.build(T0 + 1200)
    assert resampler.last_report.floor_bands == 0
    # Label :20 is its own time now, and :10 (a repeat) is no observation:
    # :20 shows the :20 scan exactly.
    assert np.array_equal(frame[:, 80:], _scan(T0 + 1200)[:, 80:])


def test_repeats_off_the_10_40_phase_keep_the_label():
    # Shift the whole product by 10 minutes: the east repeats land on
    # :20/:50, which is not the observed Meteosat phase.
    shifted = {label + 600: _scan(label) for label in LABELS}
    resampler = RRQPEResampler(lambda: sorted(shifted), shifted.get, PIXEL, region_name="TEST")
    resampler.build(T0 + 2100)
    assert resampler.last_report.floor_bands == 0


def test_rates_round_trip_to_codes():
    offset = settings.rrqpe_dbz_offset
    low = _min_code(offset)
    codes = np.arange(256, dtype=np.uint8)
    back = rates_to_codes(_RATES[codes], low)
    assert np.array_equal(back[low:], codes[low:])
    assert not back[:low].any()
    # The encoder's own floor: 0.01 mm/h and below are 0, just above is ``low``.
    assert precip_rate_to_dbz_encoded(np.array([0.0101]), dbz_offset=offset)[0] == low


def test_parse_longitude_ranges():
    assert parse_longitude_ranges("") == []
    assert parse_longitude_ranges(" 45:75 , 100:110.5") == [(45.0, 75.0), (100.0, 110.5)]
