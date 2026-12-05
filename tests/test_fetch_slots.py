"""Slot mapping for the fetch lag (``librewxr.data.fetch_slots``)."""
import pytest

from librewxr.data import fetch_slots

I = 300
T = 1_796_474_400  # 2026-12-05 12:40:00 UTC, a 5-minute boundary


@pytest.mark.parametrize("offset", [0, 1, 150, 299])
def test_zero_lag_keeps_the_boundary_rule(offset):
    now = T + offset
    assert fetch_slots.newest_slot(now, I, 0) == T
    assert fetch_slots.next_cycle_start(now, I, 0) == T + I
    assert fetch_slots.newest_minutes_ago(now, I, 0) == 0


def test_lag_cycle_fetches_a_published_slot():
    # OPERA publishes slot T about 270 s after T; with lag 320 the cycle
    # for T starts at T+320 (T+5:20) and its newest slot is T.
    lag = 320
    start = fetch_slots.next_cycle_start(T + lag - 1, I, lag)
    assert start == T + lag
    assert fetch_slots.newest_slot(start, I, lag) == T
    # Sources count minutes from the wall-clock boundary T+300.
    assert fetch_slots.minutes_ago(T, start, I) == 5
    assert fetch_slots.newest_minutes_ago(start, I, lag) == 5
    assert fetch_slots.minutes_ago(T - 11 * I, start, I) == 60


@pytest.mark.parametrize("lag", [60, 299, 300, 320, 900])
@pytest.mark.parametrize("offset", [0, 7, 150, 299, 300, 451, 899])
def test_newest_slot_never_runs_ahead_of_its_lag(lag, offset):
    now = T + offset
    newest = fetch_slots.newest_slot(now, I, lag)
    assert newest % I == 0
    assert now - lag - I < newest <= now - lag
    assert fetch_slots.next_cycle_start(now, I, lag) > now
    assert fetch_slots.next_cycle_start(now, I, lag) == newest + I + lag
    # minutes_ago is never negative and stays on the slot grid.
    m = fetch_slots.newest_minutes_ago(now, I, lag)
    assert m >= 0 and (m * 60) % I == 0
