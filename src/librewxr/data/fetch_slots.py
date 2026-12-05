# SPDX-License-Identifier: AGPL-3.0-or-later
"""Map wall-clock time to radar frame slots.

A slot is a multiple of ``fetch_interval``. With ``fetch_lag`` 0 the cycle
that starts at a boundary fetches the slot of that boundary. A source that
publishes later than that (OPERA: about 4.5 min) has nothing for the slot
yet, so the fetcher fills it from the previous slot, and the newest frame
duplicates the one before it until the next cycle.

With a lag ``L`` the cycle for slot ``T`` starts at ``T + L`` and the newest
slot is ``T``. Sources keep receiving ``minutes_ago`` relative to the
current wall-clock boundary, which is how every source computes its target
time, so no source has to know about the lag.
"""
from __future__ import annotations


def newest_slot(now: float, interval: int, lag: int) -> int:
    """Newest slot whose cycle has started at ``now``."""
    return int((now - lag) // interval) * interval


def next_cycle_start(now: float, interval: int, lag: int) -> int:
    """Start of the first cycle after ``now`` (fetches the next slot)."""
    return newest_slot(now, interval, lag) + interval + lag


def minutes_ago(ts: int, now: float, interval: int) -> int:
    """``ts`` as minutes before the current wall-clock boundary."""
    return (int(now // interval) * interval - ts) // 60


def newest_minutes_ago(now: float, interval: int, lag: int) -> int:
    """``minutes_ago`` of the newest slot (0 when ``lag`` is 0)."""
    return minutes_ago(newest_slot(now, interval, lag), now, interval)
