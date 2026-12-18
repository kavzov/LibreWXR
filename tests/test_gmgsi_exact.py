# SPDX-License-Identifier: AGPL-3.0-or-later
import asyncio
import struct
import zlib

import numpy as np
import pytest
from fastapi import HTTPException

from librewxr.api import routes
from librewxr.sources.satellite.gmgsi.source import GMGSILWSource, GRID_SHAPE


def test_exact_lw(monkeypatch):
    hour = 1_800_000_000
    lw = GMGSILWSource()
    lw._sorted_timestamps = [hour - 3600, hour, hour + 3600]
    lw._frames = {hour - 3600: np.full(GRID_SHAPE, 91, np.uint8),
                  hour + 3600: np.full(GRID_SHAPE, 200, np.uint8)}
    monkeypatch.setattr(routes, "satellite_grids", {"gmgsi_lw_grid": lw, "gmgsi_vis_grid": object()})

    def read(ts, z=0, x=0, y=0):
        return asyncio.run(routes.satellite_lw_tile(ts, z, x, y))

    with pytest.raises(HTTPException) as gap:
        read(hour)
    assert gap.value.status_code == 410
    for args in [(0,), (hour + 1,), (hour, 2, 4, 0)]:
        with pytest.raises(HTTPException) as bad:
            read(*args)
        assert bad.value.status_code == 400
    lw._frames[hour] = np.full(GRID_SHAPE, 173, np.uint8)
    lw._frames[hour][:, :1000] = 0
    overview = read(hour).body
    assert struct.unpack(">4sIBBBB", overview[:12]) == (b"LW01", hour, 0, 0, 0, 0)

    def decode(body):
        delta = np.frombuffer(zlib.decompress(body[12:]), np.uint8).reshape((514, 514))
        return delta.cumsum(axis=1, dtype=np.uint8)

    codes = decode(overview)
    assert codes[256, 256] == 173
    assert not codes[0].any() and not codes[-1].any() and not codes[:, :80].any()
    detail = read(hour - 3600, 3, 5, 4).body
    assert struct.unpack(">4sIBBBB", detail[:12]) == (b"LW01", hour - 3600, 3, 5, 4, 0)
    assert np.all(decode(detail) == 91)
    lw._frames[hour][:] = np.arange(GRID_SHAPE[1], dtype=np.uint8)
    left = decode(read(hour, 3, 3, 3).body)
    right = decode(read(hour, 3, 4, 3).body)
    np.testing.assert_array_equal(left[:, -2:], right[:, :2])
    below = decode(read(hour, 3, 3, 4).body)
    np.testing.assert_array_equal(left[-2:], below[:2])
    monkeypatch.setattr(routes, "satellite_grids", {})
    with pytest.raises(HTTPException) as offline:
        read(hour)
    assert offline.value.status_code == 503
