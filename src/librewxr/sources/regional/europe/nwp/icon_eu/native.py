# SPDX-License-Identifier: AGPL-3.0-or-later
"""Map DWD's native ICON-EU cells onto the existing north-up tile grid."""
from __future__ import annotations

import asyncio
import logging

import numpy as np

logger = logging.getLogger(__name__)


def _decode(content):
    from eccodes import codes_get, codes_get_values, codes_new_from_message, codes_release

    message = codes_new_from_message(content)
    try:
        if codes_get(message, "gridType") != "unstructured_grid":
            raise ValueError("Expected an unstructured ICON-EU grid")
        return codes_get(message, "numberOfGridUsed"), codes_get_values(message)
    finally:
        codes_release(message)


def _unit_vectors(latitudes, longitudes):
    latitudes, longitudes = np.deg2rad(latitudes), np.deg2rad(longitudes)
    return np.stack((
        np.cos(latitudes) * np.cos(longitudes),
        np.cos(latitudes) * np.sin(longitudes),
        np.sin(latitudes),
    ), axis=-1)


def _nearest_cells(cell_lat, cell_lon, target_lat, target_lon):
    from scipy.spatial import cKDTree

    tree = cKDTree(_unit_vectors(cell_lat, cell_lon))
    lon, lat = np.meshgrid(target_lon, target_lat)
    # Do not extend the last grid cells to points beyond the model domain.
    _, indices = tree.query(_unit_vectors(lat, lon), distance_upper_bound=8 / 6371)
    return indices


class NativeGridRemapper:
    def __init__(self):
        self._lock = asyncio.Lock()
        self._grid_key = None
        self._indices = None

    async def remap(self, content, download, target_lat, target_lon):
        from eccodes import CodesInternalError

        try:
            number, values = await asyncio.to_thread(_decode, content)
            key = (number, values.size)
            async with self._lock:
                if key != self._grid_key:
                    lat_file, lon_file = await asyncio.gather(download("clat", 0), download("clon", 0))
                    if lat_file is None or lon_file is None:
                        return None
                    lat_grid, lat = await asyncio.to_thread(_decode, lat_file)
                    lon_grid, lon = await asyncio.to_thread(_decode, lon_file)
                    if lat_grid != number or lon_grid != number or lat.shape != values.shape or lon.shape != values.shape:
                        raise ValueError("ICON-EU coordinate and data grids differ")
                    if not (np.isfinite(lat).all() and np.isfinite(lon).all()
                            and np.abs(lat).max() <= 90 and np.abs(lon).max() <= 360):
                        raise ValueError("Invalid ICON-EU cell coordinates")
                    self._indices = await asyncio.to_thread(_nearest_cells, lat, lon, target_lat, target_lon)
                    self._grid_key = key
                indices = self._indices
            # cKDTree marks unmatched targets with index equal to the number of cells.
            return np.append(values.astype(np.float32), np.float32(np.nan))[indices]
        except (CodesInternalError, ValueError) as exc:
            logger.warning("Cannot remap DWD ICON-EU data: %s", exc)
            return None
