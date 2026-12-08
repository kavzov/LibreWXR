# SPDX-License-Identifier: AGPL-3.0-or-later
"""IFS precipitation pinned to one radar frame.

A past radar frame's model fill (precipitation outside radar coverage and
the rain/snow decision) is frozen when the frame is first built: the
pipeline copies the IFS precipitation field and snow mask of the timestep
nearest the frame into memmaps next to the frame's region files.  Radar
data tiles of that frame are rendered from the copy, so their content and
their token (``{ts}-r{version}{token}``) never change after an IFS update.
See docs/radar-data-tiles.md, "Owner decisions".

Files: ``{ts}_ifspin_{token}_{source_time}_precip.dat`` (uint8, encoded
dBZ) and ``..._snowratio.dat`` (uint8 snow fraction, 0 = rain, 255 = snow),
in the FrameStore's radar directory; pins written before snow fractions
were stored have a boolean ``..._snow.dat`` instead.  The
``{ts}_`` prefix makes every existing sweep (FrameStore eviction,
``RadarFrameCache.cleanup``) remove them together with the frame.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ``model_token`` form of an IFS model version: m{YYYYMMDDHHMM}g{grid}c{content}.
PIN_TOKEN_RE = re.compile(r"^m\d{12}g\d{1,6}c\d{1,9}$")
_FILE_RE = re.compile(
    r"^(?P<ts>\d+)_ifspin_(?P<token>m\d{12}g\d{1,6}c\d{1,9})_"
    r"(?P<source>\d+)_(?P<kind>precip|snowratio|snow)\.dat$"
)

# Snow file kind -> dtype.  ``snow`` is the legacy boolean mask.
SNOW_FILE_DTYPES = {"snowratio": np.dtype(np.uint8), "snow": np.dtype(np.bool_)}


def snow_file_kind(snow: np.ndarray) -> str:
    """File kind a pinned snow array is written under, by its dtype."""

    return "snowratio" if snow.dtype == np.uint8 else "snow"


@dataclass(frozen=True)
class PinnedModel:
    """IFS precipitation snapshot behind one past radar frame."""

    token: str  # model_token() of the IFS version the copy came from
    source_time: int  # IFS valid time that was copied
    precip: np.ndarray  # uint8 encoded dBZ, IFS grid shape
    snow: np.ndarray | None  # uint8 snow fraction (legacy: bool mask), or None

    @property
    def nbytes(self) -> int:
        return self.precip.nbytes + (0 if self.snow is None else self.snow.nbytes)


def pin_file_stem(timestamp: int, token: str, source_time: int) -> str:
    return f"{int(timestamp)}_ifspin_{token}_{int(source_time)}"


def find_pinned_files(directory: Path, timestamp: int) -> tuple[str, int, Path, Path | None] | None:
    """``(token, source_time, precip_path, snow_path)`` already on disk, if any.

    ``snow_path`` is the ``_snowratio.dat`` fraction when present, else a
    legacy ``_snow.dat`` mask; :data:`SNOW_FILE_DTYPES` by
    :func:`pinned_snow_kind` gives its dtype.

    A restarted pipeline restores its frames from disk; their pins must be
    reused, not re-taken from whatever IFS run is loaded now.  With several
    candidates (not produced by this code) the first in name order wins.
    """

    candidates: dict[tuple[str, int], dict[str, Path]] = {}
    for path in Path(directory).glob(f"{int(timestamp)}_ifspin_*.dat"):
        match = _FILE_RE.match(path.name)
        if match is None or int(match["ts"]) != int(timestamp):
            continue
        key = (match["token"], int(match["source"]))
        candidates.setdefault(key, {})[match["kind"]] = path
    for key in sorted(candidates):
        files = candidates[key]
        if "precip" in files:
            snow = files.get("snowratio") or files.get("snow")
            return key[0], key[1], files["precip"], snow
    return None


def pinned_snow_kind(path: Path) -> str:
    """``snowratio`` or ``snow`` for a pinned snow file name."""

    match = _FILE_RE.match(Path(path).name)
    if match is None or match["kind"] == "precip":
        raise ValueError(f"not a pinned snow file: {path}")
    return match["kind"]


def ifs_model_pinner(grid):
    """``FrameStore.set_model_pinner`` callable for an ``ECMWFGrid``."""

    from librewxr.tiles.radar_data import model_token

    def pin(timestamp: int):
        taken = grid.pin_precipitation(timestamp)
        if taken is None:
            return None
        version, source_time, precip, snow = taken
        token = model_token(version)
        if not PIN_TOKEN_RE.match(token):
            return None  # unpublished run: nothing to pin yet
        return token, source_time, precip, snow

    return pin


def attach_ifs_pinner(store, sources) -> bool:
    """Pin the IFS fill to ``store``'s frames when IFS is in the NWP chain."""

    from librewxr.sources.world.ifs.grid import GRID_HEIGHT, GRID_WIDTH, ECMWFGrid

    for source in sources:
        if isinstance(source, ECMWFGrid):
            store.set_model_pinner(ifs_model_pinner(source), (GRID_HEIGHT, GRID_WIDTH))
            return True
    return False
