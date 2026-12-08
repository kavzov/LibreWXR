# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Round-trip tests for the persisted coverage/feather mask cache.

``save_masks`` / ``load_masks`` share the built coverage + feather masks
between processes via read-only memmaps under the cache dir.  These tests
verify the round trip (build -> save -> load into fresh module state ->
identical arrays), the failure modes (missing manifest, signature
mismatch, missing / truncated files), and that the parameter signature
actually tracks the inputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from librewxr.data import coverage as cov

pytestmark = pytest.mark.store


@pytest.fixture
def _mask_state():
    """Restore the module-global mask dicts after each test."""
    state = [
        cov._COVERAGE_MASKS, cov._FEATHER_MASKS, cov._COVERAGE_MARGINS,
        cov._COVERAGE_RANGES_KM, cov._SNOW_MARGINS_KM,
    ]
    before = [dict(d) for d in state]
    yield
    for d, saved in zip(state, before):
        d.clear()
        d.update(saved)


# Tiny synthetic station sets over small real regions (SVCOMP / TWCOMP) so
# the station-circle rasterisation stays cheap.
_STATIONS: dict[str, list[tuple[float, float]]] = {
    "SVCOMP": [(13.7, -89.2), (13.9, -88.9), (14.2, -89.4)],
    "TWCOMP": [(23.5, 120.5), (22.6, 120.3)],
}
_ENABLED = ["SVCOMP", "TWCOMP"]
_OVERRIDES = {"SVCOMP": 120.0}


def _build_and_snapshot():
    """Build masks for the synthetic set; snapshot copies of the arrays."""
    cov.build_coverage_masks(_STATIONS, range_overrides=_OVERRIDES)
    cov.build_feather_masks()
    expected_cov = {
        name: (mask.copy(), west, south, dx, dy)
        for name, (mask, west, south, dx, dy) in cov._COVERAGE_MASKS.items()
    }
    expected_feather = {
        name: (mask.copy(), west, south, dx, dy)
        for name, (mask, west, south, dx, dy) in cov._FEATHER_MASKS.items()
    }
    return expected_cov, expected_feather


def test_save_load_roundtrip(tmp_path: Path, _mask_state):
    """Built masks survive a save -> fresh state -> load cycle byte-for-byte."""
    expected_cov, expected_feather = _build_and_snapshot()
    assert set(expected_cov) == {"SVCOMP", "TWCOMP"}

    cov.save_masks(tmp_path, _ENABLED, _STATIONS, range_overrides=_OVERRIDES)

    # Fresh module state: nothing loaded yet.
    cov._COVERAGE_MASKS.clear()
    cov._FEATHER_MASKS.clear()
    assert cov.load_masks(
        tmp_path, _ENABLED, _STATIONS, range_overrides=_OVERRIDES,
    ) is True

    assert set(cov._COVERAGE_MASKS) == {"SVCOMP", "TWCOMP"}
    assert set(cov._FEATHER_MASKS) == {"SVCOMP", "TWCOMP"}
    for name, (exp_mask, exp_west, exp_south, exp_dx, exp_dy) in expected_cov.items():
        loaded_mask, west, south, dx, dy = cov._COVERAGE_MASKS[name]
        np.testing.assert_array_equal(loaded_mask, exp_mask)
        assert (west, south, dx, dy) == (exp_west, exp_south, exp_dx, exp_dy)
        loaded_feather, f_west, f_south, f_dx, f_dy = cov._FEATHER_MASKS[name]
        exp_feather = expected_feather[name][0]
        np.testing.assert_array_equal(loaded_feather, exp_feather)
        assert (f_west, f_south, f_dx, f_dy) == (exp_west, exp_south, exp_dx, exp_dy)


def test_save_load_roundtrip_with_polygon(tmp_path: Path, _mask_state):
    """Polygon-based masks (the JPCOMP-style path) persist and load alike."""
    polygon = {
        "SVCOMP": [
            [(13.0, -90.0), (13.0, -87.5), (14.8, -87.5), (14.8, -90.0)],
        ],
    }
    cov.build_coverage_masks({}, coverage_polygons=polygon)
    cov.build_feather_masks()
    expected = {
        name: mask.copy()
        for name, (mask, _w, _s, _dx, _dy) in cov._COVERAGE_MASKS.items()
    }
    assert set(expected) == {"SVCOMP"}

    cov.save_masks(tmp_path, ["SVCOMP"], {}, coverage_polygons=polygon)
    cov._COVERAGE_MASKS.clear()
    cov._FEATHER_MASKS.clear()
    assert cov.load_masks(
        tmp_path, ["SVCOMP"], {}, coverage_polygons=polygon,
    ) is True
    np.testing.assert_array_equal(cov._COVERAGE_MASKS["SVCOMP"][0], expected["SVCOMP"])


def test_file_layout(tmp_path: Path, _mask_state):
    """Save writes one .dat per mask kind plus a manifest; no tmp leftovers."""
    _build_and_snapshot()
    cov.save_masks(tmp_path, _ENABLED, _STATIONS, range_overrides=_OVERRIDES)

    mask_dir = tmp_path / cov.MASK_CACHE_DIRNAME
    files = sorted(p.name for p in mask_dir.iterdir())
    assert files == [
        "SVCOMP.coverage.dat",
        "SVCOMP.feather.dat",
        "SVCOMP.margin.dat",
        "TWCOMP.coverage.dat",
        "TWCOMP.feather.dat",
        "TWCOMP.margin.dat",
        "masks.json",
    ]

    manifest = json.loads((mask_dir / "masks.json").read_text())
    assert manifest["format_version"] == cov.MASK_FORMAT_VERSION
    assert manifest["signature"] == cov.mask_signature(
        _ENABLED, _STATIONS, range_overrides=_OVERRIDES,
    )
    assert set(manifest["regions"]) == {"SVCOMP", "TWCOMP"}
    sv = manifest["regions"]["SVCOMP"]
    assert sv["coverage"]["dtype"] == "bool"
    assert sv["feather"]["dtype"] == "float32"
    assert sv["coverage"]["shape"] == sv["feather"]["shape"]
    assert sv["margin"]["dtype"] == "float32"
    assert sv["margin"]["shape"] == sv["coverage"]["shape"]
    assert sv["range_km"] == 120.0
    # No leftover tmp files after a clean save.
    assert not list(mask_dir.glob("*.tmp.*"))


def test_load_missing_manifest_returns_false(tmp_path: Path, _mask_state):
    """No masks.json -> False and the dicts stay untouched."""
    cov._COVERAGE_MASKS.clear()
    cov._FEATHER_MASKS.clear()
    assert cov.load_masks(
        tmp_path, _ENABLED, _STATIONS, range_overrides=_OVERRIDES,
    ) is False
    assert cov._COVERAGE_MASKS == {}
    assert cov._FEATHER_MASKS == {}


def test_load_rejects_signature_mismatch(tmp_path: Path, _mask_state):
    """Different build parameters -> signature mismatch -> False, no install."""
    _build_and_snapshot()
    cov.save_masks(tmp_path, _ENABLED, _STATIONS, range_overrides=_OVERRIDES)

    cov._COVERAGE_MASKS.clear()
    cov._FEATHER_MASKS.clear()

    # Same region set, but one station moved — the mask content changes.
    moved = {name: list(stations) for name, stations in _STATIONS.items()}
    moved["SVCOMP"][0] = (13.75, -89.25)
    assert cov.load_masks(
        tmp_path, _ENABLED, moved, range_overrides=_OVERRIDES,
    ) is False
    assert cov._COVERAGE_MASKS == {}
    assert cov._FEATHER_MASKS == {}

    # A different enabled-region set is also a signature change.
    assert cov.load_masks(
        tmp_path, ["SVCOMP"], {"SVCOMP": _STATIONS["SVCOMP"]},
        range_overrides=_OVERRIDES,
    ) is False
    assert cov._COVERAGE_MASKS == {}
    assert cov._FEATHER_MASKS == {}


def test_load_rejects_missing_file(tmp_path: Path, _mask_state):
    """A deleted .dat file fails the load and leaves the dicts untouched."""
    _build_and_snapshot()
    cov.save_masks(tmp_path, _ENABLED, _STATIONS, range_overrides=_OVERRIDES)

    (tmp_path / cov.MASK_CACHE_DIRNAME / "SVCOMP.feather.dat").unlink()
    cov._COVERAGE_MASKS.clear()
    cov._FEATHER_MASKS.clear()
    assert cov.load_masks(
        tmp_path, _ENABLED, _STATIONS, range_overrides=_OVERRIDES,
    ) is False
    assert cov._COVERAGE_MASKS == {}
    assert cov._FEATHER_MASKS == {}


def test_load_rejects_truncated_file(tmp_path: Path, _mask_state):
    """A truncated .dat file (e.g. crashed writer) fails the load cleanly."""
    _build_and_snapshot()
    cov.save_masks(tmp_path, _ENABLED, _STATIONS, range_overrides=_OVERRIDES)

    feather = tmp_path / cov.MASK_CACHE_DIRNAME / "SVCOMP.feather.dat"
    feather.write_bytes(feather.read_bytes()[:16])
    cov._COVERAGE_MASKS.clear()
    cov._FEATHER_MASKS.clear()
    assert cov.load_masks(
        tmp_path, _ENABLED, _STATIONS, range_overrides=_OVERRIDES,
    ) is False
    assert cov._COVERAGE_MASKS == {}
    assert cov._FEATHER_MASKS == {}


def test_signature_tracks_parameters(_mask_state):
    """mask_signature is deterministic and changes with any input."""
    base = cov.mask_signature(_ENABLED, _STATIONS, range_overrides=_OVERRIDES)
    assert base == cov.mask_signature(
        _ENABLED, _STATIONS, range_overrides=_OVERRIDES,
    )

    moved = {name: list(stations) for name, stations in _STATIONS.items()}
    moved["SVCOMP"].append((13.5, -89.1))
    assert cov.mask_signature(_ENABLED, moved, range_overrides=_OVERRIDES) != base

    assert cov.mask_signature(
        ["SVCOMP"], {"SVCOMP": _STATIONS["SVCOMP"]}, range_overrides=_OVERRIDES,
    ) != base
    assert cov.mask_signature(
        _ENABLED, _STATIONS, range_overrides={"SVCOMP": 150.0},
    ) != base


def test_opera_covers_200_km_around_each_station(_mask_state):
    """OPERA counts as radar only within 200 km of a station.

    Beyond that the satellite estimate or the model fills dry pixels,
    and the radar data tiles flag the pixels as not radar.
    """
    from librewxr.sources.regional.europe.radar.opera.stations import (
        RANGE_OVERRIDES,
    )

    assert RANGE_OVERRIDES["OPERA"] == 200.0
    vilnius = (54.6262, 25.1067)  # the OPERA station near Vilnius
    cov.build_coverage_masks(
        {"OPERA": [vilnius]}, range_overrides=dict(RANGE_OVERRIDES),
    )
    km_per_lon_degree = 111.32 * np.cos(np.radians(vilnius[0]))
    lons = vilnius[1] + np.array([150.0, 250.0]) / km_per_lon_degree
    lats = np.full(lons.shape, vilnius[0])
    covered = cov.sample_coverage("OPERA", lats, lons)
    assert covered.tolist() == [True, False]


def _vilnius_opera():
    from librewxr.sources.regional.europe.radar.opera.stations import (
        RANGE_OVERRIDES,
    )

    vilnius = (54.6262, 25.1067)
    cov.build_coverage_masks(
        {"OPERA": [vilnius]}, range_overrides=dict(RANGE_OVERRIDES),
    )
    return vilnius


def _east_of(station, distances_km):
    """Points on the station's parallel, ``distances_km`` east of it.

    Uses the mask builder's own metric (111 km per degree, cos of the
    station latitude), so the distances are exact for the mask.
    """
    km_per_lon_degree = 111.0 * np.cos(np.radians(station[0]))
    lons = station[1] + np.asarray(distances_km, dtype=float) / km_per_lon_degree
    return np.full(lons.shape, station[0]), lons


def test_coverage_edge_is_smooth(_mask_state):
    """The edge follows the range within a fraction of a mask cell.

    Nearest-cell sampling put the edge on 0.05° cell borders (a staircase
    of ~3-5 km); the bilinear margin keeps it within ~1 km of 200 km.
    """
    vilnius = _vilnius_opera()
    lats, lons = _east_of(vilnius, np.arange(195.0, 205.0, 0.1))
    covered = cov.sample_coverage("OPERA", lats, lons)
    distances = np.arange(195.0, 205.0, 0.1)
    edge = distances[~covered][0]
    assert covered[: np.argmax(~covered)].all() and not covered[np.argmax(~covered):].any()
    assert abs(edge - 200.0) < 1.0

    # Along a circle of radius 199 km every point is covered, at 201 km none.
    az = np.radians(np.arange(0.0, 360.0, 0.5))
    for radius, expected in ((199.0, True), (201.0, False)):
        lat = vilnius[0] + radius * np.cos(az) / 111.0
        lon = vilnius[1] + radius * np.sin(az) / (111.0 * np.cos(np.radians(vilnius[0])))
        assert (cov.sample_coverage("OPERA", lat, lon) == expected).all()


def test_snow_range_shrinks_coverage_where_snow(_mask_state):
    """In snow the OPERA circle is 150 km; in rain it stays 200 km."""
    vilnius = _vilnius_opera()
    cov.set_snow_ranges({"OPERA": 150.0})
    lats, lons = _east_of(vilnius, [100.0, 140.0, 160.0, 190.0, 210.0])
    snow = np.ones(lats.shape, dtype=bool)
    assert cov.sample_coverage("OPERA", lats, lons).tolist() == [
        True, True, True, True, False,
    ]
    assert cov.sample_coverage("OPERA", lats, lons, snow=snow).tolist() == [
        True, True, False, False, False,
    ]
    assert cov.sample_coverage("OPERA", lats, lons, snow=~snow).tolist() == [
        True, True, True, True, False,
    ]
    # A broadcast scalar works too.
    assert cov.sample_coverage("OPERA", lats, lons, snow=np.bool_(True)).tolist() == [
        True, True, False, False, False,
    ]


def test_snow_ring_present(_mask_state):
    vilnius = _vilnius_opera()
    inner_lat, inner_lon = _east_of(vilnius, [50.0, 120.0])
    ring_lat, ring_lon = _east_of(vilnius, [120.0, 170.0])
    outer_lat, outer_lon = _east_of(vilnius, [210.0, 260.0])
    assert not cov.snow_ring_present(["OPERA"], ring_lat, ring_lon)  # no snow range yet
    cov.set_snow_ranges({"OPERA": 150.0})
    assert cov.snow_ring_present(["OPERA"], ring_lat, ring_lon)
    assert not cov.snow_ring_present(["OPERA"], inner_lat, inner_lon)
    assert not cov.snow_ring_present(["OPERA"], outer_lat, outer_lon)
    assert not cov.snow_ring_present(["RRQPE"], ring_lat, ring_lon)


def test_snow_range_ignored_when_not_shorter(_mask_state):
    _vilnius_opera()
    cov.set_snow_ranges({"OPERA": 250.0, "NOPE": 100.0})
    assert cov._SNOW_MARGINS_KM == {}


def test_snow_range_survives_persistence(tmp_path: Path, _mask_state):
    """Loaded masks keep the station range, so snow ranges still apply."""
    cov.build_coverage_masks(_STATIONS, range_overrides=_OVERRIDES)
    cov.build_feather_masks()
    cov.save_masks(tmp_path, _ENABLED, _STATIONS, range_overrides=_OVERRIDES)
    for d in (cov._COVERAGE_MASKS, cov._FEATHER_MASKS, cov._COVERAGE_MARGINS,
              cov._COVERAGE_RANGES_KM):
        d.clear()
    assert cov.load_masks(
        tmp_path, _ENABLED, _STATIONS, range_overrides=_OVERRIDES,
    ) is True
    assert cov._COVERAGE_RANGES_KM == {"SVCOMP": 120.0, "TWCOMP": 240.0}
    cov.set_snow_ranges({"SVCOMP": 60.0})
    assert cov._SNOW_MARGINS_KM == {"SVCOMP": 60.0}


def test_load_rejects_format_1_cache(tmp_path: Path, _mask_state):
    """A cache without margin files (format 1) is rebuilt, not loaded."""
    _build_and_snapshot()
    cov.save_masks(tmp_path, _ENABLED, _STATIONS, range_overrides=_OVERRIDES)
    mask_dir = tmp_path / cov.MASK_CACHE_DIRNAME
    for path in mask_dir.glob("*.margin.dat"):
        path.unlink()
    assert cov.load_masks(
        tmp_path, _ENABLED, _STATIONS, range_overrides=_OVERRIDES,
    ) is False
