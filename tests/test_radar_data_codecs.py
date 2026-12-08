# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Radar data tile tokens, byte layout, provenance flags and palette."""

from __future__ import annotations

import io
import re
import struct

import numpy as np
import pytest
from PIL import Image

from librewxr.colors.schemes import SCHEME_NAMES, get_lut
from librewxr.data.regions import REGIONS
from librewxr.tiles import radar_data
from librewxr.tiles.radar_data import (
    FLAG_FORECAST,
    FLAG_MODEL,
    FLAG_SATELLITE,
    FLAG_SNOW,
    RADAR_DATA_CONTENT_REVISION,
    RADAR_DATA_FRAME_PATTERN,
    RADAR_DATA_TILE_SIZE,
    chain_model_token,
    clear_radar_provenance_cache,
    constant_radar_data_png,
    encode_data_png,
    encode_radar_data,
    model_token,
    nowcast_frame_token,
    parse_frame_token,
    past_frame_token,
    radar_data_rgba,
    radar_palette_revision,
    radar_provenance,
    render_radar_data_tile,
    render_radar_palette,
)
from librewxr.tiles.renderer import TileGeometry

SIZE = RADAR_DATA_TILE_SIZE


def _rgba(body: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(body))
    assert image.format == "PNG"
    assert image.mode == "RGBA"
    return np.asarray(image)


def _png_chunks(body: bytes) -> list[bytes]:
    assert body[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, offset = [], 8
    while offset < len(body):
        (length,) = struct.unpack(">I", body[offset : offset + 4])
        chunks.append(body[offset + 4 : offset + 8])
        offset += 12 + length
    return chunks


# --- tokens -----------------------------------------------------------------


def test_model_token_compacts_ifs_model_version():
    assert model_token("2026-12-04T06:00:00+00:00:g1:c3") == "m202612040600g1c3"
    assert model_token("2026-12-04T06:00:00Z:g0:c12") == "m202612040600g0c12"
    for unknown in (None, "", "unavailable", "None:g0", "unpublished:g0:c0"):
        assert model_token(unknown) == "m0"


def test_frame_tokens_round_trip_and_match_the_published_pattern():
    model = model_token("2026-12-04T06:00:00+00:00:g1:c3")
    past = past_frame_token(1796377500, 2, model)
    nowcast = nowcast_frame_token(1796378100, 1796377500, 2, model)
    assert past == "1796377500-k2r2m202612040600g1c3"
    assert nowcast == "1796378100-k2n1796377500v2m202612040600g1c3"
    pattern = re.compile(RADAR_DATA_FRAME_PATTERN)
    for token in (past, nowcast, past_frame_token(1796377500, 0, "m0")):
        assert pattern.match(token)
        parsed = parse_frame_token(token)
        assert parsed is not None and parsed.text == token
    assert parse_frame_token(past).period == "past"
    assert parse_frame_token(past).time == 1796377500
    assert parse_frame_token(nowcast).period == "nowcast"
    assert parse_frame_token(nowcast).time == 1796378100
    assert parse_frame_token(past).revision == RADAR_DATA_CONTENT_REVISION == 2


def test_tokens_without_a_revision_are_revision_zero():
    old = parse_frame_token("1796377500-r2m0")
    assert old is not None and old.revision == 0 and old.order == (2, 0, 0, 0)
    assert past_frame_token(1796377500, 2, "m0", revision=0) == "1796377500-r2m0"
    new = parse_frame_token(past_frame_token(1796377500, 2, "m0"))
    assert new.order == old.order and new.revision > old.revision


@pytest.mark.parametrize(
    "token",
    [
        "1796377500",
        "1796377500-r2",
        "1796377500-r2m",
        "1796377500-x2m0",
        "1796377500-R2m0",
        "179637750-r2m0",
        "1796377500-n1796377500m0",
        "1796377500-r2m2026120406g1c3",
        "1796377500-r2m0.png",
        "1796377500-kr2m0",
        "1796377500-k1m0",
        "1796377500-r2m0k1",
    ],
)
def test_malformed_tokens_do_not_parse(token):
    assert parse_frame_token(token) is None
    assert not re.match(RADAR_DATA_FRAME_PATTERN, token)


def test_token_order_follows_content_age():
    old_model = model_token("2026-12-04T00:00:00+00:00:g1:c9")
    new_model = model_token("2026-12-04T06:00:00+00:00:g1:c0")
    ts = 1796377500
    assert parse_frame_token(past_frame_token(ts, 1, new_model)).order > parse_frame_token(
        past_frame_token(ts, 1, old_model)
    ).order
    assert parse_frame_token(past_frame_token(ts, 2, "m0")).order > parse_frame_token(
        past_frame_token(ts, 1, new_model)
    ).order
    later = parse_frame_token(nowcast_frame_token(ts + 600, ts, 1, old_model))
    earlier = parse_frame_token(nowcast_frame_token(ts + 600, ts - 300, 4, new_model))
    assert later.order > earlier.order


class _IFS:
    def __init__(self, version):
        self.model_version = version


class _Regional:
    def __init__(self, run, count):
        self.latest_run_iso = run
        self.frame_count = count


def test_chain_model_token_covers_every_source():
    ifs = _IFS("2026-12-04T00:00:00Z:g1:c3249")
    hrrr = _Regional("2026-12-04T10:00:00+00:00", 18)
    token = chain_model_token([ifs, hrrr])
    assert re.fullmatch(r"m202612041000h[0-9a-f]{8}", token)
    # Another lead of the same regional run: same order, other digest.
    more = chain_model_token([ifs, _Regional("2026-12-04T10:00:00+00:00", 19)])
    assert more != token and more[:13] == token[:13]
    # IFS content only: the digest still moves.
    assert chain_model_token([_IFS("2026-12-04T00:00:00Z:g1:c3250"), hrrr]) != token
    # A newer run anywhere orders the token later.
    newer = chain_model_token([ifs, _Regional("2026-12-04T11:00:00+00:00", 1)])
    ts = 1796378100
    assert parse_frame_token(nowcast_frame_token(ts, ts - 300, 1, newer)).order > parse_frame_token(
        nowcast_frame_token(ts, ts - 300, 1, token)
    ).order
    assert parse_frame_token(nowcast_frame_token(ts, ts - 300, 1, more)).order == parse_frame_token(
        nowcast_frame_token(ts, ts - 300, 1, token)
    ).order
    assert re.match(RADAR_DATA_FRAME_PATTERN, nowcast_frame_token(ts, ts - 300, 1, token))
    # Order is independent of the chain's order; no runs at all -> m0.
    assert chain_model_token([hrrr, ifs]) == token
    assert chain_model_token([]) == "m0"
    assert chain_model_token([_IFS("unpublished:g0:c0"), _Regional(None, 0)]) == "m0"


# --- byte layout --------------------------------------------------------------


def test_encode_keeps_codes_and_only_coverage_flags_on_dry_pixels():
    values = np.array([[0, 20], [84, 255]], dtype=np.uint8)
    snow = np.array([[True, True], [False, True]])
    provenance = np.array(
        [[FLAG_MODEL, FLAG_SATELLITE], [0, FLAG_MODEL]], dtype=np.uint8
    )
    rgba = encode_radar_data(values, snow, provenance, forecast=True)
    assert rgba.dtype == np.uint8
    np.testing.assert_array_equal(rgba[..., 0], values)
    np.testing.assert_array_equal(
        rgba[..., 1],
        [
            [FLAG_MODEL, FLAG_SATELLITE | FLAG_SNOW | FLAG_FORECAST],
            [FLAG_FORECAST, FLAG_MODEL | FLAG_SNOW | FLAG_FORECAST],
        ],
    )
    assert (rgba[..., 2] == 0).all()
    assert (rgba[..., 3] == 255).all()


def test_encode_marks_nodata_with_zero_alpha_and_zero_channels():
    values = np.array([[40, 40]], dtype=np.uint8)
    provenance = np.zeros((1, 2), dtype=np.uint8)
    rgba = encode_radar_data(
        values, None, provenance, forecast=True, valid=np.array([[True, False]])
    )
    assert rgba[0, 0].tolist() == [40, FLAG_FORECAST, 0, 255]
    assert rgba[0, 1].tolist() == [0, 0, 0, 0]


def test_data_png_is_lossless_without_colour_management_chunks():
    rng = np.random.default_rng(7)
    rgba = rng.integers(0, 256, (SIZE, SIZE, 4), dtype=np.uint8)
    rgba[..., 3] = np.where(rgba[..., 3] > 127, 255, 0)
    body = encode_data_png(rgba)
    np.testing.assert_array_equal(_rgba(body), rgba)
    chunks = _png_chunks(body)
    for chunk in (b"gAMA", b"cHRM", b"iCCP", b"sRGB"):
        assert chunk not in chunks


def _padded_geometry(pad: int, snow: bool) -> TileGeometry:
    full = SIZE + 2 * pad
    values = np.zeros((full, full), dtype=np.uint8)
    values[:pad, :] = 200  # padding only: must be cropped away
    values[pad + 10 : pad + 20, pad + 30 : pad + 40] = 110
    snow_mask = None
    if snow:
        snow_mask = np.zeros((full, full), dtype=bool)
        snow_mask[pad + 10 : pad + 15, :] = True
    return TileGeometry(
        values=values, snow_mask=snow_mask, tile_size=SIZE, pad=pad, blur_radius=pad / 3
    )


def test_geometry_padding_is_cropped_and_blur_is_not_applied():
    provenance = np.zeros((SIZE, SIZE), dtype=np.uint8)
    rgba = radar_data_rgba(
        _padded_geometry(6, snow=True), provenance, forecast=False, has_nwp=True
    )
    assert rgba.shape == (SIZE, SIZE, 4)
    expected = np.zeros((SIZE, SIZE), dtype=np.uint8)
    expected[10:20, 30:40] = 110
    np.testing.assert_array_equal(rgba[..., 0], expected)
    flags = np.zeros((SIZE, SIZE), dtype=np.uint8)
    flags[10:15, 30:40] = FLAG_SNOW
    np.testing.assert_array_equal(rgba[..., 1], flags)


def test_geometry_of_another_size_is_rejected():
    geometry = TileGeometry(
        values=np.zeros((512, 512), dtype=np.uint8),
        snow_mask=None, tile_size=512, pad=0, blur_radius=0.0,
    )
    with pytest.raises(ValueError):
        radar_data_rgba(geometry, np.zeros((SIZE, SIZE), np.uint8), forecast=False, has_nwp=True)


def test_dry_and_nodata_tiles_are_memoised_constants():
    dry = TileGeometry.transparent(SIZE, fast_path="tier1_post_fill")
    covered = np.zeros((SIZE, SIZE), dtype=np.uint8)
    uncovered = np.full((SIZE, SIZE), FLAG_MODEL, dtype=np.uint8)

    with_model = render_radar_data_tile(dry, uncovered, forecast=False, has_nwp=True)
    assert with_model is constant_radar_data_png(True, FLAG_MODEL)
    assert (_rgba(with_model) == [0, FLAG_MODEL, 0, 255]).all()

    covered_with_model = render_radar_data_tile(dry, covered, forecast=False, has_nwp=True)
    assert covered_with_model is constant_radar_data_png(True)
    assert (_rgba(covered_with_model) == [0, 0, 0, 255]).all()

    satellite = np.full((SIZE, SIZE), FLAG_SATELLITE, dtype=np.uint8)
    for has_nwp in (True, False):
        tile = render_radar_data_tile(dry, satellite, forecast=True, has_nwp=has_nwp)
        assert tile is constant_radar_data_png(True, FLAG_SATELLITE)

    radar_only = render_radar_data_tile(dry, covered, forecast=False, has_nwp=False)
    assert radar_only is constant_radar_data_png(True)

    nothing = render_radar_data_tile(dry, uncovered, forecast=False, has_nwp=False)
    assert nothing is constant_radar_data_png(False)
    assert (_rgba(nothing) == 0).all()


def test_partial_coverage_without_model_keeps_dry_and_nodata_apart():
    dry = TileGeometry.transparent(SIZE, fast_path="case_a_no_nwp_empty_radar")
    provenance = np.zeros((SIZE, SIZE), dtype=np.uint8)
    provenance[:, SIZE // 2 :] = FLAG_MODEL
    rgba = _rgba(render_radar_data_tile(dry, provenance, forecast=False, has_nwp=False))
    assert (rgba[:, : SIZE // 2, 3] == 255).all()
    assert (rgba[:, SIZE // 2 :, 3] == 0).all()
    assert (rgba[..., :3] == 0).all()


def test_dry_tile_across_the_coverage_edge_carries_the_coverage_flags():
    dry = TileGeometry.transparent(SIZE, fast_path="tier1_post_fill")
    provenance = np.zeros((SIZE, SIZE), dtype=np.uint8)
    provenance[:, SIZE // 2 :] = FLAG_SATELLITE
    provenance[: SIZE // 4, SIZE // 2 :] = FLAG_MODEL
    rgba = _rgba(render_radar_data_tile(dry, provenance, forecast=True, has_nwp=True))
    assert (rgba[..., 3] == 255).all()
    assert (rgba[..., 0] == 0).all() and (rgba[..., 2] == 0).all()
    # Dry pixels never carry snow or forecast, only where radar is missing.
    np.testing.assert_array_equal(rgba[..., 1], provenance)

    without_model = _rgba(
        render_radar_data_tile(dry, provenance, forecast=False, has_nwp=False)
    )
    model = provenance == FLAG_MODEL
    assert (without_model[model] == 0).all()
    np.testing.assert_array_equal(without_model[~model, 1], provenance[~model])
    assert (without_model[~model, 3] == 255).all()


# --- provenance ---------------------------------------------------------------


@pytest.fixture
def bbox_coverage(monkeypatch):
    """Coverage = region bounding box, independent of station masks."""

    def _bbox(name, lat, lon, snow=None):
        region = REGIONS[name]
        return (
            (lon >= region.west) & (lon <= region.east)
            & (lat >= region.south) & (lat <= region.north)
        )

    monkeypatch.setattr(radar_data, "sample_coverage", _bbox)
    clear_radar_provenance_cache()
    yield
    clear_radar_provenance_cache()


def _tile_rows_south_of(lat_limit: float, z: int, x: int, y: int) -> np.ndarray:
    from librewxr.tiles.coordinates import tile_pixel_latlons

    lat, _lon = tile_pixel_latlons(z, x, y, SIZE)
    return lat[:, 0] < lat_limit


def test_provenance_follows_compositing_priority(bbox_coverage):
    # z4 3/6 spans 21.9-40.9 N: its southern rows lie outside USCOMP (23 N).
    south = _tile_rows_south_of(REGIONS["USCOMP"].south, 4, 3, 6)
    assert south.any() and not south.all()

    radar_only = radar_provenance(("USCOMP",), 4, 3, 6)
    assert (radar_only[~south] == 0).all()
    assert (radar_only[south] == FLAG_MODEL).all()

    with_satellite = radar_provenance(("USCOMP", "RRQPE"), 4, 3, 6)
    assert (with_satellite[~south] == 0).all()
    assert (with_satellite[south] == FLAG_SATELLITE).all()

    satellite_only = radar_provenance(("RRQPE",), 4, 3, 6)
    assert (satellite_only == FLAG_SATELLITE).all()

    nothing = radar_provenance((), 4, 3, 6)
    assert (nothing == FLAG_MODEL).all()
    assert not nothing.flags.writeable


# --- palette ----------------------------------------------------------------


@pytest.mark.parametrize("scheme", sorted(SCHEME_NAMES))
def test_palette_is_the_exact_rain_and_snow_lut(scheme):
    rgba = _rgba(render_radar_palette(scheme))
    assert rgba.shape == (2, 256, 4)
    np.testing.assert_array_equal(rgba[0], get_lut(scheme, snow=False))
    np.testing.assert_array_equal(rgba[1], get_lut(scheme, snow=True))


def test_palette_revision_is_a_short_stable_hash():
    revision = radar_palette_revision()
    assert re.fullmatch(r"[0-9a-f]{8}", revision)
    radar_palette_revision.cache_clear()
    assert radar_palette_revision() == revision
