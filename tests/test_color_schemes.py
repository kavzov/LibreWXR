# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
import numpy as np
import pytest

pytestmark = pytest.mark.tiles

from librewxr.colors.schemes import colorize, get_lut, SCHEME_NAMES


class TestGetLut:
    def test_lut_shape(self):
        for scheme_id in SCHEME_NAMES:
            lut = get_lut(scheme_id)
            assert lut.shape == (256, 4), f"Scheme {scheme_id} LUT wrong shape"
            assert lut.dtype == np.uint8

    def test_snow_lut_shape(self):
        for scheme_id in SCHEME_NAMES:
            lut = get_lut(scheme_id, snow=True)
            assert lut.shape == (256, 4)

    def test_raw_scheme(self):
        lut = get_lut(255)
        assert lut.shape == (256, 4)
        # Pixel value 0 should be transparent
        assert lut[0, 3] == 0
        # Pixel value 128 should be grayscale 128, opaque
        assert lut[128, 0] == 128
        assert lut[128, 3] == 255

    def test_zero_pixel_transparent(self):
        """Pixel value 0 maps to dBZ -32, which should be transparent for most schemes."""
        for scheme_id in [1, 2, 3, 4, 5]:
            lut = get_lut(scheme_id)
            assert lut[0, 3] == 0, f"Scheme {scheme_id}: pixel 0 should be transparent"

    def test_invalid_scheme_defaults(self):
        """Unknown scheme ID should fall back to Rainbow @ Selex SI."""
        lut = get_lut(99)
        expected = get_lut(7)
        np.testing.assert_array_equal(lut, expected)



def _code(dbz: float) -> int:
    """N0Q pixel value of a reflectivity: dBZ = code * 0.5 - 32."""
    return int((dbz + 32) * 2)


def _hex(lut: np.ndarray, dbz: float) -> str:
    return "#" + bytes(lut[_code(dbz)]).hex()


class TestSteppedGreySchemes:
    """Schemes 15/16: the site's stepped rain/snow colours for light/dark maps."""

    RAIN = {
        15: ["#b4bdcaff", "#949fb2ff", "#74809aff", "#80608eff", "#a3406fff"],
        16: ["#6a7d9cff", "#8b9cb6ff", "#adbad0ff", "#c48bb3ff", "#e893bdff"],
    }
    SNOW = {
        15: ["#d6e2fbff", "#a7bdf2ff", "#6f8fe3ff"],
        16: ["#3f5ea3ff", "#5f84d6ff", "#9dbaf5ff"],
    }

    def test_names(self):
        assert SCHEME_NAMES[15] == "Steps Grey (Light)"
        assert SCHEME_NAMES[16] == "Steps Grey (Dark)"

    @pytest.mark.parametrize("scheme", [15, 16])
    def test_rain_steps_start_every_10_dbz(self, scheme):
        lut = get_lut(scheme)
        for index, color in enumerate(self.RAIN[scheme]):
            start = 10 + 10 * index
            assert _hex(lut, start) == color
            assert _hex(lut, start + 9.5) == color
            if index:
                assert _hex(lut, start - 0.5) == self.RAIN[scheme][index - 1]
        assert _hex(lut, 95.5) == self.RAIN[scheme][-1]

    @pytest.mark.parametrize("scheme", [15, 16])
    def test_snow_has_three_steps_of_its_own(self, scheme):
        lut = get_lut(scheme, snow=True)
        for index, color in enumerate(self.SNOW[scheme]):
            assert _hex(lut, 10 + 10 * index) == color
        assert _hex(lut, 95.5) == self.SNOW[scheme][-1]
        rain = {bytes(get_lut(scheme)[code]) for code in range(_code(10), 256)}
        snow = {bytes(lut[code]) for code in range(_code(10), 256)}
        assert not rain & snow

    @pytest.mark.parametrize("scheme", [15, 16])
    @pytest.mark.parametrize("snow", [False, True])
    def test_below_10_dbz_is_transparent_and_echoes_are_opaque(self, scheme, snow):
        lut = get_lut(scheme, snow=snow)
        assert not lut[: _code(10), 3].any()
        assert (lut[_code(10):, 3] == 255).all()


class TestColorize:
    def test_basic_colorize(self):
        values = np.array([[0, 128, 255]], dtype=np.uint8)
        result = colorize(values, scheme=1)
        assert result.shape == (1, 3, 4)
        assert result.dtype == np.uint8

    def test_zero_values_transparent(self):
        values = np.zeros((10, 10), dtype=np.uint8)
        result = colorize(values, scheme=2)
        # All alpha should be 0
        assert np.all(result[:, :, 3] == 0)

    def test_vectorized(self):
        """Colorize should work on arbitrary shaped arrays."""
        values = np.random.randint(0, 256, size=(100, 100), dtype=np.uint8)
        result = colorize(values, scheme=6)
        assert result.shape == (100, 100, 4)


class TestConcurrentLazyInit:
    """Reset module-level LUTs and hammer ``get_lut`` from many threads.

    Pre-fix this would intermittently KeyError because ``_load_color_table``
    populated the global dicts entry-by-entry — readers entering between
    the first ``_rain_luts[0] = …`` and the final ``_rain_luts[255] = …``
    saw a truthy-but-incomplete dict and skipped the reload.  The fix
    builds the dicts in locals and atomically reassigns at the end,
    inside a lock that dedupes redundant loads.
    """

    def test_no_keyerror_under_concurrent_first_use(self):
        import concurrent.futures
        import librewxr.colors.schemes as schemes

        # Force a fresh lazy-init for this test.
        schemes._rain_luts = {}
        schemes._snow_luts = {}

        schemes_to_try = list(SCHEME_NAMES.keys()) + [99, 255]  # include invalid + raw

        def worker(scheme: int) -> tuple[int, int]:
            # Each worker hammers both rain + snow paths for one scheme.
            rain = schemes.get_lut(scheme, snow=False)
            snow = schemes.get_lut(scheme, snow=True)
            return rain.shape[0], snow.shape[0]

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            futures = [pool.submit(worker, s) for s in schemes_to_try * 8]
            results = [f.result(timeout=10) for f in futures]

        assert all(r == (256, 256) for r in results)
