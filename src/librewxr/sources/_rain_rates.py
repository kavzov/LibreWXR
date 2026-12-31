# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""uint8 reflectivity codes <-> rain rates, for blending frames.

Frames are averaged as rain rates, not as dBZ (dBZ is logarithmic: a mean
of two dBZ values is not the mean rain).  Marshall-Palmer, Z = 200 R^1.6.
"""
from __future__ import annotations

import math

import numpy as np

ZR_A_RAIN = 200.0
ZR_B_RAIN = 1.6


def _code_rates() -> np.ndarray:
    """Rain rate of each uint8 code at the middle of its 0.5 dB bin.

    The encoder truncates ``(dBZ + 32) * 2``; a middle-of-bin rate
    re-encodes to the same code.  A constant dBZ offset scales every rate
    by the same factor, so it cancels out of a blend.
    """
    codes = np.arange(256, dtype=np.float64)
    dbz = (codes + 0.5) / 2.0 - 32.0
    rates = (10.0 ** (dbz / 10.0) / ZR_A_RAIN) ** (1.0 / ZR_B_RAIN)
    rates[0] = 0.0
    return rates.astype(np.float32)


CODE_RATES = _code_rates()


def rates_to_codes(rates: np.ndarray, min_code: int) -> np.ndarray:
    """Encode blended rates back to uint8 codes (truncating, like the encoder)."""
    with np.errstate(divide="ignore"):
        dbz = 10.0 * math.log10(ZR_A_RAIN) + 10.0 * ZR_B_RAIN * np.log10(rates)
    codes = np.clip(np.floor((dbz + 32.0) * 2.0), 0, 255).astype(np.uint8)
    codes[codes < min_code] = 0
    return codes
