# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""DWD ICON-EU — self-contained NWP source package.

7 km European regional model.  Gated by
``settings.eu_nwp_profile``: on under ``icon_eu_only`` and
``dini_with_icon_eu``, off under ``ifs`` and ``dini_only``.  When
paired with DMI DINI (``dini_with_icon_eu``) DINI wins inside its
smaller 2 km domain and ICON-EU catches the rest of Europe.
"""
from __future__ import annotations

from librewxr.sources._base import NWPContribution

from .grid import ICONEUGrid

__all__ = ["ICONEUGrid", "nwp_provider"]


def nwp_provider(settings, cache_dir) -> NWPContribution | None:
    """Load ICON-EU for blending, the dedicated forecast layer, or both."""
    profile = getattr(settings, "eu_nwp_profile", "icon_eu_only")
    include_in_blend = profile in ("icon_eu_only", "dini_with_icon_eu")
    forecast_layer = getattr(settings, "icon_eu_precipitation_layer", False)
    if not include_in_blend and not forecast_layer:
        return None
    include_in_blend = include_in_blend and getattr(settings, "regional_nwp_enabled", True)
    return NWPContribution(
        instance=ICONEUGrid(cache_dir=cache_dir, blended=include_in_blend),
        priority=35,
        name="ICON-EU",
        regional=not forecast_layer,
        include_in_blend=include_in_blend,
    )
