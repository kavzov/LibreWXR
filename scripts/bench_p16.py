# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Small, offline P-16 comparison. Run from the repository root (docs/p16.md)."""
import io
import subprocess
import time
import tracemalloc
from pathlib import Path
from statistics import median
from types import ModuleType

import cv2
import numpy as np
import xarray as xr
from PIL import Image

from librewxr.data.regions import RegionDef
from librewxr.sources.regional.north_america.canada.radar.msc_canada import source as msc
from librewxr.sources.regional.north_america.usa.radar.mrms import source as mrms

BASE = "9380eb013f8e354574b6945d2b1ffd7d7f9d1670"


def baseline(module):
    path = Path(module.__file__).relative_to(Path.cwd())
    code = subprocess.check_output(["git", "show", f"{BASE}:{path}"])
    old = ModuleType(module.__package__ + ".baseline")
    old.__package__ = module.__package__
    exec(compile(code, str(path), "exec"), vars(old))
    return old


def compare(name, module, method, *args):
    reference = None
    for label, source in [("base", baseline(module)), ("local", module)]:
        cache = getattr(source, "_MAP_CACHE", {})
        decode = getattr(source, method)
        cache.clear()
        for phase, repeats in [("cold", 1), ("warm", 7)]:
            cpu, wall = [], []
            for _ in range(repeats):
                start, clock = time.process_time_ns(), time.perf_counter_ns()
                result = decode(*args)
                wall.append((time.perf_counter_ns() - clock) / 1e6)
                cpu.append((time.process_time_ns() - start) / 1e6)
                assert result.dtype == np.uint8 and result.size > 0
                if reference is None:
                    reference = result.copy()
                np.testing.assert_array_equal(result, reference)
                del result
            print(name, label, phase, f"CPU/wall ms {median(cpu):.3f}/{median(wall):.3f}")

        # Trace separately to avoid charging instrumentation to CPU time.
        cache.clear()
        tracemalloc.start()
        for phase in ("cold", "warm"):
            tracemalloc.reset_peak()
            result = decode(*args)
            _, peak = tracemalloc.get_traced_memory()
            del result
            held, _ = tracemalloc.get_traced_memory()
            maps = sum(m.map_x.nbytes + m.map_y.nbytes for m in cache.values())
            print(name, label, phase, f"peak/held MiB {peak/2**20:.3f}/{held/2**20:.3f}",
                  f"maps {maps} B")
        tracemalloc.stop()


if __name__ == "__main__":
    cv2.setNumThreads(1)
    rng = np.random.default_rng(16)
    data = rng.uniform(-35, 100, (390, 260)).astype(np.float32)
    data[::4, ::3] = -999
    data.flags.writeable = False
    ds = xr.Dataset({"dbz": (("latitude", "longitude"), data)}, coords={
        "latitude": np.linspace(51, 35, 390), "longitude": np.linspace(249, 261, 260),
    })
    region = RegionDef("P16", -110, -100, 35, 50, 10/512, "US", pixel_size_y=15/769)
    compare("MRMS", mrms, "_resample_mrms_to_region", ds, region)

    rgba = rng.integers(0, 256, (257, 257, 4), dtype=np.uint8)
    palette = np.array([a[:3] for a in msc._MSC_CANADA_PALETTE], dtype=np.uint8)
    rgba[::2, :, :3] = palette[rng.integers(len(palette), size=(129, 257))]
    for mode in ("opaque", "mixed"):
        rgba[..., 3] = 255
        if mode == "mixed":
            rgba[:, :193, 3] = 0
            rgba[:, 193, 3] = 1
        buf = io.BytesIO()
        Image.fromarray(rgba).save(buf, format="PNG")
        compare("MSC-" + mode, msc, "_decode_msc_canada_png", buf.getvalue())
