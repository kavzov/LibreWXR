# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Smoke tests for the standalone data-pipeline entry point.

We don't exercise the full fetch loop here — that touches real network
endpoints and is covered by the per-source integration tests.  The
goals are:

1. An unset ``LIBREWXR_CACHE_DIR`` falls back to a stable tempdir via
   ``resolve_cache_dir`` (covered in test_config.py); a render-only
   worker still fails loudly when no pipeline ever writes state.json.
2. The module imports without dragging in FastAPI / uvicorn.
3. A minimal pipeline can be wired up far enough to dump a state.json
   snapshot and shut down cleanly when SIGTERM arrives.
"""
from __future__ import annotations

import asyncio
import importlib
import os
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.store


@pytest.fixture(autouse=True)
def _restore_render_singletons(monkeypatch):
    # Lifespan tests rewire global routes state. Restore it afterwards so
    # API fixtures collected earlier retain their own stores and executors.
    from librewxr.api import routes

    for name in (
        "frame_store", "tile_cache", "nwp_grids", "ecmwf_grid", "nwp_chain",
        "satellite_grids", "nowcast_store", "storm_cell_store", "alerts_store",
        "alerts_fetcher", "radar_cache", "radar_fetcher", "enabled_regions",
        "alerts_enabled", "precip_mask", "shared_tile_store", "present_executor",
        "io_executor", "render_queue", "memory_monitor", "tile_request_tracker",
        "start_time",
    ):
        monkeypatch.setattr(routes, name, getattr(routes, name))


def test_module_does_not_import_fastapi():
    # The whole point of the split is that the pipeline doesn't need
    # FastAPI / uvicorn / starlette / librewxr.api pulled in.  We can't
    # check sys.modules in the full suite (other tests get there first),
    # but a static scan of the source file catches the regression we care
    # about: someone copy-pasting an import out of main.py.
    mod = importlib.import_module("librewxr.data_pipeline")
    src = Path(mod.__file__).read_text(encoding="utf-8")
    forbidden = ("fastapi", "uvicorn", "starlette", "librewxr.api")
    for name in forbidden:
        assert name not in src, f"data_pipeline must not import {name}"
    assert hasattr(mod, "run_pipeline")
    assert hasattr(mod, "main")


@pytest.mark.parametrize("separate_alerts_cache", [False, True])
async def test_pipeline_alerts_cache_precedence(tmp_path, monkeypatch, separate_alerts_cache):
    """The alerts fetcher honours its explicit cache, or uses the shared one."""
    from unittest.mock import Mock

    from librewxr import data_pipeline
    from librewxr.config import settings

    shared_cache = tmp_path / "shared"
    alerts_cache = tmp_path / "alerts"
    monkeypatch.setattr(settings, "cache_dir", str(shared_cache))
    monkeypatch.setattr(
        settings, "alerts_cache_dir", str(alerts_cache) if separate_alerts_cache else "",
    )
    monkeypatch.setattr(settings, "alerts_enabled", True)
    monkeypatch.setattr(data_pipeline, "_mask_save_task", None)
    for name in ("nowcast_enabled", "arrow_flow_enabled", "storm_cells_enabled"):
        monkeypatch.setattr(settings, name, False)

    monkeypatch.setattr(data_pipeline, "enabled_regions_with_always_on", Mock(return_value=[]))
    for name in ("collect_nwp_contributions", "collect_satellite_contributions"):
        monkeypatch.setattr(data_pipeline, name, Mock(return_value=[]))
    monkeypatch.setattr(
        data_pipeline, "collect_radar_coverage_metadata", Mock(return_value=({}, {}, {})),
    )
    for name in (
        "FrameStore", "RadarFetcher", "build_coverage_masks", "build_feather_masks",
        "persist_masks_in_background",
    ):
        monkeypatch.setattr(data_pipeline, name, Mock())
    monkeypatch.setattr(
        data_pipeline, "RadarFrameCache", Mock(return_value=Mock(load_frames=lambda _: [])),
    )

    class AlertsWired(Exception):
        pass

    fetcher = Mock(side_effect=AlertsWired)
    monkeypatch.setattr(data_pipeline, "WMOAlertsFetcher", fetcher)
    # Stop at construction, before any network fetch or signal registration.
    with pytest.raises(AlertsWired):
        await data_pipeline.run_pipeline()

    expected = alerts_cache if separate_alerts_cache else shared_cache
    assert fetcher.call_args.kwargs["cache_dir"] == str(expected)


def test_pipeline_writes_state_json_via_hook(tmp_path, monkeypatch):
    # End-to-end: bypass the heavy bits (fetcher, nwp_chain, alerts)
    # and verify that on_cycle_complete dumps state.json with the
    # frame_store entry populated.  This is the contract render-only
    # workers depend on.
    from librewxr.data.master_state import (
        STATE_FILENAME,
        STATE_VERSION,
        load_state,
    )
    from librewxr.data.store import FrameStore, RadarFrame
    from librewxr.tiles.coordinates import COMPOSITE_HEIGHT, COMPOSITE_WIDTH

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    store = FrameStore(max_frames=4, cache_dir=cache_dir)

    async def _exercise():
        data = np.zeros((COMPOSITE_HEIGHT, COMPOSITE_WIDTH), dtype=np.uint8)
        await store.add_frame(RadarFrame(timestamp=12345, regions={"USCOMP": data}))

        # Build the same "stores" dict data_pipeline.py builds and run
        # the dump path the on_cycle_complete hook calls.
        from librewxr.data.master_state import dump_state

        # All per-source grid entries are None here — dump_state should
        # skip them, mirroring what the pipeline does when those sources
        # are disabled by config.  The slug shape is still arbitrary;
        # what matters is that the test treats them all as opt-out.
        stores = {
            "frame_store": store,
            "ecmwf_grid": None,
            "nowcast_store": None,
        }
        dump_state(stores, cache_dir)

    try:
        asyncio.run(_exercise())
    finally:
        store.cleanup()

    state_path = cache_dir / STATE_FILENAME
    assert state_path.exists()
    payload = load_state(cache_dir)
    assert payload["version"] == STATE_VERSION
    assert "frame_store" in payload["stores"]
    # Disabled stores should be absent — render workers shouldn't try to
    # __setstate__ on a None entry.
    assert "ecmwf_grid" not in payload["stores"]


@pytest.mark.parametrize("fallback_cache", [False, True])
async def test_render_only_lifespan_picks_up_snapshot(tmp_path, monkeypatch, fallback_cache):
    # Pipeline-side: write a state.json with one frame.  Render-only-side:
    # spin up _render_only_lifespan and confirm the FrameStore came back
    # populated and routes were wired.
    from librewxr.config import settings
    from librewxr.data.master_state import dump_state
    from librewxr.data.store import FrameStore, RadarFrame
    from librewxr.tiles.coordinates import COMPOSITE_HEIGHT, COMPOSITE_WIDTH

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    # Producer side
    producer = FrameStore(max_frames=4, cache_dir=cache_dir)
    arr = np.zeros((COMPOSITE_HEIGHT, COMPOSITE_WIDTH), dtype=np.uint8)
    await producer.add_frame(RadarFrame(timestamp=42, regions={"USCOMP": arr}))
    dump_state({"frame_store": producer}, cache_dir)

    monkeypatch.setattr(settings, "render_only", True)
    monkeypatch.setattr(settings, "cache_dir", "" if fallback_cache else str(cache_dir))
    # Disable optional stores that don't appear in the snapshot — keeps
    # the render-only path from spinning up Cloud / Nowcast plumbing
    # this smoke test doesn't care about.  Both ``nowcast_enabled`` and
    # ``arrow_flow_enabled`` must be off: the latter would otherwise
    # construct NowcastStore via the widened build condition added when
    # decoupling optical flow from nowcast.
    monkeypatch.setattr(settings, "satellite_enabled", False)
    monkeypatch.setattr(settings, "nowcast_enabled", False)
    monkeypatch.setattr(settings, "arrow_flow_enabled", False)
    monkeypatch.setattr(settings, "alerts_enabled", False)
    monkeypatch.setattr(settings, "state_wait_timeout", 5.0)
    monkeypatch.setattr(settings, "state_poll_interval", 0.1)
    # Keeps the warm+jitter wiring covered without a multi-GB zoom-6 store
    # publish in a unit test.
    monkeypatch.setattr(settings, "warm_coord_zoom", 2)

    from librewxr import main as main_module
    from librewxr.api import routes

    if fallback_cache:
        monkeypatch.setattr(main_module, "resolve_cache_dir", lambda _: cache_dir)

    # The warm-pass jitter (uniform 0..15 s) would stall this smoke test;
    # the constant is module-level precisely so tests can neutralize it.
    monkeypatch.setattr(main_module, "_WARM_JITTER_MAX_S", 0.0)

    # FastAPI app stub — _render_only_lifespan only takes app for symmetry.
    class _StubApp:
        pass

    async with main_module._render_only_lifespan(_StubApp()):
        # Frame store should have been populated from the snapshot.
        assert routes.frame_store is not None
        assert settings.cache_dir == str(cache_dir)
        timestamps = await routes.frame_store.get_timestamps()
        assert timestamps == [42]
        # Render-only workers must not have a fetcher or radar_cache.
        assert routes.radar_fetcher is None
        assert routes.radar_cache is None
        # Disabled stores should be absent (snapshot didn't include them).
        assert routes.ecmwf_grid is None

    # cleanup happens inside the lifespan __aexit__; nothing to assert.


@pytest.mark.asyncio
async def test_render_only_lifespan_nowcast_store_skips_tmp_sweep(
    tmp_path, monkeypatch,
):
    """Render workers construct their NowcastStore with ``cleanup_tmp=False``.

    The pipeline owns the shared nowcast dir and may be mid-write when a
    worker boots; a default ``True`` sweep in ``__init__`` would unlink
    its in-flight ``*.tmp`` files (the sweep stays the pipeline's job at
    its own boot).  Capture the constructor kwargs on the boot path.
    """
    from librewxr.config import settings
    from librewxr.data.master_state import dump_state
    from librewxr.data.store import FrameStore, RadarFrame
    from librewxr.tiles.coordinates import COMPOSITE_HEIGHT, COMPOSITE_WIDTH
    from librewxr import main as main_module

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    producer = FrameStore(max_frames=4, cache_dir=cache_dir)
    arr = np.zeros((COMPOSITE_HEIGHT, COMPOSITE_WIDTH), dtype=np.uint8)
    await producer.add_frame(RadarFrame(timestamp=42, regions={"USCOMP": arr}))
    dump_state({"frame_store": producer}, cache_dir)

    monkeypatch.setattr(settings, "render_only", True)
    monkeypatch.setattr(settings, "cache_dir", str(cache_dir))
    # Nowcast on so the boot path actually constructs the store; other
    # optional stores stay off (the snapshot doesn't include them).
    monkeypatch.setattr(settings, "satellite_enabled", False)
    monkeypatch.setattr(settings, "nowcast_enabled", True)
    monkeypatch.setattr(settings, "arrow_flow_enabled", False)
    monkeypatch.setattr(settings, "alerts_enabled", False)
    monkeypatch.setattr(settings, "state_wait_timeout", 5.0)
    monkeypatch.setattr(settings, "state_poll_interval", 0.1)
    monkeypatch.setattr(settings, "warm_coord_zoom", 2)
    monkeypatch.setattr(main_module, "_WARM_JITTER_MAX_S", 0.0)

    captured: list[dict] = []
    real_nowcast_store = main_module.NowcastStore

    def _capturing_nowcast_store(*args, **kwargs):
        captured.append(kwargs)
        return real_nowcast_store(*args, **kwargs)

    monkeypatch.setattr(main_module, "NowcastStore", _capturing_nowcast_store)

    class _StubApp:
        pass

    async with main_module._render_only_lifespan(_StubApp()):
        # The boot path constructed the store with the sweep opt-out.
        assert captured, "render-only boot did not construct NowcastStore"
        assert all(
            kwargs.get("cleanup_tmp") is False for kwargs in captured
        )


@pytest.mark.asyncio
async def test_render_only_lifespan_storm_cell_store_skips_tmp_sweep(
    tmp_path, monkeypatch,
):
    """Render workers construct their StormCellStore with ``cleanup_tmp=False``.

    The pipeline owns the shared storm-cells dir and may be mid-write
    when a worker boots; a default ``True`` sweep in ``__init__`` would
    unlink its in-flight ``*.tmp`` files (the sweep stays the pipeline's
    job at its own boot).  Capture the constructor kwargs on the boot
    path.
    """
    from librewxr.config import settings
    from librewxr.data.master_state import dump_state
    from librewxr.data.store import FrameStore, RadarFrame
    from librewxr.tiles.coordinates import COMPOSITE_HEIGHT, COMPOSITE_WIDTH
    from librewxr import main as main_module

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    producer = FrameStore(max_frames=4, cache_dir=cache_dir)
    arr = np.zeros((COMPOSITE_HEIGHT, COMPOSITE_WIDTH), dtype=np.uint8)
    await producer.add_frame(RadarFrame(timestamp=42, regions={"USCOMP": arr}))
    dump_state({"frame_store": producer}, cache_dir)

    monkeypatch.setattr(settings, "render_only", True)
    monkeypatch.setattr(settings, "cache_dir", str(cache_dir))
    # Storm cells on so the boot path actually constructs the store;
    # other optional stores stay off (the snapshot doesn't include them).
    monkeypatch.setattr(settings, "satellite_enabled", False)
    monkeypatch.setattr(settings, "nowcast_enabled", False)
    monkeypatch.setattr(settings, "arrow_flow_enabled", False)
    monkeypatch.setattr(settings, "alerts_enabled", False)
    monkeypatch.setattr(settings, "storm_cells_enabled", True)
    monkeypatch.setattr(settings, "state_wait_timeout", 5.0)
    monkeypatch.setattr(settings, "state_poll_interval", 0.1)
    monkeypatch.setattr(settings, "warm_coord_zoom", 2)
    monkeypatch.setattr(main_module, "_WARM_JITTER_MAX_S", 0.0)

    captured: list[dict] = []
    real_storm_cell_store = main_module.StormCellStore

    def _capturing_storm_cell_store(*args, **kwargs):
        captured.append(kwargs)
        return real_storm_cell_store(*args, **kwargs)

    monkeypatch.setattr(
        main_module, "StormCellStore", _capturing_storm_cell_store,
    )

    class _StubApp:
        pass

    async with main_module._render_only_lifespan(_StubApp()):
        # The boot path constructed the store with the sweep opt-out.
        assert captured, "render-only boot did not construct StormCellStore"
        assert all(
            kwargs.get("cleanup_tmp") is False for kwargs in captured
        )


@pytest.mark.asyncio
async def test_render_only_lifespan_frame_store_skips_tmp_sweep(
    tmp_path, monkeypatch,
):
    """Render workers construct their FrameStore with ``cleanup_tmp=False``.

    The pipeline writes radar memmaps into ``<cache_dir>/radar`` and may
    be mid-write when a worker boots; a default ``True`` sweep in
    ``__init__`` would unlink its in-flight ``*.tmp`` files, making the
    pipeline's ``os.replace`` raise and abort its fetch cycle.  Capture
    the constructor kwargs on the boot path.
    """
    from librewxr.config import settings
    from librewxr.data.master_state import dump_state
    from librewxr.data.store import FrameStore, RadarFrame
    from librewxr.tiles.coordinates import COMPOSITE_HEIGHT, COMPOSITE_WIDTH
    from librewxr import main as main_module

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    producer = FrameStore(max_frames=4, cache_dir=cache_dir)
    arr = np.zeros((COMPOSITE_HEIGHT, COMPOSITE_WIDTH), dtype=np.uint8)
    await producer.add_frame(RadarFrame(timestamp=42, regions={"USCOMP": arr}))
    dump_state({"frame_store": producer}, cache_dir)

    monkeypatch.setattr(settings, "render_only", True)
    monkeypatch.setattr(settings, "cache_dir", str(cache_dir))
    monkeypatch.setattr(settings, "satellite_enabled", False)
    monkeypatch.setattr(settings, "nowcast_enabled", False)
    monkeypatch.setattr(settings, "arrow_flow_enabled", False)
    monkeypatch.setattr(settings, "alerts_enabled", False)
    monkeypatch.setattr(settings, "state_wait_timeout", 5.0)
    monkeypatch.setattr(settings, "state_poll_interval", 0.1)
    monkeypatch.setattr(settings, "warm_coord_zoom", 2)
    monkeypatch.setattr(main_module, "_WARM_JITTER_MAX_S", 0.0)

    captured: list[dict] = []
    real_frame_store = main_module.FrameStore

    def _capturing_frame_store(*args, **kwargs):
        captured.append(kwargs)
        return real_frame_store(*args, **kwargs)

    monkeypatch.setattr(main_module, "FrameStore", _capturing_frame_store)

    class _StubApp:
        pass

    async with main_module._render_only_lifespan(_StubApp()):
        assert captured, "render-only boot did not construct FrameStore"
        assert all(
            kwargs.get("cleanup_tmp") is False for kwargs in captured
        )


def test_pipeline_stores_use_frame_deletion_grace(tmp_path, monkeypatch):
    """The pipeline builds a lingering FrameStore + matching cache grace.

    Both layers are required together: a snapshot published this cycle
    still names a timestamp the pipeline evicts next cycle, and the
    ``RadarFrameCache`` cleanup walks the same directory.  Capture the
    construction kwargs and abort the pipeline right there (everything
    after that point touches the network / real fetch loop).
    """
    from librewxr.config import settings
    from librewxr import data_pipeline

    class _Stop(Exception):
        """Abort run_pipeline once both construction sites were captured."""

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    monkeypatch.setattr(settings, "cache_dir", str(cache_dir))
    monkeypatch.setattr(settings, "volatile_cache_dir", "")
    monkeypatch.setattr(settings, "nowcast_enabled", False)
    monkeypatch.setattr(settings, "arrow_flow_enabled", False)
    monkeypatch.setattr(settings, "storm_cells_enabled", False)

    # Stub the source walkers / coverage builders the pipeline runs before
    # the two construction sites this test cares about.
    monkeypatch.setattr(data_pipeline, "collect_nwp_contributions", lambda *a, **k: [])
    monkeypatch.setattr(
        data_pipeline, "collect_satellite_contributions", lambda *a, **k: [],
    )
    monkeypatch.setattr(
        data_pipeline, "collect_radar_coverage_metadata",
        lambda *a, **k: ({}, {}, []),
    )
    monkeypatch.setattr(data_pipeline, "build_coverage_masks", lambda *a, **k: None)
    monkeypatch.setattr(data_pipeline, "build_feather_masks", lambda *a, **k: None)
    monkeypatch.setattr(
        data_pipeline, "persist_masks_in_background", lambda *a, **k: None,
    )

    captured: dict[str, dict] = {}
    real_frame_store = data_pipeline.FrameStore

    def _capturing_frame_store(*args, **kwargs):
        captured["frame_store"] = kwargs
        return real_frame_store(*args, **kwargs)

    def _capturing_radar_cache(*args, **kwargs):
        captured["radar_cache"] = kwargs
        raise _Stop

    monkeypatch.setattr(data_pipeline, "FrameStore", _capturing_frame_store)
    monkeypatch.setattr(data_pipeline, "RadarFrameCache", _capturing_radar_cache)

    with pytest.raises(_Stop):
        asyncio.run(data_pipeline.run_pipeline())

    expected = max(60.0, float(settings.fetch_interval))
    assert captured["frame_store"]["evict_grace_s"] == expected
    assert captured["frame_store"]["evict_grace_s"] > 0
    # The radar-cache cleanup walks the same directory and must use the
    # same window, or it deletes exactly what eviction deliberately kept.
    assert captured["radar_cache"]["grace_s"] == expected
    assert captured["radar_cache"]["grace_s"] > 0


@pytest.mark.asyncio
async def test_render_only_lifespan_yields_before_coord_warm(tmp_path, monkeypatch):
    """The coordinate warm must never block a render worker's readiness.

    Regression for the slow-storage boot incident: with a cold shared
    coord store the eager warm held the lifespan before ``yield`` for
    14-26 minutes, so the worker served no tiles.  The warm now runs as
    a background task after the lifespan yields; this test stubs
    ``warm_coordinate_caches`` with a blocker and asserts the lifespan
    enters (yields) while the warm is still blocked.
    """
    from librewxr.config import settings
    from librewxr.data.master_state import dump_state
    from librewxr.data.store import FrameStore, RadarFrame
    from librewxr.tiles.coordinates import COMPOSITE_HEIGHT, COMPOSITE_WIDTH
    from librewxr import main as main_module

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    producer = FrameStore(max_frames=4, cache_dir=cache_dir)
    arr = np.zeros((COMPOSITE_HEIGHT, COMPOSITE_WIDTH), dtype=np.uint8)
    await producer.add_frame(RadarFrame(timestamp=42, regions={"USCOMP": arr}))
    dump_state({"frame_store": producer}, cache_dir)

    monkeypatch.setattr(settings, "render_only", True)
    monkeypatch.setattr(settings, "cache_dir", str(cache_dir))
    # Disable optional stores that don't appear in the snapshot — same
    # rationale as test_render_only_lifespan_picks_up_snapshot.
    monkeypatch.setattr(settings, "satellite_enabled", False)
    monkeypatch.setattr(settings, "nowcast_enabled", False)
    monkeypatch.setattr(settings, "arrow_flow_enabled", False)
    monkeypatch.setattr(settings, "alerts_enabled", False)
    monkeypatch.setattr(settings, "state_wait_timeout", 5.0)
    monkeypatch.setattr(settings, "state_poll_interval", 0.1)
    # Force the warm ON so this test proves it no longer blocks entry.
    monkeypatch.setattr(settings, "warm_coord_zoom", 2)
    monkeypatch.setattr(main_module, "_WARM_JITTER_MAX_S", 0.0)

    loop = asyncio.get_running_loop()
    warm_started = asyncio.Event()
    release_warm = threading.Event()

    def _blocking_warm(regions, max_zoom, tile_size=256):
        loop.call_soon_threadsafe(warm_started.set)
        release_warm.wait()
        return 0

    # Patch the module-level reference main.py resolves at call time.
    monkeypatch.setattr(main_module, "warm_coordinate_caches", _blocking_warm)

    class _StubApp:
        pass

    entered = asyncio.Event()
    finish = asyncio.Event()

    async def _hold():
        async with main_module._render_only_lifespan(_StubApp()):
            entered.set()
            # Keep the worker alive until the assertions finish, even if
            # the background warm is scheduled slowly on a busy runner.
            await finish.wait()

    task = asyncio.create_task(_hold())
    try:
        # Synchronize on both events without starting a wall-clock wait
        # in another thread while startup still occupies the event loop.
        # The timeout only guards against a deadlock: an eager warm cannot
        # reach yield while the stub is waiting for release_warm.
        await asyncio.wait_for(
            asyncio.gather(entered.wait(), warm_started.wait()), timeout=30,
        )
    finally:
        release_warm.set()
        finish.set()
        await asyncio.wait_for(task, timeout=30)


@pytest.mark.asyncio
async def test_render_only_requires_cache_dir(monkeypatch):
    # A missing LIBREWXR_CACHE_DIR no longer hard-fails: resolve_cache_dir
    # falls back to a stable per-host tempdir.  With no pipeline writing
    # state.json there, the worker fails on the state wait timeout, and
    # the error names the fallback path so the operator can see where it
    # looked.
    import tempfile
    from pathlib import Path

    from librewxr.config import settings

    monkeypatch.setattr(settings, "render_only", True)
    monkeypatch.setattr(settings, "cache_dir", "")
    monkeypatch.setattr(settings, "state_wait_timeout", 1)
    monkeypatch.setattr(settings, "state_poll_interval", 0.1)

    from librewxr import main as main_module

    fallback = Path(tempfile.gettempdir()) / "librewxr-cache"

    class _StubApp:
        pass

    with pytest.raises(RuntimeError) as excinfo:
        async with main_module._render_only_lifespan(_StubApp()):
            pass
    message = str(excinfo.value)
    assert "Is the data pipeline running?" in message
    assert str(fallback) in message


async def test_snapshot_holds_nowcast_files_until_the_generation_links_them(
    tmp_path, monkeypatch,
):
    """A nowcast swap during the hardlink phase waits (production race)."""
    import time

    from librewxr import data_pipeline
    from librewxr.data.master_state import load_state, write_state_snapshot
    from librewxr.data.nowcast import NowcastStore

    cache = tmp_path / "cache"
    store = NowcastStore(cache_dir=cache)
    await store.replace_flows({"OPERA": np.full((4, 6, 2), 1.0, np.float32)})
    linking = threading.Event()

    def slow_write(*args):
        linking.set()
        time.sleep(0.2)
        return write_state_snapshot(*args)

    monkeypatch.setattr(data_pipeline, "write_state_snapshot", slow_write)
    publish = asyncio.create_task(data_pipeline.publish_state_snapshot(
        {"nowcast_store": store}, cache, 2, store,
    ))
    await asyncio.to_thread(linking.wait)
    swap = asyncio.create_task(
        store.replace_flows({"OPERA": np.full((4, 6, 2), 2.0, np.float32)})
    )
    await asyncio.sleep(0.05)
    assert not swap.done()
    assert await publish is not None
    await swap

    published = load_state(cache)["stores"]["nowcast_store"]
    basename, dtype, shape = published["flows"]["OPERA"]
    linked = np.memmap(
        Path(published["memmap_dir"]) / basename, dtype=np.dtype(dtype),
        mode="r", shape=tuple(shape),
    )
    assert float(linked[0, 0, 0]) == 1.0  # the content the state describes
    assert float((await store.get_flows())["OPERA"][0, 0, 0]) == 2.0


async def test_snapshot_that_lost_a_file_is_retried_once(tmp_path, monkeypatch):
    from librewxr import data_pipeline
    from librewxr.data.nowcast import NowcastStore

    store = NowcastStore(cache_dir=tmp_path / "cache")
    await store.replace_flows({"OPERA": np.zeros((4, 6, 2), np.float32)})
    calls = []

    def flaky_write(*args):
        calls.append(args)
        if len(calls) == 1:
            raise FileNotFoundError("flow_OPERA.dat")

    monkeypatch.setattr(data_pipeline, "write_state_snapshot", flaky_write)
    payload = await data_pipeline.publish_state_snapshot(
        {"nowcast_store": store}, tmp_path / "cache", 2, store,
    )
    assert payload is not None and len(calls) == 2

    def missing_write(*args):
        calls.append(args)
        raise FileNotFoundError("flow_OPERA.dat")

    calls.clear()
    monkeypatch.setattr(data_pipeline, "write_state_snapshot", missing_write)
    assert await data_pipeline.publish_state_snapshot(
        {"nowcast_store": store}, tmp_path / "cache", 2, store,
    ) is None
    assert len(calls) == 2
