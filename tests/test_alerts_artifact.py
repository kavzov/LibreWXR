# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Tests for the alerts artifact, the alerts reader and the worker switch.

The contract under test: the reader gives the same ``/v2/alerts`` answer as
the render-worker route, for the same alerts, at the same time.
"""
from __future__ import annotations

import gzip
import json
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from shapely.geometry import MultiPolygon, Polygon

from librewxr import alerts_reader
from librewxr.api import routes
from librewxr.config import settings
from librewxr.data import master_state
from librewxr.data.alerts_artifact import (
    ARTIFACT_DIRNAME,
    ARTIFACT_FILENAME,
    SCHEMA_VERSION,
    AlertsArtifactReader,
    AlertsUnavailable,
    artifact_path,
    parse_bbox,
    write_alerts_artifact,
)
from librewxr.data.alerts_fetcher import WMOAlertsFetcher
from librewxr.data.alerts_store import AlertEntry, AlertsStore
from librewxr.data.master_state import (
    STATE_FILENAME,
    STATE_VERSION,
    _load_and_apply_state,
    _object_member_end,
    _strip_store_sections,
    load_state,
    render_skip_stores,
    write_state_snapshot,
)

pytestmark = pytest.mark.alerts

FUTURE = "2099-05-07T06:00:00+00:00"
PAST = "2020-05-07T06:00:00+00:00"


def _square(west: float, south: float, size: float = 1.0) -> Polygon:
    return Polygon([
        (west, south), (west + size, south), (west + size, south + size),
        (west, south + size), (west, south),
    ])


def _alert(url: str, polygon, *, expires: str = FUTURE, area: str = "Area", **extra) -> AlertEntry:
    fields = dict(
        source_id="xx-test-en",
        event="Wind Warning",
        description='Strong wind. He said "take care" {now} [soon] \\ end',
        severity="Severe",
        effective="2026-05-07T00:15:00+00:00",
        expires=expires,
        area_desc=area,
        url=url,
        polygon=polygon,
    )
    fields.update(extra)
    return AlertEntry(**fields)


def _sample_alerts() -> list[AlertEntry]:
    wavy = Polygon([
        (-74.5, 40.5), (-74.3, 40.55), (-74.1, 40.52), (-73.9, 40.58),
        (-73.7, 40.55), (-73.5, 40.5), (-73.5, 41.0), (-73.7, 41.1),
        (-73.9, 41.05), (-74.1, 41.1), (-74.3, 41.05), (-74.5, 41.5),
        (-74.5, 40.5),
    ])
    return [
        _alert("https://example.com/ny", wavy, area="Sullivan, NY"),
        # One alert in two entries: the answer joins them into one feature.
        _alert("https://example.com/multi", _square(20, 41, 2), area="Region A"),
        _alert("https://example.com/multi", _square(26, 43, 2), area="Region B"),
        # The same area twice must appear once in ``regions``.
        _alert("https://example.com/multi", _square(21, 42, 2), area="Region A"),
        _alert("https://example.com/none", None, area="Normandy"),
        _alert("https://example.com/expired", _square(10, 10), expires=PAST),
        _alert("https://example.com/forever", _square(10.5, 10.5), expires=""),
        _alert(
            "https://example.com/parts",
            MultiPolygon([_square(100, 0), _square(103, 0)]),
            area="Острова; Île",
            event="Штормовое предупреждение",
        ),
        # A hole: a point inside the hole is outside the alert.
        _alert(
            "https://example.com/hole",
            Polygon(_square(50, 50, 4).exterior.coords, [_square(51, 51, 2).exterior.coords]),
        ),
        # Part of one alert expired: only the live entry stays.
        _alert("https://example.com/half", _square(-10, -10), expires=PAST, area="Old"),
        _alert("https://example.com/half", _square(-9, -10), area="New"),
    ]


QUERIES = [
    "",
    "?simplify=0",
    "?simplify=5000",
    "?lat=40.7&lon=-74.0",
    "?lat=40.7&lon=-74.0&simplify=0",
    "?lat=40.7&lon=-74.0&simplify=50000",
    "?lat=42.0&lon=21.0",          # two entries of one alert contain it
    "?lat=44.0&lon=27.0",
    "?lat=10.7&lon=10.7",          # expired + never-expiring overlap
    "?lat=0.5&lon=100.5",
    "?lat=52.0&lon=52.0",          # inside the hole
    "?lat=50.5&lon=50.5",          # on the ring around the hole
    "?lat=-9.5&lon=-8.5",
    "?lat=-9.5&lon=-9.5",          # only the expired entry covers it
    "?lat=41.0&lon=20.0",          # exactly on a corner
    "?lat=0&lon=0",
    "?lat=90&lon=180",
    "?lat=40.7&lon=-74.0&lang=ru",  # the site proxy can pass unknown keys
    "?lat=40.7",                    # one coordinate alone means no point filter
    "?bbox=-125,35,-70,45",
    "?bbox=0,0,10,10",
    "?bbox=19,40,30,46&simplify=0",
    "?bbox=-180,-90,180,90",
    "?lat=40.7&lon=-74.0&bbox=garbage",  # a point wins and the box is not read
    "?bbox=1,2,3",
    "?bbox=a,b,c,d",
    "?bbox=-200,0,0,10",
    "?bbox=10,0,0,10",
    "?lat=91&lon=0",
    "?lat=0&lon=181",
    "?lat=abc&lon=0",
    "?simplify=-1",
]


async def _get(app: FastAPI, path: str, **headers):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        return await ac.get(path, headers=headers)


@pytest.fixture
def worker_app(monkeypatch):
    """A render-worker app that serves the sample alerts from its store."""
    store = AlertsStore()
    store.replace_all(_sample_alerts())
    monkeypatch.setattr(routes, "alerts_store", store)
    monkeypatch.setattr(routes, "alerts_enabled", True)
    app = FastAPI()
    app.include_router(routes.router)
    return app


@pytest.fixture
def reader_app(tmp_path, monkeypatch):
    """The alerts-reader app over an artifact that holds the sample alerts."""
    write_alerts_artifact(
        tmp_path, _sample_alerts(), last_updated=1234.5, fetch_success=True,
    )
    monkeypatch.setattr(alerts_reader, "reader", AlertsArtifactReader(tmp_path))
    return alerts_reader.app


# ---------------------------------------------------------------------------
# Artifact file
# ---------------------------------------------------------------------------

class TestArtifactFile:
    def test_write_creates_one_file_and_no_leftovers(self, tmp_path):
        path = write_alerts_artifact(
            tmp_path, _sample_alerts(), last_updated=1234.5, fetch_success=True,
        )
        assert path == artifact_path(tmp_path)
        assert path == tmp_path / ARTIFACT_DIRNAME / ARTIFACT_FILENAME
        assert [p.name for p in path.parent.iterdir()] == [ARTIFACT_FILENAME]

    def test_status_reports_the_store_version(self, tmp_path):
        before = time.time()
        write_alerts_artifact(
            tmp_path, _sample_alerts(), last_updated=1234.5, fetch_success=False,
        )
        status = AlertsArtifactReader(tmp_path).status()
        assert status["available"] is True
        assert status["count"] == len(_sample_alerts())
        assert status["last_updated"] == 1234.5
        assert status["fetch_success"] is False
        assert status["vertices"] > 0
        assert status["written_at"] >= before
        assert status["file_bytes"] == artifact_path(tmp_path).stat().st_size
        assert status["age_seconds"] >= 0

    def test_entries_keep_text_and_geometry_exactly(self, tmp_path):
        alerts = _sample_alerts()
        write_alerts_artifact(tmp_path, alerts, last_updated=1.0, fetch_success=True)
        reader = AlertsArtifactReader(tmp_path)
        answer = reader.query(simplify=0)
        by_uri = {f.properties.uri: f for f in answer.features}
        parts = by_uri["https://example.com/parts"]
        assert parts.properties.title == "Штормовое предупреждение"
        assert parts.properties.regions == ["Острова; Île"]
        assert parts.geometry["type"] == "MultiPolygon"
        ny = by_uri["https://example.com/ny"]
        assert ny.properties.description == alerts[0].description
        assert Polygon(ny.geometry["coordinates"][0]).equals(alerts[0].polygon)

    def test_lone_surrogate_text_is_kept(self, tmp_path):
        broken = _alert("https://example.com/s", _square(0, 0), description="bad \ud800 text")
        write_alerts_artifact(tmp_path, [broken], last_updated=1.0, fetch_success=True)
        answer = AlertsArtifactReader(tmp_path).query(lat=0.5, lon=0.5)
        assert answer.features[0].properties.description == "bad \ud800 text"

    def test_rewrite_replaces_the_answer(self, tmp_path):
        reader = AlertsArtifactReader(tmp_path)
        write_alerts_artifact(
            tmp_path, [_alert("https://example.com/a", _square(0, 0))],
            last_updated=1.0, fetch_success=True,
        )
        assert [f.properties.uri for f in reader.query(lat=0.5, lon=0.5).features] == [
            "https://example.com/a"
        ]
        write_alerts_artifact(
            tmp_path, [_alert("https://example.com/b", _square(0, 0))],
            last_updated=2.0, fetch_success=True,
        )
        assert [f.properties.uri for f in reader.query(lat=0.5, lon=0.5).features] == [
            "https://example.com/b"
        ]
        assert reader.status()["last_updated"] == 2.0

    def test_open_connection_keeps_the_old_file_during_a_rewrite(self, tmp_path):
        """A request that started before the rename still reads one whole file."""
        write_alerts_artifact(
            tmp_path, [_alert("https://example.com/a", _square(0, 0))],
            last_updated=1.0, fetch_success=True,
        )
        reader = AlertsArtifactReader(tmp_path)
        conn, meta = reader._open()
        try:
            write_alerts_artifact(tmp_path, [], last_updated=2.0, fetch_success=True)
            assert meta["last_updated"] == 1.0
            assert conn.execute("SELECT COUNT(*) FROM entries").fetchone() == (1,)
        finally:
            conn.close()
        assert reader.query().features == []

    def test_failed_write_keeps_the_previous_artifact(self, tmp_path):
        write_alerts_artifact(
            tmp_path, [_alert("https://example.com/a", _square(0, 0))],
            last_updated=1.0, fetch_success=True,
        )

        def broken():
            yield _alert("https://example.com/b", _square(0, 0))
            raise RuntimeError("store changed under the writer")

        with pytest.raises(RuntimeError):
            write_alerts_artifact(tmp_path, broken(), last_updated=2.0, fetch_success=True)
        folder = artifact_path(tmp_path).parent
        assert [p.name for p in folder.iterdir()] == [ARTIFACT_FILENAME]
        reader = AlertsArtifactReader(tmp_path)
        assert reader.status()["last_updated"] == 1.0
        assert len(reader.query().features) == 1

    def test_stale_temporary_file_is_removed(self, tmp_path):
        folder = artifact_path(tmp_path).parent
        folder.mkdir(parents=True)
        leftover = folder / f".{ARTIFACT_FILENAME}.999.tmp"
        leftover.write_bytes(b"half a file")
        write_alerts_artifact(tmp_path, [], last_updated=1.0, fetch_success=True)
        assert not leftover.exists()

    def test_empty_store_is_a_valid_artifact(self, tmp_path):
        write_alerts_artifact(tmp_path, [], last_updated=5.0, fetch_success=True)
        reader = AlertsArtifactReader(tmp_path)
        assert reader.query().features == []
        assert reader.query(lat=1, lon=1).features == []
        assert reader.status()["count"] == 0


class TestArtifactUnavailable:
    def test_missing_file(self, tmp_path):
        reader = AlertsArtifactReader(tmp_path)
        with pytest.raises(AlertsUnavailable):
            reader.query(lat=0, lon=0)
        status = reader.status()
        assert status["available"] is False
        assert "missing" in status["reason"]

    def test_file_that_is_not_sqlite(self, tmp_path):
        path = artifact_path(tmp_path)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"this is not a database" * 100)
        reader = AlertsArtifactReader(tmp_path)
        with pytest.raises(AlertsUnavailable):
            reader.query()
        assert reader.status()["available"] is False

    def test_unknown_schema_version(self, tmp_path):
        path = write_alerts_artifact(tmp_path, [], last_updated=1.0, fetch_success=True)
        with sqlite3.connect(path) as conn:
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
        reader = AlertsArtifactReader(tmp_path)
        with pytest.raises(AlertsUnavailable):
            reader.query()
        assert "schema" in reader.status()["reason"]

    def test_truncated_file(self, tmp_path):
        alerts = [_alert(f"https://example.com/{i}", _square(i, 0)) for i in range(200)]
        path = write_alerts_artifact(tmp_path, alerts, last_updated=1.0, fetch_success=True)
        data = path.read_bytes()
        path.write_bytes(data[: len(data) // 3])
        reader = AlertsArtifactReader(tmp_path)
        with pytest.raises(AlertsUnavailable):
            reader.query()

    def test_recovers_when_the_file_appears(self, tmp_path):
        reader = AlertsArtifactReader(tmp_path)
        assert reader.status()["available"] is False
        write_alerts_artifact(
            tmp_path, [_alert("https://example.com/a", _square(0, 0))],
            last_updated=1.0, fetch_success=True,
        )
        assert reader.status()["available"] is True
        assert len(reader.query(lat=0.5, lon=0.5).features) == 1

    def test_any_age_is_served_by_default(self, tmp_path):
        write_alerts_artifact(
            tmp_path, [_alert("https://example.com/a", _square(0, 0))],
            last_updated=1.0, fetch_success=True,
        )
        reader = AlertsArtifactReader(tmp_path)
        week = time.time() + 7 * 86400
        assert len(reader.query(lat=0.5, lon=0.5, now=week).features) == 1
        assert reader.status(now=week)["available"] is True
        assert reader.status(now=week)["age_seconds"] > 6 * 86400

    def test_max_age_refuses_an_old_artifact(self, tmp_path):
        write_alerts_artifact(
            tmp_path, [_alert("https://example.com/a", _square(0, 0))],
            last_updated=1.0, fetch_success=True,
        )
        reader = AlertsArtifactReader(tmp_path, max_age=900)
        now = time.time()
        assert len(reader.query(lat=0.5, lon=0.5, now=now + 800).features) == 1
        with pytest.raises(AlertsUnavailable):
            reader.query(lat=0.5, lon=0.5, now=now + 1000)
        status = reader.status(now=now + 1000)
        assert status["available"] is False
        assert "too old" in status["reason"]
        assert status["count"] == 1

    def test_expiry_is_checked_at_request_time(self, tmp_path):
        soon = "2030-01-01T00:00:00+00:00"
        write_alerts_artifact(
            tmp_path, [_alert("https://example.com/a", _square(0, 0), expires=soon)],
            last_updated=1.0, fetch_success=True,
        )
        reader = AlertsArtifactReader(tmp_path)
        edge = 1893456000  # 2030-01-01T00:00:00Z
        assert len(reader.query(lat=0.5, lon=0.5, now=edge - 1).features) == 1
        assert reader.query(lat=0.5, lon=0.5, now=edge).features == []
        assert reader.query(now=edge).features == []


def test_parse_bbox_messages():
    assert parse_bbox("-125,35,-70,45") == (-125.0, 35.0, -70.0, 45.0)
    for text, message in [
        ("1,2,3", "bbox must be: west,south,east,north"),
        ("a,b,c,d", "bbox values must be numeric"),
        ("-200,0,0,10", "bbox values out of range"),
        ("10,0,0,10", "bbox values out of range"),
    ]:
        with pytest.raises(ValueError, match=message):
            parse_bbox(text)


# ---------------------------------------------------------------------------
# Same answers as the render-worker route
# ---------------------------------------------------------------------------

class TestSameContractAsWorker:
    @pytest.mark.parametrize("query", QUERIES)
    async def test_status_and_body_match(self, worker_app, reader_app, query):
        old = await _get(worker_app, "/v2/alerts" + query)
        new = await _get(reader_app, "/v2/alerts" + query)
        assert new.status_code == old.status_code
        assert new.json() == old.json()
        assert new.headers["content-type"] == old.headers["content-type"]
        # Neither side sets a cache policy; the site proxy adds its own.
        for name in ("cache-control", "etag", "last-modified", "expires"):
            assert name not in old.headers
            assert name not in new.headers

    async def test_the_queries_cover_alerts_and_errors(self, worker_app):
        codes = set()
        with_features = 0
        for query in QUERIES:
            resp = await _get(worker_app, "/v2/alerts" + query)
            codes.add(resp.status_code)
            if resp.status_code == 200 and resp.json()["features"]:
                with_features += 1
        assert codes == {200, 400, 422}
        assert with_features >= 12

    async def test_same_answers_after_the_worker_reloads_a_snapshot(
        self, tmp_path, monkeypatch, reader_app,
    ):
        """The worker store after a JSON round trip, as on a real worker."""
        source = AlertsStore()
        source.replace_all(_sample_alerts())
        state = json.loads(json.dumps(source.__getstate__()))
        loaded = AlertsStore()
        loaded.__setstate__(state)
        monkeypatch.setattr(routes, "alerts_store", loaded)
        monkeypatch.setattr(routes, "alerts_enabled", True)
        app = FastAPI()
        app.include_router(routes.router)
        for query in QUERIES:
            old = await _get(app, "/v2/alerts" + query)
            new = await _get(reader_app, "/v2/alerts" + query)
            assert (new.status_code, new.json()) == (old.status_code, old.json()), query

    async def test_missing_artifact_answers_like_a_worker_without_alerts(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.setattr(routes, "alerts_store", None)
        monkeypatch.setattr(routes, "alerts_enabled", False)
        app = FastAPI()
        app.include_router(routes.router)
        monkeypatch.setattr(alerts_reader, "reader", AlertsArtifactReader(tmp_path))
        for query in ("", "?lat=1&lon=1", "?bbox=0,0,1,1"):
            old = await _get(app, "/v2/alerts" + query)
            new = await _get(alerts_reader.app, "/v2/alerts" + query)
            assert old.status_code == new.status_code == 503
            assert old.json() == new.json() == {"detail": "Alerts not available"}

    async def test_reader_not_started_answers_503(self, monkeypatch):
        monkeypatch.setattr(alerts_reader, "reader", None)
        assert (await _get(alerts_reader.app, "/v2/alerts")).status_code == 503
        assert (await _get(alerts_reader.app, "/health")).status_code == 503


class TestReaderService:
    async def test_health_ok(self, reader_app):
        resp = await _get(reader_app, "/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["role"] == "alerts-reader"
        alerts = body["alerts"]
        # The four keys of the render-worker /health section.
        assert alerts["enabled"] is True
        assert alerts["count"] == len(_sample_alerts())
        assert alerts["last_updated"] == 1234
        assert alerts["ingest_ok"] is True
        assert alerts["available"] is True
        assert alerts["stale"] is False
        assert alerts["file_bytes"] > 0

    async def test_health_reports_a_failed_ingest(self, tmp_path, monkeypatch):
        write_alerts_artifact(tmp_path, [], last_updated=9.0, fetch_success=False)
        monkeypatch.setattr(alerts_reader, "reader", AlertsArtifactReader(tmp_path))
        body = (await _get(alerts_reader.app, "/health")).json()
        assert body["status"] == "ok"
        assert body["alerts"]["ingest_ok"] is False

    async def test_health_unavailable_without_a_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr(alerts_reader, "reader", AlertsArtifactReader(tmp_path))
        resp = await _get(alerts_reader.app, "/health")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "unavailable"
        assert body["alerts"]["available"] is False
        assert body["alerts"]["count"] == 0
        assert body["alerts"]["ingest_ok"] is False
        assert "missing" in body["alerts"]["reason"]

    async def test_health_degraded_when_the_pipeline_stops(self, reader_app, monkeypatch):
        real = time.time()
        late = real + 4 * settings.alerts_fetch_interval
        monkeypatch.setattr(alerts_reader.time, "time", lambda: late)
        resp = await _get(reader_app, "/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["alerts"]["stale"] is True
        assert body["alerts"]["available"] is True

    async def test_large_answers_are_gzipped_on_request(self, tmp_path, monkeypatch):
        alerts = [
            _alert(f"https://example.com/{i}", _square(i % 150, i % 60)) for i in range(60)
        ]
        write_alerts_artifact(tmp_path, alerts, last_updated=1.0, fetch_success=True)
        monkeypatch.setattr(alerts_reader, "reader", AlertsArtifactReader(tmp_path))
        packed = await _get(alerts_reader.app, "/v2/alerts", **{"accept-encoding": "gzip"})
        plain = await _get(alerts_reader.app, "/v2/alerts", **{"accept-encoding": "identity"})
        assert packed.headers.get("content-encoding") == "gzip"
        assert "content-encoding" not in plain.headers
        assert packed.json() == plain.json()
        assert len(packed.json()["features"]) == 60

    async def test_root_names_the_source(self, reader_app):
        body = (await _get(reader_app, "/")).json()
        assert body["role"] == "alerts-reader"
        assert body["source"] == settings.source_url

    def test_reader_module_does_not_import_the_render_stack(self):
        """The reader stays small only while it imports no render code."""
        text = Path(alerts_reader.__file__).read_text(encoding="utf-8")
        artifact = Path(artifact_path.__code__.co_filename).read_text(encoding="utf-8")
        for name in ("librewxr.api.routes", "librewxr.main", "librewxr.tiles", "cv2"):
            assert name not in text
            assert name not in artifact


# ---------------------------------------------------------------------------
# Pipeline side
# ---------------------------------------------------------------------------

class TestPipelineSide:
    async def test_fetcher_calls_the_hook_after_each_store_replacement(self):
        store = AlertsStore()
        seen: list[int] = []

        async def hook():
            seen.append(store.count)

        fetcher = WMOAlertsFetcher(store=store, on_update=hook)
        await fetcher._publish([_alert("https://example.com/a", _square(0, 0))], fetch_success=True)
        await fetcher._publish([], fetch_success=False)
        assert seen == [1, 0]

    async def test_a_failing_hook_does_not_fail_the_cycle(self):
        store = AlertsStore()

        async def hook():
            raise OSError("disk full")

        fetcher = WMOAlertsFetcher(store=store, on_update=hook)
        await fetcher._publish([_alert("https://example.com/a", _square(0, 0))], fetch_success=True)
        assert store.count == 1

    async def test_publish_alerts_artifact_writes_the_store(self, tmp_path):
        from librewxr.data_pipeline import publish_alerts_artifact

        store = AlertsStore()
        store.replace_all(_sample_alerts(), fetch_success=True)
        await publish_alerts_artifact(store, tmp_path)
        status = AlertsArtifactReader(tmp_path).status()
        assert status["count"] == store.count
        assert status["last_updated"] == store.last_updated
        assert status["fetch_success"] is True

    async def test_publish_alerts_artifact_survives_a_write_error(
        self, tmp_path, monkeypatch, caplog,
    ):
        from librewxr import data_pipeline

        def fail(*_args, **_kwargs):
            raise OSError("read-only file system")

        monkeypatch.setattr(data_pipeline, "write_alerts_artifact", fail)
        store = AlertsStore()
        store.replace_all(_sample_alerts())
        await data_pipeline.publish_alerts_artifact(store, tmp_path)
        assert "Failed to write the alerts artifact" in caplog.text

    def test_snapshot_keeps_alerts_by_default(self, monkeypatch):
        from librewxr.data_pipeline import stores_for_snapshot

        monkeypatch.setattr(settings, "alerts_in_snapshot", True)
        stores = {"frame_store": object(), "alerts_store": AlertsStore()}
        assert stores_for_snapshot(stores) is stores

    def test_snapshot_can_leave_the_alerts_out(self, tmp_path, monkeypatch):
        from librewxr.data_pipeline import stores_for_snapshot

        monkeypatch.setattr(settings, "alerts_in_snapshot", False)
        monkeypatch.setattr(settings, "alerts_artifact_enabled", True)
        store = AlertsStore()
        store.replace_all(_sample_alerts())
        stores = {"alerts_store": store}
        reduced = stores_for_snapshot(stores)
        assert reduced == {"alerts_store": None}
        assert stores["alerts_store"] is store
        master_state.dump_state(reduced, tmp_path)
        assert "alerts_store" not in load_state(tmp_path)["stores"]

    def test_alerts_published_nowhere_is_a_warning(self, monkeypatch, caplog):
        from librewxr.data_pipeline import stores_for_snapshot

        monkeypatch.setattr(settings, "alerts_in_snapshot", False)
        monkeypatch.setattr(settings, "alerts_artifact_enabled", False)
        with caplog.at_level("WARNING"):
            stores_for_snapshot({"alerts_store": AlertsStore()})
        assert "published nowhere" in caplog.text

    @pytest.mark.parametrize("enabled", [False, True])
    async def test_pipeline_wires_the_hook_only_when_enabled(
        self, tmp_path, monkeypatch, enabled,
    ):
        from unittest.mock import Mock

        from librewxr import data_pipeline

        monkeypatch.setattr(settings, "cache_dir", str(tmp_path))
        monkeypatch.setattr(settings, "alerts_cache_dir", "")
        monkeypatch.setattr(settings, "alerts_enabled", True)
        monkeypatch.setattr(settings, "alerts_artifact_enabled", enabled)
        monkeypatch.setattr(data_pipeline, "_mask_save_task", None)
        for name in ("nowcast_enabled", "arrow_flow_enabled", "storm_cells_enabled"):
            monkeypatch.setattr(settings, name, False)
        monkeypatch.setattr(
            data_pipeline, "enabled_regions_with_always_on", Mock(return_value=[]),
        )
        for name in ("collect_nwp_contributions", "collect_satellite_contributions"):
            monkeypatch.setattr(data_pipeline, name, Mock(return_value=[]))
        monkeypatch.setattr(
            data_pipeline, "collect_radar_coverage_metadata",
            Mock(return_value=({}, {}, {})),
        )
        for name in (
            "FrameStore", "RadarFetcher", "build_coverage_masks", "build_feather_masks",
            "persist_masks_in_background",
        ):
            monkeypatch.setattr(data_pipeline, name, Mock())
        monkeypatch.setattr(
            data_pipeline, "RadarFrameCache",
            Mock(return_value=Mock(load_frames=lambda _: [])),
        )

        class AlertsWired(Exception):
            pass

        fetcher = Mock(side_effect=AlertsWired)
        monkeypatch.setattr(data_pipeline, "WMOAlertsFetcher", fetcher)
        with pytest.raises(AlertsWired):
            await data_pipeline.run_pipeline()

        hook = fetcher.call_args.kwargs["on_update"]
        if not enabled:
            assert hook is None
            return
        store = fetcher.call_args.kwargs["store"]
        store.replace_all(_sample_alerts())
        await hook()
        assert AlertsArtifactReader(tmp_path).status()["count"] == store.count


# ---------------------------------------------------------------------------
# Render worker: skip the alerts section of the snapshot
# ---------------------------------------------------------------------------

def _alerts_state() -> dict:
    store = AlertsStore()
    store.replace_all(_sample_alerts())
    return store.__getstate__()


def _payload(**stores) -> dict:
    return {"version": STATE_VERSION, "written_at": 7, "stores": dict(stores)}


class _FakeStore:
    def __init__(self) -> None:
        self.state = None
        self.loads = 0

    def __setstate__(self, state: dict) -> None:
        self.state = state
        self.loads += 1


class TestSkipSnapshotSection:
    TRICKY = {
        "text": 'quote " brace } bracket ] backslash \\ end',
        "tail": "ends with a backslash \\",
        "key }": ["]", "}", '"'],
        "nested": {"a": [[1, 2], [3, [4, {"b": "}]}"}]]], "c": {}},
        "unicode": "Ёлка \u2028 \ud83d\ude00",
        "empty": [],
    }

    @pytest.mark.parametrize("separators", [None, (",", ":"), (", ", " : ")])
    @pytest.mark.parametrize("position", ["first", "middle", "last"])
    def test_cut_equals_parse_then_drop(self, separators, position):
        other = {"frames": [[1, 2, 3], {"x": "y}"}], "note": "a \"quoted\" ] word"}
        ordered = {
            "first": {"alerts_store": self.TRICKY, "a": other, "b": other},
            "middle": {"a": other, "alerts_store": self.TRICKY, "b": other},
            "last": {"a": other, "b": other, "alerts_store": self.TRICKY},
        }[position]
        payload = {"version": 1, "stores": ordered, "generation": {"id": "g}1"}}
        raw = json.dumps(payload, separators=separators).encode()
        cut = json.loads(_strip_store_sections(raw, ("alerts_store",)))
        assert cut["stores"].pop("alerts_store") is None
        expected = json.loads(raw)
        del expected["stores"]["alerts_store"]
        assert cut == expected

    def test_cut_handles_real_alert_text_and_geometry(self):
        payload = _payload(frame_store={"frames": [1, 2]}, alerts_store=_alerts_state(),
                           precip_mask={"masks": {"1": ["a.dat", "uint8", [2, 2]]}})
        raw = json.dumps(payload, default=str).encode()
        cut = _strip_store_sections(raw, ("alerts_store",))
        assert len(cut) < len(raw) / 5
        assert b"example.com" not in cut
        assert json.loads(cut)["stores"] == {
            "frame_store": {"frames": [1, 2]},
            "alerts_store": None,
            "precip_mask": {"masks": {"1": ["a.dat", "uint8", [2, 2]]}},
        }

    def test_absent_or_null_section_changes_nothing(self):
        raw = json.dumps(_payload(frame_store={"frames": []})).encode()
        assert _strip_store_sections(raw, ("alerts_store",)) == raw
        raw = json.dumps(_payload(alerts_store=None, frame_store={})).encode()
        assert _strip_store_sections(raw, ("alerts_store",)) == raw

    def test_unbalanced_text_is_left_alone(self):
        raw = b'{"stores": {"alerts_store": {"alerts": [[1, 2], [3'
        assert _strip_store_sections(raw, ("alerts_store",)) == raw
        assert _object_member_end(b'{"a": 1', 0) is None
        assert _object_member_end(b'"text"', 0) is None

    def test_load_state_skips_the_section_unparsed(self, tmp_path, monkeypatch):
        write_state_snapshot(
            _payload(frame_store={"frames": [1]}, alerts_store=_alerts_state()), tmp_path,
        )
        full = load_state(tmp_path)
        assert len(full["stores"]["alerts_store"]["alerts"]) == len(_sample_alerts())

        parsed_sizes: list[int] = []
        real_loads = json.loads

        def counting_loads(text, *args, **kwargs):
            parsed_sizes.append(len(text))
            return real_loads(text, *args, **kwargs)

        monkeypatch.setattr(master_state.json, "loads", counting_loads)
        skipped = load_state(tmp_path, skip_stores=("alerts_store",))
        assert "alerts_store" not in skipped["stores"]
        del full["stores"]["alerts_store"]
        assert skipped == full
        # One parse, of a text that no longer holds the alerts.
        raw_size = len(gzip.decompress((tmp_path / STATE_FILENAME).read_bytes()))
        assert len(parsed_sizes) == 1
        assert parsed_sizes[0] < raw_size / 5

    def test_load_state_reads_plaintext_snapshots_too(self, tmp_path):
        payload = _payload(alerts_store=_alerts_state(), frame_store={"frames": [1]})
        (tmp_path / STATE_FILENAME).write_text(json.dumps(payload))
        skipped = load_state(tmp_path, skip_stores=("alerts_store",))
        assert skipped["stores"] == {"frame_store": {"frames": [1]}}

    def test_load_state_falls_back_when_the_cut_breaks_the_text(
        self, tmp_path, monkeypatch, caplog,
    ):
        write_state_snapshot(
            _payload(frame_store={"frames": [1]}, alerts_store=_alerts_state()), tmp_path,
        )
        monkeypatch.setattr(master_state, "_strip_store_sections", lambda raw, names: raw[:50])
        with caplog.at_level("WARNING"):
            skipped = load_state(tmp_path, skip_stores=("alerts_store",))
        assert "Could not skip alerts_store" in caplog.text
        assert skipped["stores"]["frame_store"] == {"frames": [1]}
        assert "alerts_store" not in skipped["stores"]

    def test_load_state_falls_back_when_the_cut_hits_another_member(
        self, tmp_path, caplog,
    ):
        """A nested key with the store name comes first in the text."""
        payload = {
            "version": STATE_VERSION, "written_at": 7,
            "notes": {"alerts_store": {"keep": "me"}},
            "stores": {"frame_store": {"frames": [1]}, "alerts_store": _alerts_state()},
        }
        (tmp_path / STATE_FILENAME).write_text(json.dumps(payload, default=str))
        with caplog.at_level("WARNING"):
            skipped = load_state(tmp_path, skip_stores=("alerts_store",))
        assert "Could not skip alerts_store" in caplog.text
        assert skipped["notes"] == {"alerts_store": {"keep": "me"}}
        assert skipped["stores"] == {"frame_store": {"frames": [1]}}

    def test_render_skip_stores_follows_the_worker_stores(self):
        assert render_skip_stores({"alerts_store": None}) == ("alerts_store",)
        assert render_skip_stores({"frame_store": object()}) == ("alerts_store",)
        assert render_skip_stores({"alerts_store": AlertsStore()}) == ()

    def test_worker_without_alert_store_never_sees_the_alerts(self, tmp_path):
        frame_store = _FakeStore()
        stores = {"frame_store": frame_store, "alerts_store": None}
        write_state_snapshot(
            _payload(frame_store={"frames": [1]}, alerts_store=_alerts_state()), tmp_path,
        )
        payload, refreshed = _load_and_apply_state(tmp_path, stores, None)
        assert refreshed == ["frame_store"]
        assert "alerts_store" not in payload["stores"]
        # The next cycle differs only in the alerts: nothing reloads.
        changed = _alerts_state()
        changed["last_updated"] += 300
        write_state_snapshot(
            _payload(frame_store={"frames": [1]}, alerts_store=changed), tmp_path,
        )
        payload, refreshed = _load_and_apply_state(tmp_path, stores, payload)
        assert refreshed == []
        assert frame_store.loads == 1

    def test_worker_with_alert_store_still_loads_the_alerts(self, tmp_path):
        alert_store = AlertsStore()
        stores = {"alerts_store": alert_store}
        write_state_snapshot(_payload(alerts_store=_alerts_state()), tmp_path)
        payload, refreshed = _load_and_apply_state(tmp_path, stores, None)
        assert refreshed == ["alerts_store"]
        assert alert_store.count == len(_sample_alerts())

    def test_snapshot_without_alerts_leaves_a_worker_store_untouched(self, tmp_path):
        """Pipeline with LIBREWXR_ALERTS_IN_SNAPSHOT=false, worker still loading."""
        alert_store = AlertsStore()
        stores = {"alerts_store": alert_store, "frame_store": _FakeStore()}
        write_state_snapshot(_payload(frame_store={"frames": [1]}), tmp_path)
        payload, refreshed = _load_and_apply_state(tmp_path, stores, None)
        assert refreshed == ["frame_store"]
        assert alert_store.count == 0
        assert alert_store.last_updated == 0.0


class TestWorkerSwitch:
    @pytest.fixture(autouse=True)
    def _restore_render_singletons(self, monkeypatch):
        for name in (
            "frame_store", "tile_cache", "nwp_grids", "ecmwf_grid", "nwp_chain",
            "satellite_grids", "nowcast_store", "storm_cell_store", "alerts_store",
            "alerts_fetcher", "radar_cache", "radar_fetcher", "enabled_regions",
            "alerts_enabled", "precip_mask", "shared_tile_store", "present_executor",
            "io_executor", "render_queue", "memory_monitor", "tile_request_tracker",
            "start_time", "lightning_store", "lightning_enabled",
        ):
            monkeypatch.setattr(routes, name, getattr(routes, name))
        # The worker lifespan builds the module-global coverage masks.
        from librewxr.data import coverage as cov

        mask_state = [
            cov._COVERAGE_MASKS, cov._FEATHER_MASKS, cov._COVERAGE_MARGINS,
            cov._COVERAGE_RANGES_KM, cov._SNOW_MARGINS_KM,
        ]
        before = [dict(d) for d in mask_state]
        yield
        for current, saved in zip(mask_state, before):
            current.clear()
            current.update(saved)

    @pytest.mark.parametrize("worker_enabled", [True, False])
    async def test_render_worker_loads_alerts_only_when_enabled(
        self, tmp_path, monkeypatch, worker_enabled,
    ):
        import numpy as np

        from librewxr import main as main_module
        from librewxr.data.master_state import dump_state
        from librewxr.data.store import FrameStore, RadarFrame
        from librewxr.tiles.coordinates import COMPOSITE_HEIGHT, COMPOSITE_WIDTH

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        producer = FrameStore(max_frames=4, cache_dir=cache_dir)
        arr = np.zeros((COMPOSITE_HEIGHT, COMPOSITE_WIDTH), dtype=np.uint8)
        await producer.add_frame(RadarFrame(timestamp=42, regions={"USCOMP": arr}))
        alerts = AlertsStore()
        alerts.replace_all(_sample_alerts())
        dump_state({"frame_store": producer, "alerts_store": alerts}, cache_dir)

        monkeypatch.setattr(settings, "render_only", True)
        monkeypatch.setattr(settings, "cache_dir", str(cache_dir))
        for name in (
            "satellite_enabled", "nowcast_enabled", "arrow_flow_enabled",
            "storm_cells_enabled", "lightning_enabled",
        ):
            monkeypatch.setattr(settings, name, False)
        monkeypatch.setattr(settings, "alerts_enabled", True)
        monkeypatch.setattr(settings, "alerts_worker_enabled", worker_enabled)
        monkeypatch.setattr(settings, "state_wait_timeout", 5.0)
        monkeypatch.setattr(settings, "state_poll_interval", 0.1)
        monkeypatch.setattr(settings, "warm_coord_zoom", -1)
        monkeypatch.setattr(main_module, "_WARM_JITTER_MAX_S", 0.0)

        seen_skips: list[tuple] = []
        real_load = main_module.load_state

        def recording_load(cache, skip_stores=()):
            seen_skips.append(tuple(skip_stores))
            return real_load(cache, skip_stores=skip_stores)

        monkeypatch.setattr(main_module, "load_state", recording_load)

        class _StubApp:
            pass

        async with main_module._render_only_lifespan(_StubApp()):
            assert await routes.frame_store.get_timestamps() == [42]
            app = FastAPI()
            app.include_router(routes.router)
            resp = await _get(app, "/v2/alerts?lat=40.7&lon=-74.0")
            health = (await _get(app, "/health")).json()
            if worker_enabled:
                assert seen_skips == [()]
                assert routes.alerts_enabled is True
                assert routes.alerts_store.count == len(_sample_alerts())
                assert resp.status_code == 200
                assert len(resp.json()["features"]) == 1
                assert health["alerts"]["enabled"] is True
                assert health["alerts"]["count"] == len(_sample_alerts())
            else:
                assert seen_skips == [("alerts_store",)]
                assert routes.alerts_enabled is False
                assert routes.alerts_store is None
                assert resp.status_code == 503
                assert health["alerts"] == {"enabled": False}
            assert health["status"] == "ok"
