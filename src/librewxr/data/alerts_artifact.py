# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Alerts artifact: the alerts as one SQLite file, outside ``state.json``.

The pipeline writes ``<cache_dir>/alerts-artifact/alerts.sqlite`` after every
alert cycle (``LIBREWXR_ALERTS_ARTIFACT_ENABLED``).  The alerts reader
(``python -m librewxr.alerts_reader``) answers ``/v2/alerts`` from that file,
so render workers do not have to hold the alert polygons.

Update safety: the writer builds a temporary file in the same directory,
checks it, syncs it and renames it over the final name.  The rename is atomic.
A reader opens the file for one request and never keeps it open between
requests, so each request sees one complete file: the old one or the new one.
The published file is never changed in place.

Layout (``PRAGMA user_version`` = :data:`SCHEMA_VERSION`)::

    meta(schema, last_updated, fetch_success, count, vertices, written_at)
    entries(seq, minx, miny, maxx, maxy, props, geometry)

``seq`` keeps the order of the alert store.  ``props`` is the UTF-8 JSON list
of the eight text fields of :class:`AlertEntry`.  ``geometry`` is the
zlib-compressed WKB of the polygon (lossless), or NULL.  The bounding box
columns and their index let a point query read only the alerts near the point.

The response building below repeats ``/v2/alerts`` in ``api/routes.py`` step
by step.  It lives here because the reader must not import the render stack.
``tests/test_alerts_artifact.py`` holds the two paths to the same answer.
"""
from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import time
import zlib
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, Optional

import shapely
from shapely.errors import GEOSException
from shapely.geometry import Point, box, mapping
from shapely.ops import unary_union

from librewxr.api.models import AlertProperties, AlertsResponse, GeoJSONFeature
from librewxr.data.alerts_store import AlertEntry, ensure_valid_polygon

logger = logging.getLogger(__name__)

ARTIFACT_DIRNAME = "alerts-artifact"
ARTIFACT_FILENAME = "alerts.sqlite"
SCHEMA_VERSION = 1

_SCHEMA_SQL = """
CREATE TABLE meta (
    schema INTEGER NOT NULL,
    last_updated REAL NOT NULL,
    fetch_success INTEGER NOT NULL,
    count INTEGER NOT NULL,
    vertices INTEGER NOT NULL,
    written_at REAL NOT NULL
);
CREATE TABLE entries (
    seq INTEGER PRIMARY KEY,
    minx REAL, miny REAL, maxx REAL, maxy REAL,
    props BLOB NOT NULL,
    geometry BLOB
);
CREATE INDEX entries_bbox ON entries (minx, maxx, miny, maxy);
"""

# Errors that mean "this file cannot be served", as opposed to a bug.
_READ_ERRORS = (sqlite3.Error, OSError, ValueError, TypeError, zlib.error)


class AlertsUnavailable(Exception):
    """The artifact is missing, unreadable or too old to serve."""


def artifact_path(cache_dir: Path | str) -> Path:
    """Return the path of the alerts artifact below ``cache_dir``."""
    return Path(cache_dir) / ARTIFACT_DIRNAME / ARTIFACT_FILENAME


# ---------------------------------------------------------------------------
# Writer (pipeline)
# ---------------------------------------------------------------------------

def _fsync_directory(path: Path) -> None:
    """Persist directory-entry changes across a host crash."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _props_blob(alert: AlertEntry) -> bytes:
    """Encode the text fields the way the state snapshot does (JSON)."""
    props = [
        alert.source_id, alert.event, alert.description, alert.severity,
        alert.effective, alert.expires, alert.area_desc, alert.url,
    ]
    try:
        return json.dumps(props, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        # A lone surrogate cannot be UTF-8.  ASCII escapes keep it.
        return json.dumps(props).encode("ascii")


def _entry_rows(alerts: Iterable[AlertEntry], totals: dict) -> Iterator[tuple]:
    """Yield one ``entries`` row for each alert and count the vertices."""
    for seq, alert in enumerate(alerts):
        polygon = alert.polygon
        bounds: tuple = (None, None, None, None)
        blob = None
        if polygon is not None:
            raw = tuple(polygon.bounds)
            if len(raw) == 4 and all(math.isfinite(v) for v in raw):
                bounds = raw
            blob = zlib.compress(polygon.wkb, 1)
            totals["vertices"] += int(shapely.get_num_coordinates(polygon))
        totals["count"] += 1
        yield (seq, *bounds, _props_blob(alert), blob)


def write_alerts_artifact(
    cache_dir: Path | str,
    alerts: Iterable[AlertEntry],
    *,
    last_updated: float,
    fetch_success: bool,
) -> Path:
    """Write the alerts to the artifact and publish it with one rename.

    Blocking: the pipeline runs it in a worker thread.  ``alerts`` must not
    change during the call.  Raises on failure; the previous artifact then
    stays in place unchanged.
    """
    final = artifact_path(cache_dir)
    folder = final.parent
    folder.mkdir(parents=True, exist_ok=True)
    # A crashed writer can leave a temporary file.  Only one pipeline writes.
    for stale in folder.glob(f".{ARTIFACT_FILENAME}.*"):
        stale.unlink(missing_ok=True)
    tmp = folder / f".{ARTIFACT_FILENAME}.{os.getpid()}.tmp"
    started = time.monotonic()
    totals = {"count": 0, "vertices": 0}
    try:
        with closing(sqlite3.connect(tmp, isolation_level=None)) as conn:
            # The file is not visible before the rename, so the journal and
            # the per-statement syncs give nothing.  One fsync follows below.
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("PRAGMA synchronous=OFF")
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            conn.executescript(_SCHEMA_SQL)
            conn.execute("BEGIN")
            conn.executemany(
                "INSERT INTO entries VALUES (?,?,?,?,?,?,?)",
                _entry_rows(alerts, totals),
            )
            conn.execute(
                "INSERT INTO meta VALUES (?,?,?,?,?,?)",
                (
                    SCHEMA_VERSION, float(last_updated), int(bool(fetch_success)),
                    totals["count"], totals["vertices"], time.time(),
                ),
            )
            conn.execute("COMMIT")
            if conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("alerts artifact failed the SQLite check")
        with tmp.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp, final)
        _fsync_directory(folder)
    finally:
        tmp.unlink(missing_ok=True)
    logger.debug(
        "Alerts artifact written: %d alerts, %d vertices, %d bytes (%.2fs)",
        totals["count"], totals["vertices"], final.stat().st_size,
        time.monotonic() - started,
    )
    return final


# ---------------------------------------------------------------------------
# Response building (the same steps as /v2/alerts in api/routes.py)
# ---------------------------------------------------------------------------

def _parse_cap_time(value: str) -> int | None:
    """Parse CAP ISO 8601 time string to Unix epoch."""
    if not value:
        return None
    try:
        return int(datetime.fromisoformat(value).timestamp())
    except (ValueError, TypeError):
        return None


def _alert_not_expired(alert: AlertEntry, now_utc: int) -> bool:
    """True when the alert has no expiry or expires in the future."""
    expires = _parse_cap_time(alert.expires)
    return expires is None or expires > now_utc


def group_feature(group: list[AlertEntry], simplify: float) -> GeoJSONFeature:
    """Build one feature from the entries that share an alert ``url``."""
    deg_per_meter = simplify / 111_000.0 if simplify > 0 else 0.0
    first = group[0]
    polygons = [
        p for p in (
            ensure_valid_polygon(a.polygon)
            for a in group
            if a.polygon is not None
        )
        if p is not None
    ]
    geom = None
    if polygons:
        try:
            geom = unary_union(polygons)
        except GEOSException:
            geom = polygons[0]
        if deg_per_meter > 0 and geom is not None:
            try:
                geom = geom.simplify(deg_per_meter, preserve_topology=True)
            except GEOSException:
                pass  # ship unsimplified rather than fail the request

    regions: list[str] = []
    for a in group:
        if a.area_desc and a.area_desc not in regions:
            regions.append(a.area_desc)

    return GeoJSONFeature(
        type="Feature",
        properties=AlertProperties(
            title=first.event,
            severity=first.severity,
            time=_parse_cap_time(first.effective),
            expires=_parse_cap_time(first.expires),
            description=first.description,
            regions=regions,
            uri=first.url,
        ),
        geometry=mapping(geom) if geom is not None else None,
    )


def parse_bbox(bbox: str) -> tuple[float, float, float, float]:
    """Parse ``west,south,east,north``.  Raises ValueError with the API text."""
    parts = bbox.split(",")
    if len(parts) != 4:
        raise ValueError("bbox must be: west,south,east,north")
    try:
        w, s, e, n = map(float, parts)
    except ValueError:
        raise ValueError("bbox values must be numeric") from None
    if w < -180 or e > 180 or s < -90 or n > 90 or w > e or s > n:
        raise ValueError("bbox values out of range")
    return w, s, e, n


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------

def _decode_polygon(geometry: Optional[bytes]):
    """Rebuild the polygon of one row, or None when the alert has none."""
    if geometry is None:
        return None
    # The same repair as AlertsStore.__setstate__ on a render worker.
    return ensure_valid_polygon(shapely.from_wkb(zlib.decompress(geometry)))


class AlertsArtifactReader:
    """Answer alert queries from the artifact.  Safe to call from threads.

    Every call opens the file, reads it and closes it.  Nothing is kept in
    memory between calls except the last status for ``/health``.
    """

    def __init__(self, cache_dir: Path | str, max_age: float = 0):
        self.path = artifact_path(cache_dir)
        self.max_age = max_age
        self._status: dict = {"available": False, "reason": "not read yet"}

    # -- file access -------------------------------------------------------

    def _open(self) -> tuple[sqlite3.Connection, dict]:
        """Open the current file read-only and read its ``meta`` row."""
        try:
            size = self.path.stat().st_size
        except OSError as exc:
            raise AlertsUnavailable("alerts artifact is missing") from exc
        # immutable=1: no locks and no journal lookup.  The published file
        # is never written again, and this connection pins its inode.
        uri = self.path.absolute().as_uri() + "?mode=ro&immutable=1"
        try:
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        except sqlite3.Error as exc:
            raise AlertsUnavailable("alerts artifact cannot be opened") from exc
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version != SCHEMA_VERSION:
                raise ValueError(f"unsupported artifact schema {version!r}")
            row = conn.execute(
                "SELECT last_updated, fetch_success, count, vertices, written_at"
                " FROM meta"
            ).fetchone()
            if row is None:
                raise ValueError("artifact has no meta row")
            meta = {
                "last_updated": float(row[0]),
                "fetch_success": bool(row[1]),
                "count": int(row[2]),
                "vertices": int(row[3]),
                "written_at": float(row[4]),
                "file_bytes": size,
            }
        except _READ_ERRORS as exc:
            conn.close()
            raise AlertsUnavailable(f"alerts artifact is not valid: {exc}") from exc
        return conn, meta

    def _checked_open(self, now: float) -> tuple[sqlite3.Connection, dict]:
        """Open the file, record the status and apply the age limit."""
        try:
            conn, meta = self._open()
        except AlertsUnavailable as exc:
            self._status = {"available": False, "reason": str(exc)}
            raise
        age = max(0.0, now - meta["written_at"])
        too_old = bool(self.max_age) and age > self.max_age
        self._status = {"available": not too_old, **meta}
        if too_old:
            self._status["reason"] = "alerts artifact is too old"
            conn.close()
            raise AlertsUnavailable("alerts artifact is too old")
        return conn, meta

    def status(self, now: float | None = None) -> dict:
        """Read the file header and return the current status.  Never raises."""
        now = time.time() if now is None else now
        try:
            conn, _ = self._checked_open(now)
            conn.close()
        except AlertsUnavailable:
            pass
        status = dict(self._status)
        if "written_at" in status:
            status["age_seconds"] = round(max(0.0, now - status["written_at"]), 1)
        return status

    # -- queries -----------------------------------------------------------

    def query(
        self,
        *,
        lat: float | None = None,
        lon: float | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        simplify: float = 1000.0,
        now: float | None = None,
    ) -> AlertsResponse:
        """Return the ``/v2/alerts`` answer.  Raises :class:`AlertsUnavailable`.

        ``lat`` + ``lon`` select the alerts that contain the point, ``bbox``
        (west, south, east, north) the alerts that intersect the box, and no
        filter every alert.  A point takes precedence over a box, as in the
        render-worker route.
        """
        now = time.time() if now is None else now
        now_utc = int(now)
        conn, _ = self._checked_open(now)
        try:
            with closing(conn):
                if lat is not None and lon is not None:
                    area = Point(lon, lat)
                elif bbox is not None:
                    area = box(*bbox)
                else:
                    return self._world(conn, simplify, now_utc)
                return self._area(conn, area, simplify, now_utc)
        except _READ_ERRORS as exc:
            self._status = {"available": False, "reason": f"read failed: {exc}"}
            raise AlertsUnavailable("alerts artifact cannot be read") from exc

    def _area(self, conn, area, simplify: float, now_utc: int) -> AlertsResponse:
        """Point or box query: read only the alerts whose box meets the area."""
        west, south, east, north = area.bounds
        rows = conn.execute(
            "SELECT props, geometry FROM entries"
            " WHERE minx <= ? AND maxx >= ? AND miny <= ? AND maxy >= ?"
            " ORDER BY seq",
            (east, west, north, south),
        )
        by_uri: dict[str, list[AlertEntry]] = {}
        for props, geometry in rows:
            entry = AlertEntry(*json.loads(props))
            if not _alert_not_expired(entry, now_utc):
                continue
            entry.polygon = _decode_polygon(geometry)
            if entry.polygon is None or not entry.polygon.intersects(area):
                continue
            by_uri.setdefault(entry.url, []).append(entry)
        return AlertsResponse(
            type="FeatureCollection",
            features=[group_feature(group, simplify) for group in by_uri.values()],
        )

    def _world(self, conn, simplify: float, now_utc: int) -> AlertsResponse:
        """Every active alert.  Holds the polygons of one alert at a time."""
        by_uri: dict[str, list[tuple[int, AlertEntry]]] = {}
        for seq, props in conn.execute("SELECT seq, props FROM entries ORDER BY seq"):
            entry = AlertEntry(*json.loads(props))
            if _alert_not_expired(entry, now_utc):
                by_uri.setdefault(entry.url, []).append((seq, entry))
        features: list[GeoJSONFeature] = []
        for members in by_uri.values():
            group = []
            for seq, entry in members:
                row = conn.execute(
                    "SELECT geometry FROM entries WHERE seq = ?", (seq,)
                ).fetchone()
                if row is None:
                    raise ValueError("alerts artifact lost a row")
                entry.polygon = _decode_polygon(row[0])
                group.append(entry)
            features.append(group_feature(group, simplify))
            # Release the full-resolution polygons before the next alert.
            for entry in group:
                entry.polygon = None
        return AlertsResponse(type="FeatureCollection", features=features)
