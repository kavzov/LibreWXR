# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Alerts reader: a small HTTP process that answers ``/v2/alerts``.

It reads the alerts artifact that the pipeline writes
(``LIBREWXR_ALERTS_ARTIFACT_ENABLED``) and gives the same answers as the
render-worker route, so a reverse proxy can send ``/v2/alerts`` here and the
render workers can stop loading alert polygons
(``LIBREWXR_ALERTS_WORKER_ENABLED=false``).

Run with::

    python -m librewxr.alerts_reader

The process needs read access to ``LIBREWXR_CACHE_DIR`` only.  It imports no
render code, fetches nothing and holds no alert in memory between requests.
It listens on ``LIBREWXR_HOST`` / ``LIBREWXR_PORT`` like the render worker.
"""
from __future__ import annotations

import asyncio
import functools
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.gzip import GZipMiddleware

from librewxr.api.models import AlertsResponse
from librewxr.config import resolve_cache_dir, settings
from librewxr.data.alerts_artifact import (
    AlertsArtifactReader,
    AlertsUnavailable,
    parse_bbox,
)

logger = logging.getLogger(__name__)

# Two threads: a slow world query does not hold back a point query.
_QUERY_THREADS = 2
# /health reports the artifact as stale after this many missed alert cycles.
_STALE_CYCLES = 3

reader: AlertsArtifactReader | None = None
start_time = time.time()
_executor = ThreadPoolExecutor(
    max_workers=_QUERY_THREADS, thread_name_prefix="alerts-reader",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Bind the reader to the artifact below the shared cache directory."""
    global reader
    if reader is None:
        reader = AlertsArtifactReader(
            resolve_cache_dir(settings), max_age=settings.alerts_reader_max_age,
        )
    logger.info(
        "Alerts reader ready (artifact=%s, max_age=%ds)",
        reader.path, settings.alerts_reader_max_age,
    )
    yield


app = FastAPI(
    title="LibreWXR alerts reader",
    version="0.3.1",
    description=(
        "Weather alerts for the LibreWXR API. Corresponding source for "
        f"this modified version: {settings.source_url}"
    ),
    license_info={
        "name": "AGPL-3.0-or-later",
        "url": "https://www.gnu.org/licenses/agpl-3.0.html",
    },
    lifespan=lifespan,
)
# The same order as the render worker: gzip inside, CORS outermost.  Large
# JSON (the world query) is compressed when the client accepts gzip.
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=6)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET"],
    allow_headers=["*"],
)

async def _in_thread(func, /, **kwargs):
    """Run blocking file and geometry work off the event loop."""
    return await asyncio.get_running_loop().run_in_executor(
        _executor, functools.partial(func, **kwargs),
    )


@app.get("/", include_in_schema=False)
async def project_metadata():
    """Offer the corresponding source at the API's conventional root."""
    return {
        "name": "LibreWXR",
        "role": "alerts-reader",
        "version": "0.3.1",
        "license": "AGPL-3.0-or-later",
        "source": settings.source_url,
        "upstream": "https://github.com/JoshuaKimsey/LibreWXR",
    }


@app.get("/v2/alerts", response_model=AlertsResponse)
async def get_alerts(
    lat: float | None = Query(None, ge=-90, le=90, description="Latitude for point lookup"),
    lon: float | None = Query(None, ge=-180, le=180, description="Longitude for point lookup"),
    bbox: str | None = Query(None, description="Bounding box: west,south,east,north"),
    simplify: float = Query(1000.0, ge=0, description="Polygon simplification tolerance in meters (0=off)"),
):
    """Weather alerts as GeoJSON FeatureCollection.

    The same parameters and answers as ``/v2/alerts`` of a render worker:

    - No params: all active alerts worldwide.
    - lat+lon: alerts containing that point.
    - bbox: alerts intersecting the bounding box (polygon-only).
    """
    box = None
    if (lat is None or lon is None) and bbox is not None:
        try:
            box = parse_bbox(bbox)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    if reader is None:
        raise HTTPException(status_code=503, detail="Alerts not available")
    try:
        return await _in_thread(
            reader.query, lat=lat, lon=lon, bbox=box, simplify=simplify,
        )
    except AlertsUnavailable:
        raise HTTPException(status_code=503, detail="Alerts not available")


@app.get("/health")
async def health():
    """Report whether the artifact can be served, and how old it is.

    HTTP 200 when ``/v2/alerts`` can answer, HTTP 503 when it cannot.  The
    ``alerts`` section carries the four keys of the render-worker ``/health``
    (``enabled``, ``count``, ``last_updated``, ``ingest_ok``) plus the state
    of the file.
    """
    now = time.time()
    status = (
        await _in_thread(reader.status, now=now)
        if reader is not None
        else {"available": False, "reason": "reader not started"}
    )
    available = bool(status.get("available"))
    age = status.get("age_seconds")
    stale = age is not None and age > _STALE_CYCLES * settings.alerts_fetch_interval
    alerts = {
        "enabled": True,
        "count": status.get("count", 0),
        "last_updated": int(status.get("last_updated", 0)),
        "ingest_ok": bool(status.get("fetch_success", False)) and available,
        "available": available,
        "stale": stale,
        "age_seconds": age,
        "written_at": int(status["written_at"]) if "written_at" in status else None,
        "vertices": status.get("vertices"),
        "file_bytes": status.get("file_bytes"),
        "max_age_seconds": settings.alerts_reader_max_age,
    }
    if "reason" in status:
        alerts["reason"] = status["reason"]
    body = {
        "status": "ok" if available and not stale else (
            "degraded" if available else "unavailable"
        ),
        "role": "alerts-reader",
        "version": "0.3.1",
        "uptime_seconds": int(now - start_time),
        "alerts": alerts,
    }
    return JSONResponse(body, status_code=200 if available else 503)


def main() -> None:
    import uvicorn

    from librewxr.logging_setup import setup_logging

    setup_logging()
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level="info",
        access_log=False,
        log_config=None,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )


if __name__ == "__main__":
    main()
