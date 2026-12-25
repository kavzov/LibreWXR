# Weather Alerts

LibreWXR ingests global weather alerts (WMO CAP) from the WMO alert hub
at [severeweather.wmo.int](https://severeweather.wmo.int/) and US alerts
directly from the NWS API, resolves national area codes to polygons
through pluggable geocode tables, and serves the result as GeoJSON at
`GET /v2/alerts` and through the MCP `get_active_alerts` tool.

## Table of Contents

- [How it works](#how-it-works)
- [Geocode tables](#geocode-tables)
- [CAP entry semantics](#cap-entry-semantics)
- [Configuration](#configuration)
- [Alerts reader](#alerts-reader)
- [REST endpoint](#rest-endpoint)
- [MCP tool](#mcp-tool)
- [Health monitoring](#health-monitoring)
- [Coverage and attribution](#coverage-and-attribution)
- [See also](#see-also)

## How it works

The ingest is pipeline-owned (`data/alerts_fetcher.py`) and runs on its
own clock-aligned loop, every `LIBREWXR_ALERTS_FETCH_INTERVAL` seconds
(default 300, i.e. every 5 minutes). Each cycle:

1. Fetches the hub's agency registry, `json/sources.json` -- per-agency
   `sourceId`, `capAlertFeed` (the agency's own feed URL, sometimes a
   comma-separated list of several feeds) and `capAlertFeedStatus` -- and
   `v2/json/wmo_all.json`, the index of active alerts with their CAP
   `id`s, in parallel with the NWS `/alerts/active` call for the US
   slice.
2. Selects agencies whose `capAlertFeedStatus` is `operating`, that are
   not in `_EXCLUDED_SOURCE_IDS`, and that either match an agency path
   segment in `wmo_all.json` exactly, or match it on the
   `(authorityCountry, authorityAbbrev)` family. The family fallback
   recovers language-suffix drift between the registry and the hub (the
   registry says `de-dwd-en` while the hub publishes `de-dwd-de`, and
   likewise for `ir-irimo`, `kz-kazhydromet`, `ly-nmc` and `th-tmd`).
3. Fetches each selected agency's declared `capAlertFeed` URL(s). The
   legacy per-agency proxy `v2/cap-alerts/{sid}/rss.xml` is only used as
   a fallback when an agency declares no feed -- those proxy URLs are
   dead for 48 of the 49 selected agencies, which is why the declared
   feeds are the primary path.
4. Parses the feeds as RSS 2.0 or Atom. Atom entries are read through
   their `application/cap+xml` link (many agencies, MeteoAlarm among
   them, serve Atom), the `cap:identifier` element is used as the id
   candidate, and the decoy geocode links MeteoAlarm ships are ignored.
5. Matches hub ids with the `urn:oid:` prefix stripped, first exactly
   and then by bidirectional substring -- feeds append query parameters
   to the hub id or embed it inside the CAP href, so either direction
   alone would miss real alerts. A feed whose id scheme matches nothing
   at all (INMET publishes URL guids) still gets its newest 100 items
   fetched; stale entries are filtered at serve time.
6. Downloads each candidate CAP document and turns it into one alert
   entry (see [CAP entry semantics](#cap-entry-semantics)).

The cycle ends by replacing the store and logging a summary line,
`Alerts updated: N total (N WMO + N NWS) from K/J WMO feed URLs`, so the
operator-visible health of the ingest is one grep away. Feeds that fail
are counted rather than silently dropped; a cycle in which every
attempted feed URL failed logs
`WMO CAP feeds failing: N of M feed URLs unreachable (last failures: ...)`
and marks the store degraded (see [Health monitoring](#health-monitoring)).

Two sources are deliberately excluded from the WMO feed path:

- **US NWS** -- handled directly by the NWS API path, so the hub's US
  agency entries never double-ingest.
- **`cn-cma-xx` (China)** -- publishes `CPEAS` 12-digit admin codes and
  no usable polygons, and no resolver covers CPEAS yet. It is the
  largest single hub source (roughly 21% of active items), so it is
  excluded rather than downloaded and discarded; the rationale is
  documented inline at the exclusion in `_EXCLUDED_SOURCE_IDS`. It stays
  parked: a resolver would now be a trivial registry data drop, but no
  openly licensed geometry source exists (township polygons are not
  public, and the county-level DataV/AMAP source prohibits caching and
  redistribution).

A sources.json or wmo_all.json outage does not freeze the US slice: the
last-known non-NWS alerts are kept and refreshed NWS alerts are merged
in, with the store flagged degraded.

## Geocode tables

Many CAP areas carry no `<polygon>` at all -- they reference a national
or regional area code instead. The tables that turn those codes into
polygons live in `src/librewxr/data/alert_geocodes.py` and are a
registry of `GeocodeProvider`s: each provider claims one or more CAP
`valueName` strings and loads a `{code: Polygon}` table. Resolution is
routed by `valueName` in registration order, and the first claiming
provider that actually holds the code wins -- a claiming provider that
misses does not stop the search.

| Provider | Claimed `valueName`s | Source | Size | Notes |
|---|---|---|---|---|
| `meteoalarm` | `EMMA_ID`, `NUTS2`, `NUTS3` | MeteoAlarm region tables (GeoJSON + alias CSV), as published by the Pirate Weather project | ~33 MB | Europe. The NUTS2/NUTS3 aliases resolve the NUTS codes some agencies publish (Belgium's `BE23`, for example) |
| `dwd_warncell` | `WARNCELLID` | DWD GeoServer WFS GeoJSON (EPSG:4326) | ~12 MB | Germany. Four layers -- Gemeinden, Kreise, Kueste, Binnenseen -- 11,647 cells; ids are zero-padded to the 9-digit form CAP publishes |
| `bom_amoc` | `AMOC-AREACODE` | BoM AAC shapefile zips over anonymous FTP | ~22 MB | Australia. Products IDM00001 (PW), IDM00003 (MW), IDM00007 (FW), IDM00014 (ME) and IDM00017 (RC); 958 areas; GDA94 geometry is treated as WGS84 |

Operational notes:

- The tables download on first startup (~67 MB in total), cache under
  `<LIBREWXR_ALERTS_CACHE_DIR or LIBREWXR_CACHE_DIR>/alerts/`, and load
  once per process lifetime. Only the pipeline process loads them --
  render workers read the resulting alerts from `state.json` and never
  touch a table.
- They do not refresh on their own; upstream changes arrive with a cache
  clear. A corrupt cached table file is self-healing: the bad file is
  deleted and re-downloaded on the next cycle.
- BoM publishes its AAC geometry on anonymous FTP only (the HTTPS paths
  answer 403), so that loader downloads over FTP with bounded timeouts
  and needs the `pyshp` dependency to read the shapefile zips.
- Invalid table polygons are repaired with `buffer(0)`; a repair that
  still fails drops the polygon.
- A code that no provider resolves drops its area -- visible at `DEBUG`
  as a `Dropped CAP alert` line, so the gap is discoverable without
  inflating the store with geometry-less alerts.

> **Table credits.** MeteoAlarm warning data, CC BY 4.0-equivalent (via
> the region tables published by the Pirate Weather project). DWD
> Warngebiete © Deutscher Wetterdienst, CC BY 4.0; underlying
> administrative geometry © GeoBasis-DE / BKG 2021 (Daten modifiziert),
> used under GeoNutzV. BoM AAC areas © Commonwealth of Australia,
> Bureau of Meteorology, CC BY 4.0.

## CAP entry semantics

Each CAP document yields one alert entry per `<info>` block. Only the
first language encountered is kept -- infos in any other language are
skipped -- and `urgency=past` infos are dropped. Within an `<info>`:

- Every area contributes geometry: `<polygon>` areas directly, geocode
  areas through the tables above. Geocode resolution runs even when the
  same info also has explicit polygons, so a mixed CAP keeps all of its
  coverage.
- The areas merge into ONE geometry: a single `Polygon` when only one
  area polygon survives, otherwise an assembled `MultiPolygon` of the
  exact parts (no union at ingest).
- A geocode-resolved polygon that lies fully inside an explicit polygon
  of the same info is pruned. This is what keeps DWD's
  aggregate-polygon-plus-warncells documents from carrying the same
  coverage twice.
- `areaDesc` becomes the info's unique area descriptions joined with
  `"; "` -- one string per entry, the same multi-area string shape WMO
  feeds already publish natively.

The practical effect is one entry per info rather than one per area: a
DWD warning that lists a hundred warn cells is a single stored alert
with a multi-part geometry, not a hundred.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `LIBREWXR_ALERTS_ENABLED` | `true` | Master switch for the alert ingest, `/v2/alerts` and the MCP `get_active_alerts` tool. |
| `LIBREWXR_ALERTS_FETCH_INTERVAL` | `300` | Clock-aligned ingest cadence, in seconds. |
| `LIBREWXR_ALERTS_CONCURRENCY` | `5` | Max concurrent HTTP connections for the feed and CAP fetches. |
| `LIBREWXR_ALERTS_SIMPLIFY_METERS` | `0` | Pipeline-only. Drops alert polygon vertices that move the boundary by less than this many metres before the alerts are stored and published. `0` keeps the source geometry. See [Polygon simplification at ingest](#polygon-simplification-at-ingest). |
| `LIBREWXR_ALERTS_ARTIFACT_ENABLED` | `false` | Pipeline-only. Writes the alerts to `<cache_dir>/alerts-artifact/alerts.sqlite` after every alert cycle. See [Alerts reader](#alerts-reader). |
| `LIBREWXR_ALERTS_IN_SNAPSHOT` | `true` | Pipeline-only. `false` keeps the alerts out of `state.json`. |
| `LIBREWXR_ALERTS_WORKER_ENABLED` | `true` | Render-worker-only. `false` makes the worker skip the alerts in the snapshot. |
| `LIBREWXR_ALERTS_READER_MAX_AGE` | `0` | Alerts-reader-only. Oldest artifact that the reader serves, in seconds. `0` = any age. |
| `LIBREWXR_ALERTS_CACHE_DIR` | *(empty)* | Cache directory for the geocode tables and the NWS zone cache. Empty = shared `LIBREWXR_CACHE_DIR` (or the shared temporary-cache fallback). |

The BoM table additionally needs `pyshp>=2.3`, which ships with the
project's dependencies and is imported lazily by that one loader.

### Polygon simplification at ingest

Alert zones carry far more vertices than any consumer needs. NWS marine and
coastal zones are the heaviest: one advisory can hold tens of thousands of
points. The whole alert set goes into the state snapshot, and every render
worker rebuilds every polygon each time the snapshot changes. The memory and
CPU of that rebuild grow with the vertex count.

`LIBREWXR_ALERTS_SIMPLIFY_METERS` makes the pipeline simplify each freshly
fetched polygon once, before it reaches the store. Render workers need no
setting: they load what the pipeline published.

- The simplification preserves topology. No part and no hole is dropped.
- The boundary moves by at most the configured distance. Rings that are
  themselves about that small (islets) can move up to about twice as far.
- A polygon keeps every vertex when its area would change by more than 1 %,
  when the result is not a valid polygon, or when nothing would be saved.
- `/v2/alerts` still applies its own `simplify` parameter on top.

On a production snapshot of 2,284 alerts, `100` kept 30 % of 3.44 million
vertices and cut the snapshot from 92 MB to 27 MB of JSON. One pass took
about 5 seconds in a worker thread of the pipeline.

See [docs/configuration-reference.md](configuration-reference.md) for
the full per-variable descriptions.

## Alerts reader

By default every render worker loads all alerts from the state snapshot and
answers `/v2/alerts` itself. Each worker parses megabytes of polygon JSON on
every alert cycle and keeps one copy of every polygon. With many workers this
is the largest avoidable memory cost of the alerts.

The alerts reader moves `/v2/alerts` into one small process:

```
pipeline ──► <cache_dir>/alerts-artifact/alerts.sqlite ──► alerts reader ──► /v2/alerts
        └──► state.json (alerts optional) ──► render workers (tiles; alerts optional)
```

### The alerts artifact

`LIBREWXR_ALERTS_ARTIFACT_ENABLED=true` makes the pipeline write the alerts
to one SQLite file after every alert cycle. The file holds the same data as
the `alerts_store` section of `state.json`: the alert text as JSON and the
polygon as compressed WKB, without loss. A bounding-box index lets a point
query read only the alerts near the point.

- The pipeline writes a temporary file, checks it, and renames it over the
  old file. A reader sees the old file or the new file, never a part of one.
- A failed write keeps the old file. The pipeline logs the error and tries
  again in the next alert cycle.
- A restarted pipeline does not touch the file until its first alert ingest
  is complete. The reader serves the old file during that time.
- The file is not the alert cache of the pipeline. You can delete it: the
  next alert cycle writes it again.

### The reader process

```
python -m librewxr.alerts_reader
```

The reader uses the same image, `LIBREWXR_HOST`, `LIBREWXR_PORT` and
`LIBREWXR_CACHE_DIR` as a render worker. It needs read access to the cache
directory only. It fetches nothing, imports no render code and holds no
alert between requests: each request opens the file, reads the rows it needs
and closes the file.

`GET /v2/alerts` on the reader has the same parameters, defaults, status
codes and JSON as on a render worker (see [REST endpoint](#rest-endpoint)).
This includes the query without parameters (all alerts worldwide) and the
`bbox` query, so clients that still send them get the usual answer. The
reader removes expired alerts at request time, as the worker does. Neither
the worker nor the reader sets cache headers.

The reader answers `503 Service Unavailable` with
`{"detail": "Alerts not available"}` when the file is missing, cannot be
read, has an unknown schema, or is older than
`LIBREWXR_ALERTS_READER_MAX_AGE`. This is the answer of a render worker with
alerts disabled. With the default `0` the reader serves a file of any age:
old alerts expire one by one, and an answer from an old file is better than
no answer for most clients.

`GET /health` on the reader returns HTTP 200 when `/v2/alerts` can answer
and HTTP 503 when it cannot:

```json
{
  "status": "ok",
  "role": "alerts-reader",
  "version": "0.3.1",
  "uptime_seconds": 86400,
  "alerts": {
    "enabled": true,
    "count": 2432,
    "last_updated": 1785130265,
    "ingest_ok": true,
    "available": true,
    "stale": false,
    "age_seconds": 41.5,
    "written_at": 1785130266,
    "vertices": 1113023,
    "file_bytes": 15425536,
    "max_age_seconds": 0
  }
}
```

`status` is `ok`, `degraded` (the file is older than three alert cycles, but
the reader still serves it) or `unavailable`. The first four keys of
`alerts` have the same meaning as in the worker `/health`. A `reason` key
explains an unavailable file.

### Render workers without alerts

`LIBREWXR_ALERTS_WORKER_ENABLED=false` makes a render worker ignore the
alerts. The worker removes the `alerts_store` section from the snapshot text
before it parses the JSON, so it does not parse or hold a polygon. In such a
worker:

- `/v2/alerts` returns `503`. Send `/v2/alerts` to the reader in the reverse
  proxy.
- The `alerts` section of `/health` is `{"enabled": false}`. The other
  sections do not change.
- The MCP `get_active_alerts` tool at `/mcp` returns an empty collection.

`LIBREWXR_ALERTS_ENABLED=false` on a render worker has the same effect. The
separate setting exists because the pipeline and the workers frequently
share one environment file, and `LIBREWXR_ALERTS_ENABLED=false` stops the
ingest in the pipeline.

### Alerts out of the snapshot

`LIBREWXR_ALERTS_IN_SNAPSHOT=false` makes the pipeline write `state.json`
without the alerts. The snapshot becomes much smaller, and the pipeline
compresses and writes less on every cycle. Then only the artifact carries
the alerts:

- Render workers that still load alerts keep the last set they loaded and do
  not update it. Disable the alerts in the workers first.
- The MCP `get_active_alerts` tool has no alerts on the two transports
  (`/mcp` and stdio). The alerts reader has no MCP endpoint.
- If the artifact is also disabled, the alerts are published nowhere. The
  pipeline logs a warning at startup.

### Cost

Measured on 2,300 to 2,430 alerts with `LIBREWXR_ALERTS_SIMPLIFY_METERS=100`
(about 1.1 million vertices):

- The artifact is 15 MB. The pipeline writes it in about 0.3 seconds.
- A render worker with alerts held 506 MiB of anonymous memory after seven
  alert cycles. A worker with `LIBREWXR_ALERTS_WORKER_ENABLED=false` held
  163 MiB.
- The reader holds 47 to 67 MiB while it gets point queries only. A query
  for a point in an alert has a median of 3 ms and a 95th percentile of 70
  to 80 ms. A query for a point with no alert takes 1 to 2 ms.
- The query for all alerts costs about 3.7 seconds of CPU, as on a render
  worker. The reader then holds 150 to 230 MiB, with a peak of 294 MiB.

### Compose service and reverse proxy

The reader is one more service on the image of the pipeline.
`docker-compose.pool.yml` has this service, and
`deploy/renderer-pool.nginx.conf` has the route below. The short form of the
service:

```yaml
services:
  alerts-reader:
    build: .
    command: ["python", "-m", "librewxr.alerts_reader"]
    env_file:
      - .env
    environment:
      LIBREWXR_CACHE_DIR: /data/cache
    volumes:
      - librewxr-cache:/data/cache:ro
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/health', timeout=3)"]
      interval: 30s
      timeout: 5s
      retries: 3
```

`deploy/renderer-pool.nginx.conf` sends `/v2/alerts` to the reader. With
the fallback below, a request goes to the renderers when the reader is down
or has no artifact. While the render workers still load the alerts, the
fallback gives a full answer. After that, it gives the `503` of the workers.

```nginx
upstream alerts_reader {
  zone alerts_reader 64k;
  server alerts-reader:8080 resolve max_fails=0;
  keepalive 8;
}

server {
  location = /v2/alerts {
    proxy_pass http://alerts_reader;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_set_header Host $host;
    proxy_connect_timeout 2s;
    proxy_read_timeout 45s;
    proxy_intercept_errors on;
    error_page 502 503 504 = @alerts_from_renderers;
  }

  location @alerts_from_renderers {
    proxy_pass http://renderers;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_set_header Host $host;
  }
}
```

### Order of the change

Each step is safe alone, and you can stop after each step.

1. Pipeline: set `LIBREWXR_ALERTS_ARTIFACT_ENABLED=true`. Wait for one alert
   cycle and make sure that the file exists.
2. Start the reader and compare its answers with a render worker. Send
   `/v2/alerts` to the reader in the reverse proxy.
3. Render workers: set `LIBREWXR_ALERTS_WORKER_ENABLED=false` and restart
   them.
4. Optional. Pipeline: set `LIBREWXR_ALERTS_IN_SNAPSHOT=false`.

To go back, do the steps in the opposite order.

## REST endpoint

```
GET /v2/alerts
GET /v2/alerts?lat={lat}&lon={lon}
GET /v2/alerts?bbox=west,south,east,north
```

Returns a GeoJSON `FeatureCollection` of `Polygon` or `MultiPolygon`
features (merged alerts carry a `MultiPolygon`; the coordinate nesting
differs accordingly). Each feature's properties are `title`, `severity`,
`time`, `expires`, `description`, `regions` and `uri`.

| Query parameter | Description |
|---|---|
| *(none)* | Every active alert worldwide |
| `lat` + `lon` | Alerts whose geometry contains the point (both required together) |
| `bbox` | `west,south,east,north` rectangle; returns alerts whose geometry intersects it |
| `simplify` | Geometry simplification tolerance in metres (default 1000, `0` disables) |

Filtering runs against the full-resolution geometry, features are grouped
per alert `uri` and unioned before encoding, and `regions` is a list
carrying the entry's `areaDesc` string -- for merged alerts that is the
semicolon-joined list of area descriptions. Expiry is evaluated at
request time: features are filtered to `expires` in the future, and
alerts with no expiry always pass. Returns `503 Service Unavailable`
when alerts are disabled (`LIBREWXR_ALERTS_ENABLED=false`, or
`LIBREWXR_ALERTS_WORKER_ENABLED=false` on a render worker).

The [alerts reader](#alerts-reader) serves the same endpoint from a
separate process.

## MCP tool

The same alerts are available to AI agents through the MCP
`get_active_alerts` tool on both transports (HTTP at `/mcp` and the
stdio `python -m librewxr.mcp`):

```
get_active_alerts(lat, lon, radius_km=25, severity=None)
```

It filters by radius around a point with an optional CAP severity, and
returns an empty `FeatureCollection` (never raises) when alerts are
disabled or nothing matches.

The tool reads the alerts of the process it runs in. It returns an empty
collection at `/mcp` of a render worker with
`LIBREWXR_ALERTS_WORKER_ENABLED=false`, and on the two transports when the
pipeline runs with `LIBREWXR_ALERTS_IN_SNAPSHOT=false`. The stdio server
ignores `LIBREWXR_ALERTS_WORKER_ENABLED`: it loads the alerts when the
snapshot has them.

See [docs/mcp-server.md](mcp-server.md) for the full tool reference and
transport setup.

## Health monitoring

The `/health` endpoint carries an additive `alerts` section:

```json
{
  "alerts": {
    "enabled": true,
    "count": 1999,
    "last_updated": 1785130265,
    "ingest_ok": true
  }
}
```

`enabled` reports the master switch, `count` is how many alert entries
the store currently holds, `last_updated` is the epoch second of the last
successful store replace, and `ingest_ok` mirrors the store's
`fetch_success` flag. `ingest_ok` degrades to `false` only when every
attempted WMO feed URL failed in the last cycle -- an agency that simply
has no active alerts is healthy and leaves the flag alone. When alerts
are disabled the section degrades to `{"enabled": false}`. This is also
the section of a render worker with `LIBREWXR_ALERTS_WORKER_ENABLED=false`;
monitor the alert ingest through `/health` of the
[alerts reader](#alerts-reader) then.

## Coverage and attribution

Coverage follows the contributing agencies: WMO-hub agencies worldwide,
with Europe resolving through MeteoAlarm's EMMA_ID/NUTS2/NUTS3 regions,
Germany through DWD's warn cells, and Australia through BoM's AMOC/AAC
areas. Areas whose code no table resolves are dropped, so a region can
simply have no polygon coverage rather than a guessed one. US alerts
come directly from the NWS API, with zone-based alerts (e.g. Tornado
Watches) resolved to zone polygons at ingest and the zone geometry
disk-cached for 30 days.

Credits:

> MeteoAlarm warning data, CC BY 4.0-equivalent (region tables published
> by the Pirate Weather project).

> DWD Warngebiete © Deutscher Wetterdienst, CC BY 4.0. Underlying
> administrative geometry © GeoBasis-DE / BKG 2021 (Daten modifiziert),
> used under GeoNutzV.

> BoM AMOC/AAC areas © Commonwealth of Australia, Bureau of Meteorology,
> CC BY 4.0.

## See also

- [docs/web-integration-guide.md](web-integration-guide.md) -- drawing
  the `/v2/alerts` response on a Leaflet or MapLibre map.
- [docs/mcp-server.md](mcp-server.md) -- the `get_active_alerts` tool and
  both MCP transports.
- [docs/configuration-reference.md](configuration-reference.md) -- full
  descriptions of every `LIBREWXR_ALERTS_*` variable.
