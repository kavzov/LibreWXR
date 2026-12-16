<p align="center">
  <img src="LibreWXR-Logo.png" alt="LibreWXR" width="200">
</p>

# LibreWXR

> [!IMPORTANT]
> This repository is a modified fork of
> [JoshuaKimsey/LibreWXR](https://github.com/JoshuaKimsey/LibreWXR).
> Fork-specific development began on 2026-08-06 and includes global weather
> fields, motion-aware radar animation, multi-worker deployment hardening,
> shared caches, and native Rust rendering kernels. The corresponding source
> for the version maintained and deployed by this fork is
> [kavzov/LibreWXR](https://github.com/kavzov/LibreWXR). See
> [NOTICE.md](NOTICE.md) for authorship and licensing details.

A self-hostable, drop-in replacement for the [Rain Viewer](https://www.rainviewer.com/) API. LibreWXR serves weather radar tiles using freely available radar composite data from multiple sources, with full compatibility for any client built against the Rain Viewer v2 API.

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-blue" alt="License: AGPL-3.0-or-later"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://github.com/JoshuaKimsey/LibreWXR/actions/workflows/test.yml"><img src="https://github.com/JoshuaKimsey/LibreWXR/actions/workflows/test.yml/badge.svg" alt="Tests status"></a>
  <a href="https://ko-fi.com/librewxr"><img src="https://img.shields.io/badge/Ko--fi-LibreWXR-FF5E5B" alt="Support on Ko-fi"></a>
</p>

<p align="center">
  <img src="docs/readme-hero.png" alt="LibreWXR rendering radar and satellite layers on a map" width="800">
</p>

<p align="center">
  <img src="docs/readme-demo.gif" alt="Animated radar loop rendered by LibreWXR" width="720">
</p>

## Why?

Rain Viewer recently (as of January 1st, 2026) restricted their free API tier. LibreWXR restores the full pre-restriction functionality as a free, self-hosted service:

| | Rain Viewer free tier | LibreWXR (self-hosted) |
|---|---|---|
| Max zoom level | 7 | 12 (configurable) |
| Color schemes | Universal Blue only | 15 schemes + raw grayscale |
| Satellite layer | None | Global (GOES / Meteosat / Himawari composite) |
| Forecast layer | None | 60-minute nowcast (radar extrapolation + NWP blend) |
| Image formats | PNG | PNG + WebP (configurable quality) |
| Permitted use | Personal / educational only | Your server, your terms (AGPL-3.0-or-later) |
| Uptime & rate limits | Best-effort, none guaranteed | Set by your own infrastructure |

<sub>Rain Viewer free-tier details as published at rainviewer.com/api, current as of October 2026.</sub>

Switching an existing client over? The [Rain Viewer → LibreWXR migration guide](docs/rainviewer-migration-guide.md) covers the two-line change most apps need.

Beyond compatibility, the goal is a far more customizable API backend for self-hosters — configurable regions, radar styles, denoising levels, and more — with no limits on what the API can ingest and output beyond what the implementation allows.

## Features

- **Rain Viewer v2 API compatible** — drop-in replacement, no client changes needed
- **All 17 color schemes** — Black & White, Rainviewer Original, Universal Blue, Titan, The Weather Channel (TWC), Meteored, NEXRAD Level III, Rainbow @ Selex SI, Dark Sky, Datameteo Valerio, Viper HD, MRMS CREF, 33/40 Max Storm, MetService NZ (Dark), Windy, Steps Grey (Light), Steps Grey (Dark), plus raw grayscale
- **Tile sizes** — 256px and 512px
- **Image formats** — PNG and WebP (with configurable lossy/lossless quality)
- **Smoothing** — zoom-adaptive Gaussian blur with seamless tile boundaries
- **Multi-region coverage** — US (CONUS, Alaska, Hawaii, Puerto Rico, Guam) via NOAA MRMS quality-controlled mosaics with IEM fallback, Europe (OPERA pan-European composite, 184 radars across 27 countries) with the DPC Italian national composite (24 radars) filling Italy where OPERA's neighbour-radar fringe falls short, Canada (MSC GeoMet with MRMS blending), Central America (MARN/SNET El Salvador, 120 km), Taiwan (CWA QPESUMS 7-radar composite, 1.4 km observed dBZ), Japan (JMA HRPN gauge-corrected QPE from 20 C-band radars + AMeDAS), SE Asia (MET Malaysia 12-radar composite covering Peninsular Malaysia, Borneo, Brunei, Singapore, and N. Sumatra; PAGASA PANAHON 9-radar composite covering the Philippines), plus a global always-on observed bottom tier — NOAA RRQPE (Enterprise Rain Rate GLB-5, satellite-derived observed precipitation across the 60S-70N band) that fills past/current frames wherever no finer radar region claims the pixel
- **Regional NWP chain** — high-resolution rapid-refresh NWP models layered specificity-first: NOAA HRRR (CONUS + Alaska), ECCC HRDPS (Canada + N. CONUS), DMI HARMONIE-AROME DINI (most of populated Europe), DWD ICON-EU (the European remainder), JMA MSM (Japan + Korean Peninsula + Taiwan + Yellow Sea), SMN WRF-DET (Argentina + S. American Cone), and the full Météo-France AROME Outre-Mer family (Antilles, Guyane, Indien, Nouvelle-Calédonie, Polynésie), all on top of ECMWF IFS for global coverage. Soft-feathering at each domain edge prevents visible seams
- **Modular toggles** — every radar source, regional NWP, satellite channel, and the alerts feed has its own enable flag; master switches (`LIBREWXR_RADAR_ENABLED`, `LIBREWXR_REGIONAL_NWP_ENABLED`, `LIBREWXR_SATELLITE_ENABLED`) collapse whole layers in one line for satellite-only or nowcast-only deployments
- **Global observed precipitation animation** — within the 60S-70N band, the global precipitation animation comes from NOAA RRQPE (Enterprise Rain Rate GLB-5), an always-on observed satellite-derived radar region. ECMWF IFS 9 km model data powers the nowcast blend and fills the layer only poleward of the RRQPE band, in the 2-degree fringe excluded by RRQPE's coverage polygon, and when RRQPE declines (missed scans / stale store). Multi-timestep animation auto-scales to match radar history length
- **Optical flow interpolation** — hourly ECMWF IFS frames are interpolated to the radar frame cadence (10 or 5 minutes) using dense motion vectors, blended as rain rate, so IFS/model coverage animates smoothly like real radar data instead of jumping hour-to-hour (configurable, enabled by default); within the 60S-70N band the observed global precipitation animation comes from RRQPE's native 10-min scans, not interpolation
- **Precipitation nowcasting (experimental)** — 60-minute short-range forecast by extrapolating recent radar forward using optical flow, with configurable blend mode: smooth radar-to-model blending (default), pure radar extrapolation (closest to Rain Viewer), or pure NWP forecast. The model side is taken from the active NWP chain — HRRR over CONUS, ICON-EU/DINI over Europe, WRF-SMN over the S. American Cone, JMA MSM over Japan + adjacent East Asia, IFS elsewhere. Beyond 60 minutes, always uses pure model. Quality varies by weather pattern — works best for steady, organized precipitation; less reliable for fast-developing convection
- **Precipitation motion arrows** — optional Dark Sky-style arrows showing storm movement direction and speed, derived from optical flow. Available for both radar and ECMWF data globally. Supports light and dark styles for different map themes via `?arrows=light` or `?arrows=dark` query parameter
- **Real satellite imagery (GMGSI composite)** — NOAA's hourly global mosaic (GOES-East + GOES-West + Meteosat-9 + Meteosat-10 + Himawari-9, composited by NESDIS) ingested as longwave IR + visible channels and rendered as a VIS-over-LW composite with a natural day/night terminator crossfade. Day side shows continents and clouds as they appear from space; night side shows cold-cloud IR on a transparent basemap. Up to 12 hours of hourly animation with persistent disk caching. Populates the Rain Viewer-compatible `satellite.infrared` endpoint
- **Weather alerts (WMO CAP + NWS)** — global weather alerts polled every 5 minutes from severeweather.wmo.int, with MeteoAlarm geocodes for European polygon resolution. US alerts come directly from the NWS API, with zone-based alerts (e.g. Tornado Watches) resolved to zone polygons at ingest. Surfaced through a Rain Viewer-extension alerts API (`/v2/alerts`). Configurable via `LIBREWXR_ALERTS_ENABLED`
- **Snow detection** — per-pixel snow/rain classification. Regional NWP sources classify natively from their own 2-metre temperature field (HRRR-CONUS, HRRR-Alaska, WRF-SMN, DMI DINI, ICON-EU, JMA MSM); ECMWF IFS snowfall ratio fills everywhere else
- **Noise filtering** — configurable dBZ noise floor and speckle removal
- **Pipeline + render-worker architecture** — a data pipeline process fetches all radar / NWP / satellite / alerts / lightning data while one or more render workers serve tiles from a shared memmap snapshot. Split across processes so every core can render in parallel instead of being GIL-bound at one. `COMPOSE_PROFILES=multi` is the shipped default; a legacy `single` profile maps to one render worker with the legacy-single defaults
- **Persistent disk cache** — radar / NWP / satellite / alerts data are cached to disk with atomic writes, surviving restarts and container recreation without re-downloading from upstream. Configurable via `LIBREWXR_CACHE_DIR` (a per-host tempdir fallback is used, with a warning, when unset)
- **Memory-efficient storage** — radar frames, NWP grids, satellite frames, and nowcast data are all backed by memory-mapped files, letting the OS page cache manage physical RAM instead of pinning data on the heap. Pages are reclaimed under memory pressure and re-faulted on access
- **Smart fetch optimization** — radar sources skip re-downloading frames already in memory (only ~1 of 12 frames is new each cycle), NWP models skip redundant S3 fetches when the model run hasn't changed, and parallel NWP fetches are concurrency-capped via `LIBREWXR_NWP_FETCH_CONCURRENCY` so peak transient RAM stays bounded
- **Health endpoint** — `/health` for monitoring uptime, per-component memory breakdown, frame count, NWP chain status, alerts status, MCP mount state, and cache state, plus a `cluster` aggregation of per-worker stats in multi-worker deployments
- **MCP server** for AI agents — query precipitation nowcast, active weather alerts, storm cells, and recent lightning strikes via Model Context Protocol. HTTP transport mounted at `/mcp` for n8n-style automation; stdio transport for local agents like Claude Desktop. See [MCP server](#mcp-server-librewxr-extension) below.
- **Storm-cell detection** — convective cells detected on radar frames each cycle via connected-component labeling at a configurable dBZ threshold. Overlay them on tiles with `?cells=light|dark` (parallel to `?arrows=`). See [Storm-Cell Detection](docs/storm-cells.md).
- **Lightning overlay** — NOAA GOES GLM flash points (GOES-East + GOES-West) drawn on radar tiles with `?lightning=dots`/`bolts`, each frame showing the strikes from its own 10-minute window; also queryable via `/v2/lightning` and the MCP `get_recent_lightning` tool. See [Lightning](docs/lightning.md).
- **Fully configurable** — all tunable parameters exposed via environment variables

## Current Limitations

- **Limited radar coverage outside US / Canada / Europe / Central America / Taiwan / Japan / SE Asia** — real radar composites cover the US (CONUS, Alaska, Hawaii, Puerto Rico, Guam), Canada, El Salvador and its neighbours, Europe (via OPERA pan-European composite + DPC for Italy), Taiwan (CWA QPESUMS), Japan (JMA HRPN), Malaysia + Borneo + Brunei + Singapore + N. Sumatra (MET Malaysia), and the Philippines (PAGASA PANAHON). Within the 60S-70N band, the precipitation layer outside these radar domains is satellite-derived OBSERVED data (NOAA RRQPE, Enterprise Rain Rate GLB-5) — an IR-based estimate at 0.04° rather than radar-grade detail. Only poleward of the RRQPE band, in the fringe excluded by RRQPE's coverage polygon, and when RRQPE declines does the regional NWP chain on top of ECMWF IFS fill in — that's a complete picture of global precipitation, but those regions are modelled output, not direct radar observation
- **Experimental nowcasting** — precipitation nowcast uses optical flow extrapolation blended with whichever regional model is active in the active NWP chain (or ECMWF IFS where none is), which works well for steady, organized precipitation but is less reliable for fast-developing convection, cell initiation/dissipation, or complex terrain effects
- **Satellite is hourly, not real-time** — GMGSI publishes one composite per hour with tens of minutes of latency from observation. Native per-satellite feeds (GOES, Himawari, Meteosat) refresh every 5–15 minutes, but at the cost of seam-blending and reprojection work that GMGSI handles upstream. GMGSI also caps at ±72.7° latitude — the deep polar regions are out of frame
- **Lightning coverage follows the GOES GLM observation footprint** — strikes come from the GOES-East + GOES-West geostationary disks, roughly the Americas, the Atlantic, and the eastern Pacific, to about ±57° latitude per satellite. Africa, Asia, and the Indian Ocean sit outside GLM's view, so no lightning overlay is available there

## Coverage

LibreWXR fuses native radar from regional networks across multiple
continents and layers a chain of high-resolution NWP models on top of
ECMWF IFS for global coverage.

**Radar composites:**

![Radar coverage map](docs/coverage-map-radar.png)

**Regional NWP models:**

![Regional NWP coverage map](docs/coverage-map-models.png)

Polygon shapes follow each grid's actual projected domain (LCC, polar
stereographic, LAEA, rotated lat/lon, or regular lat/lon) — not a
misleading lat/lon bounding box — so the curved edges visible on HRRR,
HRDPS, DMI DINI, OPERA, WRF-SMN, and JMA MSM are the real coverage
boundaries. See [`docs/coverage.md`](docs/coverage.md) for a labelled
breakdown of each polygon (resolution, projection, cycle cadence).
Regenerate both PNGs with
[`scripts/generate_coverage_map.py`](scripts/generate_coverage_map.py)
after adding or changing a radar source or NWP grid (the script header
documents the throwaway venv recipe).

### Radar regions

Fourteen radar composites — US (CONUS, Alaska, Hawaii, Puerto Rico, Guam), Canada, Central America, Europe (OPERA pan-European composite + DPC for Italy), Taiwan, Japan, Peninsular + East Malaysia, and the Philippines — plus the always-on global `RRQPE` observed band. Per-region codes, sources, resolutions, and station counts live in [`docs/coverage.md`](docs/coverage.md); what each region costs in frame memory is in [`docs/self-host-sizing.md`](docs/self-host-sizing.md).

Region groups: `CONUS`, `US`, `CANADA`, `CENTRAL_AMERICA`, `EUROPE`, `SOUTHEAST_ASIA`, `TAIWAN`, `JAPAN`, `ALL` — freely mixable with individual regions, e.g. `LIBREWXR_ENABLED_REGIONS=CONUS,EUROPE`.

### Regional NWP chain

LibreWXR layers regional NWP models on top of the global IFS layer using
a **specificity-first chain**: at each pixel, the chain dispatches to
the narrowest model whose domain covers it, falling through to wider
models elsewhere. Soft feathering at every domain edge prevents visible
seams where domains meet.

The full model-by-model table (coverage, resolution, projection, cycle cadence, and per-model toggles) is in [`docs/coverage.md`](docs/coverage.md); fine-tuning knobs (`LIBREWXR_*_PUBLISH_DELAY_MINUTES`, `LIBREWXR_*_DBZ_OFFSET`) and the default global-coverage recipe are in [`docs/configuration-reference.md`](docs/configuration-reference.md).

The active chain is logged at startup as `NWP chain: [...]` and surfaced under `/health` for verification.

## Quick Start

LibreWXR always runs as a data pipeline plus one or more render workers.
Docker Compose starts both services for you; the only thing to choose is
how many render workers to run. See [Deployment](#deployment) for the
full architecture.

### Docker

`docker-compose.yml` starts a `pipeline` service (fetches all data and
writes a shared snapshot) and a `renderer` service (serves tiles). Set
`COMPOSE_PROFILES=multi` in your `.env`:

```bash
git clone https://github.com/kavzov/LibreWXR.git
cd LibreWXR
cp .env.example .env
# Edit .env — set COMPOSE_PROFILES=multi and size LIBREWXR_WORKERS to your box
docker compose up -d
```

The app reads `COMPOSE_PROFILES` to pick sensible defaults for worker
counts, cache sizes, thread pools, and memory limits. The multi defaults
target an 80-core / 32 GB rack (16 render workers, 12 GB pipeline cap,
18 GB render cap). Tune `LIBREWXR_WORKERS` and the
`LIBREWXR_PIPELINE_MEMORY` / `LIBREWXR_RENDER_MEMORY` env vars in
`.env` for smaller hardware — for a laptop or small VPS,
`LIBREWXR_WORKERS=1` or `2` is plenty.

`COMPOSE_PROFILES=single` still works as a legacy compatibility alias: it
starts the same two services with 1 render worker and the legacy-single
cache defaults, and logs a startup warning. See
[Single-Mode Migration](docs/single-mode-migration.md).

For bursty cold-tile traffic, the optional pool overlay runs two renderer
containers behind a small `least_conn` router while retaining one shared
pipeline and cache volume. Its defaults total 9 CPU and 12 GiB across two
3-worker instances:

```bash
docker compose -f docker-compose.yml -f docker-compose.pool.yml up -d
```

Set `LIBREWXR_RENDER_POOL_ENABLED=true` when using `scripts/auto-update.sh`;
the helper then includes the pool overlay automatically. Host-specific
`docker-compose.override.yml` remains last in the merge order.

### Manual

Requires Python 3.11+.

```bash
git clone https://github.com/kavzov/LibreWXR.git
cd LibreWXR
python3 -m venv .venv
source .venv/bin/activate
pip install .
# Optional extras:
#   pip install -e ".[mcp]"   # MCP server (AI agents, n8n, Claude Desktop)
cp .env.example .env
# Edit .env to taste
python -m librewxr.main
```

The server starts at `http://localhost:8080` by default. Run with no
flags, `main.py` auto-spawns the data pipeline as a child process and
runs this process as a render worker (1 uvicorn worker unless
`LIBREWXR_WORKERS` is set). It begins serving tiles immediately; radar
data loads in the background after startup.

For dedicated multi-process operation — an existing pipeline plus
separate render workers — run the data pipeline as a sidecar and start
the render workers with `LIBREWXR_RENDER_ONLY=1`:

```bash
export LIBREWXR_CACHE_DIR=/path/to/shared/cache    # recommended, shared

# Terminal 1 — data pipeline
python -m librewxr.data_pipeline

# Terminal 2 — tile-server worker pool
LIBREWXR_RENDER_ONLY=1 python -m librewxr.main
```

Both processes need the same `LIBREWXR_CACHE_DIR` pointed at a shared
directory. When it is unset, the app falls back to a per-host tempdir
(`<tmp>/librewxr-cache`) with a one-time warning.

### Auto-updating a Docker deployment

`scripts/auto-update.sh` is an optional helper for self-hosters running LibreWXR from a git checkout with `docker compose`. When run, it:

1. Fetches `origin` and checks whether the tracked branch has new commits.
2. If so, fast-forwards the working tree and runs `docker compose up -d --build` to rebuild and redeploy.
3. Otherwise exits quietly — it's safe to schedule via cron or a systemd timer.

The script is a **no-op by default** on any host. To opt in on a production host:

```bash
touch /path/to/LibreWXR/.auto-update-enabled
```

(Or export `LIBREWXR_AUTO_UPDATE=1` in the environment.) This sentinel is in `.gitignore`, so cloning the repo on a development machine will *not* accidentally enable auto-updates.

A typical cron entry for hourly updates:

```cron
0 * * * * /path/to/LibreWXR/scripts/auto-update.sh >> /var/log/librewxr-update.log 2>&1
```

Use `scripts/auto-update.sh --dry-run` to see what the script would do without making any changes; dry-run is always allowed regardless of the sentinel.

## Usage

### As a Rain Viewer replacement

Point any Rain Viewer-compatible client at your LibreWXR instance. The only change needed is replacing the Rain Viewer host URL with your LibreWXR URL.

For example, in JavaScript:

```javascript
// Before (Rain Viewer)
const apiUrl = "https://tilecache.rainviewer.com";

// After (LibreWXR)
const apiUrl = "http://localhost:8080";
```

### API Endpoints

#### Metadata

```
GET /public/weather-maps.json
```

Returns available radar timestamps and the host URL, matching Rain Viewer's response format:

```json
{
  "version": "2.0",
  "generated": 1773037528,
  "host": "http://localhost:8080",
  "radar": {
    "past": [
      {"time": 1773030600, "path": "/v2/radar/1773030600"},
      ...
    ],
    "nowcast": [
      {"time": 1773038400, "path": "/v2/radar/1773038400"},
      ...
    ],
    "animation": {
      "substeps": 2,
      "past": [
        {"time": 1773030750, "path": "/v2/radar/1773030750"}
      ],
      "nowcast": [
        {"time": 1773038250, "path": "/v2/radar/1773038250"}
      ]
    },
    "motion": {
      "path_template": "/v2/radar/motion/{from}/{to}/{size}/{z}/{x}/{y}.png",
      "encoding": "rgb12-offset-2048",
      "vector_scale": 2.0,
      "vector_offset": 2048,
      "max_interval_seconds": 300
    },
    "colorSchemes": [
      {"id": 0, "name": "Black and White"},
      {"id": 7, "name": "Rainbow @ Selex SI"},
      ...
    ]
  },
  "satellite": {"infrared": [{"time": 1773030600, "path": "/v2/satellite/1773030600"}, ...]}
}
```

`radar.animation` is an optional LibreWXR extension containing display-only,
motion-compensated frames between the native `past` and `nowcast` timestamps.
Clients that do not recognise it continue to use the Rain Viewer-compatible
arrays unchanged. These synthetic frames are never returned by point-nowcast
or used for alerts. Global scalar layers use the separate endpoint below.

`radar.motion` is an optional LibreWXR extension for continuous client-side
animation. It describes compact displacement-vector tiles between adjacent
radar timestamps. Clients that support WebGL can warp the two coloured radar
frames along those vectors on every display refresh instead of cross-fading
whole PNG frames. Other clients can ignore this block.

#### Radar Point Nowcast (LibreWXR extension)

```text
GET /v2/radar/point-nowcast.json?lat={lat}&lon={lon}
    &radius_km=2&past_minutes=30&future_minutes=60
```

Returns summaries from the native dBZ grids for a circular neighbourhood
around one coordinate. Each frame includes its observed/forecast period,
minute offset from the latest observation, radar coverage, region, sampled and
wet pixel counts, wet fraction, maximum dBZ/rain rate, and nowcast blend
weight. The response also reports the latest observation age, stale status,
and the history/forecast horizons actually available, plus a `source` object
naming the region that answered and what it observes: `type` is `radar` for
Doppler composites and `satellite` for RRQPE, together with the grid spacing,
the nominal data lag (RRQPE frames carry the scan 30 minutes older than their
label) and the requested attribution. `source` is `null` when no frame has
in-range data for the point. See [RRQPE rollout notes](docs/rrqpe-rollout.md)
for how RRQPE behaves in the forecast frames.

`radius_km` accepts `(0, 10]`, `past_minutes` accepts `0-120`, and
`future_minutes` accepts `0-60`. The endpoint only filters frames already held
by LibreWXR; requesting 60 minutes does not manufacture a longer forecast when
the configured `LIBREWXR_NOWCAST_FRAMES * LIBREWXR_FETCH_INTERVAL` horizon is
shorter. Exact-coordinate responses use a browser-private 60-second cache.

Example response fields:

```json
{
  "latest_observation_time": 1787372400,
  "latest_age_seconds": 221,
  "stale": false,
  "history_minutes_available": 30,
  "forecast_minutes_available": 30,
  "source": {
    "region": "OPERA",
    "type": "radar",
    "grid_spacing_km": 1.0,
    "nominal_lag_seconds": null,
    "attribution": null
  },
  "frames": [
    {
      "time": 1787372700,
      "minutes_offset": 5,
      "period": "forecast",
      "coverage": "in_range",
      "region": "OPERA",
      "sample_count": 9,
      "wet_pixel_count": 2,
      "wet_fraction": 0.2222,
      "max_dbz": 24.5,
      "max_rate_mmh": 1.15,
      "blend_weight": 0.92
    }
  ]
}
```

#### Global Weather Map Layers (LibreWXR extension)

```text
GET /v2/weather/metadata.json
GET /v2/weather/{field}/{timestamp}/{size}/{z}/{x}/{y}/{palette}.{ext}
GET /v2/weather/{field}/{timestamp}/point.json?lat={lat}&lon={lon}
```

The metadata response advertises the active IFS run, stale status, attribution,
available timestamps, fields, units, palettes, legend stops, tile sizes,
formats, and complete tile and point URL templates. The point endpoint returns
the bilinearly interpolated physical value used by the tile renderer. Public
fields are:

| Field | Unit | Palette |
|---|---|---|
| `temperature_2m` | °C | `temperature` |
| `dewpoint_2m` | °C | `dewpoint` |
| `relative_humidity_2m` | % | `humidity` |
| `pressure_msl` | hPa | `pressure` |
| `wind_speed_10m` | m/s | `wind_speed` |

Example:

```text
http://localhost:8080/v2/weather/temperature_2m/1785996000/256/4/8/5/temperature.png
```

The wind-speed tile accepts `?vectors=light` or `?vectors=dark` to overlay
compact direction arrows derived from the same 10 m U/V components. Other
weather fields reject this option.

These are ECMWF IFS model fields delivered through Open-Meteo bulk data, not
observations. Display the metadata attribution (`ECMWF IFS data via
Open-Meteo`) and construct legends from `palettes[].stops`. See
[Global weather map layers](docs/global-weather-fields.md) for the full API,
storage sizing, stale behaviour, deployment guidance, precision limits, and
CDN recommendations. A minimal Leaflet client is available at
[`examples/leaflet-weather-fields.html`](examples/leaflet-weather-fields.html).

#### Radar Tiles

```
GET /v2/radar/{timestamp}/{size}/{z}/{x}/{y}/{color}/{smooth}_{snow}.{ext}
```

| Parameter | Values | Description |
|---|---|---|
| `timestamp` | Unix timestamp | From the metadata endpoint |
| `size` | `256`, `512` | Tile size in pixels |
| `z` | integer | Zoom level |
| `x`, `y` | integer-valued strings | Standard slippy map tile coordinates — segments containing a dot are interpreted as lat/lon (see the Radar Point Tiles section) |
| `color` | `0`-`14`, `255` | Color scheme (see below) |
| `smooth` | `0`, `1` | Enable smoothing |
| `snow` | `0`, `1` | Enable snow precipitation colors |
| `ext` | `png`, `webp` | Image format |

**Optional query parameters:**

| Parameter | Values | Description |
|---|---|---|
| `arrows` | `light`, `dark` | Draw precipitation motion arrows (light for dark maps, dark for light maps) |
| `cells` | `light`, `dark` | Draw detected storm-cell markers (light for dark maps, dark for light maps) |
| `lightning` | `""`, `1`, `true`, `dots`, `bolts` | Draw GOES GLM lightning strike glyphs (`""` / `1` / `true` / `dots` = energy-scaled dots, `bolts` = bolt glyphs; default off, unknown values fall back to off silently) |

Ready-made integration snippets: see [`docs/web-integration-guide.md`](docs/web-integration-guide.md) and the [Examples](#examples) section below.

#### Radar Motion Tiles (LibreWXR extension)

```text
GET /v2/radar/motion/{from}/{to}/{size}/{z}/{x}/{y}.png
```

The endpoint returns an opaque RGB PNG containing dense pixel displacement
from the earlier radar frame to the later one. Both timestamps must be present
in the current radar/animation catalogue, ordered, and no farther apart than
`radar.motion.max_interval_seconds` from the metadata response.

For the `rgb12-offset-2048` encoding, combine each pixel's RGB bytes into one
24-bit integer. Zero means that no reliable motion vector is available. For a
non-zero value, the upper 12 bits are X and the lower 12 bits are Y; subtract
`vector_offset` and divide by `vector_scale` to obtain displacement in tile
pixels. The vector describes the full interval from `from` to `to`. Motion
tiles are data textures, not user-visible map images, and should be sampled
without colour-space conversion.

**Color schemes:**

<!-- BEGIN GENERATED: color-scheme-table -->
| ID | Name |
|---|---|
| 0 | Black and White |
| 1 | Rainviewer Original |
| 2 | Universal Blue |
| 3 | Titan |
| 4 | The Weather Channel (TWC) |
| 5 | Meteored |
| 6 | NEXRAD Level III |
| 7 | Rainbow @ Selex SI |
| 8 | Dark Sky |
| 9 | Datameteo Valerio |
| 10 | Viper HD |
| 11 | MRMS CREF |
| 12 | 33/40 Max Storm |
| 13 | MetService NZ (Dark) |
| 14 | Windy |
| 15 | Steps Grey (Light) |
| 16 | Steps Grey (Dark) |
| 255 | Raw (grayscale) |
<!-- END GENERATED: color-scheme-table -->

#### Radar Point Tiles (Lat/Lon Windows)

A fixed-location variant of the radar tile endpoint, centered on an EPSG:4326 coordinate instead of a tile index:

```
GET /v2/radar/{timestamp}/{size}/{z}/{lat}/{lon}/{color}/{smooth}_{snow}.{ext}
```

| Parameter | Values | Description |
|---|---|---|
| `lat`, `lon` | decimal degrees | Image center; path segments containing a dot are treated as lat/lon, plain integer segments as x/y tile indices |
| `size` | `256`, `512` | Image size (intermediate values quantize: `< 512` becomes `256`) |

The center is snapped to the nearest pixel at that zoom; longitude wraps across the antimeridian and latitude clamps to the Web Mercator limit. Unknown timestamps return 404; no-data areas return a transparent 200 PNG; a timestamp of `0` aliases the latest frame, with the resolved timestamp returned in the `X-Frame-Timestamp` header. The `?arrows=` / `?cells=` / `?lightning=` parameters are tile-mode only; the coverage variant is `/v2/coverage/0/{size}/{z}/{lat}/{lon}/0/0_0.png`.

#### Satellite Tiles

```
GET /v2/satellite/{timestamp}/{size}/{z}/{x}/{y}/0/0_0.{ext}
```

| Parameter | Values | Description |
|---|---|---|
| `timestamp` | Unix timestamp | From `satellite.infrared` in the metadata endpoint |
| `size` | `256`, `512` | Tile size in pixels |
| `z`, `x`, `y` | integers | Standard slippy map tile coordinates |
| `ext` | `png`, `webp` | Image format |

Returns NOAA GMGSI satellite tiles: the daytime side shows visible reflectance (continents, oceans, sunlit clouds); the night side falls through to longwave IR. Hourly cadence, global between ±72.7° latitude.

#### Coverage Tiles

```
GET /v2/coverage/0/{size}/{z}/{x}/{y}/0/0_0.png
```

Returns tiles showing where radar data exists (white semi-transparent overlay). A lat/lon window variant is also available at `/v2/coverage/0/{size}/{z}/{lat}/{lon}/0/0_0.png` — see the Radar Point Tiles section for the dot rule and semantics.

#### Weather Alerts (LibreWXR extension)

```
GET /v2/alerts
GET /v2/alerts?lat={lat}&lon={lon}
GET /v2/alerts?bbox=west,south,east,north
```

Returns active weather alerts as a GeoJSON `FeatureCollection` carrying the alert polygon plus CAP metadata (severity, urgency, certainty, event, headline, sender, expiry) — fed by the WMO CAP feed (global) and the NWS API (US direct), with US zone-based alerts (e.g. Tornado Watches) resolved to zone polygons at ingest. Point queries (`lat`/`lon`) return containing alerts; `bbox=W,S,E,N` returns intersecting alerts; `simplify` sets polygon simplification in meters (default 1000, `0` = full resolution). Returns `503` if `LIBREWXR_ALERTS_ENABLED=false`.

#### Storm Cells (LibreWXR extension)

```
GET /v2/storm-cells
GET /v2/storm-cells?lat={lat}&lon={lon}&radius_km={radius}
GET /v2/storm-cells?format=json
```

Returns detected storm cells from the latest radar frame as a GeoJSON `FeatureCollection` (one `Point` feature per cell centroid; `format=json` returns a plain `{generated_at, cells}` payload instead). Each cell carries `area_km2`, `max_dbz`, `motion_speed_kmh` / `motion_heading_deg` (null when no motion data), and `region`. `lat` + `lon` + `radius_km` (default 100) filter to a search radius. Returns `503` when storm-cell detection is disabled.

#### Lightning (LibreWXR extension)

```
GET /v2/lightning
GET /v2/lightning?lat={lat}&lon={lon}&radius_km={radius}
GET /v2/lightning?bbox=west,south,east,north
```

Returns recent GOES GLM lightning strikes as a GeoJSON `FeatureCollection` of `Point` features, each carrying `utc`, `energy` (joules), and `satellite` (`goes18` / `goes19`) properties. With no parameters it returns every strike in the held 30-minute window. `lat` + `lon` (with optional `radius_km`, default 25) returns strikes within distance of the point; `bbox=west,south,east,north` returns strikes inside the rectangle. `minutes` sets the lookback window (clamped to the 30-minute retention) and `limit` caps the results newest-first (default: the full window). Returns `503` when lightning is disabled. Prefer `bbox` or point + `radius_km` during severe outbreaks — the no-args window can be large; `limit` caps a large window.

#### Health

```
GET /health
```

Returns server status, frame count, cache usage, NWP chain state, satellite cache state, alerts status, lightning status, MCP mount state, and per-component memory breakdown, plus a `cluster` aggregation of per-worker stats in multi-worker deployments.

#### MCP Server (LibreWXR extension)

LibreWXR exposes an [MCP (Model Context Protocol)](https://modelcontextprotocol.io/) endpoint for AI agents and automation pipelines. Four tools are available:

- `get_precip_nowcast(lat, lon, minutes=60)` — returns future precipitation frames (up to 60 minutes ahead) with dBZ, rain rate (mm/h), data source (`radar` | `nwp` | `none`), blend weight, and coverage (`in_range` | `out_of_range`).
- `get_active_alerts(lat, lon, radius_km=25, severity=None)` — returns a GeoJSON FeatureCollection of alerts within `radius_km` from the merged WMO + NWS store; US zone-based alerts (e.g. Tornado Watches) are resolved to zone polygons at ingest. Returns an empty collection when alerts are disabled or none match; never raises.
- `get_storm_cells(lat, lon, radius_km=100)` — returns a list of detected storm cells within `radius_km` of the point. Each cell dict: `{lat, lon, area_km2, max_dbz, motion_speed_kmh, motion_heading_deg, region}`. Returns an empty list when detection is disabled or no cells are within range; never raises.
- `get_recent_lightning(lat, lon, radius_km=100.0, bbox=None, minutes=30.0, limit=2000)` — returns recent GOES GLM lightning strikes near a point, inside a `bbox`, or across the held window. Each strike dict: `{lat, lon, utc, energy, satellite}`. Returns an empty list when lightning is disabled or nothing matches; never raises.

The endpoint is mounted at `LIBREWXR_MCP_PATH` (default `/mcp`) when the `[mcp]` extra is installed and `LIBREWXR_MCP_ENABLED=true` (the default). Failures (missing extra, build error) are silently skipped so the REST API still boots; the `/health` endpoint surfaces the actual mount state as `mcp: {enabled, mounted, path, tools}`.

Two transport modes:
- **HTTP (primary, default, for n8n / hosted agents):** POST a JSON-RPC `initialize` request to `<public_url>/mcp`, then call tools via JSON-RPC `tools/call`. The HTTP transport is stateless — each request is self-contained, no `Mcp-Session-Id` is required, and any render worker can serve any request (what makes multi-worker deployments behind a load balancer work).
- **stdio (for local agents like Claude Desktop):** run the `librewxr-mcp` console entry. Requires `LIBREWXR_CACHE_DIR` pointing at the same shared volume the data pipeline (auto-spawned by `librewxr.main`) writes `state.json` into.

See [`docs/mcp-server.md`](docs/mcp-server.md) for full install instructions, transport configuration, example client configs (Claude Desktop, n8n), and the tool reference.

Instances self-describe via `/.well-known/ai-catalog.json` and `<mcp path>/server-card` (SEP-2127 draft) — see [docs/mcp-server.md#discovery](docs/mcp-server.md#discovery).

## Configuration

All settings are configured via environment variables (or a `.env` file). Copy `.env.example` to `.env` and adjust as needed. Every setting has a sensible default, so the service boots with zero configuration:

```bash
LIBREWXR_PUBLIC_URL=https://radar.example.com   # advertised in metadata responses
LIBREWXR_CACHE_DIR=/var/lib/librewxr            # persistent disk cache shared by pipeline + renderers
LIBREWXR_ENABLED_REGIONS=ALL                    # radar regions to enable (see [Coverage](#radar-regions))
LIBREWXR_WORKERS=8                              # render workers, ideally one per physical core
```

| Variable | Default | Description |
|---|---|---|
| **Server** | | |
| `LIBREWXR_PUBLIC_URL` | `http://localhost:8080` | Public URL for metadata responses |
| `LIBREWXR_SOURCE_URL` | `https://github.com/kavzov/LibreWXR` | Corresponding source for the deployed modified version |
| `LIBREWXR_PORT` | `8080` | Server listen port |
| `LIBREWXR_MAX_ZOOM` | `12` | Maximum tile zoom level |
| **Radar** | | |
| `LIBREWXR_RADAR_ENABLED` | `true` | Master switch for the entire radar layer (false = satellite-only deployment) |
| `LIBREWXR_ENABLED_REGIONS` | `ALL` | Radar region spec — see [Coverage](#radar-regions) for codes and groups |
| `LIBREWXR_NA_SOURCE` | `mrms_fallback` | US-side radar source: `mrms_fallback`, `mrms`, or `iem` |
| `LIBREWXR_CA_SOURCE` | `mrms_with_msc_blend` | Canada-side radar source: `mrms_with_msc_blend`, `mrms`, or `msc` |
| `LIBREWXR_MMD_ENABLED` | `true` | MET Malaysia 12-radar composite (Peninsular + Borneo + Brunei + Singapore + N. Sumatra) |
| `LIBREWXR_PAGASA_ENABLED` | `true` | PAGASA PANAHON 9-radar national mosaic (Philippines) |
| `LIBREWXR_DPC_ENABLED` | `true` | DPC Italian national radar composite |
| `LIBREWXR_JMA_ENABLED` | `true` | JMA HRPN Japanese national radar composite |
| `LIBREWXR_FETCH_INTERVAL` | `600` | Seconds between radar data fetches (10 min, clock-aligned) |
| `LIBREWXR_FETCH_LAG` | `0` | Seconds after a slot's time at which its fetch cycle starts (e.g. `320` for OPERA at a 300 s interval) |
| `LIBREWXR_MAX_FRAMES` | `12` | Radar frames in memory (2h at default 10-min cadence) |
| `LIBREWXR_FRAME_GRACE_FRAMES` | `3` | Older renderable frames hidden from metadata (rollover grace window) |
| **Regional NWP chain** | | |
| `LIBREWXR_REGIONAL_NWP_ENABLED` | `true` | Master switch for every regional NWP source (false collapses the chain to IFS) |
| `LIBREWXR_NA_NWP_SOURCE` | `ifs` | `hrrr` to enable NOAA HRRR (CONUS + Alaska) |
| `LIBREWXR_EU_NWP_PROFILE` | `ifs` | `icon_eu_only` or `dini_with_icon_eu` to enable European NWP |
| `LIBREWXR_HRDPS_ENABLED` | `true` | ECCC HRDPS-Continental (Canada) |
| `LIBREWXR_AROME_ANTILLES_ENABLED` | `true` | Météo-France AROME Antilles (eastern Caribbean) |
| `LIBREWXR_AROME_GUYANE_ENABLED` | `true` | Météo-France AROME Guyane (French Guiana) |
| `LIBREWXR_AROME_INDIEN_ENABLED` | `true` | Météo-France AROME Indien (SW Indian Ocean — Réunion, Mayotte, Madagascar) |
| `LIBREWXR_AROME_NCALED_ENABLED` | `true` | Météo-France AROME Nouvelle-Calédonie |
| `LIBREWXR_AROME_POLYN_ENABLED` | `true` | Météo-France AROME Polynésie (French Polynesia) |
| `LIBREWXR_WRF_SMN_ENABLED` | `true` | SMN Argentina WRF-DET (South American Cone) |
| `LIBREWXR_JMA_MSM_ENABLED` | `true` | JMA Mesoscale Model (Japan + Korean Peninsula + Taiwan) |
| `LIBREWXR_ECMWF_ENABLED` | `true` | ECMWF IFS global precipitation (disable for regional-only debugging) |
| `LIBREWXR_NWP_FETCH_CONCURRENCY` | `4` | Max parallel NWP grid fetches per cycle |
| **Global weather maps** | | |
| `LIBREWXR_WEATHER_FIELDS_ENABLED` | `true` | Enable the separate global scalar-field store and `/v2/weather/...` API |
| `LIBREWXR_WEATHER_FIELDS_FIELDS` | `temperature_2m,dewpoint_2m,relative_humidity_2m,pressure_msl,wind_speed_10m` | Public/native fields to retain; derived fields automatically add dependencies |
| `LIBREWXR_WEATHER_FIELDS_FORECAST_HOURS` | `48` | Forecast horizon, independent of radar history |
| `LIBREWXR_WEATHER_FIELDS_MAX_TIMESTEPS` | `0` | Optional valid-time cap; 0 keeps all published times in the horizon |
| `LIBREWXR_WEATHER_PNG_MODE` | `quantized` | `quantized` or full-RGBA `lossless` weather PNGs |
| `LIBREWXR_NATIVE_RENDER` | `auto` | Optional sampling backend: `auto`, `on`, or `off` |
| **Nowcast** | | |
| `LIBREWXR_NOWCAST_ENABLED` | `true` | Enable experimental precipitation nowcast |
| `LIBREWXR_NOWCAST_FRAMES` | `6` | Number of nowcast frames, one per fetch interval (60 min at the default 10-min cadence; 30 min at a 5-min cadence) |
| `LIBREWXR_NOWCAST_BLEND_MODE` | `blended` | `radar`, `blended`, or `model`. Beyond 60 min always uses pure model |
| `LIBREWXR_ARROW_FLOW_ENABLED` | `true` | Toggle for the `?arrows=` motion-arrow overlay |
| `LIBREWXR_NOWCAST_COARSEN_ENABLED` | `true` | Lead-time-ramped Gaussian coarsening of extrapolated radar |
| `LIBREWXR_NOWCAST_COARSEN_MAX_KM` | `3.0` | Effective resolution floor at the last nowcast blend step |
| **Satellite + alerts** | | |
| `LIBREWXR_SATELLITE_ENABLED` | `true` | Master switch for the GMGSI satellite layer (LW + VIS composite) |
| `LIBREWXR_GMGSI_LW_ENABLED` | `true` | GMGSI longwave IR channel (24/7 base of the composite) |
| `LIBREWXR_GMGSI_VIS_ENABLED` | `true` | GMGSI visible channel (daytime overlay) |
| `LIBREWXR_SATELLITE_MAX_FRAMES` | `12` | Hourly satellite frames per channel to keep (12 = 12 hours) |
| `LIBREWXR_ALERTS_ENABLED` | `true` | Enable WMO CAP weather alerts |
| `LIBREWXR_ALERTS_FETCH_INTERVAL` | `300` | Alerts refresh interval in seconds |
| **Tile rendering** | | |
| `LIBREWXR_TILE_CACHE_MB` | `128` (200 in the legacy-single profile) | Max tile cache size in MB per worker (byte-capped) |
| `LIBREWXR_COORD_CACHE_SIZE` | `512` (2048 in the legacy-single profile) | Coordinate cache entries per cache (lower = less RAM) |
| `LIBREWXR_COORD_STORE_ASYNC_PUBLISH` | `false` | Move shared coordinate writes off cold requests via a bounded background writer |
| `LIBREWXR_COORD_STORE_ASYNC_QUEUE_SIZE` | `8` | Maximum queued coordinate writes per process |
| `LIBREWXR_SMOOTH_RADIUS` | `1.0` | Gaussian blur radius (0 = disabled) |
| `LIBREWXR_NOISE_FLOOR_DBZ` | `10.0` | Min dBZ to display (-32 = disabled) |
| `LIBREWXR_DESPECKLE_MIN_NEIGHBORS` | `3` | Speckle filter strength (0 = disabled) |
| `LIBREWXR_WEBP_QUALITY` | `100` | WebP quality (100 = lossless default, 1-99 = lossy) |
| `LIBREWXR_RENDER_THREADS` | `4` (0 = auto in the legacy-single profile) | Per-render-worker geometry compute pool size. Legacy alias: `LIBREWXR_WARMER_THREADS` |
| `LIBREWXR_WARM_COORD_ZOOM` | *profile* | Background pre-warm of coordinate caches up to this zoom at startup (multi: no eager warm; legacy-single: 4; 0 = profile default, negative = disabled, positive = force that zoom) |
| `LIBREWXR_COORD_PAGECACHE_PRIME_INTERVAL` | `1800` | Multi-mode interval in seconds for re-advising existing shared coordinate arrays into the host page cache (0 = every fetch cycle; reboot always re-primes) |
| **Deployment mode + workers** | | |
| `COMPOSE_PROFILES` | `multi` | The deployment shape. A legacy `single` value maps to 1 render worker with the legacy-single cache defaults and logs a warning |
| `LIBREWXR_MODE` | *(from `COMPOSE_PROFILES`)* | Override `COMPOSE_PROFILES` when not using docker compose; accepts `multi` (legacy `single` alias) |
| `LIBREWXR_WORKERS` | *profile* | Uvicorn render workers (multi: 16; legacy-single: 1) |
| `LIBREWXR_MEMORY_LIMIT_MB` | `0` | Memory limit in MB (0 = auto-detect from Docker/cgroup) |
| `LIBREWXR_CACHE_DIR` | *(empty)* | Persistent cache directory shared by pipeline + renderers. Empty = per-host tempdir fallback with a warning |
| `LIBREWXR_RENDER_POOL_ENABLED` | `false` | Make `scripts/auto-update.sh` include the optional two-instance `docker-compose.pool.yml` overlay |
| `LIBREWXR_POOL_WORKERS` | `3` | Uvicorn workers per renderer instance in pool mode |
| `LIBREWXR_POOL_RENDER_MEMORY` | `6G` | Memory limit per renderer instance in pool mode |
| `LIBREWXR_POOL_RENDER_MEMSWAP_LIMIT` | `-1` | Combined RAM + swap limit per pool renderer (`8G` with `7G` RAM allows 1G swap) |
| `LIBREWXR_POOL_RENDER_CPUS` | `4.5` | CPU limit per renderer instance in pool mode |
| `LIBREWXR_POOL_RENDER_MEMORY_LIMIT_MB` | `0` | Internal pressure threshold per renderer instance (`0` = auto-detect its cgroup limit) |
| `LIBREWXR_POOL_RENDER_MEMORY_PRESSURE_CHECK_INTERVAL` | `30` | Memory-pressure check interval per pool renderer, in seconds |
| **Render-only workers** (set automatically by compose) | | |
| `LIBREWXR_RENDER_ONLY` | `false` | When `1`, skip fetcher / NWP / satellite init and only render tiles from the snapshot |
| `LIBREWXR_STATE_POLL_INTERVAL` | `1.0` | Seconds between state.json mtime polls in render-only mode |
| `LIBREWXR_STATE_WAIT_TIMEOUT` | `300` | Seconds to wait for the first state.json on cold start (0 = forever) |
| **MCP server** | | |
| `LIBREWXR_MCP_ENABLED` | `true` | Master switch for the MCP HTTP transport (mounted inside the FastAPI app). When `false`, no `/mcp` route is mounted. The standalone stdio entry (`librewxr-mcp`) is unaffected. |
| `LIBREWXR_MCP_PATH` | `/mcp` | URL path where the MCP HTTP transport is mounted. See [MCP server](#mcp-server-librewxr-extension). |
| **Storm-cell detection** | | |
| `LIBREWXR_STORM_CELLS_ENABLED` | `true` | Master switch for storm-cell detection. When `false`, no detection runs and `?cells=` has no effect. |
| `LIBREWXR_STORM_CELLS_MIN_DBZ` | `40` | Minimum dBZ for a pixel to be part of a detected cell. |
| `LIBREWXR_STORM_CELLS_MIN_AREA_KM2` | `25.0` | Minimum cell area in km^2 — filters out noise/small cells. |

The full surface (every `LIBREWXR_*` variable with type, default, and range — including per-source NWP publish delays, dBZ calibration offsets, and source base URLs) lives in [`docs/configuration-reference.md`](docs/configuration-reference.md), with inline comments in [`src/librewxr/config.py`](src/librewxr/config.py). See `.env.example` for detailed descriptions and tuning guidance for each setting.

## Deployment

LibreWXR runs as a data pipeline plus one or more render workers,
sharing state via memmap files + a `state.json` snapshot on a shared
volume. Docker Compose starts both for you; the `pipeline` and
`renderer` services both belong to the `multi` profile (a legacy
`single` profile starts the same pair). The process layout and data
flow diagrams are in [Architecture](#architecture) below.

```bash
# In .env
COMPOSE_PROFILES=multi

# Then:
docker compose up -d
```

For a laptop, small VPS, or home server, keep the same architecture but
run fewer render workers (`LIBREWXR_WORKERS=1` or `2`). Bare metal,
`python -m librewxr.main` auto-spawns the pipeline and runs one render
worker unless `LIBREWXR_WORKERS` is set.

Tiles are served with `Cache-Control: public, max-age=300`, so any caching
reverse proxy or free-tier CDN works out of the box — for most
self-hosting scenarios, one worker behind Cloudflare is sufficient. RAM
and scaling tables (per-worker-count and per-audience) live in
[`docs/self-host-sizing.md`](docs/self-host-sizing.md). Coming from the
removed one-process deployment: [`docs/single-mode-migration.md`](docs/single-mode-migration.md).

## Architecture

### Process layout

The data pipeline fetches and stores everything; the render side scales
to N worker processes that each map the same files, so 32 workers don't
cost 32× the radar/NWP RAM — just the per-worker tile cache and Python
interpreter overhead.

```
┌────────────────────────────────────────┐    ┌────────────────────────────────────────┐
│   data-pipeline                        │    │   tile-server                          │
│   (one asyncio process)                │    │   (N uvicorn workers,                  │
│                                        │    │    LIBREWXR_RENDER_ONLY=1)             │
│   [radar/NWP/sat/alerts/lightning] ──┐ │    │                                        │
│                                      │ │    │       ┌──> Worker 1 ─┐                 │
│   [Fetchers] ──> [Memmap stores +    │ │    │       ├──> Worker 2 ─┤                 │
│                   state.json         │ │    │       ├──> Worker 3 ─┼──> tiles + API  │
│                   snapshot]          │ │    │       ├──> ...      ─┤                 │
│                                      │ │    │       └──> Worker N ─┘                 │
└────────────────────────────────────────┘    │       (each polls state.json mtime and │
                  │                           │        re-loads stores on change)      │
                  │                           └────────────────────────────────────────┘
                  │                                            │
                  └──────────── shared volume (LIBREWXR_CACHE_DIR) ────────────┘
                                  (memmap files + state.json)
```

This is the right architecture for any deployment — the pipeline/render
split hands one core to each render process instead of serializing the
render path through a single process's GIL, and a fetch crash in the
pipeline no longer takes the tile server down. Production observation on
an 80-core / 32 GB rack: ~16 GB total RSS, all cores active under load.

### Data flow

```
[MRMS / IEM]       ──┐
[MSC Canada]       ──┤
[MARN El Salvador] ──┤
[OPERA / DPC]      ──┼──> [Radar Frames (memmap)] ───┐
[CWA / JMA HRPN]   ──┤     (N frames, multi-region)  │
[MET Malaysia]     ──┤                                │
[PAGASA]           ──┘                                │
                                                      │
[HRRR / HRRR-AK]   ──┐                                ├──> [Nowcast Store (memmap)]
[HRDPS]            ──┤                                │     (radar extrap + NWP blend,
[DMI DINI]         ──┤   ┌─> [NWP Chain (memmap)] ───┤      6 frames / 60 min)
[ICON-EU]          ──┼───┤    (per-source feather +   │
[AROME-OM family]  ──┤   │     specificity-first      │
[WRF-SMN]          ──┤   │     blending)              ├──> [FastAPI + Tile Renderer]
[JMA MSM]          ──┤   │                            │      (per-worker LRU cache)
[ECMWF IFS]        ──┘   │                            │
                          │                            │
                          └─> [Optical Flow Interp] ───┤      [Satellite Tile Renderer]
                              (hourly → 10-min)        │       (VIS-over-LW composite)
                                                       │
[NOAA GMGSI S3] ─> [LW + VIS frames] ──> [Disk Cache] ─┤
   (hourly global mosaic)                (atomic writes)│
                                                       │
[WMO CAP] ───────> [Alert Store] ──────────────────────┤
   (severeweather.wmo.int + MeteoAlarm geocodes)
                                                       │
[GOES GLM] ──────> [Lightning Store] ──────────────────┘
   (NOAA NODD S3, clock-aligned 5-min loop)
```

All stores are memmap-backed — the OS page cache manages physical RAM
and pages are reclaimed under pressure, so total resident set scales
with what's actually being touched, not with what's loaded.

### Adding a new source

Every radar composite and regional NWP grid lives as a self-contained
package under `src/librewxr/sources/` and is auto-discovered at startup.
Adding a new source means creating one directory; the discovery walker
handles registration, so `data/fetcher.py`, `data/regions.py`, and
`data/coverage.py` need no edits.

See [`docs/adding-a-source.md`](docs/adding-a-source.md) for the full
walkthrough — directory layout, provider function shapes, the
country-dir convention, station / range overrides, NWP priority
numbers, worked examples, and a final PR checklist.

## Data Sources

All sources are provided by government-funded institutions and are
freely available for any use. No external dependencies beyond pip — no
GDAL, rasterio, or system geo libraries needed.

### Radar

- **[NCEP MRMS](https://www.ncep.noaa.gov/products/mrms/)** — MultiSensor/3DReflectivity quality-controlled mosaics covering the US plus Canadian radar ingest. 2-min cadence; default source for North American regions. Falls back to IEM NEXRAD N0Q if MRMS is unavailable (`LIBREWXR_NA_SOURCE`).
- **[Iowa Environmental Mesonet (IEM)](https://mesonet.agron.iastate.edu/)** — NEXRAD N0Q composite radar imagery (US regions, legacy fallback for MRMS).
- **[ECCC MSC GeoMet](https://eccc-msc.github.io/open-data/msc-geomet/readme_en/)** — Canadian weather radar composite (RADAR_1KM_RRAI via WMS) — pre-colored PNG decoded via palette reverse-engineering back to dBZ. MRMS blending fills gaps in northern Canada and the Atlantic coast.
- **[MARN / SNET](https://www.snet.gob.sv/)** — Servicio Nacional de Estudios Territoriales (Ministerio de Medio Ambiente y Recursos Naturales, El Salvador), San Andrés 120 km radar product via anonymous Google Cloud Storage. 5-min cadence, covering all of El Salvador + western Honduras + southern Guatemala + offshore Pacific. Continuous HSV hue gradient decoded back to dBZ. Reproduced with attribution per MARN's open-data permission.
- **[EUMETNET OPERA](https://www.eumetnet.eu/activities/observations-programme/current-activities/opera/)** — Pan-European CIRRUS radar composite via [MeteoGate](https://meteogate.eu/) S3. ODIM HDF5, 3800×4400 at 1 km (LAEA), 184 radars across 27 countries.
- **[DPC Radar (Italy)](https://radar-api.protezionecivile.it/)** — Dipartimento della Protezione Civile national VMI composite via the open Radar-DPC v2 REST API. Cloud-Optimized GeoTIFF, 1200×1400 at 1 km (spherical Transverse Mercator), 24 radars (11 DPC-direct + 13 partner), 5-min cadence. Wins precedence over OPERA wherever it covers, because Italy is not in the EUMETNET OPERA station list. Licensed under [CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) — attribution-share-alike (derivative tiles inherit the share-alike clause). Source: Dipartimento della Protezione Civile — Presidenza del Consiglio dei Ministri.
- **[CWA QPESUMS](https://www.cwa.gov.tw/)** — Central Weather Administration of Taiwan, 7-radar composite reflectivity product `O-A0059-001` via the `cwaopendata` AWS bucket. UTF-8 XML with raw dBZ at 1.4 km / 10-min cadence, covering Taiwan + a substantial western Pacific buffer for typhoon tracking. Filename timestamps are Taipei local time (UTC+8); data uses TWD67 datum (sub-pixel offset vs WGS84 at this resolution). Licensed under the [Open Government Data License v1.0](https://data.gov.tw/license) (資料來源：中央氣象署 / Source: Central Weather Administration, Taiwan).
- **[MET Malaysia](https://www.met.gov.my/)** — Jabatan Meteorologi Malaysia, 12-radar national composite (CAPPI 1 km, Rainbow 5 / LEONARDO Germany GmbH processing) via anonymous HTTPS at `api.met.gov.my`. 1352×570 animated GIF carrying 6 frames at 10-min cadence (~60 min of backfill per fetch), decoded via 18-stop palette → dBZ table. Split into `MYPENINSULAR` and `MYEAST` covering Peninsular Malaysia + N. Sumatra and East Malaysia (Borneo) + Brunei respectively. Singapore sits within `MYPENINSULAR`'s KLIA-radar coverage. Licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) (Radar data © Jabatan Meteorologi Malaysia / METMalaysia).
- **[PAGASA](https://www.pagasa.dost.gov.ph/)** — Philippine Atmospheric, Geophysical and Astronomical Services Administration, 9-radar national mosaic via the PANAHON web app's anonymous CDN at `cdn.panahon.gov.ph`. JSON timeline endpoint returns 6 frames at 15-min cadence with explicit UTC timestamps, paired with 2048×2048 RGBA PNGs in EPSG:4326. Decoded via the JS bundle's exact 13-stop linear 0-75 dBZ palette. Single `PHCOMP` region covering Luzon + Visayas + Mindanao + W. Palawan + edges of Sabah / N. Sulawesi. Public domain per Philippine IP code RA 8293 §176 (government-works exception); attributed to PAGASA / DOST.
- **[JMA HRPN](https://www.jma.go.jp/bosai/nowc/)** — Japan Meteorological Agency High-Resolution Precipitation Nowcast (気象庁ナウキャスト), 20 C-band Doppler radars + AMeDAS rain-gauge network composited as gauge-corrected QPE. Analysis leg only (radar composite); JPCOMP nowcast frames come from LibreWXR's internal optical-flow extrapolation blended with JMA MSM as the regional NWP overlay. Licensed under the [JMA Public Data License v1.0](https://www.jma.go.jp/jma/en/copyright.html) (CC-BY equivalent, commercial reuse permitted with attribution). Source: Japan Meteorological Agency website ([jma.go.jp](https://www.jma.go.jp/)).

### Regional NWP models

Layered ahead of IFS via specificity-first dispatch (see the [Regional NWP chain](#regional-nwp-chain) table for domain coverage and toggles).

- **NOAA HRRR-CONUS** — 3 km LCC, 15-min subh, hourly cycles. Anonymous AWS Open Data.
- **NOAA HRRR-Alaska** — 3 km polar stereographic, hourly wrfsfcf, 3-hourly cycles. Anonymous AWS Open Data.
- **ECCC HRDPS-Continental** — 2.5 km rotated lat/lon, 6-hourly cycles. Anonymous HTTPS via `dd.weather.gc.ca`.
- **DMI HARMONIE-AROME DINI** — 2 km native LCC, 3-hourly cycles. Anonymous AWS Open Data; covers most of populated Europe.
- **DWD ICON-EU** — ~7 km, 3-hourly cycles. DWD opendata; fills the European gaps DINI doesn't reach.
- **Météo-France AROME Outre-Mer family** — five regional grids sharing one Météo-France upstream (anonymous via OVH Object Storage, ~7 h publish delay), 2.5 km native lat/lon, 4 cycles/day:
  - **AROME Antilles** (priority 25) — Guadeloupe + Martinique + eastern Caribbean
  - **AROME Guyane** (priority 26) — French Guiana
  - **AROME Indien** (priority 27) — Réunion + Mayotte + Madagascar + Comoros (the largest of the AROME-OM grids)
  - **AROME Nouvelle-Calédonie** (priority 28) — New Caledonia
  - **AROME Polynésie** (priority 29) — French Polynesia
- **SMN Argentina WRF-DET** — 4 km LCC, 4 cycles/day. Anonymous AWS Open Data; covers the South American Cone.
- **[JMA MSM](https://www.jma.go.jp/jma/en/Activities/nwp.html)** via [Open-Meteo](https://open-meteo.com/) — Japan Meteorological Agency Mesoscale Model (5 km native, Japan + Korean Peninsula + Taiwan + Yellow Sea), republished by Open-Meteo to anonymous AWS Open Data. The regional NWP overlay paired with the JPCOMP radar composite — fills the model side of the nowcast blend with a Japanese mesoscale forecast instead of falling through to global IFS. Licensed [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/); data provided by Open-Meteo.com.

### Global precipitation

- **[ECMWF IFS](https://www.ecmwf.int/)** via [Open-Meteo](https://open-meteo.com/) — ECMWF IFS 9 km global precipitation and snowfall. Marshall-Palmer Z-R conversion with snow/rain classification from snowfall ratio. Hourly frames optical-flow-interpolated to 10-min steps. The model base for precipitation animation and the nowcast blend outside the regional NWP chain — for past frames that means poleward of the RRQPE band, the fringe excluded by RRQPE's coverage polygon, and when RRQPE declines (within the band, NOAA RRQPE below provides the observed global animation). Licensed [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/); data provided by Open-Meteo.com.
- **[NOAA Enterprise Rain Rate (RRQPE)](https://registry.opendata.aws/noaa-ghe/)** — satellite-derived observed precipitation (IR-based estimate), NOAA NODD open data from the anonymous `noaa-enterprise-rainrate-pds` S3 bucket. The GLB-5 blend of geostationary IR rain estimates (inputs include GOES-East/West, EUMETSAT Meteosat-9/10, JMA Himawari-9), 10-min cadence, ~17-min publish latency, 60°S-70°N coverage, native 0.02° grid block-averaged to 0.04°. Because it is observed, not forecast, it serves past frames only — LibreWXR ingests it as a single global radar region at the bottom of the multi-region compositor, filling only pixels no finer radar claims, with the models answering future/nowcast times. Attribution requested: "Precipitation data from NOAA Enterprise Rain Rate (RRQPE)" — no endorsement implied; don't present modified data as unaltered NOAA data.

### Global scalar weather fields

- **ECMWF IFS via Open-Meteo bulk `.om` files** — 2 m temperature
  (`temperature_2m`), 2 m dew point (`dew_point_2m`), mean sea-level pressure
  (`pressure_msl`), and 10 m wind components (`wind_u_component_10m`,
  `wind_v_component_10m`). LibreWXR derives relative humidity and wind speed
  after sampling. Runs are staged atomically and the last complete run remains
  available during upstream outages. Attribution: ECMWF IFS data via
  Open-Meteo.

### Satellite

- **[NOAA GMGSI](https://registry.opendata.aws/noaa-gmgsi/)** — Global Mosaic of Geostationary Satellite Imagery, composited by NESDIS from GOES-East, GOES-West, Meteosat-9, Meteosat-10, and Himawari-9. Ingested as longwave IR + visible channels and rendered as a VIS-over-LW composite with natural day/night terminator. Anonymous AWS Open Data; hourly cadence; ±72.7° latitude coverage. Persistent disk cache survives restarts.

### Lightning

- Lightning: NOAA GOES-R Geostationary Lightning Mapper (GLM) — flash points from GOES-East + GOES-West, ingested from anonymous NOAA NODD S3 as an optional `?lightning=` radar-tile overlay and served through the MCP `get_recent_lightning` tool and the `/v2/lightning` GeoJSON endpoint (no-args full window, or `lat` + `lon` + `radius_km`, or `bbox`). Tiles replay each frame's strikes - every frame draws the strikes from its own 10-minute slot window. US public domain; attribution requested-not-required. See [docs/lightning.md](docs/lightning.md) for the full guide.

### Weather alerts

- **WMO CAP** at [severeweather.wmo.int](https://severeweather.wmo.int/) — global weather alerts with MeteoAlarm geocodes for European polygon resolution. Updates every 5 minutes; surfaced through a Rain Viewer-extension alerts API.

## Examples

The `examples/` directory contains three self-contained HTML files showcasing the LibreWXR feature set. Each file is a single, liftable artifact — copy it into your own project and it runs standalone, no build step required:

- **`leaflet.html`** — Leaflet-based weather map
- **`maplibre.html`** — MapLibre GL JS-based weather map
- **`widget.html`** — dependency-free radar widget built on the lat/lon-centered point-tile API

`hero.html` is a compact, config-locked variant of the Leaflet example used on the marketing site. The two map pages include:
- **Source selector** — switch between local (`localhost:8080`) and the public instance (`api.librewxr.net`) with auto-detection
- **Layer modes** — Radar, Satellite, or Radar + Satellite (satellite as background under radar)
- **Light/dark theme** — toggles both the base map and UI styling
- **Color scheme selector** — 17 color schemes plus a raw grayscale (255) option
- **Weather-alerts overlay** — severity-styled WMO alert polygons
- **Options panel** — collapsible controls for smoothing, snow mask, PNG/WebP output format, and 256/512px tile size with HiDPI auto-detection
- **Motion arrows** — off, light, or dark
- **Storm-cell markers** — cell detection with light/dark label styles
- **Lightning strikes** — GOES GLM flash overlay via the `?lightning=` toggle (dots or bolts)
- **Scrubber bar** — draggable timeline with past/nowcast visual distinction and tick labels
- **Background preloading** — pre-renders all frames with a progress indicator for smooth animation
- **Keyboard shortcuts** — Space to play/pause, arrow keys to step through frames
- **Locate Me** — geolocate and zoom to your position
- **Auto-refresh** — metadata refreshes every 5 minutes to stay current

The `widget.html` page is different by design: no map library, no tile grid (with an optional toggleable OpenStreetMap background). It fetches the same `weather-maps.json` catalog, then asks the server for a single image rendered *centered on a chosen location* via the point-tile endpoint (`.../{size}/{z}/{lat}/{lon}/{color}/{smooth}_{snow}.png`). It animates past and nowcast frames with play/pause, preloads ahead, and shows the exact image URL in a click-to-copy box — the drop-in snippet for a RainViewer-style weather card, email, or iframe. Everything configurable sits in one commented block at the top of the script.

### Building / editing

The HTML files are generated — do not hand-edit them. Edit the modular sources in `examples/src/` and rebuild:

```bash
python3 examples/src/build.py           # regenerate all example pages
python3 examples/src/build.py --site    # also regenerate the published site variants
```

Each generated file carries a `GENERATED ... do not edit` header comment.

The map examples auto-detect whether to use your local server or the public instance based on how the file is opened. The widget instead ships an API-source selector in its controls, defaulting to the public instance.

## Supporters

LibreWXR is developed and maintained for free. If it has been useful to you, please consider supporting development via [Ko-Fi](https://ko-fi.com/librewxr), [Liberapay](https://liberapay.com/librewxr), or [PayPal](https://paypal.me/jkimsey95) - every bit helps keep development and hosting going.

With many thanks to those who have supported the project:

- [Dolphin Island Sea Lab - ARCOS](https://www.disl.edu/arcos)
- [Weather Gods](https://apps.apple.com/app/weather-gods/id1041512978)
- [Linecast](https://github.com/ashuttl/linecast)
- To the anonymous Ko-Fi donators: thank you!

## Who's Using LibreWXR

A sample of the projects and deployments built on the LibreWXR API:

| Project | Description |
|---|---|
| [Advanced Weather Widget](https://github.com/pnedyalkov91/advanced-weather-widget) | A modern, highly customizable weather widget built specifically for KDE Plasma 6. |
| [Aether](https://github.com/iamthegreatdestroyer/aether) | One app instead of four subscriptions: Windy-class weather, live aircraft, tides & buoys, trails, and forecast receipts that score themselves. |
| [Cirrus](https://github.com/woheller69/omweather) | Weather and rain radar for any location - worldwide. |
| [DailyWX](https://dailywx.com) | A daily weather game inside a fully featured weather app. |
| [Dolphin Island Sea Lab - ARCOS](https://www.disl.edu/arcos) | An educational initiative focused on collecting real-time environmental monitoring data for Mobile Bay. |
| [FlightScnr Pi](https://github.com/yashmulgaonkar/FlightScnr_Pi) | A round 4″ touch display flight and marine tracker for Raspberry Pi. |
| [Lea Hill Weather](https://lhwx.org) ([GitHub](https://github.com/johlym/leahillwx)) | Rails 8.1 app for lhwx.org: a live personal weather-station dashboard (home, reports, graphs, records, trends, almanac, radar). |
| [Linecast](https://github.com/ashuttl/linecast) | Weather, tides, the sun, the moon, and maps, drawn for the terminal. The Old Farmer's Almanac meets Minitel. |
| [LocalSky](https://github.com/silenthooligan/localsky) | Hyperlocal weather on your hardware. Smart irrigation when you want it. |
| [Merry Sky](https://merrysky.net) | A lightweight forecasting website providing an all-in-one hourly summary of the upcoming temperature, precipitations and more. |
| [MeteoZoom](https://meteozoom.com) | A free worldwide weather portal with minutely precipitation forecasts, live radar and satellite maps, and weather alerts. |
| [MMM-RAIN-MAP](https://github.com/jalibu/MMM-RAIN-MAP) | A MagicMirror² module that displays an animated rain-radar map from LibreWXR or RainViewer on OpenStreetMap. |
| [OSS Weather](https://github.com/Akylas/oss-weather) | An open-source, privacy-first weather app for Android and iOS with LibreWXR radar and satellite available as map layers. |
| [Photo-Planner](https://apps.apple.com/de/app/photo-planner/id6764817751) | An app to visualize the field of view for selected cameras and lenses and overlay it onto a map. |
| [PiClock](https://github.com/n0bel/PiClock) ([PiClock3](https://github.com/n0bel/PiClock3)) | A Fancy Clock built around a monitor and a Raspberry Pi. |
| [Presura](https://presura.eu) | A multi-language weather viewer for the European Union. |
| [RidePilot](https://apps.apple.com/us/app/ridepilot-smart-bike-computer/id6790916720) | A cycling tracking app. |
| [Rueckenwind](https://rueckenwind.piepgras.de) | A cycling navigation app for iOS, built on BRouter and OpenStreetMap. |
| [Sensecast](https://sensecast.app) | A multi-source weather app for iOS and Android that explains the forecast, with Doppler radar frames provided by LibreWXR. |
| [Silver Skies (Desktop)](https://github.com/poliberry/silverskies-desktop) | A desktop weather radar, forecast, and severe alert dashboard (Electron + Next.js). |
| [SkyForge](https://apps.apple.com/us/app/skyforge/id6792437650) | A weather app for iOS with LibreWXR radar and satellite layers in its weather map. |
| [SkyMonitor](https://skymonitor.app) ([GitHub](https://github.com/chicagoeas/sky-monitor)) | SkyMonitor is a weather website that uses multiple APIs to get you the most accurate weather information for where you are! |
| [South Alabama Mesonet](https://mesonet.southalabama.edu) | A network of weather stations monitoring conditions across Southern Alabama. |
| [SparkRadar](https://sparkradar.app) | A weather radar app with LibreWXR powering its International Mosaic layer. |
| [StormView Rewrite](https://github.com/arc360alt/StormView-Rewrite) | A rewritten version of stormview to be faster, lighter. |
| [Variable Weather](https://variablewx.librewxr.net) ([GitHub](https://github.com/JoshuaKimsey/variable-weather)) | Inspired by Breezy Weather, Variable Weather makes it easy and fun to get the weather information you need. |
| [WhatWeather](https://play.google.com/store/apps/details?id=com.kolov.weatherstation) | A weather-station app that repurposes old Android phones and tablets as always-on weather displays. |
| [YAWP (Yet Another Weather Program)](https://play.google.com/store/apps/details?id=com.delatte.yawp) | A full-featured Android weather app with animated radar and nowcast loops, satellite clouds, nearby personal weather stations, widgets, and a live weather wallpaper. |
| [ZeusWatch](https://github.com/SysAdminDoc/ZeusWatch) | A free, open-source Android weather app with a premium dark UI. No API keys required. |

Built something with LibreWXR? Head over to our [Discussions post](https://github.com/JoshuaKimsey/LibreWXR/discussions/29) to get listed.

## License

LibreWXR and the modifications in this fork are distributed under the
[GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0-or-later). The
original project is Copyright (C) 2026 Joshua Kimsey. Fork-specific changes
beginning on 2026-08-06 are Copyright (C) 2026 Igor Kavzov and the other
contributors identified in the Git history. Existing copyright and license
notices must be preserved.

The AGPL's network-use clause (section 13) requires an operator running a
modified version as a network service to offer the corresponding source to
users of that service. For this fork, the maintained corresponding source is
available at [github.com/kavzov/LibreWXR](https://github.com/kavzov/LibreWXR).
Deployments can advertise another exact source location with
`LIBREWXR_SOURCE_URL`. See [NOTICE.md](NOTICE.md) for the fork notice and a
summary of material modifications.

### Commercial licensing

The upstream maintainer offers separate commercial licensing for rights they
control in the original project. See the
[upstream repository](https://github.com/JoshuaKimsey/LibreWXR) or contact
<jkimsey@proton.me> for those terms.

That upstream commercial license does not automatically cover fork-specific
modifications owned by other contributors. Anyone who needs to use the complete
fork under terms other than AGPL-3.0-or-later must obtain permission from all
relevant rightsholders.
