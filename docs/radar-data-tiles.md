# Radar data tiles (WebGL clients)

Palette radar tiles (`/v2/radar/{timestamp}/...`) are finished, blurred
pictures. A radar data tile carries the reflectivity code of every pixel
instead, packed losslessly into an RGBA PNG, so a WebGL client can interpolate
between frames in dBZ, colour the result with the server's own colour tables
and animate without a new picture per step. Every URL names the content
version of its frame, so every successful response is immutable.

The palette tiles are unchanged. Clients that do not read `radar.data` see no
difference.

## Metadata

`/public/weather-maps.json` gains one additive key, `radar.data`:

```json
{
  "radar": {
    "past": ["..."],
    "nowcast": ["..."],
    "data": {
      "format_version": 1,
      "url_template": "/v2/radar/data/v1/{frame}/{z}/{x}/{y}.png",
      "palette_url_template": "/v2/radar/data/v1/palette/34165429/{scheme}.png",
      "tile_size": 256,
      "min_zoom": 0,
      "max_zoom": 7,
      "value": {"encoding": "uint8-n0q", "dbz_scale": 0.5, "dbz_offset": -32.0,
                "noise_floor_dbz": 10.0},
      "flags": {"snow": 1, "satellite": 2, "model": 4, "forecast": 8},
      "nodata": "alpha-zero",
      "rrqpe_dbz_offset": 0.0,
      "frames": [
        {"time": 1796377500, "frame": "1796377500-r2m202612040600g1c3", "period": "past"},
        {"time": 1796378700, "frame": "1796378700-n1796378100v1m202612040600g1c3",
         "period": "nowcast"}
      ]
    }
  }
}
```

- `frames` lists every frame this worker can serve, oldest first: past frames
  and, once the pipeline has published a nowcast, the nowcast slots after the
  newest past frame. Animation midpoints (`radar.animation`) have no data
  tiles; the client interpolates itself.
- `frame` is the only thing a client puts into `url_template`. Treat it as
  opaque; its grammar is below for servers and caches.
- `value` decodes the red byte; `noise_floor_dbz` is the server's noise
  floor, already applied (anything below it is stored as dry).
- `rrqpe_dbz_offset` is the display calibration already applied to satellite
  (RRQPE) pixels, for information only.
- The paths are relative to `host`, like the other `radar` paths.

## Frame tokens

```text
{time}-r{frame_version}m{model}               past frame
{time}-n{latest}v{latest_version}m{chain}     nowcast frame
m{model} = m0 | m{YYYYMMDDHHMM}g{grid}c{content}
m{chain} = m0 | m{YYYYMMDDHHMM}h{digest}
```

- `frame_version` is the FrameStore content version of the observation
  (it grows when a late radar region is merged in).
- A nowcast frame is extrapolated from the newest observation; `latest` and
  `latest_version` name it.
- `m{chain}` covers **every** model of the NWP chain, because the nowcast
  blend and its snow decision may sample any of them: the newest run of any
  source (`YYYYMMDDHHMM`, UTC) and an 8-hex digest of every source's version
  (IFS `model_version`; a regional grid's newest run and frame count).
- `m{model}` of past frames is, for now, the IFS model version
  (`ECMWFGrid.model_version`: run, grid version, content version). It is
  being replaced so that past tokens never change after a frame is first
  built (see "Owner decisions").
- `m0` means no model is loaded.

The parts are ordered. When a request does not match the worker's current
token for that time, the server compares them: an older token gets **410**
(the client re-reads metadata), a token the worker has not loaded yet gets
**503** with `Retry-After: 5` (another worker is ahead; retry). Two chain
tokens with the same newest run but different digests cannot be ordered and
get 503: workers converge within one state poll. An observation replaces a
nowcast slot, never the other way round.

## Tiles

```http
GET /v2/radar/data/v1/{frame}/{z}/{x}/{y}.png
```

256 px XYZ Web Mercator tiles, z0 to `max_zoom` (7). Pixel centres are at
`(x + (i + 0.5) / 256, y + (j + 0.5) / 256)` in tile units, exactly as in a
256 px palette tile. Above z7 the client magnifies the z7 parent.

The values are the same geometry a `.../256/{z}/{x}/{y}/{c}/1_1` palette tile
is coloured from (it is cached once for both): regions composited in
priority order, model fill, nowcast blend, noise floor and the server's value
smoothing, but **not** the RGBA blur the palette tiles add after colouring.
The client smooths on the GPU instead.

### Byte layout

8-bit RGBA PNG without `gAMA`, `sRGB`, `iCCP` or `cHRM` chunks.

| Channel | Meaning |
|---|---|
| R | N0Q code `v`; `dBZ = v * 0.5 - 32`; `v = 0` is dry |
| G | Flags, only where `v > 0`: 1 snow, 2 satellite estimate, 4 model fill, 8 nowcast |
| B | 0 |
| A | 255 data (dry included); 0 no data at all, with R = G = 0 |

Alpha is only ever 0 or 255, because browsers un-premultiply canvas pixels:
any other alpha would corrupt R and G on decode. Upload with
`UNPACK_PREMULTIPLY_ALPHA_WEBGL = false` and
`UNPACK_COLORSPACE_CONVERSION_WEBGL = NONE` (or `createImageBitmap` with
`premultiplyAlpha: "none", colorSpaceConversion: "none"`), and sample R with
`NEAREST` before any interpolation of your own: hardware `LINEAR` filtering
would blend codes across the dry/wet edge and across flags.

- **Snow** is the same rain/snow decision the palette tiles use (NWP 2 m
  temperature, or radar-reported phase).
- **Satellite** marks pixels whose value is the satellite estimate (RRQPE),
  i.e. the first region covering the pixel is a satellite region.
- **Model** marks pixels no enabled radar region covers; their value is
  model precipitation converted to dBZ.
- **Nowcast** marks every wet pixel of a nowcast frame.

When no model is loaded, pixels outside radar coverage are no data (A = 0);
with a model they are data (dry or wet).

Uniformly dry tiles and tiles with no data at all are fixed byte strings;
both are a few hundred bytes.

## Colour tables

```http
GET /v2/radar/data/v1/palette/{revision}/{scheme}.png
```

A 256 × 2 RGBA PNG per colour scheme (`colorSchemes[].id`): row 0 is the rain
table, row 1 the snow table, column `v` is the colour of code `v`. These are
the exact tables the palette tiles use, so a client that looks up `v` with
`NEAREST` reproduces the server's colours (before its blur). `revision` is a
hash of every table: editing a table changes the URL instead of serving new
colours under an immutable old one. Take the URL from metadata.

## Cache and errors

| Response | Status | `Cache-Control` |
|---|---|---|
| Data tile or colour table | 200, or 304 for a matching `If-None-Match` | `public, max-age=31536000, immutable`, plus `ETag` |
| Malformed token, a time that was never a frame inside the window, z above `max_zoom`, x/y out of range, unknown scheme, malformed revision | 404 | `no-store` |
| Token replaced by newer content, frame left the window, old palette revision | 410 | `no-store` |
| Token newer than this worker, frame being replaced, no frames loaded, render failure | 503, `Retry-After: 5` where retrying helps | `no-store` |

Data tiles carry `X-Frame-Timestamp` like palette tiles.

## Measured sizes

Production state of 2026-12-04 10:45 UTC (12 past + 12 nowcast frames, IFS
00Z), rendered by this branch in a read-only copy of a production renderer.
Viewport 814 × 610 CSS px; the site requests 512 px palette tiles at
`round(zoom)` (max 7), a data client 256 px tiles at `round(zoom) + 1`
(max 7). Data and palette columns cover the same ground and the same frames.

| View | Palette tiles | Data tiles | Wet ≥ 10 dBZ | Step, palette / data | 24 frames, palette / data | Ratio |
|---|---|---|---|---|---|---|
| Kentucky z7.5 | 4 × z7 | 4 × z7 | 53% | 907 / 97 KB | 20.7 / 2.1 MB | 0.10 |
| Kentucky z5 | 9 × z5 | 36 × z6 | 10% | 703 / 263 KB | 15.8 / 5.7 MB | 0.36 |
| Germany z7.5 | 6 × z7 | 6 × z7 | < 1% | 58 / 9 KB | 1.0 / 0.18 MB | 0.18 |
| Germany z5 | 4 × z5 | 16 × z6 | 1% | 102 / 33 KB | 1.9 / 0.66 MB | 0.35 |

- At the same pixel density (z5 → z6 data) a data tile costs about a third
  of the palette tile: the palette tiles are full RGBA after the blur, the
  data tiles one byte of signal plus sparse flags.
- At z7.5 the data tiles stop at z7, half the palette tile's linear
  resolution (2.8 screen px per data pixel against 1.4), hence 0.10. The
  heaviest data tile was 40 KB (convective z7); a uniformly dry tile is a
  fixed few hundred bytes.
- Rendering a data tile took 13–27 ms at the median and 66 ms at most, on
  two CPUs, with cold geometry.

## Deployment notes

- Renderers serve past frames as soon as they run this version. Nowcast
  frames appear only after the pipeline also runs it: the pipeline records
  which observation a nowcast was extrapolated from (`NowcastStore.anchor`),
  and a renderer without that anchor lists no nowcast data frames.
- The cache key of a data tile contains its token, so stale entries are
  never served; they age out of the tile cache's LRU.
- `RADAR_DATA_FORMAT_VERSION` is also the `v1` path segment. Bump it on any
  change to the byte layout, flags, token grammar or geometry inputs.

## Owner decisions (2026-12-04)

1. **Past frames never change token after they are first built.** The
   model fill is pinned to the frame at first build; the past token is the
   radar frame version plus the version of the fill model(s) actually used.
   An IFS (or regional) update does not re-download the timeline. *Open:*
   which implementation (pinned IFS snapshot per frame, or no model fill in
   past frames) — awaiting the owner's choice after the measured trade-off.
2. **Nowcast tokens carry the versions of every model that fills them**
   (`m{chain}` above). Implemented.
3. **The palette URL keeps its revision segment**,
   `palette/{revision}/{scheme}.png`. Proxies route the whole
   `/v2/radar/data/v1/` prefix.
4. **No z8**, USCOMP included: data tiles stay z0–7 everywhere. Revisit only
   if US traffic becomes significant.
5. **Pipeline and renderers ship together** in one rollout, so nowcast data
   frames appear at once. Clients must work cleanly with no nowcast frames
   (past frames only).
6. **Site proxy route and tile-cache zone** for `/v2/radar/data/v1/` belong to
   the next stage, following the weather data tiles pattern (site
   `backend/web/api/radar.js`, `backend/tile-cache/nginx.conf` zone
   `weather_data`).
