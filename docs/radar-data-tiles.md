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
      "content_revision": 2,
      "nodata": "alpha-zero",
      "rrqpe_dbz_offset": 0.0,
      "frames": [
        {"time": 1796377500, "frame": "1796377500-k1r2m202612040600g1c3", "period": "past"},
        {"time": 1796378700, "frame": "1796378700-k1n1796378100v1m202612040600g1c3",
         "period": "nowcast"}
      ],
      "motion": {
        "url_template": "/v2/radar/data/v1/motion/{frame0}/{frame1}/{z}/{x}/{y}.png",
        "tile_size": 64, "unit_tile_size": 256,
        "encoding": "int8-rg", "scale": 0.25, "bias": 128,
        "minimum": -31.75, "maximum": 31.75,
        "nodata": "alpha-zero", "components": ["dx", "dy"]
      }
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
- `content_revision` names the content rules inside format v1 (see
  "Content revisions"). Absent means 0.
- `rrqpe_dbz_offset` is the display calibration already applied to satellite
  (RRQPE) pixels, for information only.
- `motion` describes motion tiles (below); it is `null` when the pipeline
  keeps no flows (`LIBREWXR_RADAR_MOTION_RING_SIZE=0`, or neither nowcast nor arrow
  flows enabled).
- The paths are relative to `host`, like the other `radar` paths.

## Frame tokens

```text
{time}-{rev}r{frame_version}m{model}               past frame
{time}-{rev}n{latest}v{latest_version}m{chain}     nowcast frame
{rev}     = k{content_revision} | (empty: revision 0)
m{model} = m0 | m{YYYYMMDDHHMM}g{grid}c{content}
m{chain} = m0 | m{YYYYMMDDHHMM}h{digest}
```

- `k{content_revision}` is the content revision the tile was drawn with
  (see "Content revisions"). Tokens of revision 0 have no `k` part.
- `frame_version` is the FrameStore content version of the observation
  (it grows when a late radar region is merged in).
- A nowcast frame is extrapolated from the newest observation; `latest` and
  `latest_version` name it.
- `m{chain}` covers **every** model of the NWP chain, because the nowcast
  blend and its snow decision may sample any of them: the newest run of any
  source (`YYYYMMDDHHMM`, UTC) and an 8-hex digest of every source's version
  (IFS `model_version`; a regional grid's newest run and frame count).
- `m{model}` of a past frame is the IFS version **pinned to that frame**
  when it was first built (`ECMWFGrid.model_version`: run, grid version,
  content version; see "Pinned model fill"). An IFS update does not change
  it. A frame not pinned yet (no IFS loaded, or a pipeline older than the
  renderer) carries the live IFS version until it is pinned.
- If regional models join the NWP chain, they are not pinned: the past
  model part then takes the `m{chain}` form over the pinned IFS version
  plus the live regional versions, so a regional update changes past
  tokens. Production runs IFS alone.
- `m0` means no model is loaded.

The parts are ordered, the content revision first: a token of a lower
revision is older content whatever its other parts say. When a request does not match the worker's current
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
| G | Flags. Wet pixels (`v > 0`): 1 snow, 2 satellite estimate, 4 model fill, 8 nowcast. Dry pixels: only 2 or 4, where no radar region covers the pixel (content revision 1; 0 before) |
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
- **Coverage** (content revision 1): satellite and model flags are on every
  valid pixel, dry ones included, so `G & 6 != 0` (or A = 0) means "no
  ground radar here". A client can draw a radar coverage mask from this
  alone. Snow and nowcast stay on wet pixels only. Provenance is decided
  per frame from the regions that have data in it: a radar region missing
  from a frame leaves its ground to the satellite or the model in that
  frame. A nowcast frame carries the regions of the observation it was
  extrapolated from.
- **Coverage edge** (content revision 2): a station region's coverage is
  a circle sampled from a bilinear distance field, so its edge is a smooth
  curve rather than 0.05° steps. A region may have a shorter range where
  the model expects snow (OPERA: `LIBREWXR_OPERA_SNOW_RANGE_KM`, 150 km).
  There the coverage follows the frame's model snow mask, so the edge
  between radar and satellite or model moves with the snow from frame to
  frame. Compositing, the model fill and the flags use the same mask.

When no model is loaded, pixels outside radar coverage are no data (A = 0);
with a model they are data (dry or wet).

### Pinned model fill

The model fill of a past frame (model pixels, and the rain/snow decision
everywhere) comes from an IFS copy taken when the frame was first built,
not from the IFS run loaded now:

- Just before each state snapshot, the pipeline copies, for every frame
  that has none yet, the IFS precipitation field and snow fraction of the
  timestep nearest the frame (the one the renderer would sample; with
  IFS interpolated at the radar cadence, the frame's own time) into
  `{ts}_ifspin_{model}_{source_time}_precip.dat` (uint8) and
  `..._snowratio.dat` (uint8, 0 = rain, 255 = snow; pins written before
  the snow fraction was stored have a boolean `..._snow.dat` instead and
  keep the nearest-cell rain/snow lookup) next to the frame's region files: 2 × 6.5 MB per frame, about
  195 MB for 12 + 3 grace frames. The files are written once and removed
  with the frame by the existing sweeps (they share the `{ts}_` prefix).
- The frame's state entry names the copy (`model`: token, source time and
  both memmap descriptors), so render workers open it read-only and the
  state generations hardlink it like the region files.
- A restarted pipeline reopens the copies on disk for the frames it
  restores instead of taking new ones.
- Data tiles of a pinned frame sample an `ECMWFGrid` view holding only
  that copy; their geometry is cached under the pin and skips the
  precipitation mask (which describes the live model). It is therefore not
  shared with the palette tiles of the frame.
- Nowcast frames are not pinned: `m{chain}` already names every model they
  sample.

Two consequences, accepted by the owner:

- **Data and palette tiles of one past frame can differ after an IFS
  update.** Palette tiles keep sampling the live IFS (they are re-rendered
  on a model update, as before); data tiles keep the copy.
- **Regional models enter past tokens unpinned** if they are enabled
  later (see "Frame tokens"): only IFS is copied.

Uniformly dry tiles (one per coverage flag value: covered, satellite,
model) and tiles with no data at all are fixed byte strings; each is a few
hundred bytes. A dry tile across a coverage edge is encoded per tile; its
G plane is two flat areas and compresses to about the same size.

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

## Motion

```http
GET /v2/radar/data/v1/motion/{frame0}/{frame1}/{z}/{x}/{y}.png
```

How far each point of data tile `z/x/y` moves from `frame0` to `frame1`, so
a client can advect both frames towards each other between them instead of
cross-fading two copies of a moving cell. `frame0` and `frame1` are two
neighbouring entries of `frames` (older first); z0–7 like data tiles.

- **Layout.** `tile_size` (64) px square RGBA PNG over the ground of data
  tile `z/x/y`, sampled at pixel centres. R is the eastward, G the
  southward displacement in pixels of a `unit_tile_size` (256) px data tile
  of the same zoom: `(byte − bias) × scale`, step 0.25 px, ±31.75 px (about
  ±4,000 km at z0, ±31 km at z7). A longer vector is shortened along its
  own direction, like `wind_uv`. A = 255 where the motion is known, A = 0
  where a radar region has no flow for this pair (treat as unknown: fall
  back to a cross-fade). Outside radar regions the model fill does not
  move: zero, A = 255.
- **Source.** The vectors are the pipeline's per-region optical flows, the
  same the nowcast extrapolates with (Farneback, 200 km/h clamp), not the
  palette motion tiles. Each nowcast cycle keeps its flows in a ring of the
  last `LIBREWXR_RADAR_MOTION_RING_SIZE` (12) cycles, reduced to
  `LIBREWXR_RADAR_MOTION_RING_DIM` (256) px on the longest side as float16 memmaps
  in the nowcast directory, keyed by the newer frame and its content
  version. A cycle that catches up several frames records the newest flow
  for each; a restarted pipeline reloads the ring from the last `state.json`. RRQPE keeps 1000 px and measures its flow on a 4500 px grid
  (`RegionDef.motion_ring_dim`, `flow_target_dim`): on its 9000 px global
  grid the shared 1000/256 px made the motion ~30 % short. A tile maps the stored region flow into Web Mercator tile pixels
  (the full Jacobian of the region grid, so LAEA and transverse Mercator
  regions turn correctly); no optical flow runs per request.
- **Which flow.** A past pair takes the flow recorded when `frame1` was the
  newest observation. The flow is scaled by the span between the region's
  observation times in the two frames, not by the frame step: a source
  that repeats its product in the next frame moves by zero there (A = 255),
  and the next new product moves by its whole span. RRQPE scans every
  600 s (the Meteosat part of the blend changes every 15 minutes), so its
  frames are rebuilt between scans and dated at their own slots: every
  RRQPE pair moves by one frame step (see `rrqpe-rollout.md`). A region
  without observation times in both frames uses the frame step.
  A pair ending in a nowcast frame takes the flow its anchor was
  extrapolated with, scaled by the step.
- **Range.** At z7 a 600 s span stays inside ±31.75 px up to about 130 km/h
  at 55° N. A source that misses a product can make one pair span
  900–1,200 s; in a strong flow its vectors then reach the limit and are
  shortened.
- **Immutability.** The ring never rewrites an entry for the same frame
  content, and it only ever records the pipeline's newest frame. A merge
  into the newest frame changes its token, and the next cycle replaces its
  entry (503 in between). Once a newer past frame exists, a frame's entry
  is final for the regions it has: a merge into it changes only its token,
  and the entry serves the new token too. A merge that brings a region the
  entry lacks (a late source filled in after an outage) gives the entry
  that region's flow from the next cycle, under the new version; until
  then the tiles that region covers answer 503, so no immutable tile keeps
  it at A = 0. Responses are immutable like data tiles.

## Cache and errors

| Response | Status | `Cache-Control` |
|---|---|---|
| Data tile or colour table | 200, or 304 for a matching `If-None-Match` | `public, max-age=31536000, immutable`, plus `ETag` |
| Malformed token, a time that was never a frame inside the window, z above `max_zoom`, x/y out of range, unknown scheme, malformed revision | 404 | `no-store` |
| Token replaced by newer content, frame left the window, old palette revision | 410 | `no-store` |
| Token newer than this worker, frame being replaced, no frames loaded, render failure | 503, `Retry-After: 5` where retrying helps | `no-store` |
| Motion: frames not neighbours, pair older than the ring, motion disabled | 404 | `no-store` |
| Motion: the pipeline has not recorded this pair's flow yet, `frame1` is the newest past frame and its entry holds another version of it, or a region merged into `frame1` after its entry has no flow yet | 503, `Retry-After: 5` | `no-store` |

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

- Pipeline and renderers ship in one rollout (decision 5). Renderers serve
  past frames as soon as they run this version. Nowcast frames and pinned
  past frames appear only after the pipeline also runs it: the pipeline
  records which observation a nowcast was extrapolated from
  (`NowcastStore.anchor`) and writes the IFS copies. Without the pipeline,
  renderers list no nowcast data frames, and past frames carry the live
  IFS version (an IFS update then changes their tokens).
- The first snapshot after the pipeline starts writes the IFS copies of
  every retained frame at once (about 195 MB); later cycles write one or
  two frames. Only the pipeline (`librewxr.data_pipeline`) pins; the legacy
  single-process mode does not.
- The cache key of a data tile contains its token, so stale entries are
  never served; they age out of the tile cache's LRU.
- The motion ring ships with the pipeline: renderers of this version serve
  motion tiles only for pairs the pipeline has recorded (503 until then,
  404 for pairs older than the ring). Ring files go with the nowcast
  directory's orphan pruning after each snapshot.
- Frames often get merged content after their cycle (a region filled in by
  the next fetch), which bumps their token. The pipeline records only its
  newest frame, so the entry of every frame but the newest past one is
  final and serves any version of it (same bytes for the new token). This
  matters because the state dump that brings a cycle's frames can land
  minutes before the one that brings its ring entry (the merge triggers a
  dump before the nowcast finishes): the ring then still ends at the
  previous, already merged frame. Only the newest past frame answers 503
  for another version, and the pair ending at it is 503 until its entry
  arrives.
- `RADAR_DATA_FORMAT_VERSION` is also the `v1` path segment. Bump it on any
  change that a v1 client cannot ignore: the byte layout, the meaning of a
  flag bit, the token grammar of existing parts or the geometry inputs.
  Bumping it breaks proxies that route only `/v2/radar/data/v1/` and
  clients that accept only `format_version: 1`.
- `RADAR_DATA_CONTENT_REVISION` (the `k` token part and
  `content_revision`) covers additive changes that v1 clients can ignore.
  Bump it whenever the bytes of a frame change for the same frame content,
  so the new tiles get new URLs and never mix with cached immutable ones.

## Content revisions

| Revision | Since | Change |
|---|---|---|
| 0 | format v1 | Flags only on wet pixels |
| 1 | 2026-12 | Satellite/model flags on dry pixels too (radar coverage mask); `k1` in every token |
| 2 | 2026-12 | Smooth coverage edge; OPERA covers 150 km instead of 200 km where the model expects snow; `k2` in every token |

Revision 1 rollout notes:

- A v1 client that reads only the snow bit and alpha (the site before the
  coverage mask) draws revision 1 tiles exactly as revision 0 tiles: dry
  stays dry, the snow bit is unchanged.
- The `k1` part changes every token at once, past frames included (their
  pinned IFS part stays). Tiles of revision 0 stay in caches under the old
  URLs; requests for them get 410 (older content), and the client re-reads
  metadata. One extra metadata reload per open map at deploy time.
- Renderers of two revisions behind one router answer each other's tokens
  with 410 (older) or 503 (newer), as for a model update. Roll all
  renderers together; the router itself has no radar data code.
- Motion tiles keep their bytes; their URLs change with the frame tokens.
- A client must draw a coverage mask only when `content_revision >= 1`:
  with revision 0 a dry pixel says nothing about coverage.
- Cost: dry tiles that touch uncovered ground are no longer the shared
  constant tile. They are rendered once per frame and cached like wet
  tiles (provenance is cached per tile and region set).

Revision 2 rollout notes:

- No client change: revision 2 keeps the meaning of every flag. A client
  that draws the coverage mask from `G & 6` (revision >= 1) shows the
  smooth edge and the snow ring as they come.
- The `k2` part changes every token, as `k1` did: one extra metadata
  reload per open map at deploy time, revision 1 tokens get 410.
- The coverage mask cache (`masks/`, format 2) gains a `<region>.margin.dat`
  float32 field per region. Format 1 caches are rebuilt on the first start
  (seconds; then persisted).
- Cost: tiles that touch a snow ring read the model snow mask once more
  per frame (data tiles: for the flags; palette tiles reuse it for the
  snow colours). Other tiles are unchanged, and their snow-free provenance
  stays cached.
- Motion vectors (`radar_motion`) and the nowcast feather keep the full
  range: a region's own motion field is still estimated over its 200 km.

## Owner decisions (2026-12-04)

1. **Past frames keep their token after they are first built.** Chosen
   implementation (option 1', "pin IFS"): the pipeline copies the IFS
   precipitation and snow mask of the nearest timestep into each new
   frame, data tiles of past frames are drawn from that copy, and the past
   token is `{ts}-r{frame_version}m{IFS run of the copy}`. Implemented; see
   "Pinned model fill" for the two accepted consequences (data and palette
   tiles of a past frame can differ after an IFS update; regional models
   would join past tokens unpinned). Ships in the same pipeline+renderers
   rollout as nowcast data frames.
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
