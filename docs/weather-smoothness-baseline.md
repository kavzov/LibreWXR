# Weather map smoothness: baseline

Stage 0 of the smooth weather map work: how the Theweather site behaves with
the current palette-tile API, before any client or server change. The same
probe is rerun after each stage; results go into the "after" sections below.

Measured 3 December 2026 (20:35–21:05 UTC), site `main` 36b65015 served from
the local Docker image, LibreWXR production renderer (IFS run
`2026-12-03T12:00:00Z`, model version `…:g1:c3233`).

## Setup

| Item | Value |
| --- | --- |
| Page | `http://localhost:8788/lithuania/vilnius/vilnius/weathermap` |
| Request path | browser → local site (`/api/radar/*` proxy, Docker on the Mac) → SSH tunnel → VPS LibreWXR |
| Fresh tile through that path | TTFB 140–170 ms (`curl`, not in any cache) |
| Browser | Chromium 156 in the Claude desktop browser pane, DPR 1 |
| Viewport / map canvas | 1440×900 / 814×610 CSS px (embedded map, not fullscreen) |
| Tiles | 512 px WebP palette tiles, `/v2/weather/{field}/{ts}/512/{z}/{x}/{y}/{palette}.webp?v={model_version}` |
| Timeline | 26 native hourly IFS steps; radar 24 frames |
| Cache headers | weather tiles `public, max-age=21600` + ETag (`Vary: Origin`); metadata `no-cache` |

Tool: [weather-smoothness-probe.js](weather-smoothness-probe.js), pasted into the
page. It drives the site slider and reads Resource Timing and MapLibre tile
managers. "network" counts responses with `transferSize > 0`; HTTP-cache hits
are counted separately. Measurements avoid areas and steps that were already in
the browser cache or in a hidden frame slot.

FPS was measured from `requestAnimationFrame` pacing during playback, not with
the DevTools Performance panel (not reachable from the automation). The pane is
capped at ~75 Hz, so this shows dropped frames, not GPU headroom.

## How the site renders a step today

The site does not use `removeLayer` per step (that is only in
`examples/leaflet-weather-fields.html`). MapLibre holds three raster slots:
displayed, fading out, and one prepared step in the playback direction
(`public/js/map.js`, `prepareFrame` / `activatePreparedFrame`). A prepared step
cross-fades in 140 ms.

## Results: step change

Temperature, map zoom 7.5 (tile z8), 6–12 visible tiles. Three fresh areas
(South America, Australia, Sahara/Mongolia), 6 actions each. Times from the
slider `input` event.

| Action | Slot becomes active | All tiles of the step loaded | Requests for the step (network) | Extra requests (preload of the next step) |
| --- | --- | --- | --- | --- |
| Jump to a step that is not prepared | 29–43 ms, **always before its tiles** | 158–400 ms | 6–12 (all network) | 6–12 |
| +1 (prepared step) | 5–9 ms | 5–9 ms | 0 | 6–12 (network) |
| −1 (previous step still in a slot) | 5–8 ms | 5–8 ms | 0 | 0 |
| −3 (not prepared) | 32–36 ms, before its tiles | 166–350 ms | 6–12 | 0–12 |

Low zoom, map zoom 3 (globe, tile z3, 10 tiles):

| Action | Active | Loaded | Requests (network) | Bytes to idle |
| --- | --- | --- | --- | --- |
| Jump (not prepared) | 29–39 ms, before its tiles | 547–663 ms | 10 + 10 preload | ≈ 2.9 MB |
| +1 (prepared) | 6 ms | 6 ms | 0 + 10 preload | ≈ 1.5 MB |

Key finding: **a step that is not prepared starts its cross-fade 30–40 ms
after the slider moves, while MapLibre still reports its source as not loaded**
(`tileManager.loaded() === false`, no tile decoded). The old step fades out
over 140 ms and the new one appears tile by tile over the next 130–600 ms. This
is the visible flicker. Cause: `handleFrameSourceData` trusts a `sourcedata`
event with `isSourceLoaded: true` that arrives right after `setTiles()`, before
the source has requested the new URL's tiles; the generation check
(`loadId`) does not catch it because the event is emitted after the increment.

Only the next step in the playback direction is ever prepared. Any other step,
and every step backwards (for weather fields the prepared direction is always
+1), goes to the network.

## Results: pan and zoom

Temperature at 60° N 40° E, map zoom 7.5. Slots before the test: displayed 18,
prepared 19, and a stale slot still holding step 5.

| Action | Displayed step complete | Map idle | Requests (all network) | By step |
| --- | --- | --- | --- | --- |
| Pan 400 px | 172–226 ms | 626 ms | 9 | shown 3, prepared 19: 3, **stale 5: 3** |
| Zoom +1 (z8.5) | 600 ms | 1243 ms | 27 | 9 / 9 / 9 |
| Zoom +1 (z9.5) | 571 ms | 932 ms | 36 | 12 / 12 / 12 |
| Zoom −3 (z6.5) | 1412 ms | 1854 ms | 36 (414 KB) | 12 / 12 / 12 |

Every hidden slot keeps loading tiles for the new view, because hidden slots are
only set to `raster-opacity: 0`. A third of pan/zoom traffic is spent on a step
that nobody asked for.

## Results: playback

12 s of playback, map zoom 7.5, 650 ms per step.

| Layer | FPS (rAF) | p95 / max frame | Frames > 50 ms | Steps shown | Buffering | Requests (network) | Transferred |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Temperature | 75 | 14 / 15 ms | 0 | 17 | 0 ms | 204 (48) | 323 KB |
| Wind speed (+ vectors) | 75 | 14 / 15 ms | 0 | 17 | 0 ms | 192 (192) | 1985 KB |
| Radar | 75 | 14 / 15 ms | 0 | 17 | 0 ms | 192 (192) | 206 KB |

Frame pacing does not drop: MapLibre composites at most three raster layers.
Playback rarely waits because each step's next step loads during the 650 ms
interval; when tiles are slow, the cross-fade starts before the step is loaded
(the same premature-ready path as above).

## Results: tile weight per screen

Encoded bytes of the tiles MapLibre renders for one step in the 814×610 view.

| Layer | Map zoom | Tiles | Size |
| --- | --- | --- | --- |
| Temperature | 7.5 (Vilnius) | 12 | 91 KB |
| Temperature | 5 | 6 | 344 KB |
| Temperature | 3 (globe) | 11 | 1404 KB |
| Temperature | 1.5 (globe) | 11 | 1603 KB |
| Wind speed (with vectors) | 7.5 | 12 | 139 KB |
| Radar | 7.5 | 12 | 13 KB |
| Radar | 5 | 6 | 162 KB |

At low zoom a full 26-step weather timeline in palette tiles is ≈ 35–40 MB per
screen. This is the main argument for numeric data tiles plus one global
texture per step for z0–2 (stage 2).

## Assumptions and limits

- The Mac path adds the local site proxy and an SSH tunnel; production adds
  Caddy and the public network instead. Absolute times differ; request counts,
  ordering and the premature cross-fade do not.
- Server-side caches were not cleared; the "jump" rows still include LibreWXR
  rendering of tiles nobody had requested before (TTFB 130–510 ms).
- One browser, DPR 1, no CPU or network throttling. Mobile numbers come at the
  final measurement.

## After stage 1

Measured 3 December 2026 (21:40–22:30 UTC) with the same probe, viewport and
request path. Site branch `feature/weather-data-tiles`, commit f326d5bb
("Show weather map steps only when loaded and prefetch neighbours"); same
LibreWXR renderer and IFS run.

What changed in the site (client only, no API change):

- A frame slot becomes active only when MapLibre still reports its source
  loaded two paints after the signal (`isSourceLoaded`); map `idle` re-checks
  it when a tile fails. The stale `sourcedata` event no longer starts a
  cross-fade onto an empty slot.
- Slots that are neither displayed, fading nor prepared get
  `visibility: none` and stop loading tiles on pan and zoom.
- After the displayed step is complete, the browser HTTP cache is warmed with
  the tiles MapLibre shows, for ±2 native steps (playback direction first), or
  for the whole timeline at tile zoom ≤ 3 (not with Save-Data or 2g/3g).
  At most 400 requests and 16 MB per plan, 3 at a time, low priority; moving
  the map, changing the layer or leaving the page cancels it.
- The slider already selected only native steps (`Math.round` on the index of
  the metadata list); kept as is.

### Step change (temperature, map zoom 7.5)

Four fresh areas (Canada, Zambia, India, Venezuela).

| Action | Before: active | Before: complete | After: active = complete | After: network for the step |
| --- | --- | --- | --- | --- |
| Jump to an unprepared step | 29–43 ms, **empty** | 158–400 ms | 211–545 ms, never empty | 6–9 of 6–9 |
| +1 (prepared step) | 5–9 ms | 5–9 ms | 7–8 ms | 0 |
| +1 again (was ±2 prefetch) | 5–9 ms | 5–9 ms | 8–10 ms | 0 |
| −1 (step still in a slot) | 5–8 ms | 5–8 ms | 20–22 ms | 0 |
| −3 (was ±2 prefetch) | 32–36 ms, empty | 166–350 ms | 32–35 ms | 0 (cache) |

A cold jump now keeps the old step on screen until the new one is complete
(no blank cross-fade); its latency is the tile latency. The −1 time grows from
~6 ms to ~20 ms because a resident hidden slot is re-shown and confirmed after
two paints instead of trusting its old state.

### Low zoom (map zoom 3, tile z3, 12–14 tiles per step)

| | Before | After |
| --- | --- | --- |
| Jump to a step outside the prefetch | 547–663 ms, empty cross-fade | 569 ms, never empty |
| Step inside the prefetch | — | 67–96 ms, 0 network |
| Step at the edge of the byte budget | — | 352 ms (1 of 14 tiles from network) |
| Prefetch after the view settles | none | 110–146 requests, 15.5–15.8 MB, 7.5–10 s, 10–11 steps around the shown one |

The first version prefetched the whole low-zoom timeline (26 × 13 tiles,
338 requests, 36.4 MB, ≈ 24 s). The browser pane's HTTP cache then evicted the
steps fetched first: of 26 steps only the last 16 were still cached and step 7
went back to the network. Hence the 16 MB budget, nearest steps first. A full
low-zoom timeline is stage 2's job (numeric tiles and one global texture per
step for z0–2).

### Pan and zoom (temperature, map zoom 7.5)

| Action | Before: requests by step | After: MapLibre requests | After: total in the window |
| --- | --- | --- | --- |
| Pan 400 px | shown 3, prepared 3, stale 3 | shown 2–6, prepared 2–6, **no stale step** | 7–17 (rest = ±2 prefetch after idle) |
| Zoom +1 | 9 / 9 / 9 (27) | 9–12 / 9–12 | 22–32 |
| Zoom −3 | 12 / 12 / 12 (36), shown complete 1412 ms | 9–12 / 9–12, shown complete 453–919 ms | 20–28 |

The traffic MapLibre needs for the view drops by a third; the remaining
requests are the deliberate ±2 prefetch, which starts only at map `idle` and
is cancelled by the next movement.

### Playback (12 s, map zoom 7.5, 650 ms per step)

| Layer | FPS (rAF) | p95 / max frame | Frames > 50 ms | Steps shown | Empty activations | Buffering | Requests (network) | Transferred |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Temperature (Japan) | 75 | 14 / 27 ms | 0 | 18 | 0 | 0 ms | 451 (193) | 5546 KB |
| Temperature (Spain) | 75 | 14 / 27 ms | 0 | 18 | 0 | 0 ms | 227 (83) | 2108 KB |
| Wind speed (+ vectors) | 75 | 14 / 15 ms | 0 | 18 | 0 | 0 ms | 226 (89) | 2521 KB |
| Radar (Germany) | 75 | 14 / 15 ms | 0 | 17 | 0 | 0 ms | 426 (212) | 9843 KB |

Frame pacing is unchanged at the pane's ceiling. Requests now include HTTP-cache
hits for steps the prefetch had already fetched. Bytes depend on the area and
on the current weather (the baseline radar run was over clear Vilnius), so
compare request counts, not kilobytes.

### Tile weight

Unchanged: stage 1 does not touch the server or the tile format (see the table
above).

### Assumptions recorded in stage 1

- "All steps at low zoom" means tile zoom ≤ 3 and is bounded by the 16 MB
  budget. The embedded Chromium cache evicted after ≈ 20 MB; desktop Chrome
  usually keeps more, but its size is not observable from the page.
- MapLibre has no public tile cover. The prefetch takes the displayed slot's
  tiles from the tile manager of the pinned MapLibre 6.1.0 build and falls
  back to a Web Mercator cover of `getBounds()`.
- The site's startup budget left 107 bytes for `map.js`, which is preloaded
  at startup. The new logic lives in a lazy module loaded with MapLibre;
  `map.js` grows by 74 bytes.
- FPS is still rAF pacing in the desktop browser pane, not the DevTools
  Performance panel.

## After stage 3

Measured 4 December 2026 (06:30–08:20 UTC). Site branch
`feature/weather-data-tiles` with the stage 3 WebGL client (539530fa, 9211b1f7, 32f6c4d9, 27e07680); LibreWXR from this
fork's branch `feature/weather-data-tiles` (fdc892a), IFS run
`2026-12-04T00:00:00Z`, data format v1, data tiles z0–6 (256 px), global
texture 1440×720 for z0–2, 26 hourly steps.

| Item | Stage 0/1 | Stage 3 |
| --- | --- | --- |
| Request path | browser → local site proxy → SSH tunnel → VPS LibreWXR | browser → local site proxy → LibreWXR on the Mac (the VPS has no `/v2/weather/data/…` yet) |
| Map canvas | 814×610 CSS px | 1144×858 CSS px (the embedded map is wider in the current layout; ≈ 2× the area) |
| Network estimate | as reported | `navigator.connection.effectiveType` pinned to `4g` (the pane flips between 3g and 4g; 3g turns the warm-up off) |
| Scalar rendering | palette WebP tiles in three raster slots | MapLibre custom layer, numeric tiles decoded in a worker |

The worker's downloads are not in the page's Resource Timing, so the probe
reads `downloads` / `downloadedBytes` from the layer's stats; "page tiles"
counts palette tiles the page itself requested (0 everywhere: the rasters are
not used while the GL layer draws).

What changed in the site:

- Scalar fields draw through a MapLibre custom layer in the same WebGL
  context. Values are decoded from uint16 tiles (NEAREST + bilinear in the
  shader), coloured with a 1D palette texture from metadata, and mixed between
  two native steps; the slider is continuous.
- A worker downloads and decodes the tiles: the shown bracket and ±2 steps are
  decoded (±1 on phones), further steps stay compressed in the worker within
  32 MB (8 MB on phones, none with Save-Data or 2g/3g). When a view needs more
  than 20 tiles below zoom 4, one global texture per step is used instead.
- Wind speed draws particles with fading trails on ping-pong framebuffers.
- The hover value comes from the decoded data; `point.json` only where no
  data is loaded.
- 410 re-reads metadata, 503 waits for `Retry-After`. WebGL errors fall back
  to the palette rasters.

### Step change (temperature, map zoom 7.5)

Two fresh areas (Venezuela at 60° W 6° N and 66° W 7° N), the same six
actions as before.

| Action | Stage 0: complete | Stage 1: complete | Stage 3: drawn | Stage 3: network |
| --- | --- | --- | --- | --- |
| Jump to a step outside ±2 | 158–400 ms (empty cross-fade at 29–43 ms) | 211–545 ms | 22–24 ms | 0 |
| +1 | 5–9 ms | 7–8 ms | 22–24 ms | 0 |
| +1 again | 5–9 ms | 8–10 ms | 22–24 ms | 0 |
| −1 | 5–8 ms | 20–22 ms | 22–24 ms | 0 |
| −3 | 166–350 ms | 32–35 ms | 22–24 ms | 0 |
| Prefetch after the view settles | none | ±2 steps at map idle | 1.4 s, all 26 steps | 104 tiles, ≈ 1.9 MB |

"Drawn" is the first animation frame whose draws all use the step's own tiles
(the probe's `exact`), one or two frames after the input event. Every step is
decoded or warm before the user asks for it.

Continuous scrub (slider 0 → 25 → 0 by 0.05 step per frame): 1001 frames,
75 fps, p95 and max frame 14 ms, 501 distinct positions drawn, 0 downloads.

### Low zoom

| | Stage 0 | Stage 1 | Stage 3 |
| --- | --- | --- | --- |
| Map zoom 3 (globe), step outside the prefetch | 547–663 ms, empty cross-fade | 569 ms | — (all steps prefetched) |
| Map zoom 3, step change | — | 67–96 ms inside the prefetch | 16–25 ms, far jump 70–98 ms (decode of a compressed step), 0 network |
| Prefetch after the view settles | none | 110–146 requests, 15.5–15.8 MB, 10–11 steps | 26 requests, 17.8 MB, **all 26 steps**, 1.75 s |
| Map zoom 1.5 afterwards | — | — | 0 requests (same global texture) |

Before the 20-tile rule, map zoom 3 over Australia used 24 z4 data tiles:
233 requests and 7.8 MB covered only ≈ 10 steps, so a full timeline would
have cost ≈ 21 MB. One global texture per step is cheaper and covers every
zoom ≤ 2 as well.

### Pan and zoom (temperature, 60° N 40° E, map zoom 7.5)

| Action | Before: shown step complete | Stage 3: drawn | Stage 3: settled | Stage 3: network |
| --- | --- | --- | --- | --- |
| Pan 400 px | 172–226 ms (stage 0) | 11–61 ms | 412–463 ms | 0, 26 tiles (289 KB), 0 |
| Zoom +1 (8.5, 9.5) | 571–600 ms (stage 0) | 10 ms | — | 0 (data tiles stop at z6; the same tiles are magnified) |
| Zoom −3 (6.5) | 453–919 ms (stage 1) | 87 ms | 894 ms | 156 tiles, 1.9 MB (9 tiles × 26 steps, incl. warm-up) |

### Playback (12 s, map zoom 7.5, 650 ms per step)

| Layer | FPS (rAF) | Map renders/s | p95 / max frame | Frames > 50 ms | Steps shown | Network |
| --- | --- | --- | --- | --- | --- | --- |
| Temperature (Spain), stage 1 | 75 | — | 14 / 27 ms | 0 | 18 | 227 requests, 2108 KB |
| Temperature (Spain), stage 3 | 75 | 75 | 14 / 54 ms | 1 | 18 | 0 |
| Wind (+ vectors), stage 1 | 75 | — | 14 / 15 ms | 0 | 18 | 226 requests, 2521 KB |
| Wind with particles, stage 3 | 75 | 75 | 14 / 15 ms | 0 | 17 | 0 |

The map now redraws every frame during playback (time is interpolated between
steps); the pane's 75 Hz ceiling still holds, with one 54 ms frame in the
temperature run.

### Hover, field and theme

| Action | Before | Stage 3 |
| --- | --- | --- |
| Value under the cursor | 500 ms rest + `point.json` round trip | 0.4–1.0 ms in the same `pointermove`, 0 `point.json` |
| Switch to wind speed | palette tiles for the new layer | shown 72 ms, all tiles 111 ms, warm-up done 1.2 s; 208 tiles, 3.7 MB (speed + vectors for particles, all steps) |
| Switch to dewpoint | palette tiles for the new layer | shown 57 ms; warm-up done 0.76 s; 104 tiles, 2.0 MB |
| Back to temperature | palette tiles again (HTTP cache) | 9 ms, 0 network |
| Theme switch | the wind layer redraws its rasters | 0 network |
| Unit switch | — | 0 data tiles (the radar catalog `weather-maps.json` is re-read, as before) |

### Bytes per screen (1144×858 view, numeric tiles)

| Map zoom | Tiles | Per step | All 26 steps | Stage 0 palette per step (814×610) |
| --- | --- | --- | --- | --- |
| 7.5 | 4 (z6) | ≈ 75 KB | 1.9 MB | 91 KB |
| 5 | 35 (z6) | ≈ 630 KB | 16.3 MB | 344 KB |
| 3 (globe) | global | ≈ 680 KB | 17.8 MB | 1404 KB |
| 1.5 (globe) | global (shared with z3) | 0 after z3 | 0 after z3 | 1603 KB |

Lossless uint16 tiles weigh more than lossy palette WebP for the same pixels
(map zoom 5), but one download serves every palette, unit, theme and hover,
and at low zoom the global texture halves the full timeline (≈ 35–40 MB in
palette tiles before).

### Mobile (375×812 emulation, DPR 2, coarse pointer)

Small-device budgets apply (±1 step, 8 MB compressed warm-up, 20 MB decoded).
The map pixel ratio is capped at 1.5 (canvas 523×727 device px for a 349×485
CSS px map). Wind with particles: 75 fps, p95 14.3 ms, max 14.4 ms. The pane
emulates the viewport and touch, not a phone CPU or GPU: the 30–45 fps target
on mid-range Android remains to be checked on a device.

### Lifecycle checks

- A forced WebGL error in `render` removes the layer, closes the worker and
  shows the palette rasters for the same step; the slider snaps back to
  native steps.
- Changing city on the same map keeps the layer and its data (0 new requests
  for overlapping tiles).
- Leaving the map page removes the layer, terminates the worker and frees the
  GL resources; returning draws the field again.
- The worker test covers `Retry-After` on 503, 410 reporting and download
  counters (`scripts/test_map_weather_data.mjs` in the site).

### Assumptions recorded in stage 3

- Measured against LibreWXR on the Mac (no SSH tunnel): absolute latencies
  are lower than through the VPS; request counts and bytes are not.
- `effectiveType` was pinned to `4g` during the measurements; with the pane's
  real 3g estimate the warm-up is off and only ±2 steps are decoded.
- The time label and the pinned value stay on the nearest native step; only
  the picture is interpolated.
- Particles replace the server's wind arrows; with `prefers-reduced-motion`
  the raster arrows stay.
- FPS is rAF pacing in the desktop browser pane (75 Hz ceiling), not the
  DevTools Performance panel.
