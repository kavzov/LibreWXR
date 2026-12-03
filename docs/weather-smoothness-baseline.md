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

_To be filled after the site change (double buffering fix and ±2 / all-steps
preload)._
