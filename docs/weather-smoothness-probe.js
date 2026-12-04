// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Browser probe for docs/weather-smoothness-baseline.md.
// Paste into the DevTools console (or an automation javascript tool) on a
// Theweather map page such as /lithuania/vilnius/vilnius/weathermap.
// It drives the site's own slider and map, reads the site's exported mapState
// and MapLibre's tile managers, and reports Resource Timing per action.
// The import URL must match the site's current map.js query version, or the
// probe gets a second module instance without the live map.
//
//   const w = window.__wx;
//   await w.selectLayer("temperature_2m");
//   await w.roundAt(100, 46, 4, 12);   // fresh area: jump, +1, +1, -1, -3, jump
//   await w.moves(40, 60);             // 3 pans of 400 px, zoom +1, +1, -3
//   await w.fps(12000);                // playback frame pacing and traffic
//   await w.weigh("temperature_2m", 7.5);
//
// Pick areas and step indices that are not already in the browser HTTP cache
// or in one of the site's hidden frame slots; `roundAt` prints slot indices.
//
// Stage 3 (WebGL layer on numeric data tiles). A Web Worker downloads the data,
// so its requests are missing from the page's Resource Timing; the layer
// reports them in map.getLayer("theweather-weather-gl").implementation.stats.
//
//   await w.selectLayer("temperature_2m");
//   await w.glRoundAt(100, 46, 4, 12);  // the same six step actions
//   await w.glScrub();                  // continuous slider drag over all steps
//   await w.glMoves(40, 60);            // the same pans and zooms
//   await w.glFps(12000);               // playback (wind: with particles)
//   await w.glHover();                  // value under the cursor
//   await w.glSwitch("dewpoint_2m");    // another field
//   await w.glQuiet(() => w.theme());   // repaint without data: theme, units
//   await w.glWeigh(7.5, 100, 46);      // bytes for a fresh view, all steps

window.__wx = await (async (mapModule = "/js/map.js?v=20261129-4") => {
  const { mapState: s } = await import(new URL(mapModule, location.href).href);
  const map = s.map;
  if (!map) throw new Error("open the map first");
  performance.setResourceTimingBufferSize(20000);

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const tsOf = (name) => (name.match(/\/(\d{10})\//) || [])[1];
  const frames = () => (["radar", "clouds"].includes(s.layer) ? s.frames[s.layer] : s.weather.frames);
  const network = (entries) => entries.filter((e) => e.transferSize > 0);
  const kb = (entries) => Math.round(network(entries).reduce((a, e) => a + e.encodedBodySize, 0) / 1024);
  const tiles = (from, to = Infinity) => performance.getEntriesByType("resource").filter((e) => (
    e.name.includes("/api/radar/") && /\.(png|webp)(\?|$)/.test(e.name)
    && e.startTime >= from && e.startTime <= to
  ));
  const manager = (slot) => map.style.tileManagers[slot.sourceId];
  const waitIdle = () => new Promise((resolve) => {
    map.once("idle", () => resolve(performance.now()));
    setTimeout(() => resolve(null), 30000);
    map.triggerRepaint();
  });
  const settle = async () => { await waitIdle(); await sleep(400); };
  const slots = () => [s.overlay, s.preparedOverlay, s.fadingOverlay].map((slot) => slot?.index ?? null);

  async function selectLayer(name) {
    document.querySelector(`#map-actions-menu-panel [data-layer="${name}"]`)?.click();
    await sleep(100);
    await settle();
    return s.layer;
  }

  // active: the slot became the displayed overlay (cross-fade starts).
  // complete: that slot's MapLibre source has every visible tile loaded.
  // EMPTY marks a cross-fade that started before the step's tiles arrived.
  async function step(index) {
    const ts = String(frames()[index].time);
    const t0 = performance.now();
    let active = null;
    let complete = null;
    let loadedAtActive = null;
    const slider = document.getElementById("map-slider");
    slider.value = String(index);
    slider.dispatchEvent(new Event("input", { bubbles: true }));
    slider.dispatchEvent(new Event("change", { bubbles: true }));
    const visible = await new Promise((resolve) => {
      const tick = () => {
        const slot = s.overlay;
        const shown = s.displayedFrameIndex === index && slot?.index === index;
        if (shown && active == null) {
          active = performance.now();
          loadedAtActive = manager(slot).loaded();
        }
        if (shown && complete == null && manager(slot).loaded()) complete = performance.now();
        const opacity = shown ? map.getPaintProperty(slot.layerId, "raster-opacity") : 0;
        if (complete != null && opacity >= 0.5 && !s.fadingOverlay && !s.transitionFrame) {
          resolve(performance.now());
          return;
        }
        if (performance.now() - t0 > 30000) { resolve(null); return; }
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });
    const idle = await waitIdle();
    await sleep(300);
    const all = tiles(t0);
    const target = all.filter((e) => tsOf(e.name) === ts);
    const other = all.filter((e) => tsOf(e.name) !== ts);
    return {
      index,
      activeMs: Math.round(active - t0),
      emptyAtActive: loadedAtActive === false,
      completeMs: complete && Math.round(complete - t0),
      visibleMs: visible && Math.round(visible - t0),
      idleMs: idle && Math.round(idle - t0),
      target: `${network(target).length}/${target.length}`,
      other: `${network(other).length}/${other.length}`,
      kb: kb(all),
    };
  }

  const format = (kind, r) => `${kind} i=${r.index} active=${r.activeMs}${r.emptyAtActive ? "(EMPTY)" : ""}`
    + ` complete=${r.completeMs} idle=${r.idleMs} | target net ${r.target} other net ${r.other} ${r.kb}KB`;

  async function roundAt(lng, lat, k, far) {
    map.jumpTo({ center: [lng, lat] });
    await settle();
    const rows = [`slots ${JSON.stringify(slots())}`];
    for (const [kind, index] of [["jump", k], ["+1", k + 1], ["+1", k + 2], ["-1", k + 1], ["-3", k - 1], ["jump", far]]) {
      rows.push(format(kind, await step(index)));
    }
    return rows;
  }

  // shownComplete: the displayed slot has all tiles of the new view.
  // byStep: requests for the shown step and for hidden slots (by index).
  async function move(label, action) {
    await settle();
    const ts = String(frames()[s.displayedFrameIndex].time);
    const t0 = performance.now();
    let shown = null;
    action();
    const idle = await new Promise((resolve) => {
      const tick = () => {
        if (shown == null && manager(s.overlay).loaded()) shown = performance.now();
        if (shown == null) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
      map.once("idle", () => resolve(performance.now()));
      setTimeout(() => resolve(null), 30000);
    });
    await sleep(300);
    const all = tiles(t0);
    const byStep = {};
    for (const e of all) {
      const key = tsOf(e.name) === ts ? "shown" : `other:${frames().findIndex((f) => String(f.time) === tsOf(e.name))}`;
      byStep[key] = (byStep[key] || 0) + 1;
    }
    return `${label} z=${map.getZoom().toFixed(1)} shownComplete=${shown && Math.round(shown - t0)}`
      + ` idle=${idle && Math.round(idle - t0)} req=${all.length} net=${network(all).length} ${kb(all)}KB ${JSON.stringify(byStep)}`;
  }

  async function moves(lng, lat) {
    map.jumpTo({ center: [lng, lat] });
    await settle();
    const rows = [`slots ${JSON.stringify(slots())}`];
    for (let i = 0; i < 3; i += 1) rows.push(await move("pan400", () => map.panBy([400, 0], { duration: 0 })));
    rows.push(await move("zoom+1", () => map.setZoom(map.getZoom() + 1)));
    rows.push(await move("zoom+1", () => map.setZoom(map.getZoom() + 1)));
    rows.push(await move("zoom-3", () => map.setZoom(map.getZoom() - 3)));
    return rows;
  }

  // rAF pacing during playback. In a capped or background browser pane the
  // ceiling is the pane's refresh rate, not the GPU's capability.
  async function fps(ms = 12000) {
    await settle();
    let changes = 0;
    let last = s.displayedFrameIndex;
    let bufferingMs = 0;
    let emptyActivations = 0;
    let previous = performance.now();
    const t0 = performance.now();
    document.getElementById("map-play").click();
    const times = [];
    await new Promise((resolve) => {
      const tick = (now) => {
        times.push(now);
        if (s.displayedFrameIndex !== last) {
          changes += 1;
          last = s.displayedFrameIndex;
          if (!manager(s.overlay).loaded()) emptyActivations += 1;
        }
        if (s.buffering) bufferingMs += now - previous;
        previous = now;
        if (now - t0 < ms) requestAnimationFrame(tick); else resolve();
      };
      requestAnimationFrame(tick);
    });
    if (s.playing) document.getElementById("map-play").click();
    const deltas = times.slice(1).map((t, i) => t - times[i]).sort((a, b) => a - b);
    const all = tiles(t0);
    return {
      layer: s.layer,
      fps: Math.round((deltas.length / (times.at(-1) - times[0])) * 1000),
      p95FrameMs: Math.round(deltas[Math.floor(deltas.length * 0.95)]),
      maxFrameMs: Math.round(deltas.at(-1)),
      over50ms: deltas.filter((d) => d > 50).length,
      stepsShown: changes,
      emptyActivations,
      bufferingMs: Math.round(bufferingMs),
      requests: all.length,
      network: network(all).length,
      kb: kb(all),
    };
  }

  // Encoded bytes of the tiles MapLibre renders for the displayed step.
  async function weigh(layer, zoom, lng = 25.28, lat = 54.69) {
    if (s.layer !== layer) await selectLayer(layer);
    map.jumpTo({ center: [lng, lat], zoom });
    await settle();
    await settle();
    const tm = manager(s.overlay);
    const keys = tm.getRenderableIds().map((id) => {
      const c = tm.getTileByID(id).tileID.canonical;
      return `/${c.z}/${c.x}/${c.y}/`;
    });
    const url = s.displayedFrameUrl;
    const prefix = url.split("{z}")[0].replace(/\/$/, "");
    const query = url.split("?")[1] || "";
    const matched = new Map();
    for (const e of performance.getEntriesByType("resource")) {
      if (!e.name.includes(prefix) || !e.name.endsWith(query)) continue;
      const key = keys.find((k) => e.name.includes(prefix + k));
      if (key) matched.set(key, e.encodedBodySize);
    }
    const bytes = [...matched.values()].reduce((a, b) => a + b, 0);
    return `${layer} z=${zoom} tiles=${keys.length} matched=${matched.size} ${Math.round(bytes / 1024)}KB`;
  }

  // ---- stage 3 -------------------------------------------------------------
  const GL_LAYER = "theweather-weather-gl";
  const gl = () => map.getLayer(GL_LAYER)?.implementation?.stats ?? null;
  const complete = (st) => st && st.draws > 0 && st.exact === st.draws && (!st.tiles || st.draws === st.tiles);
  const atStep = (st, index) => st?.bracket && st.bracket.lower === index && st.bracket.upper === index;
  const pageTiles = (from) => tiles(from).length;

  // Every decode and warm-up of the current plan has finished.
  async function glSettle(timeout = 30000) {
    const t0 = performance.now();
    for (;;) {
      await sleep(100);
      const st = gl();
      if (st && !st.pending && !st.queued) {
        await sleep(300);
        const again = gl();
        if (!again.pending && !again.queued) return Math.round(performance.now() - t0);
      }
      if (performance.now() - t0 > timeout) return null;
    }
  }

  // shown: the first frame that draws the step (maybe from a coarser tile or
  // the nearest loaded step); exact: every draw has the step's own tiles.
  async function glStep(index) {
    await glSettle();
    const before = gl();
    const t0 = performance.now();
    const slider = document.getElementById("map-slider");
    slider.value = String(index);
    slider.dispatchEvent(new Event("input", { bubbles: true }));
    slider.dispatchEvent(new Event("change", { bubbles: true }));
    let shown = null;
    const exact = await new Promise((resolve) => {
      const tick = () => {
        const st = gl();
        const now = performance.now();
        if (shown == null && atStep(st, index) && st.draws > 0) shown = now;
        if (atStep(st, index) && complete(st)) { resolve(now); return; }
        if (now - t0 > 30000) { resolve(null); return; }
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });
    await glSettle();
    const after = gl();
    return {
      index,
      shownMs: shown && Math.round(shown - t0),
      exactMs: exact && Math.round(exact - t0),
      downloads: after.downloads - before.downloads,
      kb: Math.round((after.downloadedBytes - before.downloadedBytes) / 1024),
      pageTiles: pageTiles(t0),
    };
  }

  async function glRoundAt(lng, lat, k, far) {
    await glSettle();
    const before = gl();
    const t0 = performance.now();
    map.jumpTo({ center: [lng, lat] });
    await settle();
    await glSettle();
    const st = gl();
    const rows = [`prefetch ${Math.round(performance.now() - t0)} ms downloads ${st.downloads - before.downloads}`
      + ` ${Math.round((st.downloadedBytes - before.downloadedBytes) / 1024)}KB tiles ${st.tiles || "global"}`
      + ` warmed ${st.warmed} light ${st.light}`];
    for (const [kind, index] of [["jump", k], ["+1", k + 1], ["+1", k + 2], ["-1", k + 1], ["-3", k - 1], ["jump", far]]) {
      const r = await glStep(index);
      rows.push(`${kind} i=${r.index} shown=${r.shownMs} exact=${r.exactMs} | downloads ${r.downloads} ${r.kb}KB page tiles ${r.pageTiles}`);
    }
    return rows;
  }

  // Frame pacing while the slider moves by `by` steps per frame, 0 -> end -> 0.
  async function glScrub(by = 0.05) {
    await glSettle();
    const before = gl();
    const slider = document.getElementById("map-slider");
    const end = Number(slider.max);
    const t0 = performance.now();
    const times = [];
    const positions = [];
    for (let p = 0; p <= 2 * end; p += by) {
      slider.value = String(p <= end ? p : 2 * end - p);
      slider.dispatchEvent(new Event("input", { bubbles: true }));
      times.push(await new Promise((resolve) => requestAnimationFrame(resolve)));
      positions.push(gl().position);
    }
    const deltas = times.slice(1).map((t, i) => t - times[i]).sort((a, b) => a - b);
    const after = gl();
    return {
      frames: times.length,
      fps: Math.round((deltas.length / (times.at(-1) - times[0])) * 1000),
      p95FrameMs: Math.round(deltas[Math.floor(deltas.length * 0.95)]),
      maxFrameMs: Math.round(deltas.at(-1)),
      distinctPositions: new Set(positions.map((p) => p?.toFixed(2))).size,
      downloads: after.downloads - before.downloads,
      pageTiles: pageTiles(t0),
    };
  }

  async function glMove(label, action) {
    await glSettle();
    const before = gl();
    const t0 = performance.now();
    action();
    let shown = null;
    await new Promise((resolve) => {
      const tick = () => {
        if (complete(gl())) { shown = performance.now(); resolve(); return; }
        if (performance.now() - t0 > 30000) { resolve(); return; }
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });
    const settled = await glSettle();
    const after = gl();
    return `${label} z=${map.getZoom().toFixed(1)} exact=${shown && Math.round(shown - t0)}`
      + ` settled=${settled && Math.round(performance.now() - t0)} downloads=${after.downloads - before.downloads}`
      + ` ${Math.round((after.downloadedBytes - before.downloadedBytes) / 1024)}KB tiles=${after.tiles}`;
  }

  async function glMoves(lng, lat) {
    map.jumpTo({ center: [lng, lat] });
    await settle();
    await glSettle();
    const rows = [];
    for (let i = 0; i < 3; i += 1) rows.push(await glMove("pan400", () => map.panBy([400, 0], { duration: 0 })));
    rows.push(await glMove("zoom+1", () => map.setZoom(map.getZoom() + 1)));
    rows.push(await glMove("zoom+1", () => map.setZoom(map.getZoom() + 1)));
    rows.push(await glMove("zoom-3", () => map.setZoom(map.getZoom() - 3)));
    return rows;
  }

  async function glFps(ms = 12000) {
    await glSettle();
    const before = gl();
    let renders = 0;
    const onRender = () => { renders += 1; };
    map.on("render", onRender);
    let changes = 0;
    let last = s.displayedFrameIndex;
    const t0 = performance.now();
    document.getElementById("map-play").click();
    const times = [];
    await new Promise((resolve) => {
      const tick = (now) => {
        times.push(now);
        if (s.displayedFrameIndex !== last) { changes += 1; last = s.displayedFrameIndex; }
        if (now - t0 < ms) requestAnimationFrame(tick); else resolve();
      };
      requestAnimationFrame(tick);
    });
    if (s.playing) document.getElementById("map-play").click();
    map.off("render", onRender);
    const deltas = times.slice(1).map((t, i) => t - times[i]).sort((a, b) => a - b);
    const seconds = (times.at(-1) - times[0]) / 1000;
    const after = gl();
    return {
      layer: s.layer,
      particles: after.particles,
      fps: Math.round(deltas.length / seconds),
      mapRendersPerSecond: Math.round(renders / seconds),
      p95FrameMs: Math.round(deltas[Math.floor(deltas.length * 0.95)]),
      maxFrameMs: Math.round(deltas.at(-1)),
      over50ms: deltas.filter((d) => d > 50).length,
      stepsShown: changes,
      downloads: after.downloads - before.downloads,
      kb: Math.round((after.downloadedBytes - before.downloadedBytes) / 1024),
      pageTiles: pageTiles(t0),
    };
  }

  // A synthetic mouse move off the map centre (the city label there blocks the
  // hover); the tooltip appears in the same event when the layer has the data.
  async function glHover() {
    await glSettle();
    const canvas = map.getCanvas();
    const rect = canvas.getBoundingClientRect();
    const t0 = performance.now();
    canvas.dispatchEvent(new PointerEvent("pointermove", {
      bubbles: true, pointerType: "mouse",
      clientX: rect.left + rect.width * 0.3, clientY: rect.top + rect.height * 0.3,
    }));
    const sync = document.querySelector(".map-hover-tooltip")?.textContent ?? null;
    const syncMs = performance.now() - t0;
    await sleep(800);
    const points = performance.getEntriesByType("resource").filter((e) => e.startTime >= t0 && e.name.includes("/point")).length;
    return { value: sync, ms: Math.round(syncMs * 10) / 10, pointRequests: points };
  }

  async function glSwitch(name) {
    await glSettle();
    const before = gl();
    const t0 = performance.now();
    document.querySelector(`#map-actions-menu-panel [data-layer="${name}"]`)?.click();
    let shown = null;
    let exact = null;
    await new Promise((resolve) => {
      const tick = () => {
        const st = gl();
        const now = performance.now();
        if (st?.field === name && st.draws > 0 && shown == null) shown = now;
        if (st?.field === name && complete(st)) { exact = now; resolve(); return; }
        if (now - t0 > 30000) { resolve(); return; }
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });
    const settled = await glSettle();
    const after = gl();
    const sameStore = after.downloads >= before.downloads;
    return {
      field: name,
      shownMs: shown && Math.round(shown - t0),
      exactMs: exact && Math.round(exact - t0),
      settledMs: settled && Math.round(performance.now() - t0),
      downloads: sameStore ? after.downloads - before.downloads : after.downloads,
      kb: Math.round(((sameStore ? after.downloadedBytes - before.downloadedBytes : after.downloadedBytes)) / 1024),
      pageTiles: pageTiles(t0),
    };
  }

  // Theme or unit switches redraw without data tiles. apiRequests counts every
  // LibreWXR request (a unit switch re-reads the weather catalog, as before).
  async function glQuiet(action) {
    await glSettle();
    const before = gl();
    const t0 = performance.now();
    await action();
    await sleep(1500);
    await glSettle();
    const after = gl();
    const api = performance.getEntriesByType("resource").filter((e) => e.startTime >= t0 && e.name.includes("/api/radar/"));
    return {
      downloads: after.downloads - before.downloads,
      pageTiles: pageTiles(t0),
      apiRequests: api.length,
      active: Boolean(map.getLayer(GL_LAYER)),
    };
  }

  function theme() {
    const dark = document.documentElement.dataset.theme !== "dark";
    document.querySelector(`input[name="header-theme-choice"][value="${dark ? "dark" : "light"}"]`)?.click();
  }

  // Downloads for a fresh view: shown bracket, ±2 decoded, warm-up of the rest.
  async function glWeigh(zoom, lng, lat) {
    await glSettle();
    const before = gl();
    const t0 = performance.now();
    map.jumpTo({ center: [lng, lat], zoom });
    await settle();
    const settled = await glSettle(60000);
    const after = gl();
    return `z=${zoom} tiles=${after.tiles || "global"} settled=${settled && Math.round(performance.now() - t0)}ms`
      + ` downloads=${after.downloads - before.downloads}`
      + ` ${Math.round((after.downloadedBytes - before.downloadedBytes) / 1024)}KB warmed=${after.warmed}`;
  }

  return {
    s, map, sleep, settle, slots, selectLayer, step, roundAt, move, moves, fps, weigh,
    gl, glSettle, glStep, glRoundAt, glScrub, glMove, glMoves, glFps, glHover, glSwitch, glQuiet, theme, glWeigh,
  };
})();
"probe ready";
