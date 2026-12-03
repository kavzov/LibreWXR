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

window.__wx = await (async (mapModule = "/js/map.js?v=20261129-4") => {
  const { mapState: s } = await import(mapModule);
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

  return { s, map, sleep, settle, slots, selectLayer, step, roundAt, move, moves, fps, weigh };
})();
"probe ready";
