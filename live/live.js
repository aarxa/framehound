// framehound live: HexGL runs in the iframe with framehound's injector (glitch-gl.js) loaded first; this page checks
// the frames it draws with the model framehound learned for HexGL, run by ONNX Runtime Web, and ships bugs into the
// running game. "Name it" freezes the game and uses the injector to draw the frame again with each draw left out.
// ONNX Runtime Web: from jsDelivr (the version the build names in <meta name="ort">), or ./ort/ in a --ort local build
const ORT = new URL(document.querySelector('meta[name="ort"]')?.content || './ort/', import.meta.url).href;
const ort = await import(`${ORT}ort.webgpu.min.mjs`);
ort.env.wasm.wasmPaths = ORT;
ort.env.logLevel = 'error';

const $ = (id) => document.getElementById(id);
const W = 768; // the frames framehound trained on are 768x432; the model takes them padded to 768x448
const FH = 432;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const pct = (v) => `${Math.round(v * 100)}%`;

const ui = {
  stage: $('stage'), frame: $('game'), cover: $('cover'), go: $('go'), coverNote: $('cover-note'), engine: $('engine'),
  verdict: $('verdict'), meter: $('meter'), line: $('line'), score: $('score'), rate: $('rate'), spark: $('spark'),
  heat: $('heat'), showHeat: $('show-heat'), bugs: $('bugs'), name: $('name'), resume: $('resume'), found: $('found'),
  hint: $('name-hint'), what: $('bug-what'), result: $('result'), boxes: [$('box'), $('box2')], shipped: $('t-shipped'), caught: $('t-caught'), named: $('t-named'),
};

const state = {
  session: null, meta: null, engine: '', gap: 150, gw: null, hooked: false, want: false, busy: false, frozen: false,
  scores: [], flags: [], flagged: false, bug: null, bugAt: 0, caughtThisBug: false, namedThisBug: false,
  tally: { shipped: 0, caught: 0, named: 0 }, lastHeat: null, checks: 0, checkMs: 0, overWaiters: [],
};

// ---- the model ----------------------------------------------------------------------------------------------------
const capture = document.createElement('canvas');
capture.width = W;
capture.height = FH;
const cap = capture.getContext('2d', { willReadFrequently: true });
const input = new Float32Array(3 * 448 * W); // rows 432..447 stay 0: padding, as check.py pads after normalizing

// The model in parts (model.onnx.000, .001, …), fetched a few at a time and joined
async function fetchParts(meta, onProgress) {
  const bytes = new Uint8Array(meta.bytes);
  let got = 0;
  let next = 0;
  const one = async () => {
    for (let i = next++; i < meta.parts; i = next++) {
      const res = await fetch(`model/model.onnx.${String(i).padStart(3, '0')}`);
      if (!res.ok) throw new Error(`model part ${i}: ${res.status}`);
      const part = new Uint8Array(await res.arrayBuffer());
      bytes.set(part, i * meta.part_bytes);
      got += part.length;
      onProgress(got / meta.bytes);
    }
  };
  await Promise.all(Array.from({ length: 6 }, one));
  if (got !== meta.bytes) throw new Error(`the model arrived incomplete (${got} of ${meta.bytes} bytes)`);
  return bytes;
}

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const bytes = new Uint8Array(total);
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    bytes.set(value, got);
    got += value.length;
    onProgress(got / total);
  }
  return bytes;
}

async function loadModel() {
  state.meta = await (await fetch('model/model.json')).json();
  ui.line.style.left = pct(state.meta.threshold);
  // the first visit downloads about 70 MB, so the start button shows it moving too (until the game is ready to drive)
  const progress = (p) => {
    ui.engine.textContent = `loading the model ${pct(p)}`;
    if (ui.go.disabled) ui.go.textContent = `Loading… ${pct(p)}`;
  };
  const bytes = state.meta.parts ? await fetchParts(state.meta, progress) : await fetchWithProgress('model/model.onnx', progress);
  ui.engine.textContent = 'starting the model';
  if (ui.go.disabled) ui.go.textContent = 'Loading the game…';
  let gpu = false;
  try { gpu = !!(navigator.gpu && await navigator.gpu.requestAdapter()); } catch { gpu = false; }
  if (new URLSearchParams(location.search).get('engine') === 'wasm') gpu = false; // to try the slower path
  for (const ep of gpu ? ['webgpu', 'wasm'] : ['wasm']) {
    try {
      state.session = await ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: 'all' });
      state.engine = ep;
      break;
    } catch (e) {
      console.warn(`framehound: ${ep} failed`, e);
    }
  }
  if (!state.session) throw new Error('the model could not start in this browser');
  state.gap = state.engine === 'webgpu' ? 120 : 900;
  // one warm-up run: the first run on WebGPU compiles its shaders
  await infer();
  ui.engine.textContent = state.engine === 'webgpu' ? 'WebGPU' : 'WebAssembly (no WebGPU: slower)';
  ui.verdict.textContent = state.hooked ? 'Watching' : 'Ready';
}

function fillInput(data) {
  const n = 448 * W;
  for (let i = 0, m = FH * W; i < m; i++) {
    const j = i * 4;
    input[i] = (data[j] / 255 - MEAN[0]) / STD[0];
    input[n + i] = (data[j + 1] / 255 - MEAN[1]) / STD[1];
    input[2 * n + i] = (data[j + 2] / 255 - MEAN[2]) / STD[2];
  }
}

// score, likely kind and heatmap of the frame in `input`
async function infer() {
  const t0 = performance.now();
  const out = await state.session.run({ image: new ort.Tensor('float32', input, [1, 3, 448, W]) });
  const logits = out.type.data;
  const top = Math.max(...logits);
  const e = Array.from(logits, (v) => Math.exp(v - top));
  const sum = e.reduce((a, b) => a + b, 0);
  const p = e.map((v) => v / sum);
  let k = 1;
  for (let i = 2; i < p.length; i++) if (p[i] > p[k]) k = i;
  const mask = out.mask.data; // 448 x 768 logits; the frame is the top 432 rows
  const heat = new Float32Array(FH * W);
  for (let i = 0; i < heat.length; i++) heat[i] = 1 / (1 + Math.exp(-mask[i]));
  const ms = performance.now() - t0;
  state.checkMs = state.checkMs ? state.checkMs * 0.9 + ms * 0.1 : ms;
  return { score: 1 - p[0], kind: state.meta.types[k], heat };
}

// the biggest connected patch of strongly flagged pixels (check.py's hottest_patch), as [x0, y0, x1, y1]
// The hot areas of the heatmap, largest first: up to `most` of them, each at least a sixth the size of the largest. The
// model can be hot in two places (the bug, and a false alarm on scenery close to the camera), so both are looked at.
function hotPatches(heat, floor = 0.5, cell = 4, most = 2) {
  const gw = W / cell;
  const gh = FH / cell;
  const grid = new Float32Array(gw * gh);
  let max = 0;
  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      let s = 0;
      for (let y = 0; y < cell; y++) for (let x = 0; x < cell; x++) s += heat[(gy * cell + y) * W + gx * cell + x];
      grid[gy * gw + gx] = s / (cell * cell);
      max = Math.max(max, grid[gy * gw + gx]);
    }
  }
  const cut = Math.max(floor, 0.6 * max);
  const seen = new Uint8Array(grid.length);
  const parts = [];
  for (let i = 0; i < grid.length; i++) {
    if (seen[i] || grid[i] <= cut) continue;
    const stack = [i];
    const cells = [];
    seen[i] = 1;
    while (stack.length) {
      const c = stack.pop();
      cells.push(c);
      const x = c % gw;
      const y = (c - x) / gw;
      for (const [nx, ny] of [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]) {
        const ni = ny * gw + nx;
        if (nx >= 0 && nx < gw && ny >= 0 && ny < gh && !seen[ni] && grid[ni] > cut) {
          seen[ni] = 1;
          stack.push(ni);
        }
      }
    }
    parts.push(cells);
  }
  parts.sort((a, b) => b.length - a.length);
  const min = Math.max(4, (parts[0]?.length ?? 0) / 6);
  return parts.filter((cells) => cells.length >= min).slice(0, most).map((cells) => {
    const xs = cells.map((c) => c % gw);
    const ys = cells.map((c) => Math.floor(c / gw));
    return [Math.min(...xs) * cell, Math.min(...ys) * cell, (Math.max(...xs) + 1) * cell, (Math.max(...ys) + 1) * cell];
  });
}

// the heatmap on an 8-pixel grid, which the injector's locate() uses to rank draws
function coarseHeat(heat, c = 8) {
  const cols = W / c;
  const rows = FH / c;
  const values = [];
  for (let gy = 0; gy < rows; gy++) {
    for (let gx = 0; gx < cols; gx++) {
      let s = 0;
      for (let y = 0; y < c; y++) for (let x = 0; x < c; x++) s += heat[(gy * c + y) * W + gx * c + x];
      values.push(Math.round((s / (c * c)) * 1000) / 1000);
    }
  }
  return { rows, cols, values };
}

// The same grid with only the cells inside `box` (grown by `pad` pixels) kept, so a draw is ranked on one hot area.
function heatInside(grid, box, pad = 8) {
  const cw = W / grid.cols;
  const ch = FH / grid.rows;
  const values = grid.values.map((v, i) => {
    const x = ((i % grid.cols) + 0.5) * cw;
    const y = (Math.floor(i / grid.cols) + 0.5) * ch;
    return x >= box[0] - pad && x <= box[2] + pad && y >= box[1] - pad && y <= box[3] + pad ? v : 0;
  });
  return { rows: grid.rows, cols: grid.cols, values };
}

// ---- what the page shows --------------------------------------------------------------------------------------------
const heatCtx = ui.heat.getContext('2d');
const heatImage = heatCtx.createImageData(W, FH);
function drawHeat(heat) {
  const d = heatImage.data;
  for (let i = 0; i < heat.length; i++) {
    const v = heat[i];
    const a = v < 0.15 ? 0 : Math.min(1, (v - 0.15) / 0.6);
    d[i * 4] = 255;
    d[i * 4 + 1] = 59;
    d[i * 4 + 2] = 47;
    d[i * 4 + 3] = Math.round(a * 200);
  }
  heatCtx.putImageData(heatImage, 0, 0);
}

const spark = ui.spark.getContext('2d');
function drawSpark() {
  const { width: w, height: h } = ui.spark;
  spark.clearRect(0, 0, w, h);
  const t = state.meta?.threshold ?? 0.9;
  const y = (v) => h - 4 - v * (h - 8);
  spark.strokeStyle = 'rgba(255,59,47,.9)';
  spark.setLineDash([6, 6]);
  spark.lineWidth = 2;
  spark.beginPath();
  spark.moveTo(0, y(t));
  spark.lineTo(w, y(t));
  spark.stroke();
  spark.setLineDash([]);
  const s = state.scores.slice(-90);
  const dx = w / 89;
  spark.strokeStyle = '#0d0d0d';
  spark.lineWidth = 3;
  spark.beginPath();
  s.forEach((v, i) => (i ? spark.lineTo(i * dx, y(v)) : spark.moveTo(i * dx, y(v))));
  spark.stroke();
  // the checks that crossed the line
  spark.fillStyle = '#ff3b2f';
  s.forEach((v, i) => { if (v > t) spark.fillRect(i * dx - 3, y(v) - 3, 6, 6); });
}

function showScore(score) {
  const t = state.meta.threshold;
  ui.meter.querySelector('i').style.width = pct(score);
  ui.meter.classList.toggle('alarm', score > t);
  ui.score.textContent = `score ${score.toFixed(3)} · line ${t.toFixed(3)}`;
  ui.rate.textContent = state.checkMs ? `${Math.round(state.checkMs)} ms a check` : '';
  drawSpark();
}

function setFlagged(on) {
  state.flagged = on;
  ui.verdict.textContent = on ? 'Something is wrong' : state.frozen ? 'Frozen' : 'Looks right';
  ui.verdict.classList.toggle('alarm', on);
  if (on && state.bug && !state.caughtThisBug) {
    state.caughtThisBug = true;
    state.tally.caught++;
    const secs = ((performance.now() - state.bugAt) / 1000).toFixed(1);
    ui.hint.textContent = `Flagged ${secs} s after you shipped the bug. Freeze the frame to see which draw it blames.`;
    tally();
  }
}

function tally() {
  ui.shipped.textContent = state.tally.shipped;
  ui.caught.textContent = state.tally.caught;
  ui.named.textContent = state.tally.named;
}

// ---- watching the game ----------------------------------------------------------------------------------------------
function glCanvas() {
  return state.gw?.hexGL?.manager?.renderer?.domElement ?? null;
}

// grab the frame right after HexGL renders it, while its drawing buffer still holds it
function hookRender() {
  const hx = state.gw.hexGL;
  const m = hx.manager;
  const render = m.renderCurrent;
  m.renderCurrent = function (...args) {
    const r = render.apply(this, args);
    if (state.want && !state.busy && state.session && !state.frozen) {
      state.want = false;
      const c = glCanvas();
      if (c?.width) {
        cap.drawImage(c, 0, 0, W, FH);
        state.busy = true;
        check().finally(() => { state.busy = false; setTimeout(() => { state.want = true; }, state.gap); });
      } else state.want = true;
    }
    return r;
  };
  state.hooked = true;
  state.want = true;
  state.gw.__fh?.setSize(W, FH);
}

// HexGL ends the race when the ship ends up inside a wall ("game over", even with godmode on). Here that would reload
// the game, so instead put the ship back where it was about a second earlier and let the race go on.
function keepShipOnTrack() {
  const c = state.gw.hexGL?.components?.shipControls;
  if (!c || c.__kept) return;
  c.__kept = true;
  const trail = [];
  let n = 0;
  const update = c.update;
  c.update = function (...args) {
    if (this.active && !this.falling && !this.collision.front && !this.collision.left && !this.collision.right && n++ % 6 === 0) {
      trail.push({ p: this.dummy.position.clone(), q: this.dummy.quaternion.clone() });
      if (trail.length > 20) trail.shift();
    }
    return update.apply(this, args);
  };
  c.fall = function () {
    const back = trail[Math.max(0, trail.length - 10)];
    if (!back) return;
    this.dummy.position.copy(back.p);
    this.dummy.quaternion.copy(back.q);
    this.speed = 0;
    this.movement.set(0, 0, 0);
    trail.length = Math.max(0, trail.length - 10);
  };
}

async function check() {
  fillInput(cap.getImageData(0, 0, W, FH).data);
  const v = await infer();
  if (state.frozen) return;
  state.checks++;
  state.lastHeat = v.heat;
  state.scores.push(v.score);
  if (state.scores.length > 400) state.scores.shift();
  const t = state.meta.threshold;
  if (v.score > t) for (const wake of state.overWaiters.splice(0)) wake(v);
  state.flags.push(v.score > t);
  if (state.flags.length > 5) state.flags.shift();
  const votes = state.flags.filter(Boolean).length;
  if (!state.flagged && votes >= 3) setFlagged(true);
  else if (state.flagged && votes <= 1) setFlagged(false);
  else if (!state.flagged && ui.verdict.textContent !== 'Looks right') setFlagged(false);
  if (ui.showHeat.checked) drawHeat(v.heat);
  showScore(v.score);
}

// ---- the bugs -------------------------------------------------------------------------------------------------------
// Each is a real kind of rendering bug, made in the running game and undone on the next pick. `mine` says whether a
// draw locate() found is the one the bug is in, from the texture files the draw reads.
const reads = (d, part) => (d.textures ?? []).some((t) => String(t.file ?? '').includes(part));
const isShip = (d) => reads(d, 'ships/feisar/normal') || reads(d, 'ships/feisar/specular');
const isBuildings = (d) => reads(d, '/scrapers');
// Bugs made at the WebGL level by framehound's injector: one draw call, found by a texture file it reads, is broken
// the same way in every frame while you play.
const glBug = (id, name, what, type, file, mine) => ({
  id, name, what, mine,
  apply(g) {
    if (!g.fh?.live) return null;
    g.fh.live({ type, file, seed: 11 });
    return () => g.fh.live(null);
  },
});
const SHIP = 'ships/feisar/diffuse';
// The bugs offered are the ones framehound caught in test drives; see live/README.md for how often.
const BUGS = [
  {
    id: 'wrong-texture', name: 'Wrong texture file', what: "The ship's draw reads the track's texture, as if the wrong file shipped.", mine: isShip,
    apply(g) {
      const u = g.mats.ship.uniforms.tDiffuse;
      const was = u.texture;
      u.texture = g.lib.get('textures', 'track.cityscape.diffuse');
      return () => { u.texture = was; };
    },
  },
  {
    id: 'missing-texture', name: 'Texture never loaded', what: "The ship's colour texture is bound before its image arrived, so it draws black.", mine: isShip,
    apply(g) {
      const u = g.mats.ship.uniforms.tDiffuse;
      const was = u.texture;
      u.texture = new g.THREE.Texture();
      return () => { u.texture = was; };
    },
  },
  glBug('inside-out', 'Inside out', 'The ship is drawn with its faces turned inward.', 'inside_out', SHIP, isShip),
  glBug('stretched-uvs', 'Stretched texture', "The ship's texture coordinates are scaled wrong.", 'stretched_uvs', SHIP, isShip),
  glBug('lost-uvs', 'Lost texture coordinates', "The ship's texture coordinates come through as zero.", 'lost_uvs', SHIP, isShip),
  glBug('exploded', 'Corrupt vertices', "Some of the ship's vertex positions are garbage, so spikes shoot out.", 'exploded_vertices', SHIP, isShip),
];

let undo = null;
function game() {
  const w = state.gw;
  const hx = w?.hexGL;
  if (!hx?.track?.materials) return null;
  const scene = hx.manager.get('game')?.scene;
  return {
    THREE: w.THREE, mats: hx.track.materials, lib: hx.track.lib, fh: w.__fh,
    mesh(material) {
      let found = null;
      scene?.traverse?.((o) => { if (!found && o.material === material) found = o; });
      return found;
    },
  };
}

function pickBug(bug) {
  if (undo) { undo(); undo = null; }
  const g = game();
  if (bug && g) {
    undo = bug.apply(g);
    if (!undo) bug = null;
  }
  state.bug = bug && g ? bug : null;
  state.bugAt = performance.now();
  state.caughtThisBug = false;
  state.namedThisBug = false;
  ui.found.className = 'found';
  ui.found.innerHTML = '';
  if (state.bug) { state.tally.shipped++; tally(); }
  state.flags = [];
  const shown = state.bug?.mystery ? 'mystery' : state.bug?.id ?? 'none';
  for (const b of ui.bugs.querySelectorAll('.bug')) b.setAttribute('aria-pressed', String(b.dataset.id === shown));
  ui.what.textContent = state.bug?.mystery ? MYSTERY.what : state.bug?.what ?? NONE.what;
  ui.hint.textContent = state.bug
    ? 'Keep driving. When framehound flags it, freeze the frame to see which draw it blames.'
    : 'Freeze a frame and framehound draws it again with each draw call left out, to find the draws behind what it flagged.';
  focusGame();
}

const NONE = { id: 'none', name: 'The correct build', what: 'No bug. framehound should stay quiet.' };
const MYSTERY = { id: 'mystery', name: 'A mystery bug', what: 'One of the six, picked at random. framehound has to find it before you know which.' };
function buildBugButtons() {
  for (const b of [NONE, MYSTERY, ...BUGS]) {
    const el = document.createElement('button');
    el.type = 'button';
    el.className = 'bug';
    el.dataset.id = b.id;
    el.setAttribute('aria-pressed', String(b.id === 'none'));
    el.disabled = true;
    el.innerHTML = `<b>${b.name}</b>`;
    el.title = b.what;
    el.addEventListener('click', () => {
      if (b.id === 'mystery') pickBug({ ...BUGS[Math.floor(Math.random() * BUGS.length)], mystery: true });
      else pickBug(b.id === 'none' ? null : b);
    });
    ui.bugs.append(el);
  }
}

// ---- naming the draw --------------------------------------------------------------------------------------------------
function loadImage(src) {
  return new Promise((ok, fail) => { const i = new Image(); i.onload = () => ok(i); i.onerror = fail; i.src = src; });
}

// Resolves with the next live check that scores over the line, or null after `ms`.
function waitForFlag(ms) {
  return new Promise((resolve) => {
    const wake = (v) => { clearTimeout(timer); resolve(v); };
    const timer = setTimeout(() => {
      state.overWaiters = state.overWaiters.filter((w) => w !== wake);
      resolve(null);
    }, ms);
    state.overWaiters.push(wake);
  });
}

function hold(on) {
  state.frozen = on;
  ui.stage.classList.toggle('is-frozen', on);
  if (on) {
    ui.verdict.textContent = 'Frozen';
    ui.verdict.classList.remove('alarm');
  }
}

async function nameIt() {
  const fh = state.gw?.__fh;
  if (!fh || !state.session) return;
  ui.name.disabled = true;
  ui.found.className = 'found on';
  // framehound names draws only in frames it flags. Frames close together score alike, so rather than freezing
  // whatever is on screen, wait for the live check to flag a frame and hold the one right after it.
  const t = state.meta.threshold;
  const WAIT = state.engine === 'webgpu' ? 8000 : 16000; // about six checks either way
  let v = null;
  let boxes = [];
  let tries = 0;
  let held = false;
  for (; tries < 4; tries++) {
    ui.found.innerHTML = `<p class="mono dim">${v ? `Held still, that frame scored ${v.score.toFixed(3)}, under the line. ` : ''}Waiting for a frame framehound flags…</p>`;
    const flagged = await waitForFlag(WAIT);
    if (!flagged) break;
    hold(true);
    ui.found.innerHTML = '<p class="mono dim">Holding the frame still…</p>';
    fh.freeze();
    await sleep(200);
    const settled = fh.settle();
    if (settled.ok) {
      const frame = await loadImage(fh.clean());
      cap.drawImage(frame, 0, 0, W, FH);
      fillInput(cap.getImageData(0, 0, W, FH).data);
      v = await infer();
      boxes = hotPatches(v.heat);
      if (!boxes.length && v.score > t) boxes = hotPatches(v.heat, 0.15, 4, 1);
      if (v.score > t && boxes.length) { held = true; break; }
    }
    fh.unfreeze();
    hold(false);
    ui.verdict.textContent = 'Watching';
  }
  if (!held) {
    ui.found.innerHTML = v
      ? `<p>framehound flagged frames while you played, but none stayed over the line once held still (the last scored ${v.score.toFixed(3)}, the line is ${t.toFixed(3)}). Try again in a moment.</p>`
      : `<p>Nothing to name: framehound has not flagged a frame in the last ${WAIT / 1000} seconds.</p>` +
        (state.bug ? '<p class="dim">The bug may be off screen or too small to see from here. Keep racing and try again.</p>' : '<p class="dim">With the correct build, that is the right answer.</p>');
    ui.name.disabled = false;
    focusGame();
    showResult();
    return;
  }
  drawHeat(v.heat);
  ui.stage.classList.add('show-heat');
  showScore(v.score);
  ui.found.innerHTML = `<p class="mono dim">Scores ${v.score.toFixed(3)}. Redrawing the frame with each draw left out…</p>`;
  await sleep(30);
  const heatGrid = coarseHeat(v.heat);
  const areas = [];
  for (const box of boxes) {
    // with two areas, each is ranked on its own heat; one area is ranked as framehound watch does
    const loc = fh.locate({ box, heat: boxes.length > 1 ? heatInside(heatGrid, box) : heatGrid });
    if (loc.ok && loc.draws?.length) areas.push({ box, loc });
  }
  areas.forEach((a, i) => {
    const el = ui.boxes[i];
    Object.assign(el.style, { left: pct(a.box[0] / W), top: pct(a.box[1] / FH), width: pct((a.box[2] - a.box[0]) / W), height: pct((a.box[3] - a.box[1]) / FH) });
    el.dataset.n = areas.length > 1 ? String(i + 1) : '';
    el.classList.add('on');
  });
  if (!areas.length) {
    ui.found.innerHTML = `<p>It flagged this frame (${v.score.toFixed(3)}), but no single draw explains what it flagged.</p>`;
    ui.resume.disabled = false;
    showResult();
    return;
  }
  const mine = (d) => !!state.bug?.mine?.(d);
  const hitArea = areas.findIndex((a) => mine(a.loc.draws[0]));
  const anywhere = areas.some((a) => a.loc.draws.some(mine));
  if (hitArea >= 0 && !state.namedThisBug) { state.namedThisBug = true; state.tally.named++; tally(); }
  const two = areas.length > 1;
  const reveal = state.bug?.mystery ? `<p class="mono reveal">The mystery bug was: ${state.bug.name.toLowerCase()}. ${state.bug.what}</p>` : '';
  let head;
  if (!state.bug) head = '<p><b>Flagged with no bug shipped.</b> This is one of its false alarms; here is what it would blame.</p>';
  else if (hitArea >= 0) head = two
    ? `<p><b>Named it.</b> It flagged two areas; in area ${hitArea + 1}, the first draw it blames is the one your bug is in.${hitArea ? ' Area 1 does not involve your bug\'s draw.' : ''}</p>`
    : '<p><b>Named it.</b> The first draw it blames is the one your bug is in.</p>';
  else head = `<p><b>Not first.</b> The draw your bug is in ${anywhere ? 'is further down the list' : 'is not in the list'}.</p>`;
  const tried = areas.reduce((n, a) => n + a.loc.tried, 0);
  const seconds = areas.reduce((n, a) => n + a.loc.seconds, 0);
  const card = (d, i) => {
    const files = (d.textures ?? []).map((x) => x.file).filter(Boolean).slice(0, 3)
      .map((f) => `<span>${f.replace(/\//g, '/<wbr>')}</span>`).join(''); // one file a line, breaking only after a slash
    return `<div class="draw${mine(d) ? ' yes' : ''}"><img alt="What draw #${d.index} draws" src="${d.image}">` +
      `<div><p><b>${i + 1}. Draw #${d.index}</b>${mine(d) ? '<span class="tag yes">your bug</span>' : ''}</p>` +
      `<p class="dim">${Math.round((d.count ?? 0) / 3).toLocaleString()} triangles · covers ${pct(d.coverage ?? 0)} of the flagged area</p>` +
      (files ? `<p class="files">${files}</p>` : '') + '</div></div>';
  };
  ui.found.innerHTML = reveal + head +
    `<p class="mono dim">Scored ${v.score.toFixed(3)} · redrew the frame ${tried} times in ${seconds.toFixed(1)} s, each time with one draw left out</p>` +
    areas.map((a, i) => (two ? `<p class="mono area">Area ${i + 1}</p>` : '') + '<div class="draws">' + a.loc.draws.map(card).join('') + '</div>').join('');
  ui.resume.disabled = false;
  showResult();
}

// on one column the result sits below the panel, so bring it into view
function showResult() {
  const narrow = matchMedia('(max-width: 980px)').matches;
  ui.result.scrollIntoView({ behavior: 'smooth', block: narrow ? 'start' : 'nearest' });
}

function resume() {
  const fh = state.gw?.__fh;
  ui.resume.disabled = true;
  ui.name.disabled = false;
  for (const b of ui.boxes) b.classList.remove('on');
  ui.stage.classList.remove('is-frozen');
  if (!ui.showHeat.checked) ui.stage.classList.remove('show-heat');
  heatCtx.clearRect(0, 0, W, FH);
  state.flags = [];
  state.frozen = false;
  fh?.unfreeze();
  ui.verdict.textContent = 'Watching';
  focusGame();
}

// ---- starting the game ------------------------------------------------------------------------------------------------
function focusGame() {
  try { ui.frame.contentWindow.focus(); } catch { /* not loaded yet */ }
}

// keys pressed while this page (not the game) has focus still drive the ship
const KEYS = { ArrowUp: 'forward', ArrowDown: 'backward', ArrowLeft: 'left', ArrowRight: 'right', a: 'ltrigger', q: 'ltrigger', d: 'rtrigger', e: 'rtrigger' };
for (const type of ['keydown', 'keyup']) {
  window.addEventListener(type, (e) => {
    const k = KEYS[e.key] ?? KEYS[e.key.toLowerCase?.()];
    const keys = state.gw?.hexGL?.components?.shipControls?.key;
    if (!k || !keys || e.target.closest?.('input, textarea')) return;
    keys[k] = type === 'keydown';
    e.preventDefault();
  });
}

async function startRace() {
  const d = state.gw.document;
  ui.cover.classList.add('gone');
  d.getElementById('start')?.click();
  await sleep(250);
  d.getElementById('step-2')?.click();
  focusGame();
  for (let i = 0; i < 600 && !state.gw.hexGL?.gameplay; i++) await sleep(100);
  if (!state.gw.hexGL?.gameplay) { ui.verdict.textContent = 'The game did not start'; return; }
  hookRender();
  keepShipOnTrack();
  for (const b of ui.bugs.querySelectorAll('.bug')) b.disabled = false;
  ui.name.disabled = false;
  ui.verdict.textContent = state.session ? 'Watching' : 'Loading the model';
  watchRaceEnd();
}

// the race ends after three laps, or early when the ship turns back; start a new one with the same bug
async function watchRaceEnd() {
  for (;;) {
    await sleep(1000);
    const hx = state.gw?.hexGL;
    if (!hx || state.frozen) continue;
    if (!hx.active || hx.gameplay?.step === 100) {
      const bug = state.bug;
      if (undo) { undo(); undo = null; }
      state.hooked = false;
      ui.frame.src = ui.frame.src;
      await new Promise((ok) => ui.frame.addEventListener('load', ok, { once: true }));
      state.gw = ui.frame.contentWindow;
      await startRace();
      if (bug) { state.tally.shipped--; pickBug(bug); }
      return;
    }
  }
}

// the game page may finish loading before this module runs
function gameLoaded() {
  if (state.gw) return;
  state.gw = ui.frame.contentWindow;
  ui.go.disabled = false;
  ui.go.textContent = 'Start driving';
}
const ready = () => ui.frame.contentDocument?.readyState === 'complete' && ui.frame.contentWindow?.bkcore?.hexgl?.HexGL;
ui.go.addEventListener('click', () => startRace());
ui.name.addEventListener('click', () => nameIt());
ui.resume.addEventListener('click', () => resume());
ui.showHeat.addEventListener('change', () => {
  ui.stage.classList.toggle('show-heat', ui.showHeat.checked || state.frozen);
  if (!ui.showHeat.checked && !state.frozen) heatCtx.clearRect(0, 0, W, FH);
  focusGame();
});
new ResizeObserver(() => ui.stage.style.setProperty('--fit', String(ui.stage.clientWidth / 1280))).observe(ui.stage);
const touch = matchMedia('(pointer: coarse)').matches;
if (touch) $('keys').textContent = 'Touch the left and right of the game to steer';
ui.frame.src = touch ? ui.frame.dataset.src.replace('controlType=0', 'controlType=1') : ui.frame.dataset.src;
(async () => {
  while (!ready()) await sleep(200);
  gameLoaded();
})();

window.__fhlive = state; // for tests and the curious: the scores and flags so far
buildBugButtons();
drawSpark();
loadModel().catch((e) => {
  console.error(e);
  ui.engine.textContent = 'the model could not load';
  ui.verdict.textContent = 'Not available';
  ui.coverNote.textContent = `framehound's model could not start in this browser (${e.message}). You can still play, or see a recorded run.`;
});
