// Builds framehound live: a page where you play HexGL, ship bugs into it while it runs, and watch framehound catch
// them in your browser. Everything runs client-side: HexGL, framehound's injector (generator/inject/glitch-gl.js),
// and the model learned for HexGL, exported to ONNX and run with ONNX Runtime Web (WebGPU, or WebAssembly without it).
//
//   node scripts/build-live.mjs [--model models/hexgl] [--out live/dist] [--ort local]
//
// ONNX Runtime Web is loaded from jsDelivr, at the version in node_modules; --ort local copies it into the site instead.
// The model is split into 1 MB parts, so the site can be published even over a connection that drops large uploads.
// HexGL's background music is replaced by a second of silence, which keeps the site's files under 1 MB.
//
// Needs sources/HexGL (github.com/BKcore/HexGL, MIT), a model made by framehound learn, and the Python environment
// for the ONNX export (onnx, onnxruntime, onnxconverter-common).
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { cp, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const argv = process.argv.slice(2);
const arg = (name, fallback) => (argv.includes(`--${name}`) ? argv[argv.indexOf(`--${name}`) + 1] : fallback);
const model = resolve(root, arg('model', 'models/hexgl'));
const out = resolve(root, arg('out', 'live/dist'));
const hexgl = join(root, 'sources/HexGL');
const ort = join(root, 'node_modules/onnxruntime-web/dist');
const python = process.env.FRAMEHOUND_PYTHON ?? (existsSync(join(root, '.venv/bin/python')) ? join(root, '.venv/bin/python') : 'python3');

for (const [path, hint] of [[hexgl, 'clone github.com/BKcore/HexGL into sources/HexGL'], [join(model, 'model.pt'), 'run framehound learn first'],
  [ort, 'npm install']]) {
  if (!existsSync(path)) throw new Error(`${path} is missing: ${hint}`);
}

await rm(out, { recursive: true, force: true });
await mkdir(out, { recursive: true });

// the page and framehound's injector
for (const f of ['index.html', 'live.js', 'live.css', 'poster.jpg']) await cp(join(root, 'live', f), join(out, f));
await cp(join(root, 'generator/inject/glitch-gl.js'), join(out, 'glitch-gl.js'));

// HexGL, with the injector loaded before any WebGL context exists, and without its analytics and remote icons
const skip = new Set(['.git', 'package.zip', 'cache.appcache', 'manifest.webapp', 'package.webapp', 'launch.coffee', 'replays', 'README.md', 'bg.ogg']);
await cp(hexgl, join(out, 'game'), { recursive: true, filter: (src) => !skip.has(src.split('/').pop()) });
let page = await readFile(join(hexgl, 'index.html'), 'utf8');
const analytics = page.match(/\s*<script type="text\/javascript">\s*\/\/analytics[\s\S]*?<\/script>/);
if (!analytics) throw new Error("HexGL's index.html changed: the analytics block was not found");
page = page.replace(analytics[0], '')
  .replace(/http:\/\/hexgl\.bkcore\.com\/favicon\.png/g, 'favicon.png')
  .replace('<meta charset="utf-8">', '<meta charset="utf-8">\n    <script src="../glitch-gl.js"></script>');
if (!page.includes('../glitch-gl.js')) throw new Error("HexGL's index.html changed: no <meta charset> to load the injector after");
await writeFile(join(out, 'game/index.html'), page);

// a second of silence (8 kHz, 8-bit mono WAV) for the background music; HexGL waits for every sound to decode
const silence = Buffer.alloc(44 + 8000, 128);
silence.write('RIFF', 0); silence.writeUInt32LE(36 + 8000, 4); silence.write('WAVEfmt ', 8); silence.writeUInt32LE(16, 16);
silence.writeUInt16LE(1, 20); silence.writeUInt16LE(1, 22); silence.writeUInt32LE(8000, 24); silence.writeUInt32LE(8000, 28);
silence.writeUInt16LE(1, 32); silence.writeUInt16LE(8, 34); silence.write('data', 36); silence.writeUInt32LE(8000, 40);
await writeFile(join(out, 'game/audio/bg-silent.wav'), silence);
const trackFile = join(out, 'game/bkcore/hexgl/tracks/Cityscape.js');
const track = await readFile(trackFile, 'utf8');
if (!track.includes("'audio/bg.ogg'")) throw new Error("HexGL's Cityscape.js changed: no 'audio/bg.ogg' to replace");
await writeFile(trackFile, track.replaceAll("'audio/bg.ogg'", "'audio/bg-silent.wav'"));

// the model, as ONNX
const exported = spawnSync(python, ['train/export_onnx.py', '--model', model, '--out', join(out, 'model'),
  ...(existsSync(join(root, 'watch/hexgl-wrongtex/frames')) ? ['--frames', 'watch/hexgl-wrongtex/frames'] : [])], { cwd: root, stdio: 'inherit' });
if (exported.status !== 0) throw new Error('the ONNX export failed');

// the model in 1 MB parts, listed in model.json
const PART = 1 << 20;
const onnx = await readFile(join(out, 'model/model.onnx'));
const meta = JSON.parse(await readFile(join(out, 'model/model.json'), 'utf8'));
Object.assign(meta, { bytes: onnx.length, part_bytes: PART, parts: Math.ceil(onnx.length / PART) });
for (let i = 0; i < meta.parts; i++) await writeFile(join(out, `model/model.onnx.${String(i).padStart(3, '0')}`), onnx.subarray(i * PART, (i + 1) * PART));
await writeFile(join(out, 'model/model.json'), JSON.stringify(meta, null, 1));
await rm(join(out, 'model/model.onnx'));

// ONNX Runtime Web: the WebGPU build and the WebAssembly files it loads, from jsDelivr or copied in
const ortVersion = JSON.parse(await readFile(join(root, 'node_modules/onnxruntime-web/package.json'), 'utf8')).version;
let html = await readFile(join(out, 'index.html'), 'utf8');
if (arg('ort', 'cdn') === 'local') {
  await mkdir(join(out, 'ort'));
  for (const f of ['ort.webgpu.min.mjs', 'ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm']) {
    await cp(join(ort, f), join(out, 'ort', f));
  }
  await cp(join(root, 'node_modules/onnxruntime-web/LICENSE'), join(out, 'ort/LICENSE')).catch(() => {});
} else {
  html = html.replace('<meta name="ort" content="./ort/">', `<meta name="ort" content="https://cdn.jsdelivr.net/npm/onnxruntime-web@${ortVersion}/dist/">`);
  if (!html.includes(`onnxruntime-web@${ortVersion}`)) throw new Error('live/index.html has no <meta name="ort"> to point at jsDelivr');
}
await writeFile(join(out, 'index.html'), html);
await cp(join(hexgl, 'LICENSE'), join(out, 'game/LICENSE'));
console.log(`built ${out}`);
