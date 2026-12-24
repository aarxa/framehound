# framehound live

A page where you drive [HexGL](https://github.com/BKcore/HexGL) (BKcore, MIT), ship a rendering bug into the running
game, and watch framehound catch it. Everything runs in the browser: the game, framehound's WebGL injector, and the
detector it learned for HexGL, run with [ONNX Runtime Web](https://onnxruntime.ai/) on WebGPU (or WebAssembly where
WebGPU is missing). Nothing is uploaded.

Live at [framehound.netlify.app](https://framehound.netlify.app/).

## How it works

- **The game** is HexGL as published, with its analytics removed and `generator/inject/glitch-gl.js` loaded before any
  WebGL context exists. It renders at 1280×720, the size framehound learned at, and is scaled to fit the page.
- **Watching.** Right after each frame is drawn, the page copies it at 768×432 and runs the detector, several times a
  second on WebGPU (about 45 ms a check on an M-series Mac) or once every couple of seconds on WebAssembly. A frame
  scoring over the line set while learning (5% of correct frames over it) counts as broken; three of the last five
  checks must agree before the page flags it.
- **Shipping a bug.** Two bugs are made in three.js: the ship's material is given the track's texture (the wrong file
  shipped), or an empty texture (one that never loaded). Four are made by the injector's live mode, `__fh.live()`: the
  draw call that reads the ship's texture is found once, then broken the same way in every frame (inside out,
  stretched or lost texture coordinates, corrupt vertices). These are the same breakages framehound learned from, now
  applied while the game runs rather than to single frozen frames.
- **Naming the draw.** The page waits for a check over the line, freezes the game right after it, and settles and
  scores the frozen frame. If it is still over the line, `__fh.locate()` redraws it with each draw call left out and
  ranks the draws whose pixels fill the flagged area, as `framehound watch` does. The heatmap can be hot in two places,
  the bug and scenery close to the camera, so the page looks at the two largest hot areas and ranks each on its own
  heat.
- HexGL ends a race when the ship ends up inside a wall, even in godmode. The page puts the ship back where it was about
  a second earlier instead, so the race (and the bug you shipped) keeps going.

## Build

```bash
git clone https://github.com/BKcore/HexGL sources/HexGL
npm install
node framehound.mjs learn '/HexGL/index.html?controlType=0&hud=0&godmode=1' --id hexgl --serve sources \
  --driver generator/apps/drivers/hexgl.mjs     # or use an existing models/hexgl
.venv/bin/pip install onnx onnxruntime onnxconverter-common   # for the export
node scripts/build-live.mjs                   # writes live/dist
```

`build-live.mjs` exports the model with `train/export_onnx.py` (half-precision weights, float32 in and out; it checks
the export against PyTorch on saved frames and fails if any score differs by more than 0.01), copies the game and the
injector, and writes `live/dist`, a static site. Serve it from any static host. Three choices keep every file under
1 MB, so the site can be published file by file:

- The model is split into 1 MB parts (`model/model.onnx.000` and on); the page fetches them six at a time and joins
  them, checking the total size against `model/model.json`.
- ONNX Runtime Web loads from jsDelivr, pinned to the version in `package.json`. `node scripts/build-live.mjs --ort local`
  copies it into the site instead.
- HexGL's 1.5 MB background music is replaced with a second of silence. The game waits for every sound to load before
  it starts, and the music has nothing to do with rendering.

It is published on Netlify: put `live/dist` together with the recorded run (`run/`) and its report (`report/`), then
`netlify deploy --prod --dir <that folder>`.

The first visit downloads about 70 MB: the 47 MB model, about 17 MB of game, and about 5 MB of ONNX Runtime.
Add `?engine=wasm` to the page's address to try the WebAssembly path on a machine that has WebGPU.

The ResNet-34 detector exports to 47 MB. ResNet-18 (27 MB) and MobileNetV2 (13 MB) models learned from the same play
score about the same on held-out frames (AUROC 0.861 and 0.867, against 0.863), but in the running game they caught
far fewer bugs: a ship drawn inside out was over the line in 25 of 88 and 22 of 87 checks, against 80 of 82. So the page
uses ResNet-34.

## Measured

Two test drives in headless Chrome with WebGPU on an M-series Mac: 20 seconds of the correct build, then each bug (and
the mystery bug) shipped for 12 seconds and named once, the ship at full throttle with random steering. "Flagged" is
the time until three of five checks agreed.

| Bug | Checks over the line | Flagged after | Named first |
|---|---|---|---|
| Wrong texture file | 102 of 133 | 0.5–1.5 s | 2 of 2 |
| Texture never loaded | 104 of 133 | 0.5 s | 2 of 2 |
| Inside out | 130 of 132 | 0.5 s | 2 of 2 |
| Stretched texture | 138 of 197 | 0.6–1.1 s | 3 of 3 |
| Lost texture coordinates | 120 of 199 | 0.9–1.7 s | 3 of 3 |
| Corrupt vertices | 38 of 132 | 0.5–5.8 s | 1 of 2 |
| The correct build | 0 of 219 | never | |

On the published page (December 23, same setup, one drive): wrong texture and inside out were flagged and named first;
the mystery bug came up as corrupt vertices and was flagged but not named; the correct build had 0 of 56 checks over the
line. On the WebAssembly path checks are about 1.5 s apart, so there are fewer frames to choose from: a stretched texture
was flagged within a few checks, but the ship's draw came second, not first.

Two drives are a small sample. An earlier version that looked only at the largest hot area missed both texture bugs
in one drive, when a building close to the camera ran hotter than the ship.

Corrupt vertices is the weak one: fewer of its frames are over the line, so it can take a few seconds to be flagged,
and the spikes cross other draws, so the area framehound picks may not hold enough of the ship. A seventh bug, dropped
triangles, was taken out: it was flagged, but the flagged pixels are the track showing through the holes, so it blamed
the track.

The mystery bug is one of the six, picked at random.
