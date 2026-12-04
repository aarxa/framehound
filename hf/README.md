---
license: other
license_name: mixed
license_link: LICENSE.md
pretty_name: framehound frames
task_categories:
- image-segmentation
- image-classification
tags:
- rendering
- graphics
- game-testing
- glitch-detection
- vulkan
- webgl
- godot
size_categories:
- 1K<n<10K
configs:
- config_name: tps-demo
  data_files:
  - split: train
    path: tps-demo/train-*.parquet
  - split: test
    path: tps-demo/test-*.parquet
- config_name: godot-scene
  data_files:
  - split: train
    path: godot-scene/train-*.parquet
  - split: test
    path: godot-scene/test-*.parquet
- config_name: hexgl
  data_files:
  - split: train
    path: hexgl/train-*.parquet
  - split: validation
    path: hexgl/validation-*.parquet
  - split: test
    path: hexgl/test-*.parquet
- config_name: edelweiss
  data_files:
  - split: train
    path: edelweiss/train-*.parquet
  - split: validation
    path: edelweiss/validation-*.parquet
  - split: test
    path: edelweiss/test-*.parquet
---

# framehound frames

Frames from four real-time 3D apps, each rendered clean and then again with one draw call broken on purpose. Every
row has the clean frame, the broken frame, a mask of the pixels that changed, the kind of glitch, and the draw call
that was broken.

The frames were captured by [framehound](https://github.com/aarxa/framehound), which learns what one game looks like
when its rendering breaks, then watches new builds for broken frames and names the draw call behind them. Two capture
tools made this data: a WebGL injector that runs inside a browser page, and a Vulkan layer (C++) that runs inside native
apps. Both break the app's own draw calls on the GPU, so the broken frames come out of the real engine, with its own
lighting, shadows and post effects.

![Clean frame, broken frame, and the changed pixels in red, for one row of each set](preview.jpg)

From the top: the TPS demo with one of a door's textures swapped for a fallback (a non-colour texture, so the door
darkens instead of turning magenta); the Godot test scene with a wall inside out; HexGL with the track's texture
missing; Edelweiss with a wall blended additively, so it turns see-through.

## Sets

| Set | App | Captured with | Rows: train / validation / test |
|---|---|---|---|
| `tps-demo` | Godot's [third-person shooter demo](https://github.com/godotengine/tps-demo) (commit `a82f154`), on Godot 4.7.2 | Vulkan layer | 921 / – / 201 |
| `godot-scene` | a small courtyard scene made for testing, on Godot 4.7.2 | Vulkan layer | 478 / – / 107 |
| `hexgl` | [HexGL](https://github.com/BKcore/HexGL), a three.js racing game | WebGL injector | 753 / 183 / 487 |
| `edelweiss` | [Edelweiss](https://github.com/felixmariotto/Edelweiss), a three.js platformer | WebGL injector | 386 / 98 / 198 |

3,812 rows in all. Frames are 768×432 PNG.

The splits follow time, so a model is scored on views it hasn't seen. In the Vulkan sets, `test` is the last fifth of
the play. In the WebGL games, `validation` is the last fifth of the first play-through and `test` is a second one (a new
race in HexGL, a new walk in Edelweiss). Rows within a split come from the same play, and one clean frame is broken
several ways, so neighbouring rows look alike.

Each app was played by a script. The Vulkan sets were captured through MoltenVK on an Apple M4 Pro, the WebGL games in
headless Chrome.

## Loading

```python
from datasets import load_dataset

ds = load_dataset("REPO_ID", "tps-demo", split="train")
row = ds[0]
row["clean"], row["glitched"], row["mask"]  # PIL images
row["glitch"], row["draw_call"], row["draw_index"]
```

## Columns

| Column | What it holds |
|---|---|
| `id` | set, split and capture number |
| `app` | the app |
| `engine` | `vulkan` or `webgl` |
| `moment` | which captured frame of the play, counting from 0 |
| `frame` | the app's own frame number (Vulkan sets only; the WebGL games run on wall-clock time) |
| `glitch` | the kind of breakage, below |
| `details` | JSON with the specifics, such as the fallback texture and the slot it went into |
| `changed_fraction` | share of pixels whose largest channel change is over 12 (of 255): the mask |
| `strong_fraction` | share of pixels that changed by over 40 |
| `mean_change` | mean of the largest channel change over the mask's pixels |
| `draw_index` | position of the broken draw among the frame's draw calls |
| `draw_call` | the call: `drawElements`, `drawArrays`, `vkCmdDrawIndexed`, `vkCmdDraw` and so on |
| `draw_count` | the draw's index or vertex count |
| `clean` | the frame as the app drew it |
| `glitched` | the same frame with the draw broken |
| `mask` | the pixels that changed (255) and those that didn't (0) |

The mask covers every pixel that changed, including knock-on effects such as the shadow of an object that is no longer
drawn, or glow spreading from a too-bright one.

In the Vulkan sets a glitch breaks a whole mesh whenever the layer can tell which mesh a draw uses (nearly always):
every draw of that mesh in the frame, which in Godot means its shadow-map, depth pre-pass and colour draws.
`draw_index` is then the draw that was picked, and the others are the same mesh in other passes.

## Glitches

| Glitch | What happens to the draw | Sets |
|---|---|---|
| `missing_texture` | a texture is swapped for a fallback: magenta or black checker, flat magenta, black, white or grey | all |
| `missing_draw` | it never happens: a missing wall, a body without a head | all |
| `inside_out` | culling is flipped and the inside shows | all |
| `depth_test_off` | it draws over whatever should hide it | all |
| `additive_blend` | it's blended additively, so it glows and turns see-through | all but `godot-scene` |
| `dropped_faces` | a run of its triangles is skipped, leaving a hole | Vulkan sets |
| `exploded_vertices` | a few vertices get garbage positions and drag spikes across the frame | WebGL games |
| `broken_indices` | its index data is corrupted, so triangles join the wrong vertices | WebGL games |
| `lost_uvs` | its texture coordinates are lost and the surface takes one texel's colour | WebGL games |
| `stretched_uvs` | its texture coordinates are squashed and the texture smears | WebGL games |
| `nan_color` | its material colour becomes NaN or zero, so it goes black | WebGL games |

Every frame was broken many times, and a copy was kept only if the glitch shows: at least 0.2% of the frame changed,
at least 0.1% changed plainly, in one connected patch, and the frame didn't go blank. In a big frame most draws are
small or hidden, so most copies were dropped: in the TPS demo, 1,122 of 14,400 were kept.

## What it's for

- Training or testing a glitch detector for one of these apps, or checking whether a detector made for one app works
  on another.
- Finding where a glitch is (the mask) and which draw call caused it.
- Asking a vision model whether a frame is broken, and where, with the clean frame as a reference or without it.

## Limits

- The glitches are made on purpose, by breaking one draw at a time. Real bugs can look different: a wrong texture that
  is a real texture, a shader that is slightly off, several things broken at once.
- Four apps, each played along one path. A model trained on one app's rows says little about other apps.
- Small glitches are rare, since copies that barely change the frame were dropped.
- One machine, one resolution.

## Licences

The frames show other people's games, so each set keeps its source's licence. See [LICENSE.md](LICENSE.md).

| Set | Licence |
|---|---|
| `tps-demo` | CC BY 3.0. Art by Juan Linietsky and Fernando Miguel Calabró; code MIT, by Juan Linietsky and Godot Engine contributors |
| `godot-scene` | CC BY 4.0 |
| `hexgl` | MIT, by Thibaut Despoulain. HexGL's README puts its code and resources under MIT unless a file says otherwise; some of its code files still carry an older CC BY-NC 3.0 header |
| `edelweiss` | CC0 1.0, by Felix Mariotto |

The masks, labels and other columns are CC BY 4.0.

## Citation

```bibtex
@misc{rajgor2026framehound,
  author = {Rajgor, Aarya},
  title = {framehound frames: clean and broken frames from real 3D apps},
  year = {2026},
  howpublished = {\url{https://huggingface.co/datasets/REPO_ID}}
}
```
