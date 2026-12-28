# svgvideo

Turns a video into a sequence of SVG frames, carrying the same vector shapes from frame to frame.

The first frame is painted by [svgpainter](https://github.com/RayElg/svgpainter) (about 2,800
rectangles, ellipses, triangles, curves and blobs). After that, every frame is tracked rather than
repainted:

1. **FlowLite** (1.1M params) estimates optical flow from the previous frame.
2. Each shape is moved by the affine motion fitted to the flow under it.
3. **ShapeStep** (6.8M params) refines shape parameters over three passes. Each shape attends to its 32 nearest neighbours, samples both frames around its position, and takes the render-error gradient as input.
4. **CreateHead** (1M params) adds new shapes in two rounds where the render still misses the frame, such as newly uncovered areas.
5. A keep rule drops shapes whose removal would barely change the error and caps the count.

Shapes persist across frames, so each keeps a fixed ID through the clip.



https://github.com/user-attachments/assets/ece6e8fa-9869-4c4a-9091-710468bc2bac



## Results

Eight held-out DAVIS clips, 30 frames each, starting from 2,816 shapes. PSNR at frame 29:

| Setting | PSNR (dB) | ms per frame (RTX 5090) |
|---|---:|---:|
| Default: 3 passes, 2 creation rounds, removal-cost keep rule | 26.61 | 54 |
| 2 passes | 26.30 | 45 |
| 1 pass | 25.52 | 38 |
| 1 creation round | 26.36 | 51 |
| Visible-area keep rule | 26.70 | 46 |
| Painting every frame from scratch (no tracking) | 29.5 | – |

The visible-area rule scores higher but replaces shapes more often: 69% of shapes are still present
10 frames later, against 82% with the removal-cost rule. Timings are per clip-frame with 8 clips
tracked as a batch.

## Usage

```bash
pip install -e .
# tracker weights: flowlite.pt, shapestep.pt, createhead.pt in weights/
# painter: rebuilt from svgpainter's browser export (enc.onnx, dec.onnx, head.bin, meta.json)
python tools/painter_from_onnx.py --model_dir <svgpainter>/web/model --out weights
python scripts/track.py clip.mp4 --out out/clip --video 1 --outlines 1
```

The browser export carries only the painter's `edge` offset head (about 0.05 dB below the `grad` head on photos); a `heads.pt` with both heads is used as is.

This writes `out/clip/svg/00000.svg …`, `render.mp4`, `outlines.mp4` (shape outlines coloured by
identity) and `log.json`. Frames are centre-cropped to 512x512. Every setting in the table is a flag
(`--passes`, `--rounds`, `--keep vis`, `--plan` for the first frame's shape budget, …); see
`--help`. From Python:

```python
from svgvideo.pipeline import Tracker
from svgvideo.video import load_frames, to_svg

frames = load_frames("clip.mp4", frames=60)
tr = Tracker.from_weights("weights", "cuda").start(frames[0])
for f in frames[1:]:
    tr.step(f)
    svg = to_svg(tr.C, tr.clip)   # tr.ids: stable shape identities
```

Evaluation on the held-out clips: `sh scripts/get_data.sh && python scripts/evaluate.py`.

## Browser

The whole tracker also runs in the browser on WebGPU through onnxruntime-web, with rendering,
flow-moment pooling, removal cost and render-error gradients written as WGSL compute shaders
(`web/tracker.mjs`). When WebGPU is unavailable (or when `CPU (WASM)` / `?backend=wasm` is
selected), it falls back to onnxruntime-web's CPU WASM backend (`model32`, full precision) paired
with a pure-JS `CpuRender`. It matches PyTorch on the frames tested (same PSNR, shape counts and
identities), and runs in full or half precision on WebGPU.

```bash
cd web && npm install && cd ..        # vendors onnxruntime-web 1.23.2
python tools/export_onnx.py --out web/dist/model32 && python tools/split_concat.py web/dist/model32/*.onnx
python tools/export_onnx.py --out web/dist/model16 --half 1 && python tools/split_concat.py web/dist/model16/*.onnx
python tools/make_web_assets.py <clips…> --out web/dist
python tools/make_reels.py <clips…> --out web/dist/reels
python web/build.py                   # -> web/dist, a static site
python -m http.server -d web/dist 8000
```

`web/dist` can be served from any static host. Plain HTTP is enough (single-threaded WASM when
falling back); serving `Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp` headers enables multi-threaded WASM in the CPU fallback
path (and in the linked SVG Painter worker). On S3, make sure `.mjs` is served as `text/javascript`
and `.wasm` as `application/wasm`; browsers refuse to load module scripts with a binary content
type.

## Training

All training code is included; see [docs/TRAINING.md](docs/TRAINING.md) for the chain of runs behind
the released weights. The networks were trained on YouTube-VOS 2019 and DAVIS 2017 videos.

## Layout

- `svgvideo/`: the package (`pipeline.py` is the full tracker; `tiles.py` a tiled differentiable
  renderer; `warp.py` flow-fitted motion; `net.py` ShapeStep; `create.py` CreateHead; `flownet.py`
  FlowLite)
- `scripts/`: `track.py`, `evaluate.py`, data preparation and training
- `tools/`: ONNX export, web assets, demo reels, and `painter_from_onnx.py` (svgpainter checkpoints from its browser export)
- `web/`: the browser tracker and page
- `tests/`: renderer parity with the painter's rasteriser, the painter's fast decoder, the full pipeline

## Licence

MIT, see [LICENSE](LICENSE). Datasets are not redistributed and keep their own licences.

### Sample clips

Web page sample clips, all CC0 from Wikimedia Commons, 60 frames each, centre-cropped to 512x512:

| Clip | Source | Author | Window |
|---|---|---|---|
| black-cat | [Black Cat walking](https://commons.wikimedia.org/wiki/File:Black_Cat_walking.webm) | Dzkouslavia | from 1.0 s, 24 fps |
| cheetah | [Rozi the cheetah running at the Cincinnati Zoo](https://commons.wikimedia.org/wiki/File:Rozi_the_cheetah_running_at_the_Cincinnati_Zoo.webm) | HAV0Xunderscore | from 5.5 s, 30 fps |
| monarch | [Monarch butterfly 1](https://commons.wikimedia.org/wiki/File:Monarch_butterfly_1.webm) | Truem | from 33.5 s, 29.97 fps |
 
```bash
ffmpeg -ss 5.5 -i cheetah.webm -frames:v 60 -vf "crop='min(iw,ih)':'min(iw,ih)',scale=512:512:flags=lanczos" frames/cheetah/%03d.png
```
