# Training

The released weights came out of a chain of runs rather than one script. Below is that chain,
with the exact flags, so it can be reproduced or shortened. All runs used one RTX 5090 (32 GB).

## 0. Data and the painter

```bash
sh scripts/get_data.sh --ytvos                     # DAVIS 2017 trainval + YouTube-VOS 2019 valid/test
python scripts/evaluate.py --paint_only 1          # first frames of the 8 held-out clips -> out/eval/init.pt
```

Place `painter.pt` and `heads.pt` from svgpainter in `weights/` (or rebuild them with `python tools/painter_from_onnx.py --model_dir <svgpainter>/web/model`; that `heads.pt` has only the `edge` head, so pass `--head edge` to `prep_fields.py`).

The eight evaluation clips (`bear, blackswan, car-shadow, dance-twirl, dog, horsejump-high,
parkour, soapbox`) are excluded from every training set below.

```bash
EVAL=bear,blackswan,car-shadow,dance-twirl,dog,horsejump-high,parkour,soapbox
YT=$(find data/ytvos -name '*.jpg' -printf '%h\n' | sort -u | xargs -n1 dirname | sort -u)
# frames (512 px crops) and painter fields (one painted frame per video, at several shape counts)
python scripts/prep_fields.py --src $YT data/DAVIS/JPEGImages/480p --exclude $EVAL --min_frames 30
```

## 1. FlowLite (optical flow, 1.07M params)

Distilled from torchvision's RAFT-large at 256 px.

```bash
python scripts/train_flow.py --out out/flowlite --steps 60000 --batch 16 --lr 4e-4 --cosine 1
```

## 2. ShapeStep (tracking network)

Trained on its own rollouts with the render loss. Flow comes from RAFT here (`--flow_ckpt` switches to
FlowLite, which later matched RAFT inside the tracker).

```bash
# v1c: DAVIS-only fields (the original run also used the DAVIS test-dev and test-challenge videos)
python scripts/train_shapestep.py --out out/v1c --steps 3000 --batch 8 --iters 3 --grad 1 --bounded 1 --aug 1 --l_keep 0 --lr 1.5e-4
# v2: fine-tuned on the full data
python scripts/train_shapestep.py --out out/shapestep --init_net out/v1c/ckpt.pt --steps 5000 --batch 8 \
  --iters 3 --grad 1 --bounded 1 --aug 1 --l_keep 0 --lr 1e-4
```

## 3. CreateHead (new shapes)

Trained on top of the frozen FlowLite and ShapeStep.

```bash
python scripts/train_create.py --out out/create --steps 4000 --batch 8
```

## 4. Joint fine-tuning

ShapeStep and CreateHead trained together over multi-frame rollouts, with a flicker term and a cost
per new shape. Four runs, each starting from the previous one:

```bash
J="python scripts/train_joint.py --batch 6"
$J --out out/joint  --net out/shapestep/ckpt.pt --create out/create/ckpt.pt --steps 3000
$J --out out/fine   --net out/joint/net.pt --create out/joint/create.pt --fine 1 --m_max 128 --l_count 5e-7 --steps 2000
$J --out out/joint2 --net out/fine/net.pt  --create out/fine/create.pt  --fine 1 --occ 1 --rounds 2 --m_max 128 --m2 64 \
   --res_c 512 --max_k 8 --l_count 5e-7 --evict cost --steps 1200
$J --out out/final  --net out/joint2/net.pt --create out/joint2/create.pt --fine 1 --occ 1 --rounds 2 --m_max 128 --m2 64 \
   --res_c 512 --max_k 8 --l_count 5e-7 --evict cost --steps 800 --lr_net 5e-5 --attn_k 32
```

- `joint`: creation learns to stay sparse; tracking learns to keep what creation adds.
- `fine`: adds an 8 px candidate grid, so creation recovers fine detail on revealed areas.
- `joint2`: creation sees a disocclusion map and gets two rounds; loss at 512 px over rollouts of up to
  8 frames; shapes are kept by exact removal cost.
- `final`: each shape attends to its 32 nearest shapes instead of all shapes (for speed), at the
  same quality.

`out/final/net.pt` and `out/final/create.pt` are the released `shapestep.pt` and `createhead.pt`.

## Results along the chain

Held-out clips, PSNR at frame 29 (8 clips x 30 frames):

| Stage | PSNR (dB) |
|---|---:|
| Warp only (flow-fitted affine per shape) | 23.2 |
| ShapeStep v2 + painter fill | 25.85 |
| + CreateHead instead of the painter | 25.35 |
| joint | 25.37 |
| fine | 26.36 |
| joint2 (removal-cost keep rule) | 26.59 |
| final | 26.61 |

Rows up to `fine` keep shapes by visible area; the last two use the removal-cost rule (keep decay 0.8,
no minimum creation score), which keeps more shapes alive 10 frames later (82% vs 67%).
