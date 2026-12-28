"""FastGreedy (eager path on CPU, graph path on CUDA) gives the same tokens as Decoder.sample greedy.

Usage:
    python -m tests.test_fastdecode [device] <image> [batch]
"""
import sys, time
import numpy as np
import torch
from PIL import Image
from svg_painter.model import load_model
from svgvideo.fastdecode import FastGreedy
from svgvideo.fastpaint import _views

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
model = load_model("weights/painter.pt", dev)[0].eval()
torch.manual_seed(0)
im = torch.from_numpy(np.asarray(Image.open(sys.argv[2]).convert("RGB").resize((512, 512))).copy()).permute(2, 0, 1).float()[None].to(dev) / 255
B = int(sys.argv[3]) if len(sys.argv) > 3 else 2
ref = _views(im, 4)[:B] if B <= 16 else _views(im, 4).repeat(B // 16 + 1, 1, 1, 1)[:B]
canvas = torch.ones_like(ref)
fg = FastGreedy(model.dec, use_graph=dev.type == "cuda")
amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
with torch.no_grad(), torch.autocast(**amp):
    mem = model.enc(ref, canvas)
    for K in (8, 4):
        Qa, na = model.dec.sample(mem, 1, K, greedy_first=True)
        Qa, na = Qa[:, 0], na[:, 0]
        Qb, nb = fg.sample(mem, K)
        same = (na == nb) & (Qa == Qb).flatten(1).all(1)
        print(f"K={K}: n {na.tolist()} vs {nb.tolist()}; identical sequences {int(same.sum())}/{B}", flush=True)
        if dev.type == "cuda":
            for name, fn in (("original", lambda: model.dec.sample(mem, 1, K, greedy_first=True)), ("graph", lambda: fg.sample(mem, K))):
                fn(); torch.cuda.synchronize(); t0 = time.time()
                for _ in range(5):
                    fn()
                torch.cuda.synchronize()
                print(f"  {name}: {(time.time() - t0) / 5 * 1000:.1f} ms per group (B={B})", flush=True)
