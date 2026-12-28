"""Assets for the web page: 512 px JPEG frames of each clip, and the painter's first-frame shapes for
each starting budget, so the built-in sample clips start immediately without loading the painter.

    python tools/make_web_assets.py clipA.mp4 clipB/ --out web/dist --frames 60

fields-<budget>.bin.gz holds, for every clip: uint32 name length, name (UTF-8), uint32 n,
n x 13 float32 shapes, n x 4 float32 clip rectangles; preceded by a uint32 clip count.
"""
import argparse, gzip, os, struct
import numpy as np
import torch
from svgvideo.pipeline import Tracker, Settings
from svgvideo.video import load_frames, save_image

BUDGETS = {32: "1:32", 64: "1:64", 352: "1:96,2:64", 896: "1:256,2:128,4:8", 2816: "1:256,2:128,4:64,8:16"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clips", nargs="+", help="video files or folders of frames; the clip name is the file or folder name")
    p.add_argument("--out", default="web/dist")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--weights", default="weights")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    tr = Tracker.from_weights(a.weights, a.device)
    first = {}
    for path in a.clips:
        name = os.path.splitext(os.path.basename(path.rstrip("/")))[0]
        V = load_frames(path, a.frames)
        os.makedirs(os.path.join(a.out, "frames", name), exist_ok=True)
        for i, im in enumerate(V):
            save_image(im, os.path.join(a.out, "frames", name, f"{i:03d}.jpg"), quality=90)
        first[name] = V[0].to(tr.dev)
    for budget, plan in BUDGETS.items():
        tr.s = Settings(plan=plan)
        buf = [struct.pack("<I", len(first))]
        for name, im in first.items():
            C, clip = tr.paint(im)
            n = C.shape[0]
            nb = name.encode()
            buf += [struct.pack("<I", len(nb)), nb, struct.pack("<I", n),
                    C.float().cpu().numpy().astype(np.float32).tobytes(), clip.float().cpu().numpy().astype(np.float32).tobytes()]
            print(f"{name}: budget {budget} ({plan}) -> {n} shapes", flush=True)
        with gzip.open(os.path.join(a.out, f"fields-{budget}.bin.gz"), "wb") as fh:
            fh.write(b"".join(buf))


if __name__ == "__main__":
    main()
