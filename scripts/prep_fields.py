"""Prepare training frames and initial painter shape fields.

1. frames: every video under --src (dirs of JPEGs) -> data/frames/<vid>/<i:05d>.jpg, 512 px centre crop.
2. fields: the painter paints one random frame per video (first half of each video), at a range of
   shape counts, in batches; shards go to data/fields/ (and a copy to --mirror).
"""
import argparse, glob, os, random, time
from multiprocessing import Pool
import torch
from svg_painter.model import load_model
from svg_painter.offset import load_heads
from svg_painter.paint import paint, parse_plan, plan_size
from svgvideo.data import square512, Frames

PLANS = ["1:64", "1:96,2:32", "1:128,2:64", "1:128,2:64,4:32", "1:256,2:128,4:64", "1:256,2:128,4:64,8:16"]


def convert(job):
    src, dst = job
    os.makedirs(dst, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src, "*.jpg")))
    for i, f in enumerate(files):
        out = os.path.join(dst, f"{i:05d}.jpg")
        if not os.path.exists(out):
            square512(f).save(out, quality=90)
    return len(files)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", nargs="+", required=True, help="folders whose subfolders are videos of JPEG frames")
    p.add_argument("--data", default="data")
    p.add_argument("--min_frames", type=int, default=40)
    p.add_argument("--ckpt", default="weights/painter.pt")
    p.add_argument("--heads", default="weights/heads.pt")
    p.add_argument("--head", default="grad", help="offset head: grad, or edge for heads rebuilt by tools/painter_from_onnx.py")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--plans", default=";".join(PLANS))
    p.add_argument("--per_plan", type=int, default=0, help="videos per plan (0 = split all videos evenly, -1 = every video for every plan)")
    p.add_argument("--exclude", default="", help="comma-separated video names to leave out (held-out evaluation clips)")
    p.add_argument("--mirror", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--frames_only", type=int, default=0)
    a = p.parse_args()
    root = os.path.join(a.data, "frames")
    exclude = set(a.exclude.split(",")) if a.exclude else set()
    jobs = []
    for s in a.src:
        for d in sorted(os.listdir(s)):
            fs = glob.glob(os.path.join(s, d, "*.jpg"))
            if len(fs) >= a.min_frames and d not in exclude:
                jobs.append((os.path.join(s, d), os.path.join(root, d)))
    t0 = time.time()
    with Pool(os.cpu_count()) as pool:
        n = pool.map(convert, jobs, chunksize=4)
    print(f"frames: {len(jobs)} videos, {sum(n)} frames in {time.time() - t0:.0f}s", flush=True)
    if a.frames_only:
        return

    dev = torch.device(a.device)
    model = load_model(a.ckpt, dev)[0].eval()
    heads = load_heads(a.heads, dev)
    fr = Frames(root)
    vids = sorted(fr.videos)
    rng = random.Random(a.seed)
    rng.shuffle(vids)
    plans = a.plans.split(";")
    per = len(vids) if a.per_plan == -1 else (a.per_plan or len(vids) // len(plans))
    fd = os.path.join(a.data, "fields")
    os.makedirs(fd, exist_ok=True)
    for pi, plan in enumerate(plans):
        mine = vids if a.per_plan == -1 else vids[pi * per:(pi + 1) * per]
        for bi in range(0, len(mine), a.batch):
            name = f"p{pi}_b{bi // a.batch:03d}.pt"
            if os.path.exists(os.path.join(fd, name)):
                continue
            chunk = mine[bi:bi + a.batch]
            f0 = [rng.randrange(0, max(1, fr.videos[v] // 2)) for v in chunk]
            ref = torch.cat([fr.load(v, [f], dev) for v, f in zip(chunk, f0)])
            t1 = time.time()
            out = paint(model, ref, parse_plan(plan), heads, a.head)
            items = []
            tiles = torch.tensor(out["tiles"], dtype=torch.float32)
            for b, (v, f) in enumerate(zip(chunk, f0)):
                keep = out["keep"][b].cpu()
                t = tiles[out["tile"][keep]]
                clip = torch.stack([t[:, 0], t[:, 1], t[:, 0] + t[:, 2], t[:, 1] + t[:, 3]], 1)
                items.append(dict(vid=v, f0=f, C=out["C"][b].cpu()[keep].float(), clip=clip,
                                  psnr=float(-10 * torch.log10(out["mse"][b, -1]))))
            torch.save(items, os.path.join(fd, name))
            if a.mirror:
                os.makedirs(a.mirror, exist_ok=True)
                torch.save(items, os.path.join(a.mirror, name))
            print(f"plan {plan} ({plan_size(parse_plan(plan))}): batch {bi // a.batch} of {len(chunk)} in {time.time() - t1:.0f}s, "
                  f"psnr {sum(i['psnr'] for i in items) / len(items):.2f}", flush=True)


if __name__ == "__main__":
    main()
