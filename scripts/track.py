"""Turn a video into a sequence of SVG frames.

    python scripts/track.py clip.mp4 --out out/clip          # or a folder of frames
    python scripts/track.py clip.mp4 --out out/clip --frames 60 --video 1 --outlines 1

Writes out/<name>/svg/00000.svg ..., and with --video an MP4 of the render (and of the shape
outlines, coloured by shape identity, with --outlines). Frames are centre-cropped to 512x512.
"""
import argparse, json, os, time
import torch
from svgvideo.pipeline import Tracker, Settings
from svgvideo.video import load_frames, psnr, to_svg, draw_outlines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="video file or folder of frames")
    p.add_argument("--out", default="out/track")
    p.add_argument("--weights", default="weights")
    p.add_argument("--frames", type=int, default=None, help="stop after this many frames")
    p.add_argument("--stride", type=int, default=1, help="use every n-th frame")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--svg", type=int, default=1, help="write one SVG per frame")
    p.add_argument("--video", type=int, default=0, help="write render.mp4 (needs imageio[ffmpeg])")
    p.add_argument("--outlines", type=int, default=0, help="with --video, also write outlines.mp4")
    p.add_argument("--fps", type=float, default=24)
    for k, v in Settings().__dict__.items():
        p.add_argument(f"--{k}", type=type(v), default=v)
    a = p.parse_args()
    st = Settings(**{k: getattr(a, k) for k in Settings().__dict__})
    os.makedirs(a.out, exist_ok=True)
    if a.svg:
        os.makedirs(os.path.join(a.out, "svg"), exist_ok=True)

    V = load_frames(a.input, a.frames, a.stride)
    tr = Tracker.from_weights(a.weights, a.device, st)
    writers = {}
    if a.video:
        import imageio.v2 as iio
        writers["render"] = iio.get_writer(os.path.join(a.out, "render.mp4"), fps=a.fps, quality=8)
        if a.outlines:
            writers["outlines"] = iio.get_writer(os.path.join(a.out, "outlines.mp4"), fps=a.fps, quality=8)

    log = []
    for f in range(V.shape[0]):
        t0 = time.time()
        (tr.start if f == 0 else tr.step)(V[f])
        if tr.dev.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000 * (time.time() - t0)
        img = tr.render()
        row = dict(f=f, psnr=round(psnr(img, V[f].to(img.device)), 3), shapes=tr.C.shape[0], ms=round(ms, 1), **tr.last)
        log.append(row)
        print(f"frame {f}: {row['psnr']:.2f} dB, {row['shapes']} shapes (+{row['new']} -{row['gone']}), {ms:.0f} ms", flush=True)
        if a.svg:
            with open(os.path.join(a.out, "svg", f"{f:05d}.svg"), "w") as fh:
                fh.write(to_svg(tr.C, tr.clip))
        if "render" in writers:
            writers["render"].append_data((img.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy())
        if "outlines" in writers:
            o = draw_outlines(img, tr.C, tr.ids)
            writers["outlines"].append_data((o * 255).byte().permute(1, 2, 0).cpu().numpy())
    for w in writers.values():
        w.close()
    with open(os.path.join(a.out, "log.json"), "w") as fh:
        json.dump(dict(settings=tr.settings(), frames=log), fh, indent=1)


if __name__ == "__main__":
    main()
