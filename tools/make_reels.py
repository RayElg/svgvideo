"""Pre-computed demo reels for the web page.

    python tools/make_reels.py clips/black-cat.mp4 clips/cheetah clips/monarch --out web/dist/reels --frames 192

For each clip (a video file or a folder of frames; the name is the file or folder name) this writes
    reels/<name>.mp4       source | tracked shapes | outlines, side by side, H.264
    reels/<name>.jpg       the first frame of that, as the poster
    reels/<name>-svg.zip   one SVG per frame
and reels/reels.json, the entries to paste into web/config.json under "reels".
"""
import argparse, json, os, time, zipfile
import numpy as np
import torch
from PIL import Image
from svgvideo.pipeline import Tracker, Settings
from svgvideo.video import load_frames, psnr, to_svg, draw_outlines, survival


def u8(img):
    return (img.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clips", nargs="+")
    p.add_argument("--out", default="web/dist/reels")
    p.add_argument("--weights", default="weights")
    p.add_argument("--frames", type=int, default=None)
    p.add_argument("--fps", type=float, default=24)
    p.add_argument("--panel", type=int, default=384, help="pixel size of each of the three panels")
    p.add_argument("--titles", default="", help="comma-separated display titles, in clip order")
    p.add_argument("--url", default="reels/", help="path of the reels folder as the page sees it")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for k, v in Settings().__dict__.items():
        p.add_argument(f"--{k}", type=type(v), default=v)
    a = p.parse_args()
    import imageio.v2 as iio
    st = Settings(**{k: getattr(a, k) for k in Settings().__dict__})
    os.makedirs(a.out, exist_ok=True)
    tr = Tracker.from_weights(a.weights, a.device, st)
    titles = a.titles.split(",") if a.titles else []
    entries = []
    for ci, path in enumerate(a.clips):
        name = os.path.splitext(os.path.basename(os.path.normpath(path)))[0]
        V = load_frames(path, a.frames)
        w = iio.get_writer(os.path.join(a.out, f"{name}.mp4"), fps=a.fps, codec="libx264", macro_block_size=16, pixelformat="yuv420p",
                           output_params=["-crf", "28", "-preset", "slow", "-movflags", "+faststart"])
        zf = zipfile.ZipFile(os.path.join(a.out, f"{name}-svg.zip"), "w", zipfile.ZIP_DEFLATED)
        ps, ms, alive = [], [], []
        for f in range(V.shape[0]):
            t0 = time.time()
            (tr.start if f == 0 else tr.step)(V[f])
            if tr.dev.type == "cuda":
                torch.cuda.synchronize()
            if f:
                ms.append(1000 * (time.time() - t0))
            img = tr.render()
            ps.append(psnr(img, V[f].to(img.device)))
            alive.append(tr.ids.clone().cpu())
            zf.writestr(f"{f:05d}.svg", to_svg(tr.C, tr.clip))
            row = np.concatenate([u8(V[f]), u8(img), u8(draw_outlines(img, tr.C, tr.ids))], 1)
            if a.panel != 512:
                row = np.asarray(Image.fromarray(row).resize((3 * a.panel, a.panel), Image.LANCZOS))
            w.append_data(row)
            if f == 0:
                Image.fromarray(row).save(os.path.join(a.out, f"{name}.jpg"), quality=85)
            print(f"{name} frame {f}: {ps[-1]:.2f} dB, {tr.C.shape[0]} shapes", flush=True)
        w.close()
        zf.close()
        surv = survival(alive)
        start = sum(int(z) ** 2 * int(n) for z, n in (t.split(":") for t in st.plan.split(",")))
        meta = (f"{V.shape[0]} frames · {start:,} to {tr.C.shape[0]:,} shapes · "
                f"{np.mean(ps):.2f} dB mean · {100 * surv['surv10']:.0f}% 10-frame survival")
        entries.append(dict(name=name, title=titles[ci] if ci < len(titles) else name, video=f"{a.url}{name}.mp4",
                            poster=f"{a.url}{name}.jpg", svg=f"{a.url}{name}-svg.zip", meta=meta,
                            frames=V.shape[0], psnr=round(float(np.mean(ps)), 2), shapes_end=int(tr.C.shape[0]),
                            survive10=round(surv["surv10"], 3),
                            ms=round(float(np.median(ms)), 1) if ms else None, device=a.device))
        with open(os.path.join(a.out, "reels.json"), "w") as fh:
            json.dump(entries, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
