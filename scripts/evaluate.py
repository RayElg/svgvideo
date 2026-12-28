"""Evaluate the tracker on held-out DAVIS clips (none are in the training data).

    python scripts/evaluate.py --davis data/DAVIS --out out/eval

Every clip starts from the painter's first frame (cached in <out>/init.pt, or --init). Reports PSNR
at the last frame and over all frames, flicker (how much the render changes beyond the video's own
change), new shapes per frame, and survival (share of shapes still present 10 frames later).
"""
import argparse, json, os, time
import numpy as np
import torch
from svgvideo.pipeline import Tracker, Settings
from svgvideo.video import load_davis, psnr, survival, save_image, EVAL_CLIPS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--davis", default="data/DAVIS", help="folder holding JPEGImages/480p")
    p.add_argument("--clips", default=EVAL_CLIPS)
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--weights", default="weights")
    p.add_argument("--init", default="", help="first-frame shapes saved by an earlier run")
    p.add_argument("--out", default="out/eval")
    p.add_argument("--frames_dir", default="", help="save every rendered frame as JPEG here")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--paint_only", type=int, default=0, help="only paint and save the first frames (needs just the painter)")
    for k, v in Settings().__dict__.items():
        p.add_argument(f"--{k}", type=type(v), default=v)
    a = p.parse_args()
    st = Settings(**{k: getattr(a, k) for k in Settings().__dict__})
    os.makedirs(a.out, exist_ok=True)
    names = a.clips.split(",")
    init_path = a.init or os.path.join(a.out, "init.pt")
    saved = torch.load(init_path) if os.path.exists(init_path) else {}
    if a.paint_only:
        from svg_painter.model import load_model
        from svg_painter.offset import load_heads
        tr = Tracker(None, None, None, a.device, st, load_model(os.path.join(a.weights, "painter.pt"), a.device)[0].eval(),
                     load_heads(os.path.join(a.weights, "heads.pt"), a.device))
        if torch.load(os.path.join(a.weights, "heads.pt"), map_location="cpu").get("edge_only"):
            tr.head_kind = "edge"
        for n in names:
            if n not in saved:
                C, clip = tr.paint(load_davis(a.davis, n, 1)[0].to(tr.dev))
                saved[n] = dict(C=C.cpu(), clip=clip.cpu())
                print(f"{n}: {C.shape[0]} shapes", flush=True)
        torch.save(saved, init_path)
        return
    tr = Tracker.from_weights(a.weights, a.device, st, painter=any(n not in saved for n in names))

    res, surv, ms = {}, {}, []
    for n in names:
        V = load_davis(a.davis, n, a.frames)
        if n in saved:
            tr.start(V[0], saved[n]["C"], saved[n]["clip"])
        else:
            tr.start(V[0])
            saved[n] = dict(C=tr.C.cpu(), clip=tr.clip.cpu())
            torch.save(saved, init_path)
        prev_img, prev_frame = tr.render(), V[0].to(tr.dev)
        rows, alive = [], [tr.ids.cpu()]
        for f in range(1, V.shape[0]):
            cur = V[f].to(tr.dev)
            t0 = time.time()
            tr.step(cur)
            if tr.dev.type == "cuda":
                torch.cuda.synchronize()
            ms.append(1000 * (time.time() - t0))
            img = tr.render()
            flick = float(((img - prev_img) - (cur - prev_frame)).abs().mean())
            rows.append(dict(f=f, psnr=psnr(img, cur), n=tr.C.shape[0], new=tr.last["new"], flick=flick))
            alive.append(tr.ids.cpu())
            prev_img, prev_frame = img, cur
            if a.frames_dir:
                os.makedirs(os.path.join(a.frames_dir, n), exist_ok=True)
                save_image(img, os.path.join(a.frames_dir, n, f"{f:03d}.jpg"))
        res[n], surv[n] = rows, survival(alive)
        print(f"{n}: frame {rows[-1]['f']} {rows[-1]['psnr']:.2f} dB, mean {np.mean([r['psnr'] for r in rows]):.2f}, "
              f"{rows[-1]['n']} shapes, survival {surv[n]['surv10']:.2f}", flush=True)

    allr = [r for rows in res.values() for r in rows]
    summary = dict(last=float(np.mean([rows[-1]["psnr"] for rows in res.values()])), mean=float(np.mean([r["psnr"] for r in allr])),
                   flicker=1000 * float(np.mean([r["flick"] for r in allr])), new=float(np.mean([r["new"] for r in allr])),
                   surv10=float(np.mean([s["surv10"] for s in surv.values()])), ms_median=float(np.median(ms[2:] or ms)))
    print(f"last frame {summary['last']:.2f} dB, all frames {summary['mean']:.2f} dB, flicker x1000 {summary['flicker']:.1f}, "
          f"new shapes/frame {summary['new']:.1f}, survival {summary['surv10']:.2f}, {summary['ms_median']:.0f} ms/frame")
    with open(os.path.join(a.out, "metrics.json"), "w") as fh:
        json.dump(dict(settings=tr.settings(), summary=summary, survival=surv, metrics=res), fh)


if __name__ == "__main__":
    main()
