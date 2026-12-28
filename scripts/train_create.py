"""Train CreateHead (learned shape creation) on top of frozen FlowLite + ShapeStep, and evaluate it as
the tracker's fill on the DAVIS evaluation clips against the painter fill."""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from svg_painter.model import load_model
from svg_painter.paint import parse_plan
from svgvideo.net import ShapeStep
from svgvideo.track import net_step, flows, down
from svgvideo.tiles import render
from svgvideo import tiles
from svgvideo.flownet import load_flowlite
from svgvideo.create import CreateHead, select
from svgvideo.data import Frames, Fields
from svgvideo.fastpaint import paint_fast
from svgvideo.fastdecode import FastGreedy
from svgvideo.video import load_davis as load_clip, psnr, EVAL_CLIPS

FULL = torch.tensor([0.0, 0.0, 512.0, 512.0])


def load_step(path, dev):
    ck = torch.load(path, map_location=dev)
    net = ShapeStep(**ck["cfg"]).to(dev).eval()
    net.load_state_dict(ck["net"])
    for q in net.parameters():
        q.requires_grad_(False)
    return net


def prune_cap(C, cl, min_vis, cap):
    with torch.no_grad():
        vis = render(C, cl, 512, want_vis=True)["vis"]
    keep = vis >= min_vis
    if int(keep.sum()) > cap:
        keep = torch.zeros_like(keep)
        keep[vis.topk(cap).indices] = True
    return C[keep], cl[keep]


@torch.no_grad()
def evaluate(head, net, flow, painter, a, dev, log, tag, mode):
    """mode: 'learned' (CreateHead fill), 'painter' (fast painter fill), 'none'."""
    if head is not None:
        head.eval()
    saved = torch.load(a.eval_init)
    names = a.eval_clips.split(",")
    V = torch.stack([load_clip(a.davis, n, a.eval_frames, 1) for n in names]).to(dev)
    B, Fr = V.shape[:2]
    state = [(saved[n]["C"].to(dev), saved[n]["clip"].to(dev)) for n in names]
    cap = [int(1.1 * C.shape[0]) for C, _ in state]
    fg = FastGreedy(painter.dec) if mode == "painter" else None
    res = {n: [] for n in names}
    t_fill = 0.0
    for f in range(1, Fr):
        fl = flows(flow, None, V[:, f - 1], V[:, f])
        new = [net_step(net, C, cl, V[b, f - 1], V[b, f], fl[b], 3) for b, (C, cl) in enumerate(state)]
        new = [prune_cap(C, cl, a.min_vis, 10 ** 9) for C, cl in new]
        torch.cuda.synchronize()
        t0 = time.time()
        if mode == "learned":
            R = torch.stack([render(C, cl, 256)["canvas"] for C, cl in new])
            Cc, e = head(down4(V[:, f]), R)
            Cs, mask = select(Cc, e, a.m)
            add = [(Cs[b][mask[b]], FULL.to(dev).expand(int(mask[b].sum()), 4)) for b in range(B)]
        elif mode == "painter":
            canv = torch.stack([render(C, cl, 512)["canvas"] for C, cl in new])
            o = paint_fast(painter, V[:, f], parse_plan(a.eval_fill), None, canvas=canv, decoder=fg)
            add = [(o["C"][b][o["keep"][b]].float(), o["clip"][b][o["keep"][b]].float()) for b in range(B)]
        else:
            add = [(torch.zeros(0, new[0][0].shape[1], device=dev), torch.zeros(0, 4, device=dev)) for _ in range(B)]
        torch.cuda.synchronize()
        t_fill += time.time() - t0
        for b in range(B):
            C, cl = prune_cap(torch.cat([new[b][0], add[b][0]]), torch.cat([new[b][1], add[b][1]]), a.min_vis, cap[b])
            state[b] = (C, cl)
            res[names[b]].append(dict(f=f, psnr=psnr(render(C, cl, 512)["canvas"], V[b, f]), n=C.shape[0]))
    last = float(np.mean([r[-1]["psnr"] for r in res.values()]))
    mean_all = float(np.mean([x["psnr"] for r in res.values() for x in r]))
    log(f"eval {tag} [{mode}]: frame {Fr - 1} psnr {last:.2f}, mean over frames {mean_all:.2f}, shapes {np.mean([r[-1]['n'] for r in res.values()]):.0f}, "
        f"fill {t_fill / (Fr - 1) * 1000:.0f} ms per frame ({B} clips)")
    if head is not None:
        head.train()
    return dict(tag=tag, mode=mode, last=last, mean=mean_all, per=res)


def down4(x):
    return F.interpolate(x, size=(256, 256), mode="area")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="out/create")
    p.add_argument("--net", default="out/shapestep/ckpt.pt")
    p.add_argument("--flow", default="out/flowlite/ckpt.pt")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--m", type=int, default=48)
    p.add_argument("--max_k", type=int, default=3)
    p.add_argument("--max_gap", type=int, default=3)
    p.add_argument("--min_vis", type=float, default=2.0)
    p.add_argument("--l_exist", type=float, default=1e-4, help="L2 on existence logits")
    p.add_argument("--l_size", type=float, default=1e-3, help="keep candidate radii near the cell size")
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--davis", default="data/DAVIS")
    p.add_argument("--eval_init", default="out/eval/init.pt", help="first-frame shapes of the evaluation clips (written by scripts/evaluate.py)")
    p.add_argument("--eval_clips", default=EVAL_CLIPS)
    p.add_argument("--eval_frames", type=int, default=30)
    p.add_argument("--eval_fill", default="1:16,2:8")
    p.add_argument("--ckpt", default="weights/painter.pt")
    a = p.parse_args()
    dev = torch.device("cuda")
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(json.dumps(vars(a)))
    torch.manual_seed(0)
    rng = random.Random(0)
    tiles.use_compile(True)
    frames = Frames(os.path.join(a.data, "frames"))
    fields = Fields(os.path.join(a.data, "fields"), frames, a.max_k * a.max_gap)
    net = load_step(a.net, dev)
    flow = load_flowlite(a.flow, dev)
    painter = load_model(a.ckpt, dev)[0].eval()
    head = CreateHead().to(dev)
    log(f"CreateHead {sum(q.numel() for q in head.parameters()) / 1e6:.2f}M params; {len(fields.items)} fields")
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
    evals = [evaluate(None, net, flow, painter, a, dev, log, "reference", "none"),
             evaluate(None, net, flow, painter, a, dev, log, "reference", "painter")]
    t_last, agg = time.time(), []
    for step in range(a.steps):
        frac = step / max(1, a.steps - 1)
        lr = a.lr * min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        k = min(a.max_k, 1 + int(frac * 2 * a.max_k))
        opt.zero_grad(set_to_none=True)
        for _ in range(a.batch):
            it = fields.sample(10 ** 9, rng)
            gap = rng.randint(1, a.max_gap)
            Vf = frames.load(it["vid"], [it["f0"] + j * gap for j in range(k + 1)], dev)
            fl = flows(flow, None, Vf[:-1], Vf[1:])
            C, cl = it["C"].to(dev), it["clip"].to(dev)
            cap = int(1.1 * C.shape[0])
            for j in range(k):
                X, clw = net_step(net, C, cl, Vf[j], Vf[j + 1], fl[j], 3)
                X, clw = prune_cap(X, clw, a.min_vis, 10 ** 9)
                with torch.no_grad():
                    R = render(X, clw, 256)["canvas"]
                tgt = down(Vf[j + 1])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    Cc, e = head(tgt[None], R[None])
                Cs, mask = select(Cc.float(), e.float(), a.m, train=True)
                out = render(Cs[0], FULL.to(dev).expand(Cs.shape[1], 4), 256, bg=R)["canvas"]
                mse = ((out - tgt) ** 2).mean()
                loss = mse + a.l_exist * (e.float() ** 2).mean() + a.l_size * head.size_reg
                if not torch.isfinite(loss):
                    break
                (loss / (a.batch * k)).backward()
                with torch.no_grad():
                    base = ((R - tgt) ** 2).mean().item()
                agg.append((base, mse.item(), C.shape[0]))
                keepC = Cs[0][mask[0]].detach()
                C, cl = prune_cap(torch.cat([X, keepC]), torch.cat([clw, FULL.to(dev).expand(keepC.shape[0], 4)]), a.min_vis, cap)
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        if (step + 1) % 50 == 0:
            gain = np.mean([10 * math.log10(b / max(m, 1e-12)) for b, m, _ in agg])
            log(f"step {step + 1} lr {lr:.2e} k {k} | mse {np.mean([m for _, m, _ in agg]):.5f} before fill {np.mean([b for b, _, _ in agg]):.5f} "
                f"(+{gain:.2f} dB from {a.m} new shapes) n {np.mean([n for *_, n in agg]):.0f} | {(time.time() - t_last) / 50:.2f}s/step")
            agg, t_last = [], time.time()
        if (step + 1) % 500 == 0 or step + 1 == a.steps:
            torch.save(dict(net=head.state_dict(), cfg=head.cfg, step=step + 1), os.path.join(a.out, "ckpt.pt"))
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            evals.append(evaluate(head, net, flow, painter, a, dev, log, f"step{step + 1}", "learned"))
            with open(os.path.join(a.out, "evals.json"), "w") as fh:
                json.dump(evals, fh)
            t_last = time.time()
    log("done")


if __name__ == "__main__":
    main()
