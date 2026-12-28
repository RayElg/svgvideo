"""Train ShapeStep on its own rollouts with the render loss, and evaluate it as a tracker on DAVIS.

Each sample: a painter field at frame f0 of a video, rolled forward k steps of `gap` frames. At
every step the shapes are flow-warped, the network corrects them and scores keep, and the loss is
the 256 px render error against the next frame (deleted shapes fade through their keep score).
The next step starts from the network's own (hard-pruned) output.
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
from svg_painter.model import load_model
from svg_painter.offset import load_heads
from svg_painter.paint import paint, parse_plan
from svg_painter import grammar as G
from svgvideo.tiles import render
from svgvideo.net import ShapeStep, apply_delta, grad_features
from svgvideo.track import warp_step, net_inputs, flows, down
from svgvideo.warp import refine
from svgvideo.data import Frames, Fields
from svgvideo.video import load_davis as load_clip, shapes_from_paint, psnr, EVAL_CLIPS


def mirror(V, C, clip):
    """Flip frames and shapes left-right."""
    S = G.S
    kinds = G.COL_KIND.to(C.device)[C[:, 0].long().clamp(0, G.N_TYPES - 1)]
    col = torch.arange(G.W, device=C.device).expand_as(kinds)
    C = torch.where((kinds == G.K_POS) & (col % 2 == 1), S - C, C)
    ra = (C[:, 0].long() == G.T_RECT) | (C[:, 0].long() == G.T_ELL)
    C = C.clone()
    C[ra, 5] = math.pi - C[ra, 5]
    clip = torch.stack([S - clip[:, 2], clip[:, 1], S - clip[:, 0], clip[:, 3]], 1)
    return V.flip(-1), C, clip


def step_loss(net, C, cl, I0, I1, flow, a, train=True, use_keep=True):
    """Warp, then `a.iters` network passes (each sees the current render and, with --grad, the
    render-error gradient). Loss on every pass, the last weighted most."""
    Cw, clw, aux = warp_step(C, cl, flow)
    feats0, img = net_inputs(C, cl, Cw, clw, aux, I0, I1, flow)
    tgt = down(I1)
    X, loss, mse = Cw, 0.0, None
    for it in range(a.iters):
        feats = feats0
        if it > 0:
            with torch.no_grad():
                img = img.clone()
                img[9:12] = render(X.detach(), clw, 256)["canvas"]
        if net.cfg.get("grad"):
            feats = torch.cat([feats0, grad_features(X, clw, tgt)], 1)
        with torch.autocast(I0.device.type, dtype=torch.bfloat16, enabled=bool(a.amp) and I0.device.type == "cuda"):
            delta, keep = net(X.detach() if it else X, clw, feats, img)
        delta, keep = delta.float(), keep.float()
        X = apply_delta(X.detach(), delta, bounded=bool(net.cfg.get("bounded")))
        p = torch.sigmoid(keep)
        Xs = torch.cat([X[:, :G.CA], X[:, G.CA:G.CA + 1] * p[:, None], X[:, G.CA + 1:]], 1)
        mse = ((render(Xs, clw, 256)["canvas"] - tgt) ** 2).mean()
        w = 1.0 if it == a.iters - 1 else 0.5
        loss = loss + w * (mse + a.l_delta * (delta ** 2).mean() + a.l_keep * p.mean())
    with torch.no_grad():
        mse_w = ((render(Cw, clw, 256)["canvas"] - tgt) ** 2).mean()
    k = aux["vis"] >= a.min_vis
    if use_keep:
        k = k & (keep > a.keep_logit)
    return loss, dict(mse=mse.item(), mse_warp=mse_w.item(), kept=k.float().mean().item(), n=C.shape[0]), X.detach()[k], clw[k]


@torch.no_grad()
def evaluate(net, painter, heads, raft, rtf, a, dev, tag, log):
    """Track DAVIS clips from saved painter fields: warp + network + prune + painter fill."""
    net.eval()
    saved = torch.load(a.eval_init)
    names = a.eval_clips.split(",")
    V = torch.stack([load_clip(a.davis, n, a.eval_frames, 1) for n in names]).to(dev)
    B, Fr = V.shape[:2]
    state = [(saved[n]["C"].to(dev), saved[n]["clip"].to(dev)) for n in names]
    cap = [int(1.1 * C.shape[0]) for C, _ in state]
    fill = parse_plan(a.eval_fill)
    res = {n: [] for n in names}
    t_net = 0.0
    for f in range(1, Fr):
        fl = flows(raft, rtf, V[:, f - 1], V[:, f])
        new = []
        for b in range(B):
            C, cl = state[b]
            t0 = time.time()
            _, st, X, clw = step_loss(net, C, cl, V[b, f - 1], V[b, f], fl[b], a, train=False, use_keep=bool(a.eval_keep))
            if a.eval_refine:
                with torch.enable_grad():
                    X, _ = refine(X, clw, V[b, f], steps=a.eval_refine)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_net += time.time() - t0
            new.append((X, clw))
        canv = torch.stack([render(C, cl, 512)["canvas"] for C, cl in new])
        o = paint(painter, V[:, f], fill, heads, "grad", canvas=canv)
        for b in range(B):
            Cn, cln = shapes_from_paint(o, b)
            C, cl = torch.cat([new[b][0], Cn]), torch.cat([new[b][1], cln])
            if C.shape[0] > cap[b]:
                vis = render(C, cl, 512, want_vis=True)["vis"]
                keep = torch.zeros(C.shape[0], dtype=torch.bool, device=dev)
                keep[vis.topk(cap[b]).indices] = True
                C, cl = C[keep], cl[keep]
            state[b] = (C, cl)
            res[names[b]].append(dict(f=f, psnr=psnr(render(C, cl, 512)["canvas"], V[b, f]), n=C.shape[0]))
    last = float(np.mean([r[-1]["psnr"] for r in res.values()]))
    mean_all = float(np.mean([x["psnr"] for r in res.values() for x in r]))
    log(f"eval {tag}: frame {Fr - 1} psnr {last:.2f}, mean over frames {mean_all:.2f}, shapes {np.mean([r[-1]['n'] for r in res.values()]):.0f}, "
        f"net+refine {t_net / (B * (Fr - 1)) * 1000:.0f} ms per clip-frame")
    net.train()
    return dict(tag=tag, last=last, mean=mean_all, per=res)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="out/shapestep")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--l_delta", type=float, default=1e-4)
    p.add_argument("--l_keep", type=float, default=5e-6)
    p.add_argument("--min_vis", type=float, default=2.0)
    p.add_argument("--max_k", type=int, default=4)
    p.add_argument("--max_gap", type=int, default=3)
    p.add_argument("--n_start", type=int, default=400, help="curriculum: largest field size at step 0")
    p.add_argument("--n_end", type=int, default=3000)
    p.add_argument("--amp", type=int, default=1)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--davis", default="data/DAVIS")
    p.add_argument("--eval_init", default="out/eval/init.pt", help="first-frame shapes of the evaluation clips (written by scripts/evaluate.py)")
    p.add_argument("--eval_clips", default=EVAL_CLIPS)
    p.add_argument("--eval_frames", type=int, default=30)
    p.add_argument("--eval_fill", default="1:16,2:8")
    p.add_argument("--eval_refine", type=int, default=0)
    p.add_argument("--ckpt", default="weights/painter.pt")
    p.add_argument("--heads", default="weights/heads.pt")
    p.add_argument("--resume", default="")
    p.add_argument("--flow_ckpt", default="", help="use this FlowLite network instead of RAFT")
    p.add_argument("--init_net", default="", help="start from these ShapeStep weights (fresh optimiser and schedule)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--aug", type=int, default=0, help="random left-right mirror and time reversal")
    p.add_argument("--iters", type=int, default=1, help="network passes per frame")
    p.add_argument("--grad", type=int, default=0, help="feed the render-error gradient")
    p.add_argument("--bounded", type=int, default=0, help="tanh-bounded corrections, straight-through clamps")
    p.add_argument("--keep_logit", type=float, default=0.0)
    p.add_argument("--eval_keep", type=int, default=1, help="let the network delete shapes during evaluation")
    p.add_argument("--eval_only", default="", help="checkpoint to evaluate (skips training)")
    a = p.parse_args()
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(json.dumps(vars(a)))
    torch.manual_seed(0)
    rng = random.Random(0)
    frames = Frames(os.path.join(a.data, "frames"))
    fields = Fields(os.path.join(a.data, "fields"), frames, a.max_k * a.max_gap)
    log(f"{len(frames.videos)} videos, {len(fields.items)} fields, sizes {fields.items[0]['C'].shape[0]}..{fields.items[-1]['C'].shape[0]}")
    net = ShapeStep(a.d, a.layers, grad=a.grad, bounded=a.bounded).to(dev)
    log(f"ShapeStep {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params")
    if a.init_net:
        net.load_state_dict(torch.load(a.init_net, map_location=dev)["net"])
        log(f"initialised from {a.init_net}")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    start = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    rw = Raft_Large_Weights.DEFAULT
    raft = raft_large(weights=rw).to(dev).eval()
    rtf = rw.transforms()
    if a.flow_ckpt:
        from svgvideo.flownet import load_flowlite
        raft, rtf = load_flowlite(a.flow_ckpt, dev), None
        log(f"flow: FlowLite {a.flow_ckpt}")
    painter = load_model(a.ckpt, dev)[0].eval()
    heads = load_heads(a.heads, dev)
    evals = []
    if a.eval_only:
        ck = torch.load(a.eval_only, map_location=dev)
        net = ShapeStep(**ck["cfg"]).to(dev)
        net.load_state_dict(ck["net"])
        for keep in (0, 1):
            for ref in (0, 10):
                a.eval_keep, a.eval_refine = keep, ref
                evals.append(evaluate(net, painter, heads, raft, rtf, a, dev, f"{os.path.basename(a.eval_only)} keep={keep} refine={ref}", log))
        with open(os.path.join(a.out, "evals_only.json"), "w") as fh:
            json.dump(evals, fh)
        return
    if start == 0 and a.eval_every:
        evals.append(evaluate(net, painter, heads, raft, rtf, a, dev, "step0 (warp + prune)", log))
    t_last, agg, gnorms, n_bad = time.time(), [], [], {"loss": 0, "grad": 0}
    for step in range(start, a.steps):
        frac = step / max(1, a.steps - 1)
        lr = a.lr * min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        max_n = int(a.n_start + (a.n_end - a.n_start) * min(1, frac * 1.5))
        k = min(a.max_k, 1 + int(frac * 2 * a.max_k))
        opt.zero_grad(set_to_none=True)
        for _ in range(a.batch):
            it = fields.sample(max_n, rng)
            gap = rng.randint(1, a.max_gap)
            back = a.aug and it["f0"] >= k * gap and rng.random() < 0.5
            idx = [it["f0"] + (-1 if back else 1) * j * gap for j in range(k + 1)]
            Vf = frames.load(it["vid"], idx, dev)
            C, cl = it["C"].to(dev), it["clip"].to(dev)
            if a.aug and rng.random() < 0.5:
                Vf, C, cl = mirror(Vf, C, cl)
            fl = flows(raft, rtf, Vf[:-1], Vf[1:])
            for j in range(k):
                if C.shape[0] == 0:
                    break
                loss, st, C, cl = step_loss(net, C, cl, Vf[j], Vf[j + 1], fl[j], a)
                if not torch.isfinite(loss):
                    n_bad["loss"] += 1
                    break
                (loss / (a.batch * k)).backward()
                st["k"], st["gap"] = k, gap
                agg.append(st)
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if not torch.isfinite(gn):
            n_bad["grad"] += 1
            opt.zero_grad(set_to_none=True)
        else:
            opt.step()
        gnorms.append(float(gn))
        if (step + 1) % a.log_every == 0:
            m = lambda key: float(np.mean([s[key] for s in agg]))
            gain = float(np.mean([10 * math.log10(s["mse_warp"] / max(s["mse"], 1e-12)) for s in agg]))
            log(f"step {step + 1} lr {lr:.2e} max_n {max_n} k {k} | mse {m('mse'):.5f} warp {m('mse_warp'):.5f} "
                f"(+{gain:.2f} dB over warp) kept {m('kept'):.3f} n {m('n'):.0f} | gnorm {np.median(gnorms):.3g} bad {n_bad} | {(time.time() - t_last) / a.log_every:.2f}s/step")
            agg, t_last, gnorms = [], time.time(), []
            n_bad = {"loss": 0, "grad": 0}
        if (step + 1) % 500 == 0 or step + 1 == a.steps:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step + 1, cfg=net.cfg), os.path.join(a.out, "ckpt.pt"))
        if a.eval_every and ((step + 1) % a.eval_every == 0 or step + 1 == a.steps):
            evals.append(evaluate(net, painter, heads, raft, rtf, a, dev, f"step{step + 1}", log))
            with open(os.path.join(a.out, "evals.json"), "w") as fh:
                json.dump(evals, fh)
            t_last = time.time()
    if a.eval_refine == 0 and a.eval_every:
        a.eval_refine = 10
        evals.append(evaluate(net, painter, heads, raft, rtf, a, dev, "final + refine 10", log))
        with open(os.path.join(a.out, "evals.json"), "w") as fh:
            json.dump(evals, fh)
    log("done")


if __name__ == "__main__":
    main()
