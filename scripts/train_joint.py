"""Joint fine-tuning of ShapeStep (tracking) and CreateHead (creation) for temporally stable output.

Per training rollout step: FlowLite flow -> ShapeStep (3 passes, gradients on) -> CreateHead proposes
candidates; a candidate is drawn only if its existence logit is positive (at most --m_max), with a
cost per drawn shape. Loss = render MSE vs the next frame
                          + l_temp * flicker: |out_t - warp(out_{t-1})| where the video itself is stable
                          + l_count * expected number of new shapes.
Shapes carry over between steps (created ones included), so tracking learns to keep what creation adds.
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from svgvideo.net import ShapeStep, grad_features, apply_delta
from svgvideo.track import warp_step, net_inputs, net_step, flows, down
from svgvideo.tiles import render, removal_cost
from svgvideo import tiles
from svgvideo.flownet import load_flowlite, warp
from svgvideo.create import select, load_create, propose, disocclusion
from svgvideo.data import Frames, Fields
from svgvideo.video import load_davis as load_clip, psnr, EVAL_CLIPS

FULL = torch.tensor([0.0, 0.0, 512.0, 512.0])


def track_grad(net, C, cl, I0, I1, flow, iters=3):
    """ShapeStep forward with gradients (as train_shapestep.step_loss, without keep)."""
    Cw, clw, aux = warp_step(C, cl, flow)
    feats0, img = net_inputs(C, cl, Cw, clw, aux, I0, I1, flow)
    tgt = down(I1)
    X = Cw
    once = bool(net.cfg.get("enc_once"))
    maps = None
    for it in range(iters):
        if it and not once:
            with torch.no_grad():
                img = img.clone()
                img[9:12] = render(X.detach(), clw, 256)["canvas"]
        feats = torch.cat([feats0, grad_features(X, clw, tgt)], 1) if net.cfg.get("grad") else feats0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if once and maps is None:
                maps = net.encode(img)
            delta, _ = net(X.detach() if it else X, clw, feats, img, maps)
        X = apply_delta(X.detach(), delta.float(), bounded=True)
    return X, clw, aux


def back_warp(img, flow_back):
    """img (3,H,W) at frame t -> frame t+1 coordinates using the backward flow (t+1 -> t, in px of img)."""
    return warp(img[None], flow_back[None])[0]


def prune_cap(C, cl, min_vis, cap, tgt=None, keep_min=None):
    """Drop invisible shapes and cap the count by visible area, or (tgt (3,256,256) and keep_min given)
    drop shapes whose exact removal cost is below keep_min and cap by that cost."""
    with torch.no_grad():
        if keep_min is not None:
            sc = removal_cost(C, cl, tgt, 256)[0]
            keep = sc >= keep_min
        else:
            sc = render(C, cl, 512, want_vis=True)["vis"]
            keep = sc >= min_vis
    if int(keep.sum()) > cap:
        keep = torch.zeros_like(keep)
        keep[torch.where(sc >= (keep_min if keep_min is not None else min_vis), sc, torch.full_like(sc, -1e30)).topk(cap).indices] = True
    return C[keep], cl[keep]


def occ_map(ff512, fb256):
    """Disocclusion at 256 from the forward flow (512 px units at 512) and the backward flow (256)."""
    return disocclusion(F.interpolate(ff512, size=(256, 256), mode="area") / 2, fb256)


@torch.no_grad()
def evaluate(net, head, flow, a, dev, log, tag):
    net.eval(); head.eval()
    saved = torch.load(a.eval_init)
    names = a.eval_clips.split(",")
    V = torch.stack([load_clip(a.davis, n, a.eval_frames, 1) for n in names]).to(dev)
    B, Fr = V.shape[:2]
    state = [(saved[n]["C"].to(dev), saved[n]["clip"].to(dev)) for n in names]
    cap = [int(a.cap * C.shape[0]) for C, _ in state]
    prev = [render(C, cl, 512)["canvas"] for C, cl in state]
    res = {n: [] for n in names}
    km = a.keep_min if a.evict == "cost" else None
    for f in range(1, Fr):
        fl = flows(flow, None, V[:, f - 1], V[:, f])
        I256 = F.interpolate(V[:, f], size=(256, 256), mode="area")
        new = [net_step(net, C, cl, V[b, f - 1], V[b, f], fl[b], 3) for b, (C, cl) in enumerate(state)]
        if km is None:
            new = [prune_cap(C, cl, a.min_vis, 10 ** 9) for C, cl in new]
        R = torch.stack([render(C, cl, 256)["canvas"] for C, cl in new])
        occ = None
        if head.occ:
            fb = flows(flow, None, V[:, f], V[:, f - 1])
            occ = occ_map(fl, F.interpolate(fb, size=(256, 256), mode="area") / 2)
        adds = propose(head, I256, R, a.m_max, a.thresh, occ, a.rounds, a.m2)
        for b in range(B):
            add = adds[b]
            C, cl = prune_cap(torch.cat([new[b][0], add]), torch.cat([new[b][1], FULL.to(dev).expand(add.shape[0], 4)]), a.min_vis, cap[b], I256[b], km)
            img = render(C, cl, 512)["canvas"]
            flick = float(((img - prev[b]) - (V[b, f] - V[b, f - 1])).abs().mean())
            prev[b] = img
            state[b] = (C, cl)
            res[names[b]].append(dict(f=f, psnr=psnr(img, V[b, f]), n=C.shape[0], new=int(add.shape[0]), flick=flick))
    m = lambda k: float(np.mean([x[k] for r in res.values() for x in r]))
    last = float(np.mean([r[-1]["psnr"] for r in res.values()]))
    log(f"eval {tag}: frame {Fr - 1} psnr {last:.2f}, mean {m('psnr'):.2f}, flicker x1000 {1000 * m('flick'):.1f}, "
        f"new shapes per frame {m('new'):.1f}, shapes {np.mean([r[-1]['n'] for r in res.values()]):.0f}")
    net.train(); head.train()
    return dict(tag=tag, last=last, mean=m("psnr"), flick=m("flick"), new=m("new"), per=res)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="out/joint")
    p.add_argument("--net", default="out/shapestep/ckpt.pt")
    p.add_argument("--create", default="out/create/ckpt.pt")
    p.add_argument("--flow", default="out/flowlite/ckpt.pt")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--lr_head", type=float, default=1.5e-4)
    p.add_argument("--lr_net", type=float, default=2e-5)
    p.add_argument("--m_max", type=int, default=96)
    p.add_argument("--fine", type=int, default=0, help="add the 8 px candidate grid")
    p.add_argument("--thresh", type=float, default=0.0)
    p.add_argument("--l_temp", type=float, default=0.05)
    p.add_argument("--l_count", type=float, default=2e-6, help="cost per expected new shape (MSE units)")
    p.add_argument("--l_size", type=float, default=1e-3)
    p.add_argument("--cap", type=float, default=1.5)
    p.add_argument("--max_k", type=int, default=5)
    p.add_argument("--max_gap", type=int, default=2)
    p.add_argument("--min_vis", type=float, default=2.0)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--davis", default="data/DAVIS")
    p.add_argument("--eval_init", default="out/eval/init.pt", help="first-frame shapes of the evaluation clips (written by scripts/evaluate.py)")
    p.add_argument("--eval_clips", default=EVAL_CLIPS)
    p.add_argument("--eval_frames", type=int, default=30)
    p.add_argument("--res_c", type=int, default=256, help="resolution of the creation / tracking loss")
    p.add_argument("--rounds", type=int, default=1, help="creation rounds (the head sees its earlier shapes)")
    p.add_argument("--m2", type=int, default=None, help="max new shapes in later rounds")
    p.add_argument("--occ", type=int, default=0, help="disocclusion map as an extra CreateHead input")
    p.add_argument("--evict", default="vis", help="keep rule while training: vis (visible area) or cost (exact removal cost)")
    p.add_argument("--keep_min", type=float, default=0.05)
    p.add_argument("--attn_k", type=int, default=None, help="ShapeStep attends to this many nearest shapes (0: all)")
    p.add_argument("--enc_once", type=int, default=None, help="ShapeStep image encoder once per frame")
    p.add_argument("--grad", type=int, default=None, help="0: drop the render-error gradient inputs")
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
    ck = torch.load(a.net, map_location=dev)
    cfg, sd = dict(ck["cfg"]), dict(ck["net"])
    for k in ("attn_k", "enc_once"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.grad == 0 and cfg.get("grad"):   # keep the weights of the other inputs, drop the gradient columns
        from svgvideo.net import N_FEAT
        sd["inp.0.weight"] = sd["inp.0.weight"][:, :N_FEAT]
        cfg["grad"] = 0
    net = ShapeStep(**cfg).to(dev)
    net.load_state_dict(sd)
    log(f"ShapeStep cfg {cfg}")
    head = load_create(a.create, dev, fine=a.fine or None, occ=a.occ or None)
    head.train(); net.train()
    flow = load_flowlite(a.flow, dev)
    log(f"{len(fields.items)} fields")
    opt = torch.optim.AdamW([{"params": net.parameters(), "lr": a.lr_net}, {"params": head.parameters(), "lr": a.lr_head}], weight_decay=0.01)
    evals = [evaluate(net, head, flow, a, dev, log, "start (thresholded creation, untrained)")]
    t_last, agg = time.time(), []
    for step in range(a.steps):
        frac = step / max(1, a.steps - 1)
        sched = min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = a.lr_net * sched, a.lr_head * sched
        k = min(a.max_k, 2 + int(frac * 2 * a.max_k))
        opt.zero_grad(set_to_none=True)
        for _ in range(a.batch):
            it = fields.sample(10 ** 9, rng)
            gap = rng.randint(1, a.max_gap)
            Vf = frames.load(it["vid"], [it["f0"] + j * gap for j in range(k + 1)], dev)
            fl = flows(flow, None, Vf[:-1], Vf[1:])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                small = F.interpolate(Vf, size=(256, 256), mode="area")
                fb = flow(small[1:], small[:-1]).float()  # backward flow t+1 -> t at 256
            C, cl = it["C"].to(dev), it["clip"].to(dev)
            cap = int(a.cap * C.shape[0])
            km = a.keep_min if a.evict == "cost" else None
            prev_out = None
            rc = a.res_c
            dn = (lambda x: F.interpolate(x[None], size=(256, 256), mode="area")[0]) if rc != 256 else (lambda x: x)
            for j in range(k):
                X, clw, _ = track_grad(net, C, cl, Vf[j], Vf[j + 1], fl[j])
                Rc = render(X, clw, rc)["canvas"]
                R = render(X.detach(), clw, 256)["canvas"] if rc != 256 else Rc.detach()
                tgt = small[j + 1]
                tgt_c = Vf[j + 1] if rc == 512 else F.interpolate(Vf[j + 1:j + 2], size=(rc, rc), mode="area")[0]
                occ = occ_map(fl[j:j + 1], fb[j:j + 1]) if head.occ else None
                out, count, keeps, Rin = Rc, 0.0, [], R
                for r in range(a.rounds):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        Cc, e = head(tgt[None], Rin.detach()[None], occ)
                    Cs, mask = select(Cc.float(), e.float(), a.m_max if r == 0 else (a.m2 or a.m_max), train=True, thresh=a.thresh)
                    out = render(Cs[0], FULL.to(dev).expand(Cs.shape[1], 4), rc, bg=out)["canvas"]
                    count = count + torch.sigmoid(e.float())[0].sum()
                    keeps.append(Cs[0][mask[0]].detach())
                    if r + 1 < a.rounds:
                        Rin = dn(out.detach())
                mse = ((out - tgt_c) ** 2).mean()
                out256 = dn(out)
                if prev_out is None:
                    with torch.no_grad():
                        prev_out = render(C, cl, 256)["canvas"]
                stable = torch.exp(-(tgt - back_warp(small[j], fb[j])).abs().mean(0) / 0.05)
                temp = (stable * (out256 - back_warp(prev_out, fb[j])).abs().mean(0)).mean()
                loss = mse + a.l_temp * temp + a.l_count * count + a.l_size * head.size_reg
                if not torch.isfinite(loss):
                    break
                (loss / (a.batch * k)).backward()
                with torch.no_grad():
                    base = ((Rc - tgt_c) ** 2).mean().item()
                keepC = torch.cat(keeps)
                agg.append((base, mse.item(), temp.item(), keepC.shape[0], C.shape[0]))
                prev_out = out256.detach()
                C, cl = prune_cap(torch.cat([X.detach(), keepC]), torch.cat([clw, FULL.to(dev).expand(keepC.shape[0], 4)]), a.min_vis, cap, tgt, km)
        torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        if (step + 1) % 50 == 0:
            A = np.array(agg)
            log(f"step {step + 1} k {k} | mse {A[:, 1].mean():.5f} (tracked only {A[:, 0].mean():.5f}) temp {A[:, 2].mean():.4f} "
                f"new/step {A[:, 3].mean():.1f} n {A[:, 4].mean():.0f} | {(time.time() - t_last) / 50:.2f}s/step")
            agg, t_last = [], time.time()
        if (step + 1) % 500 == 0 or step + 1 == a.steps:
            torch.save(dict(net=net.state_dict(), cfg=net.cfg, step=step + 1), os.path.join(a.out, "net.pt"))
            torch.save(dict(net=head.state_dict(), cfg=head.cfg, step=step + 1), os.path.join(a.out, "create.pt"))
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            evals.append(evaluate(net, head, flow, a, dev, log, f"step{step + 1}"))
            with open(os.path.join(a.out, "evals.json"), "w") as fh:
                json.dump([e for e in evals if e], fh)
            t_last = time.time()
    log("done")


if __name__ == "__main__":
    main()
