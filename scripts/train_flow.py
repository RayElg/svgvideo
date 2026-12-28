"""Distil RAFT (run at 256 px) into FlowLite on our own video frames."""
import argparse, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from svgvideo.data import Frames
from svgvideo.flownet import FlowLite
from svgvideo.video import load_davis as load_clip, EVAL_CLIPS


class Pairs(Dataset):
    def __init__(self, root, max_gap, n):
        self.fr, self.max_gap, self.n = Frames(root), max_gap, n
        self.vids = sorted(self.fr.videos)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random(i * 7919 + int(time.time() * 1000) % 100000)
        v = rng.choice(self.vids)
        g = rng.randint(1, self.max_gap)
        t = rng.randrange(0, self.fr.videos[v] - g)
        ims = [np.asarray(Image.open(os.path.join(self.fr.root, v, f"{k:05d}.jpg")).resize((256, 256), Image.BILINEAR)) for k in (t, t + g)]
        x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2)  # (2,3,256,256) uint8
        if rng.random() < 0.5:
            x = x.flip(-1)
        if rng.random() < 0.5:
            x = x.flip(0)
        return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/frames")
    p.add_argument("--out", default="out/flowlite")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max_gap", type=int, default=3)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--davis", default="data/DAVIS")
    p.add_argument("--cosine", type=int, default=1, help="cosine correlation")
    a = p.parse_args()
    dev = torch.device("cuda")
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    rw = Raft_Large_Weights.DEFAULT
    raft = raft_large(weights=rw).to(dev).eval()
    rtf = rw.transforms()
    net = FlowLite(cosine=bool(a.cosine)).to(dev)
    log(f"FlowLite {sum(q.numel() for q in net.parameters()) / 1e6:.2f}M params, cfg {net.cfg}")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    dl = DataLoader(Pairs(a.data, a.max_gap, a.steps * a.batch), batch_size=a.batch, num_workers=a.workers, persistent_workers=True)
    t0, agg, zero = time.time(), [], []
    for step, x in enumerate(dl):
        x = x.to(dev, non_blocking=True).float() / 255
        I0, I1 = x[:, 0], x[:, 1]
        with torch.no_grad():
            tgt = raft(*rtf(I0, I1))[-1].float()
        lr = a.lr * min(1, (step + 1) / 500) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16):
            full, outs = net(I0, I1, all_levels=True)
        full = full.float()
        loss = (full - tgt).abs().mean()
        for w, o in zip((0.25, 0.5), outs[:2]):
            h = o.shape[-1]
            tl = F.interpolate(tgt, size=(h, h), mode="area") * (h / 256)
            loss = loss + w * ((o.float() - tl).abs().mean() * (256 / h))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        agg.append((full - tgt).norm(dim=1).mean().item())
        zero.append(tgt.norm(dim=1).mean().item())
        if (step + 1) % 200 == 0:
            log(f"step {step + 1} lr {lr:.2e} EPE vs RAFT {np.mean(agg):.3f} px (256), zero-flow EPE {np.mean(zero):.3f} | {(time.time() - t0) / 200:.3f}s/step")
            zero = []
            agg, t0 = [], time.time()
        if (step + 1) % 2000 == 0 or step + 1 == a.steps:
            torch.save(dict(net=net.state_dict(), cfg=net.cfg, step=step + 1), os.path.join(a.out, "ckpt.pt"))
    # held-out: the 8 evaluation clips, consecutive pairs
    net.eval()
    names = EVAL_CLIPS.split(",")
    epe, mag = [], []
    with torch.no_grad():
        for n in names:
            V = load_clip(a.davis, n, 30, 1).to(dev)
            V = F.interpolate(V, size=(256, 256), mode="area")
            tgt = raft(*rtf(V[:-1], V[1:]))[-1].float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr = net(V[:-1], V[1:]).float()
            epe.append((pr - tgt).norm(dim=1).mean().item())
            mag.append(tgt.norm(dim=1).mean().item())
        log(f"held-out EPE vs RAFT {np.mean(epe):.3f} px at 256 (mean RAFT flow magnitude {np.mean(mag):.2f} px)")
        for B in (1, 8):
            I0 = torch.rand(B, 3, 256, 256, device=dev)
            I1 = torch.rand(B, 3, 256, 256, device=dev)
            for name, fn in (("RAFT-large 12 it", lambda: raft(*rtf(I0, I1))[-1]), ("FlowLite", lambda: net(I0, I1))):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=name == "FlowLite"):
                    for _ in range(3):
                        fn()
                    torch.cuda.synchronize(); t = time.time()
                    for _ in range(10):
                        fn()
                    torch.cuda.synchronize()
                log(f"speed B={B}: {name} {(time.time() - t) / 10 * 1000:.2f} ms")


if __name__ == "__main__":
    main()
