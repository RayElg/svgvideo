"""FlowLite: a small coarse-to-fine optical flow network for 256 px frames, distilled from RAFT.

Shared conv encoder -> features at 1/4, 1/8, 1/16. From the coarsest level up: warp frame-1
features by the current flow, correlate them with frame-0 features over a (2r+1)^2 window, and
let a small conv decoder add a flow update. Output: flow at 1/4 resolution, upsampled to 256 px,
in 256-px units (same convention as RAFT run at 256).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.LeakyReLU(0.1, inplace=True))


class Encoder(nn.Module):
    def __init__(self, ch=(32, 64, 96, 128)):
        super().__init__()
        self.s2 = nn.Sequential(conv(3, ch[0], 2), conv(ch[0], ch[0]))
        self.s4 = nn.Sequential(conv(ch[0], ch[1], 2), conv(ch[1], ch[1]))
        self.s8 = nn.Sequential(conv(ch[1], ch[2], 2), conv(ch[2], ch[2]))
        self.s16 = nn.Sequential(conv(ch[2], ch[3], 2), conv(ch[3], ch[3]))

    def forward(self, x):
        x = self.s2(x * 2 - 1)
        f4 = self.s4(x)
        f8 = self.s8(f4)
        return [f4, f8, self.s16(f8)]


def warp(f, flow):
    """Sample f at p + flow (flow in pixels of f's own resolution)."""
    B, _, H, W = f.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=f.device, dtype=f.dtype), torch.arange(W, device=f.device, dtype=f.dtype), indexing="ij")
    gx = (xs + flow[:, 0] + 0.5) / W * 2 - 1
    gy = (ys + flow[:, 1] + 0.5) / H * 2 - 1
    return F.grid_sample(f, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border", align_corners=False)


def local_corr(a, b, r, cosine=False):
    """(B,C,H,W) x (B,C,H,W) -> (B,(2r+1)^2,H,W): mean of a(p) * b(p + d) over channels, or the
    cosine similarity of the two feature vectors."""
    H, W = a.shape[-2:]
    if cosine:
        a = F.normalize(a.float(), dim=1)
        b = F.normalize(b.float(), dim=1)
        return torch.stack([(a * F.pad(b, (r, r, r, r))[:, :, dy:dy + H, dx:dx + W]).sum(1)
                            for dy in range(2 * r + 1) for dx in range(2 * r + 1)], 1)
    bp = F.pad(b, (r, r, r, r))
    out = [(a * bp[:, :, dy:dy + H, dx:dx + W]).mean(1) for dy in range(2 * r + 1) for dx in range(2 * r + 1)]
    return torch.stack(out, 1)


class Refine(nn.Module):
    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(conv(cin, 96), conv(96, 64), conv(64, 32), nn.Conv2d(32, 2, 3, 1, 1))

    def forward(self, x):
        return self.net(x)


class FlowLite(nn.Module):
    def __init__(self, ch=(32, 64, 96, 128), radius=3, cosine=False):
        super().__init__()
        self.cfg = dict(ch=list(ch), radius=radius, cosine=cosine)
        self.cosine = cosine
        self.enc = Encoder(ch)
        self.r = radius
        nc = (2 * radius + 1) ** 2
        self.dec = nn.ModuleList([Refine(ch[l] + nc + 2) for l in (1, 2, 3)])

    def forward(self, I0, I1, all_levels=False):
        f0, f1 = self.enc(I0), self.enc(I1)
        flow, outs = None, []
        for li in (2, 1, 0):  # 1/16, 1/8, 1/4
            a, b = f0[li], f1[li]
            if flow is None:
                flow = torch.zeros(a.shape[0], 2, *a.shape[-2:], device=a.device, dtype=a.dtype)
            else:
                flow = F.interpolate(flow, size=a.shape[-2:], mode="bilinear", align_corners=False) * 2
            corr = local_corr(a, warp(b, flow), self.r, self.cosine).to(a.dtype)
            flow = flow + self.dec[li](torch.cat([a, corr, flow], 1))
            outs.append(flow)
        full = F.interpolate(flow, scale_factor=4, mode="bilinear", align_corners=False) * 4
        return (full, outs) if all_levels else full


def load_flowlite(path, device):
    ck = torch.load(path, map_location=device)
    m = FlowLite(**ck["cfg"]).to(device).eval()
    m.load_state_dict(ck["net"])
    return m
