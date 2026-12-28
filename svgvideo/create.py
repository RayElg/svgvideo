"""CreateHead: propose new shapes where the tracked shapes leave error, in one parallel pass.

A small CNN reads the next frame, the current render, their difference, and (when enabled) a
disocclusion map at 256 px. Every cell of a 16x16 grid (32 px cells at 512), a 32x32 grid
(16 px cells), and optionally a fine 64x64 grid (8 px cells) proposes one ellipse: offset inside
its cell, radii, angle, colour (a correction to the frame's mean colour in the cell), opacity, and an
existence score. The top-M by existence are drawn on top of the existing shapes, coarse grid first.
In training the gate is straight-through: selected candidates are drawn with their opacity,
unselected ones at zero, and every candidate gets the gradient of how much it would have helped.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from svg_painter import grammar as G

S = G.S


def block(i, o, s):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU(), nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.GELU())


class CreateHead(nn.Module):
    N_OUT = 11  # dx dy lrx lry sin cos dr dg db alpha exist

    def __init__(self, d=128, fine=0, occ=0):
        super().__init__()
        self.cfg = dict(d=d, fine=fine, occ=occ)
        self.fine, self.occ = fine, occ
        self.s2, self.s4 = block(9 + occ, 48, 2), block(48, 64, 2)
        self.s8, self.s16 = block(64, d, 2), block(d, d, 2)
        self.ctx = nn.Sequential(nn.Conv2d(d, d, 3, 1, 2, dilation=2), nn.GELU(), nn.Conv2d(d, d, 3, 1, 4, dilation=4), nn.GELU())
        self.up = nn.Conv2d(2 * d, d, 1)
        # no output bias: a candidate's shape changes only through its own features, so the whole
        # grid cannot drift together (fixed offsets below give the defaults)
        self.h16, self.h8 = nn.Conv2d(d, self.N_OUT, 1, bias=False), nn.Conv2d(d, self.N_OUT, 1, bias=False)
        self.register_buffer("out_bias", torch.tensor([0, 0, 0, 0, 0, 1.0, 0, 0, 0, 2.0, 0]))
        if fine:  # third grid: 64x64 cells of 8 px (at 512) from the 1/4-resolution features
            self.up4 = nn.Conv2d(64 + d, 64, 1)
            self.h4 = nn.Conv2d(64, self.N_OUT, 1, bias=False)
            nn.init.normal_(self.h4.weight, std=1e-3)
        # existence = learned logit + w * log(mean squared error in the cell): highest-error cells first
        self.prior_w = nn.Parameter(torch.tensor(1.0))
        for h in (self.h16, self.h8):
            nn.init.normal_(h.weight, std=1e-3)

    def forward(self, I1, R, occ=None):
        """I1, R (B,3,256,256), occ (B,1,256,256) disocclusion map when cfg occ ->
        per image: candidate shapes (B, Nc, W) in 512-px coords, existence logits (B, Nc)."""
        x = torch.cat([I1 * 2 - 1, R * 2 - 1, (I1 - R) * 2], 1)
        if self.occ:
            x = torch.cat([x, occ.to(x.dtype) * 2 - 1], 1)
        f4 = self.s4(self.s2(x))
        f8 = self.s8(f4)
        f16 = self.ctx(self.s16(f8))
        f8 = self.up(torch.cat([f8, F.interpolate(f16, scale_factor=2, mode="nearest")], 1))
        outs, logr = [], []
        err = ((I1 - R).float() ** 2).mean(1, keepdim=True)
        ob = self.out_bias[None, :, None, None]
        heads = [(self.h16(f16) + ob, 16), (self.h8(f8) + ob, 32)]
        if self.fine:
            f4b = F.gelu(self.up4(torch.cat([f4, F.interpolate(f8, scale_factor=2, mode="nearest")], 1)))
            heads.append((self.h4(f4b) + ob, 64))
        for o, g in heads:
            C, e = self._decode(o.float(), I1, g)
            logr.append(self.last_logr)
            prior = torch.log(F.adaptive_avg_pool2d(err, g).flatten(1) + 1e-5)
            outs.append((C, e + self.prior_w * prior))
        self.size_reg = (torch.tanh(torch.cat(logr, 1) / 2.0) ** 2).mean()
        C = torch.cat([c for c, _ in outs], 1)
        e = torch.cat([e for _, e in outs], 1)
        return C, e

    def _decode(self, o, I1, g):
        B = o.shape[0]
        cell = S / g
        o = o.flatten(2).transpose(1, 2)  # (B, g*g, 11)
        ys, xs = torch.meshgrid(torch.arange(g, device=o.device, dtype=o.dtype), torch.arange(g, device=o.device, dtype=o.dtype), indexing="ij")
        cx = (xs.reshape(-1) + 0.5) * cell + torch.tanh(o[..., 0]) * cell
        cy = (ys.reshape(-1) + 0.5) * cell + torch.tanh(o[..., 1]) * cell
        rx = 0.5 * cell * torch.exp(2.0 * torch.tanh(o[..., 2] / 2.0))   # smooth bound: 0.07 .. 3.7 cells
        ry = 0.5 * cell * torch.exp(2.0 * torch.tanh(o[..., 3] / 2.0))
        ang = torch.atan2(o[..., 4], o[..., 5])
        base = F.adaptive_avg_pool2d(I1.float(), g).flatten(2).transpose(1, 2)  # (B, g*g, 3)
        col = (base + 0.3 * torch.tanh(o[..., 6:9])).clamp(0, 1)
        alpha = torch.ones_like(o[..., 9])   # opaque: a harmful candidate is dropped through existence instead
        C = torch.zeros(B, g * g, G.W, device=o.device, dtype=o.dtype)
        C[..., 0] = G.T_ELL
        C[..., 1], C[..., 2], C[..., 3], C[..., 4], C[..., 5] = cx, cy, rx.clamp(min=0.5), ry.clamp(min=0.5), ang
        C[..., G.CR:G.CR + 3] = col
        C[..., G.CA] = alpha
        self.last_logr = torch.stack([o[..., 2], o[..., 3]], -1)
        return C, o[..., 10]


def select(C, e, m, train=False, thresh=None):
    """Top-m candidates per image (and, with thresh, only those whose existence logit exceeds it),
    kept in grid order. Returns (B, Nc, W) with opacity gated (straight-through in training) and the
    hard mask (B, Nc)."""
    p = torch.sigmoid(e)
    idx = e.topk(min(m, e.shape[1]), dim=1).indices
    mask = torch.zeros_like(e, dtype=torch.bool).scatter(1, idx, True)
    if thresh is not None:
        mask = mask & (e > thresh)
    g = mask.to(C.dtype) + (p - p.detach() if train else 0.0)
    Cg = torch.cat([C[..., :G.CA], C[..., G.CA:G.CA + 1] * g[..., None], C[..., G.CA + 1:]], -1)
    return Cg, mask


def load_create(path, device, fine=None, occ=None):
    """fine=1 on a checkpoint trained without the fine grid adds it freshly initialised; occ=1 on one
    trained without the disocclusion input adds that input channel with zero weights."""
    ck = torch.load(path, map_location=device)
    cfg = dict(ck["cfg"])
    sd = dict(ck["net"])
    if fine is not None:
        cfg["fine"] = fine
    if occ is not None:
        if occ and not cfg.get("occ"):
            w = sd["s2.0.weight"]
            sd["s2.0.weight"] = torch.cat([w, torch.zeros_like(w[:, :1])], 1)
        cfg["occ"] = occ
    m = CreateHead(**cfg).to(device).eval()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith(("up4", "h4")) for k in missing), (missing, unexpected)
    return m


def disocclusion(ff, fb):
    """Forward flow t -> t+1 and backward flow t+1 -> t, (B,2,H,W) in px at that resolution ->
    (B,1,H,W) in [0,1]: 1 where a pixel of frame t+1 was not visible in frame t (the two flows
    disagree, or it maps outside frame t)."""
    from .flownet import warp
    H, W = fb.shape[-2:]
    inc = (fb + warp(ff, fb)).norm(dim=1, keepdim=True)
    ys, xs = torch.meshgrid(torch.arange(H, device=fb.device, dtype=fb.dtype), torch.arange(W, device=fb.device, dtype=fb.dtype), indexing="ij")
    x, y = xs + fb[:, 0], ys + fb[:, 1]
    out = ((x < -0.5) | (x > W - 0.5) | (y < -0.5) | (y > H - 0.5))[:, None].to(fb.dtype)
    return torch.maximum(((inc - 0.5) / 2).clamp(0, 1), out)


@torch.no_grad()
def propose(head, I1, R, m, thresh=None, occ=None, rounds=1, m2=None):
    """Inference: I1, R (B,3,256,256) -> per image the new shapes (n, W), drawn on top in order.
    With rounds=2 the head looks again at the render including the first round's shapes."""
    from .tiles import render
    B = I1.shape[0]
    full = torch.tensor([0.0, 0.0, S, S], device=I1.device)
    added = [[] for _ in range(B)]
    for r in range(rounds):
        Cc, e = head(I1, R, occ)
        Cs, mask = select(Cc, e, m if r == 0 else (m2 or m), thresh=thresh)
        Rn = []
        for b in range(B):
            Cn = Cs[b][mask[b]]
            added[b].append(Cn)
            if r + 1 < rounds:
                Rn.append(render(Cn, full.expand(Cn.shape[0], 4), 256, bg=R[b])["canvas"] if Cn.shape[0] else R[b])
        if r + 1 < rounds:
            R = torch.stack(Rn)
    return [torch.cat(a) for a in added]
