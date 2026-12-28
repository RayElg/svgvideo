"""ShapeStep: one learned tracking step.

Input: shapes after the flow-fitted affine warp, frames t and t+1, renders of the shapes before and
after the warp, and the flow. Output: a correction for every continuous parameter of every shape
and a keep logit. Shapes are tokens: they attend to each other (occlusion, groups moving together)
and read the image through deformable sampling around their own position.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from svg_painter import grammar as G
from .warp import param_scale, centre

S = G.S
NF = 8  # Fourier frequencies for the centre


def shape_features(C, clip, vis, area, disp, A):
    """(N, F) per-shape input features. disp (N,2) warp displacement px, A (N,2,2) warp linear part."""
    N, dev = C.shape[0], C.device
    t = C[:, 0].long().clamp(0, G.N_TYPES - 1)
    kinds = G.COL_KIND.to(dev)[t][:, 1:G.CR]
    g = C[:, 1:G.CR]
    pos = (g / S - 0.5) * 2
    size = torch.log(g.clamp(min=0.5) / 16) / 2
    ang = torch.sin(g)
    geom = torch.where(kinds == G.K_POS, pos, torch.where(kinds == G.K_SIZE, size, torch.where(kinds == G.K_ANG, ang, torch.zeros_like(g))))
    cosang = torch.where((t == G.T_RECT) | (t == G.T_ELL), torch.cos(g[:, 4]), torch.zeros_like(g[:, 4]))
    col = C[:, G.CR:G.CA + 1]
    cl = (clip / S - 0.5) * 2
    full = ((clip[:, 2] - clip[:, 0]) >= S).float()
    frac = (vis / area).clamp(0, 1)
    rank = torch.arange(N, device=dev, dtype=C.dtype) / max(N, 1)
    c = (centre(C) / S).clamp(-0.5, 1.5)
    fr = (2 ** torch.arange(NF, device=dev, dtype=C.dtype)) * math.pi
    four = torch.cat([torch.sin(c[:, :, None] * fr), torch.cos(c[:, :, None] * fr)], -1).flatten(1)
    return torch.cat([F.one_hot(t, G.N_TYPES).to(C.dtype), geom, cosang[:, None], col, cl, full[:, None], frac[:, None],
                      torch.log1p(vis)[:, None] / 8, torch.tanh(disp / 32), (A - torch.eye(2, device=dev)).flatten(1).clamp(-1, 1),
                      rank[:, None], four], 1)


N_FEAT = G.N_TYPES + 8 + 1 + 4 + 4 + 1 + 1 + 1 + 2 + 4 + 1 + 4 * NF
N_GRAD = G.W - 1


def grad_features(X, clip, target, res=256):
    """Per-shape gradient of the render error w.r.t. every parameter, scaled to one step of each
    parameter and normalised per frame: (N, W-1) in (-1, 1)."""
    from .tiles import render
    with torch.enable_grad():
        Xg = X.detach().clone().requires_grad_(True)
        mse = ((render(Xg, clip, res)["canvas"] - target) ** 2).mean()
        g, = torch.autograd.grad(mse, Xg)
    g = torch.nan_to_num((g * param_scale(X))[:, 1:], nan=0.0, posinf=0.0, neginf=0.0)
    return torch.tanh(g / (g.abs().mean() + 1e-12) / 4)


class ImageEncoder(nn.Module):
    """14-channel 256 px input -> features at 1/4 (64x64) and 1/8 (32x32)."""

    def __init__(self, d):
        super().__init__()
        def blk(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU(), nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.GELU())
        self.s2 = blk(14, 64, 2)
        self.s4 = blk(64, 128, 2)
        self.s8 = blk(128, 256, 2)
        self.p4, self.p8 = nn.Conv2d(128, d, 1), nn.Conv2d(256, d, 1)

    def forward(self, x):
        f4 = self.s4(self.s2(x))
        f8 = self.s8(f4)
        return [self.p4(f4), self.p8(f8)]


class Deform(nn.Module):
    """Each token samples K points per head per level around its centre, scaled by its size."""

    def __init__(self, d, heads=8, points=4, levels=2):
        super().__init__()
        self.h, self.k, self.l = heads, points, levels
        self.off = nn.Linear(d, heads * levels * points * 2)
        self.w = nn.Linear(d, heads * levels * points)
        self.o = nn.Linear(d, d)
        nn.init.zeros_(self.off.weight)
        ring = torch.tensor([[math.cos(2 * math.pi * i / points), math.sin(2 * math.pi * i / points)] for i in range(points)])
        bias = ring[None, None].repeat(heads, levels, 1, 1) * torch.linspace(0.5, 1.5, heads)[:, None, None, None]
        with torch.no_grad():
            self.off.bias.copy_(bias.flatten())
        nn.init.zeros_(self.w.weight)
        nn.init.zeros_(self.w.bias)

    def forward(self, x, maps, centre, radius):
        """x (N,d), maps list of (d,h,w), centre (N,2) in [-1,1], radius (N,) in normalised units."""
        N, d = x.shape
        h, k, L = self.h, self.k, self.l
        off = self.off(x).view(N, h, L, k, 2) * radius[:, None, None, None, None]
        loc = centre[:, None, None, None, :] + off
        w = self.w(x).view(N, h, L * k).softmax(-1).view(N, h, L, k)
        out = 0
        for li, m in enumerate(maps):
            v = m.view(h, d // h, *m.shape[-2:])
            g = loc[:, :, li].permute(1, 0, 2, 3)  # (h,N,k,2)
            s = F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False)  # (h, d/h, N, k)
            out = out + (s * w[:, :, li].permute(1, 0, 2)[:, None]).sum(-1)  # (h, d/h, N)
        return self.o(out.permute(2, 0, 1).reshape(N, d))


@torch.no_grad()
def knn(c, rad, k):
    """(N,K) indices of each shape's k nearest shapes by edge distance |c_i - c_j| - r_i - r_j
    (centre and radius in the normalised units ShapeStep uses); the shape itself is always included."""
    d = torch.cdist(c.float(), c.float()) - rad.float()[:, None] - rad.float()[None, :]
    d.fill_diagonal_(-1e9)
    return d.topk(min(k, c.shape[0]), dim=1, largest=False).indices


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.ao = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.deform = Deform(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.h = heads

    def forward(self, x, maps, centre, radius, nbr=None):
        N, d = x.shape
        if nbr is None:   # every shape attends to every shape
            q, k, v = self.qkv(self.n1(x)).view(N, 3, self.h, d // self.h).permute(1, 2, 0, 3)
            x = x + self.ao(F.scaled_dot_product_attention(q[None], k[None], v[None])[0].transpose(0, 1).reshape(N, d))
        else:             # each shape attends to its K nearest shapes only
            q, k, v = self.qkv(self.n1(x)).view(N, 3, self.h, d // self.h).unbind(1)   # (N, h, hd)
            kn, vn = k[nbr], v[nbr]                                                      # (N, K, h, hd)
            a = torch.einsum("nhd,nkhd->nhk", q, kn) / math.sqrt(d // self.h)
            x = x + self.ao(torch.einsum("nhk,nkhd->nhd", a.softmax(-1), vn).reshape(N, d))
        x = x + self.deform(self.n2(x), maps, centre, radius)
        return x + self.mlp(self.n3(x))


class ShapeStep(nn.Module):
    def __init__(self, d=256, layers=6, heads=8, grad=0, bounded=0, attn_k=0, enc_once=0):
        """attn_k > 0: attention over each shape's attn_k nearest shapes instead of all shapes.
        enc_once: the image encoder runs once per frame (the callers pass `maps` to later passes and
        do not re-render the shapes into the image stack)."""
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, grad=grad, bounded=bounded, attn_k=attn_k, enc_once=enc_once)
        self.inp = nn.Sequential(nn.Linear(N_FEAT + (N_GRAD if grad else 0), d), nn.GELU(), nn.Linear(d, d))
        self.enc = ImageEncoder(d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, G.W - 1 + 1)
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.zero_()
            self.head.bias[-1] = 4.0

    def encode(self, img):
        return [m[0] for m in self.enc(img[None])]

    def forward(self, Cw, clip, feats, img, maps=None):
        """Cw (N,W) warped shapes, feats (N, N_FEAT [+ N_GRAD]), img (14,256,256).
        Returns raw parameter deltas (N, W-1) for apply_delta and keep logits (N,)."""
        if maps is None:
            maps = self.encode(img)
        c = (centre(Cw) / S) * 2 - 1
        g = Cw[:, 1:G.CR]
        t = Cw[:, 0].long()
        rad = torch.where((t == G.T_RECT) | (t == G.T_ELL), torch.maximum(g[:, 2], g[:, 3]), torch.full_like(g[:, 0], 16.0))
        rad = (rad / S * 2).clamp(4 / S, 0.5)
        x = self.inp(feats)
        nbr = knn(c, rad, self.cfg["attn_k"]) if self.cfg.get("attn_k") else None
        for b in self.blocks:
            x = b(x, maps, c, rad, nbr)
        out = self.head(self.norm(x))
        return out[:, :-1], out[:, -1]


def apply_delta(Cw, delta, scale_mult=2.0, bounded=False):
    """Corrected shapes from raw network output (N, W-1) for columns 1..W-1, respecting each type's columns.
    bounded: each call moves a parameter by at most scale_mult steps (tanh), and the range clamp passes
    gradients straight through, so a shape pushed to zero opacity or minimum size can come back."""
    s = param_scale(Cw)[:, 1:] * scale_mult
    kinds = G.COL_KIND.to(Cw.device)[Cw[:, 0].long().clamp(0, G.N_TYPES - 1)][:, 1:]
    X = Cw[:, 1:] + (torch.tanh(delta) if bounded else delta) * s
    lo = torch.where(kinds == G.K_SIZE, 0.5, -1e9)
    lo = torch.where((kinds == G.K_COL) | (kinds == G.K_ALPHA), 0.0, lo)
    hi = torch.where((kinds == G.K_COL) | (kinds == G.K_ALPHA), 1.0, 1e9)
    Xc = torch.maximum(torch.minimum(X, hi), lo)
    if bounded:
        Xc = X + (Xc - X).detach()
    return torch.cat([Cw[:, :1], Xc], 1)
