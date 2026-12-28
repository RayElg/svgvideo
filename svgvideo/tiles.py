"""Tiled soft rasteriser for thousands of shapes.

Same coverage functions and over-compositing as svg_painter.raster.render, but each shape is
evaluated only on the T x T tiles its bounding box (and clip rectangle) touches. Compositing a
tile is closed form: out = bg * prod(1 - w) + sum_i c_i w_i prod_{j>i}(1 - w_j), done in log
space, so the whole frame is a handful of batched tensor ops and differentiable end to end.
"""
import torch
from svg_painter import grammar as G
from svg_painter.raster import _COV

_COMPILED = {}
S = G.S


def use_compile(on=True):
    """Fuse the coverage functions and the tile compositing with torch.compile (CUDA)."""
    _COMPILED.clear()
    if on:
        for ty, fn in _COV.items():
            _COMPILED[ty] = torch.compile(fn, dynamic=True)
        _COMPILED["comp"] = torch.compile(_composite, dynamic=True)


def _composite(Wd, Cd, bgt):
    lg = torch.log1p(-Wd.clamp(max=1 - 1e-6))
    incl = lg.flip(1).cumsum(1).flip(1)
    contrib = Wd * torch.exp(incl - lg)
    out = bgt * torch.exp(incl[:, 0])[:, None] + torch.einsum("nlc,nlhw->nchw", Cd, contrib)
    return out, contrib

def bbox(C):
    """(N,W) -> (N,4) x0, y0, x1, y1 in 512-px units (loose, no grad)."""
    C = C.detach()
    t, g = C[:, 0].long(), C[:, 1:G.CR]
    cx, cy = g[:, 0], g[:, 1]
    r_ell = torch.maximum(g[:, 2].abs(), g[:, 3].abs())
    r_rect = torch.hypot(g[:, 2], g[:, 3])
    r = torch.where(t == G.T_RECT, r_rect, r_ell)
    box = torch.stack([cx - r, cy - r, cx + r, cy + r], 1)
    for ty, npts, pad in ((G.T_TRI, 3, None), (G.T_CURVE, 3, 6), (G.T_BLOB, 4, None)):
        m = t == ty
        if m.any():
            P = g[m, :2 * npts].reshape(-1, npts, 2)
            w = g[m, pad, None] / 2 if pad is not None else 0
            if ty == G.T_TRI:
                # Edge-line distances let coverage leak past sharp corners by ~0.5 px / sin(angle / 2).
                a, b = P.roll(1, 1) - P, P.roll(-1, 1) - P
                cos = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp(min=1e-9)
                sin_half = ((1 - cos.clamp(-1, 1)) / 2).sqrt().amin(1).clamp(min=1e-3)
                w = (2 / sin_half).clamp(max=48)[:, None]
            box[m] = torch.cat([P.amin(1) - w, P.amax(1) + w], 1)
    return box


def plan_pairs(C, clip, res, T):
    """Enumerate (shape, tile) pairs in drawing order within each tile."""
    N, dev = C.shape[0], C.device
    nt = res // T
    px = res / S
    b = bbox(C)
    lo = torch.maximum(b[:, :2], clip[:, :2]) * px - 2
    hi = torch.minimum(b[:, 2:], clip[:, 2:]) * px + 2
    t0 = (lo / T).floor().long().clamp(0, nt - 1)
    t1 = (hi / T).ceil().long().sub(1).clamp(0, nt - 1)
    ok = (hi > lo).all(1) & (t1 >= t0).all(1)
    nx, ny = (t1[:, 0] - t0[:, 0] + 1) * ok, (t1[:, 1] - t0[:, 1] + 1) * ok
    cnt = nx * ny
    sid = torch.repeat_interleave(torch.arange(N, device=dev), cnt)
    k = torch.arange(sid.numel(), device=dev) - torch.repeat_interleave(cnt.cumsum(0) - cnt, cnt)
    tx = t0[sid, 0] + k % nx[sid]
    ty = t0[sid, 1] + k // nx[sid]
    tile = ty * nt + tx
    order = torch.argsort(tile * N + sid)
    sid, tile, tx, ty = sid[order], tile[order], tx[order], ty[order]
    counts = torch.bincount(tile, minlength=nt * nt)
    slot = torch.arange(sid.numel(), device=dev) - (counts.cumsum(0) - counts)[tile]
    L = int(counts.max()) if sid.numel() else 1
    return dict(sid=sid, tile=tile, tx=tx, ty=ty, slot=slot, L=max(L, 1), nt=nt, T=T, res=res)


def pair_weights(C, clip, pp):
    """Coverage x alpha x clip for every pair -> (P,T,T)."""
    T, res = pp["T"], pp["res"]
    sc, step = res / S, S / res
    sid = pp["sid"]
    ar = torch.arange(T, device=C.device, dtype=C.dtype)
    X = ((pp["tx"][:, None].to(C.dtype) * T + ar + 0.5) * step)[:, None, :]
    Y = ((pp["ty"][:, None].to(C.dtype) * T + ar + 0.5) * step)[:, :, None]
    t = C[sid, 0].long()
    geom = C[sid, 1:G.CR]
    cov = torch.zeros(sid.numel(), T, T, device=C.device, dtype=C.dtype)
    for ty, fn in _COV.items():
        idx = (t == ty).nonzero(as_tuple=True)[0]
        if idx.numel():
            cov = cov.index_put((idx,), _COMPILED.get(ty, fn)(geom[idx], X[idx], Y[idx], sc))
    cl = clip[sid]
    inside = ((X >= cl[:, 0, None, None]) & (X < cl[:, 2, None, None]) &
              (Y >= cl[:, 1, None, None]) & (Y < cl[:, 3, None, None]))
    return cov * C[sid, G.CA, None, None] * inside


def _scan_below(Wd, Cd, bgt):
    """Composite of the slots below each slot over the background, (n,L,3,T,T): a parallel scan of
    x_{l+1} = (1 - w_l) x_l + w_l c_l (exact with opaque shapes, unlike dividing out transmittance)."""
    L = Wd.shape[1]
    a = (1 - Wd)[:, :, None]
    b = Wd[:, :, None] * Cd[..., None, None]
    s = 1
    while s < L:
        b = torch.cat([b[:, :s], a[:, s:] * b[:, :-s] + b[:, s:]], 1)
        a = torch.cat([a[:, :s], a[:, s:] * a[:, :-s]], 1)
        s *= 2
    incl = a * bgt[:, None] + b
    return torch.cat([bgt[:, None], incl[:, :-1]], 1)


@torch.no_grad()
def removal_cost(C, clip, tgt, res=256, T=16, bg=None):
    """Exact increase of the summed squared error (3 channels, in 512-px pixel units) if each shape
    alone were removed, plus each shape's visible weight (512-px units). Negative = removal helps.
    Returns (cost (N,), vis (N,), canvas)."""
    dev, dt = C.device, C.dtype
    N = C.shape[0]
    if clip is None:
        clip = torch.tensor([0.0, 0.0, S, S], device=dev, dtype=dt).expand(N, 4)
    pp = plan_pairs(C, clip, res, T)
    nt, L = pp["nt"], pp["L"]
    w = pair_weights(C, clip, pp)
    Wd = torch.zeros(nt * nt, L, T, T, device=dev, dtype=dt).index_put((pp["tile"], pp["slot"]), w)
    Cd = torch.zeros(nt * nt, L, 3, device=dev, dtype=dt).index_put((pp["tile"], pp["slot"]), C[pp["sid"], G.CR:G.CR + 3])
    if bg is None:
        bg = torch.ones(3, res, res, device=dev, dtype=dt)
    tl = lambda x: x.reshape(3, nt, T, nt, T).permute(1, 3, 0, 2, 4).reshape(nt * nt, 3, T, T)
    bgt, tgt_t = tl(bg), tl(tgt)
    out, contrib = _composite(Wd, Cd, bgt)
    r = (out - tgt_t)[:, None]
    cost = torch.zeros(nt * nt, L, device=dev, dtype=dt)
    vis_t = contrib.sum((2, 3))
    step = max(1, int(2 ** 27 // max(1, L * 3 * T * T * 4)))  # tiles per chunk, bounds the scan's memory
    for i in range(0, nt * nt, step):
        U = _scan_below(Wd[i:i + step], Cd[i:i + step], bgt[i:i + step])
        d = contrib[i:i + step, :, None] * (Cd[i:i + step, :, :, None, None] - U)
        cost[i:i + step] = (d * d - 2 * d * r[i:i + step]).sum((2, 3, 4))
    k = (S / res) ** 2
    costs = torch.zeros(N, device=dev, dtype=dt).index_add(0, pp["sid"], cost[pp["tile"], pp["slot"]]) * k
    vis = torch.zeros(N, device=dev, dtype=dt).index_add(0, pp["sid"], vis_t[pp["tile"], pp["slot"]]) * k
    canvas = out.reshape(nt, nt, 3, T, T).permute(2, 0, 3, 1, 4).reshape(3, res, res)
    return costs, vis, canvas


def render(C, clip=None, res=512, T=16, bg=None, pool=None, want_vis=False):
    """C (N,W) shapes in drawing order, clip (N,4) x0 y0 x1 y1 (512 px) or None.
    Returns dict(canvas=(3,res,res)), plus pooled (N,k) = sum over pixels of each shape's visible
    contribution times pool[k] when pool (k,res,res) is given, and vis (N,) visible pixel weight
    in 512-px units when want_vis."""
    dev, dt = C.device, C.dtype
    N = C.shape[0]
    if clip is None:
        clip = torch.tensor([0.0, 0.0, S, S], device=dev, dtype=dt).expand(N, 4)
    pp = plan_pairs(C, clip, res, T)
    nt, L = pp["nt"], pp["L"]
    w = pair_weights(C, clip, pp)
    Wd = torch.zeros(nt * nt, L, T, T, device=dev, dtype=dt).index_put((pp["tile"], pp["slot"]), w)
    Cd = torch.zeros(nt * nt, L, 3, device=dev, dtype=dt).index_put((pp["tile"], pp["slot"]), C[pp["sid"], G.CR:G.CR + 3])
    if bg is None:
        bg = torch.ones(3, res, res, device=dev, dtype=dt)
    bgt = bg.reshape(3, nt, T, nt, T).permute(1, 3, 0, 2, 4).reshape(nt * nt, 3, T, T)
    out, contrib = _COMPILED.get("comp", _composite)(Wd, Cd, bgt)
    canvas = out.reshape(nt, nt, 3, T, T).permute(2, 0, 3, 1, 4).reshape(3, res, res)
    res_d = {"canvas": canvas, "pairs": pp["sid"].numel(), "L": L}
    if pool is not None or want_vis:
        cp = contrib[pp["tile"], pp["slot"]]
        if want_vis:
            vis = torch.zeros(N, device=dev, dtype=dt).index_add(0, pp["sid"], cp.sum((1, 2)))
            res_d["vis"] = vis * (S / res) ** 2
        if pool is not None:
            k = pool.shape[0]
            pt = pool.reshape(k, nt, T, nt, T).permute(1, 3, 0, 2, 4).reshape(nt * nt, k, T, T)
            s = torch.einsum("pkhw,phw->pk", pt[pp["tile"]], cp)
            res_d["pooled"] = torch.zeros(N, k, device=dev, dtype=dt).index_add(0, pp["sid"], s)
    return res_d
