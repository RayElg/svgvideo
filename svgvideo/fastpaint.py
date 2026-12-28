"""The painter's closed loop with all tiles of a zoom level decoded as one batch.

Equivalent to svg_painter.paint.paint: a tile only ever sees its own crop of the reference and of
the canvas, and its elements are clipped to it, so tiles of one level do not depend on each other.
Only groups within a tile (and levels) stay sequential.
"""
import time
import torch
from svg_painter import grammar as G
from svg_painter.paint import view_to_image
from svg_painter.raster import composite
from .tiles import render

S = G.S


def _views(x, z):
    """(B,3,S,S) -> (B*z*z,3,S,S): every tile magnified to full size, tile index fastest."""
    if z == 1:
        return x
    t = S // z
    B = x.shape[0]
    v = x.reshape(B, 3, z, t, z, t).permute(0, 2, 4, 1, 3, 5).reshape(B * z * z, 3, t, t)
    return torch.nn.functional.interpolate(v, size=(S, S), mode="bilinear", align_corners=False)


@torch.no_grad()
def paint_fast(model, ref, plan, heads=None, head="grad", passes=3, guard=True, canvas=None, timing=None, decoder=None):
    """Same outputs as paint(): dict(canvas, C (B,total,W) image px, keep, clip (B,total,4))."""
    dev, B, K = ref.device, ref.shape[0], model.c.k_shapes
    canvas = torch.ones_like(ref) if canvas is None else canvas.clone()
    Cs, keeps, clips = [], [], []
    tm = timing if timing is not None else {}

    def lap(key, t0):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tm[key] = tm.get(key, 0.0) + time.time() - t0

    for z, per in plan:
        t = S // z
        n_t = z * z
        ty, tx = torch.meshgrid(torch.arange(z, device=dev), torch.arange(z, device=dev), indexing="ij")
        ox, oy = (tx.reshape(-1) * t).float(), (ty.reshape(-1) * t).float()
        rv = _views(ref, z)
        left = per
        while left > 0:
            k = min(K, left)
            left -= k
            t0 = time.time()
            cv = _views(canvas, z)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                mem = model.enc(rv, cv)
            lap("encode", t0)
            t0 = time.time()
            if decoder is not None:
                Q, n = decoder.sample(mem, k)
            else:
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    Q, n = model.dec.sample(mem, 1, k, greedy_first=True)
                Q, n = Q[:, 0], n[:, 0]
            lap("decode", t0)
            C = G.q2c(Q)
            t0 = time.time()
            if heads is not None:
                for j in range(k):
                    C[:, j] = heads.refine(head, rv, cv, C[:, j], passes, guard)
                    cv = composite(cv, C[:, j], keep=j < n)
            lap("heads", t0)
            t0 = time.time()
            keep = torch.arange(k, device=dev)[None] < n[:, None]
            if z > 1:
                s = 1.0 / z
                C = view_to_image(C, s, ox.repeat(B)[:, None, None], oy.repeat(B)[:, None, None])
            C = C.reshape(B, n_t * k, G.W)
            keep = keep.reshape(B, n_t * k)
            cl = torch.stack([ox, oy, ox + t, oy + t], 1).repeat_interleave(k, 0)  # (n_t*k, 4)
            cl = cl[None].expand(B, -1, -1)
            for b in range(B):
                kb = keep[b]
                canvas[b] = render(C[b][kb].float(), cl[b][kb], S, bg=canvas[b])["canvas"]
            lap("draw", t0)
            Cs.append(C)
            keeps.append(keep)
            clips.append(cl)
    return {"canvas": canvas, "C": torch.cat(Cs, 1), "keep": torch.cat(keeps, 1), "clip": torch.cat(clips, 1), "timing": tm}
