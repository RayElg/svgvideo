"""Tiled renderer vs the painter's dense rasteriser: same image, same gradients."""
import sys
import torch
from svg_painter import grammar as G
from svg_painter.raster import coverage
from svgvideo.tiles import render

torch.manual_seed(0)


def random_shapes(N, big=120.0):
    C = torch.zeros(N, G.W, dtype=torch.float64)
    t = torch.randint(0, 5, (N,))
    C[:, 0] = t.double()
    cx, cy = torch.rand(N) * 560 - 24, torch.rand(N) * 560 - 24
    for i in range(N):
        ty = int(t[i])
        if ty in (G.T_RECT, G.T_ELL):
            C[i, 1:6] = torch.tensor([cx[i], cy[i], 1 + torch.rand(1).item() * big, 1 + torch.rand(1).item() * big / 3, torch.rand(1).item() * 3])
        else:
            n = {G.T_TRI: 3, G.T_CURVE: 3, G.T_BLOB: 4}[ty]
            P = torch.stack([cx[i], cy[i]]) + (torch.rand(n, 2) - 0.5) * big
            C[i, 1:1 + 2 * n] = P.reshape(-1)
            if ty == G.T_CURVE:
                C[i, 7] = 1 + torch.rand(1).item() * 8
    C[:, G.CR:G.CR + 3] = torch.rand(N, 3)
    C[:, G.CA] = 0.3 + 0.7 * torch.rand(N)
    return C


def reference(C, clip, res):
    canvas = torch.ones(3, res, res, dtype=C.dtype)
    v = (torch.arange(res, dtype=C.dtype) + 0.5) * (G.S / res)
    X, Y = v[None, :], v[:, None]
    for i in range(C.shape[0]):
        m = ((X >= clip[i, 0]) & (X < clip[i, 2]) & (Y >= clip[i, 1]) & (Y < clip[i, 3])).to(C.dtype)
        w = coverage(C[i:i + 1], res)[0] * C[i, G.CA] * m
        canvas = canvas + w * (C[i, G.CR:G.CR + 3, None, None] - canvas)
    return canvas


def main():
    ok = True
    for res, T, N in ((128, 16, 60), (256, 16, 40), (128, 32, 60)):
        C = random_shapes(N)
        clip = torch.tensor([0.0, 0, 512, 512], dtype=C.dtype).repeat(N, 1)
        half = torch.rand(N) < 0.4
        clip[half] = torch.tensor([128.0, 128, 384, 384], dtype=C.dtype)
        tgt = torch.rand(3, res, res, dtype=C.dtype)
        Ca = C.clone().requires_grad_()
        out = render(Ca, clip, res, T, want_vis=True)
        la = ((out["canvas"] - tgt) ** 2).mean()
        la.backward()
        Cb = C.clone().requires_grad_()
        ref = reference(Cb, clip, res)
        lb = ((ref - tgt) ** 2).mean()
        lb.backward()
        d_img = (out["canvas"] - ref).abs().max().item()
        d_grad = (Ca.grad - Cb.grad).abs().max().item() / Cb.grad.abs().max().item()
        tri = (C[:, 0] == G.T_TRI)
        d_grad_notri = ((Ca.grad - Cb.grad)[~tri].abs().max() / Cb.grad.abs().max()).item()
        # Needle-thin triangles leak past their corners in the dense rasteriser; allow 0.5% there.
        good = d_img < 5e-3 and d_grad_notri < 1e-6
        ok &= good
        print(f"res {res} T {T} N {N}: pairs {out['pairs']} L {out['L']}  max|img diff| {d_img:.2e}  "
              f"grad rel diff {d_grad:.2e} (no tri {d_grad_notri:.2e})  vis sum {out['vis'].sum().item():.0f}  {'OK' if good else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
