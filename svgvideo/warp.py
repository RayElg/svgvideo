"""Move shapes with optical flow and optionally refine them by gradient descent."""
import torch
from svg_painter import grammar as G
from .tiles import render, bbox, S


def flow_moments(C, clip, flow, res=512, T=16):
    """Visibility-weighted flow statistics per shape. flow (2,res,res) in 512-px units.
    Returns (N,12): sums of [1, x, y, xx, xy, yy, u, v, xu, yu, xv, yv] over visible pixels."""
    v = (torch.arange(res, device=C.device, dtype=C.dtype) + 0.5) * (S / res)
    X, Y = v[None, :].expand(res, res), v[:, None].expand(res, res)
    u, w = flow[0], flow[1]
    fields = torch.stack([torch.ones_like(X), X, Y, X * X, X * Y, Y * Y, u, w, X * u, Y * u, X * w, Y * w])
    with torch.no_grad():
        return render(C, clip, res, T, pool=fields)["pooled"]


def shape_area(C):
    """Approximate area in px^2 (bounding-box area for point-defined shapes)."""
    t, g = C[:, 0].long(), C[:, 1:G.CR]
    b = bbox(C)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    area = torch.where(t == G.T_ELL, 3.1416 * g[:, 2] * g[:, 3], area)
    return torch.where(t == G.T_RECT, 4 * g[:, 2] * g[:, 3], area).clamp(min=1.0)


def fit_affine(m, ridge=64.0, min_w=4.0, area=None, min_frac=0.6, det_range=(0.85, 1.18)):
    """Weighted least-squares affine map p -> p + f per shape, shrunk toward a pure translation.
    m (N,12) from flow_moments. Returns A (N,2,2), mean point pbar (N,2), mean target qbar (N,2),
    weight (N,). Shapes with less than min_w visible pixels get the identity and zero motion.
    The linear part is kept only when at least min_frac of the shape is visible (area given) and
    its determinant stays in det_range; otherwise the shape only translates."""
    W = m[:, 0].clamp(min=1e-9)
    pbar = m[:, 1:3] / W[:, None]
    fbar = m[:, 6:8] / W[:, None]
    exx = m[:, 3] / W - pbar[:, 0] ** 2
    exy = m[:, 4] / W - pbar[:, 0] * pbar[:, 1]
    eyy = m[:, 5] / W - pbar[:, 1] ** 2
    Cpp = torch.stack([torch.stack([exx, exy], -1), torch.stack([exy, eyy], -1)], -2)
    # Cov(f, p): rows u, v; columns x, y
    cux = m[:, 8] / W - fbar[:, 0] * pbar[:, 0]
    cuy = m[:, 9] / W - fbar[:, 0] * pbar[:, 1]
    cvx = m[:, 10] / W - fbar[:, 1] * pbar[:, 0]
    cvy = m[:, 11] / W - fbar[:, 1] * pbar[:, 1]
    Cfp = torch.stack([torch.stack([cux, cuy], -1), torch.stack([cvx, cvy], -1)], -2)
    I = torch.eye(2, device=m.device, dtype=m.dtype).expand_as(Cpp)
    # q = p + f, so Cqp = Cpp + Cfp; ridge pulls the linear part toward the identity.
    A = (Cpp + Cfp + ridge * I) @ torch.linalg.inv(Cpp + ridge * I)
    det = torch.linalg.det(A)
    bad = (W < min_w) | (det < det_range[0]) | (det > det_range[1]) | ~torch.isfinite(det)
    if area is not None:
        bad = bad | (m[:, 0] < min_frac * area)
    A = torch.where(bad[:, None, None], I, A)
    known = m[:, 0] >= min_w
    fbar = torch.where(known[:, None], fbar, torch.zeros_like(fbar))
    return A, pbar, pbar + fbar, m[:, 0]


def apply_affine(C, A, pbar, qbar):
    """Map every shape through p -> qbar + A (p - pbar)."""
    C = C.clone()
    t = C[:, 0].long()
    g = C[:, 1:G.CR]

    ra = (t == G.T_RECT) | (t == G.T_ELL)
    if ra.any():
        gi, Ai = g[ra], A[ra]
        c = qbar[ra] + ((gi[:, :2] - pbar[ra])[:, None] @ Ai.transpose(1, 2))[:, 0]
        cos, sin = torch.cos(gi[:, 4]), torch.sin(gi[:, 4])
        a1 = (Ai @ torch.stack([cos, sin], -1)[..., None])[..., 0] * gi[:, 2, None]
        rx = a1.norm(dim=-1).clamp(min=0.5)
        ry = (gi[:, 3] * gi[:, 2] * torch.linalg.det(Ai).abs() / rx).clamp(min=0.5)
        g[ra, 0:2] = c
        g[ra, 2], g[ra, 3] = rx, ry
        g[ra, 4] = torch.atan2(a1[:, 1], a1[:, 0])
    for ty, npts in ((G.T_TRI, 3), (G.T_CURVE, 3), (G.T_BLOB, 4)):
        m = t == ty
        if m.any():
            P = g[m, :2 * npts].reshape(-1, npts, 2)
            Q = qbar[m, None] + ((P - pbar[m, None]) @ A[m].transpose(1, 2))
            g[m, :2 * npts] = Q.reshape(-1, 2 * npts)
            if ty == G.T_CURVE:
                g[m, 6] = g[m, 6] * torch.linalg.det(A[m]).abs().sqrt()
    C[:, 1:G.CR] = g
    return C


def param_scale(C):
    """Per-column step scale: px for positions and sizes, radians, colour and alpha units."""
    kinds = G.COL_KIND.to(C.device)[C[:, 0].long().clamp(0, G.N_TYPES - 1)]
    s = torch.zeros_like(C)
    for k, v in ((G.K_POS, 4.0), (G.K_SIZE, 4.0), (G.K_ANG, 0.15), (G.K_COL, 0.1), (G.K_ALPHA, 0.1)):
        s = torch.where(kinds == k, torch.full_like(s, v), s)
    return s


def refine(C, clip, target, steps=40, res=256, lr=0.05, reg=1e-3, T=16):
    """Adam on all continuous parameters against target (3,512,512), staying near the start.
    Returns refined C (detached) and the loss history."""
    tgt = torch.nn.functional.interpolate(target[None], size=(res, res), mode="area")[0] if res != target.shape[-1] else target
    s = param_scale(C)
    D = torch.zeros_like(C, requires_grad=True)
    opt = torch.optim.Adam([D], lr=lr)
    hist = []
    kinds = G.COL_KIND.to(C.device)[C[:, 0].long().clamp(0, G.N_TYPES - 1)]
    lo = torch.where(kinds == G.K_SIZE, 0.5, -1e9)
    lo = torch.where((kinds == G.K_COL) | (kinds == G.K_ALPHA), 0.0, lo)
    hi = torch.where((kinds == G.K_COL) | (kinds == G.K_ALPHA), 1.0, 1e9)
    for _ in range(steps):
        X = torch.maximum(torch.minimum(C + D * s, hi), lo)
        img = render(X, clip, res, T)["canvas"]
        loss = ((img - tgt) ** 2).mean()
        (loss + reg * (D ** 2).sum() / max(1, C.shape[0])).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        hist.append(loss.item())
    with torch.no_grad():
        X = torch.maximum(torch.minimum(C + D * s, hi), lo)
    return X.detach(), hist


def centre(C):
    """(N,2) reference point of each shape: centre for rect/ellipse, mean of points otherwise."""
    t, g = C[:, 0].long(), C[:, 1:G.CR]
    c = g[:, 0:2].clone()
    for ty, npts in ((G.T_TRI, 3), (G.T_CURVE, 3), (G.T_BLOB, 4)):
        m = t == ty
        if m.any():
            c[m] = g[m, :2 * npts].reshape(-1, npts, 2).mean(1)
    return c


def move_clips(clip, C_old, C_new):
    """Clip rectangles narrower than the frame travel with their shape's reference point."""
    d = centre(C_new) - centre(C_old)
    part = (clip[:, 2] - clip[:, 0]) < S
    return torch.where(part[:, None], clip + d.repeat(1, 2), clip)
