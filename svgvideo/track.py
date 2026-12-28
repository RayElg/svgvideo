"""Pieces of one tracking step shared by the pipeline, training and evaluation."""
import torch
import torch.nn.functional as F
from .tiles import render
from .warp import flow_moments, fit_affine, apply_affine, shape_area, move_clips, centre
from .net import shape_features, grad_features, apply_delta


def warp_step(C, clip, flow):
    """flow (2,512,512) in 512-px units. Returns warped shapes, moved clips and the per-shape facts
    the network reads."""
    mo = flow_moments(C, clip, flow)
    area = shape_area(C)
    A, pb, qb, _ = fit_affine(mo, area=area)
    Cw = apply_affine(C, A, pb, qb)
    clw = move_clips(clip, C, Cw)
    return Cw, clw, dict(vis=mo[:, 0], area=area, disp=centre(Cw) - centre(C), A=A)


def down(x, res=256):
    return F.interpolate(x[None], size=(res, res), mode="area")[0] if x.shape[-1] != res else x


def net_inputs(C, clip, Cw, clw, aux, I0, I1, flow, res=256):
    """Per-shape features and the 14-channel image stack (frames t, t+1, render before and after
    the warp, flow/20) at `res`."""
    with torch.no_grad():
        R0 = render(C, clip, res)["canvas"]
        Rw = render(Cw, clw, res)["canvas"]
        fl = F.interpolate(flow[None], size=(res, res), mode="area")[0] / 20
    img = torch.cat([down(I0, res), down(I1, res), R0, Rw, fl], 0)
    feats = shape_features(Cw, clw, aux["vis"], aux["area"], aux["disp"], aux["A"])
    return feats, img


def flows(raft, rtf, A, B, res=256):
    """RAFT flow A -> B for batches (n,3,512,512), computed at `res`, returned at 512 in 512-px units.
    If `raft` is a FlowLite network (rtf None), it is used instead (always at 256)."""
    if rtf is None:
        with torch.no_grad(), torch.autocast(A.device.type, dtype=torch.bfloat16, enabled=A.device.type == "cuda"):
            a = F.interpolate(A, size=(256, 256), mode="area")
            b = F.interpolate(B, size=(256, 256), mode="area")
            f = raft(a, b).float()
        return F.interpolate(f, size=(512, 512), mode="bilinear", align_corners=False) * 2
    with torch.no_grad():
        a = F.interpolate(A, size=(res, res), mode="area")
        b = F.interpolate(B, size=(res, res), mode="area")
        i1, i2 = rtf(a, b)
        f = raft(i1, i2)[-1].float()
        return F.interpolate(f, size=(512, 512), mode="bilinear", align_corners=False) * (512 / res)


@torch.no_grad()
def net_step(net, C, clip, I0, I1, flow, iters=3, amp=True):
    """One learned tracking step at inference: warp, then `iters` network passes."""
    Cw, clw, aux = warp_step(C, clip, flow)
    feats0, img = net_inputs(C, clip, Cw, clw, aux, I0, I1, flow)
    tgt = down(I1)
    X = Cw
    once = bool(net.cfg.get("enc_once"))
    maps = None
    for it in range(iters):
        if it and not once:
            img = img.clone()
            img[9:12] = render(X, clw, 256)["canvas"]
        feats = torch.cat([feats0, grad_features(X, clw, tgt)], 1) if net.cfg.get("grad") else feats0
        with torch.autocast(I0.device.type, dtype=torch.bfloat16, enabled=amp and I0.device.type == "cuda"):
            if once and maps is None:
                maps = net.encode(img)
            delta, _ = net(X, clw, feats, img, maps)
        X = apply_delta(X, delta.float(), bounded=bool(net.cfg.get("bounded")))
    return X, clw
