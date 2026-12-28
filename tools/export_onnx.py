"""Export the whole tracker for onnxruntime-web (WebGPU): the networks plus the image-side glue, so
everything between frames stays on the GPU except small per-shape tables.

usage: python tools/export_onnx.py [--weights weights] [--out web/model32] [--half 1]
then: python tools/split_concat.py <out dir>/*.onnx  (WebGPU accepts at most 7 Concat inputs)

Graphs (all inputs and outputs float32; with --half 1 the arithmetic inside is float16):
  down       I512 (1,3,512,512) -> I256                              area downsample
  flow_enc   I256 -> f4, f8, f16                                      FlowLite encoder (once per frame)
  flow_dec   a4 a8 a16 b4 b8 b16 -> flow512 (1,2,512,512)             flow a->b in 512-px units, as track.flows
  occ        ff512, fb512 -> occ (1,1,256,256), fl20 (1,2,256,256)    revealed-area map, flow/20 at 256
  step_enc   I0 I1 R0 Rw fl20 (256) -> p4, p8                          ShapeStep image encoder
  step_a     x (N,F), p4, p8, centre (N,2), radius (N,) [, nbr (N,K) int32] -> h (N,256)
  step_b     h, p4, p8, centre, radius [, nbr] -> delta (N,12), keep (N,)
  create     I1 R occ (256) -> o16 o8 o4 (raw head outputs incl. bias), col16 col8 col4 (cell mean
             colours), prior16 prior8 prior4 (log mean squared error per cell)
meta.json: feature count, attn_k, enc_once, grad, prior_w, file sizes, max errors vs torch.
"""
import argparse, os, math, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import svgvideo.create as MC
from svgvideo.flownet import load_flowlite
from svgvideo.create import load_create
from svgvideo.net import ShapeStep, N_FEAT, N_GRAD

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="weights", help="folder with shapestep.pt, createhead.pt, flowlite.pt")
ap.add_argument("--out", default="web/model32")
ap.add_argument("--half", type=int, default=0, help="float16 arithmetic inside the graphs")
ap.add_argument("--attn_k", type=int, default=None, help="override the ShapeStep neighbour count")
A = ap.parse_args()
W = A.weights
NET, CRE, OUT = os.path.join(W, "shapestep.pt"), os.path.join(W, "createhead.pt"), A.out
HALF = bool(A.half)
os.makedirs(OUT, exist_ok=True)
DT = torch.float16 if HALF else torch.float32


def cat_small(xs, dim):
    while len(xs) > 7:
        xs = [torch.cat(xs[i:i + 7], dim) if len(xs[i:i + 7]) > 1 else xs[i] for i in range(0, len(xs), 7)]
    return torch.cat(xs, dim) if len(xs) > 1 else xs[0]


def bilinear(f, x, y, border):
    """f (B,C,H,W); x, y (B,P) float32 pixel coords -> (B,C,P) in f's dtype. Coordinates stay float32."""
    B, C, H, Wd = f.shape
    x, y = x.float(), y.float()
    if border:
        x = x.clamp(0, Wd - 1)
        y = y.clamp(0, H - 1)
    x0, y0 = torch.floor(x), torch.floor(y)
    fx, fy = x - x0, y - y0
    flat = f.reshape(B, C, H * Wd)
    out = 0
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        ok = ((xi >= 0) & (xi <= Wd - 1) & (yi >= 0) & (yi <= H - 1)).float()
        idx = (yi.clamp(0, H - 1) * Wd + xi.clamp(0, Wd - 1)).long()
        v = torch.gather(flat, 2, idx[:, None, :].expand(B, C, idx.shape[1]))
        out = out + v * (w * ok).to(f.dtype)[:, None, :]
    return out


def warp_g(f, flow):
    B, C, H, Wd = f.shape
    ys = torch.arange(H, dtype=torch.float32)[:, None].expand(H, Wd)
    xs = torch.arange(Wd, dtype=torch.float32)[None, :].expand(H, Wd)
    x = (xs + flow[:, 0].float()).reshape(B, -1)
    y = (ys + flow[:, 1].float()).reshape(B, -1)
    return bilinear(f, x, y, True).reshape(B, C, H, Wd)


def corr_g(a, b, r):
    H, W_ = a.shape[-2:]
    a = F.normalize(a.float(), dim=1).to(a.dtype)
    b = F.normalize(b.float(), dim=1).to(b.dtype)
    bp = F.pad(b, (r, r, r, r))
    return cat_small([(a * bp[:, :, dy:dy + H, dx:dx + W_]).sum(1, keepdim=True)
                      for dy in range(2 * r + 1) for dx in range(2 * r + 1)], 1)


def area(x, s):
    return F.avg_pool2d(x, s)


class Down(nn.Module):
    def forward(self, I):
        return area(I, 2)


class FlowEnc(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, I):
        f4, f8, f16 = self.m.enc(I.to(DT))
        return f4.float(), f8.float(), f16.float()


class FlowDec(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, a4, a8, a16, b4, b8, b16):
        m = self.m
        f0, f1 = [a4.to(DT), a8.to(DT), a16.to(DT)], [b4.to(DT), b8.to(DT), b16.to(DT)]
        flow = None
        for li in (2, 1, 0):
            a, b = f0[li], f1[li]
            if flow is None:
                flow = torch.zeros(1, 2, a.shape[2], a.shape[3], dtype=DT)
            else:
                flow = F.interpolate(flow.float(), scale_factor=2.0, mode="bilinear", align_corners=False).to(DT) * 2
            corr = corr_g(a, warp_g(b, flow), m.r)
            flow = flow + m.dec[li](torch.cat([a, corr, flow], 1))
        full = F.interpolate(flow.float(), scale_factor=4.0, mode="bilinear", align_corners=False) * 4          # 256 px
        return F.interpolate(full, size=(512, 512), mode="bilinear", align_corners=False) * 2                    # 512 px


class Occ(nn.Module):
    def forward(self, ff512, fb512):
        ff, fb = area(ff512, 2) / 2, area(fb512, 2) / 2
        H = W_ = 256
        inc = (fb + warp_g(ff, fb)).norm(dim=1, keepdim=True)
        ys = torch.arange(H, dtype=torch.float32)[:, None].expand(H, W_)
        xs = torch.arange(W_, dtype=torch.float32)[None, :].expand(H, W_)
        x, y = xs + fb[:, 0], ys + fb[:, 1]
        out = ((x < -0.5) | (x > W_ - 0.5) | (y < -0.5) | (y > H - 0.5))[:, None].float()
        occ = torch.maximum(((inc - 0.5) / 2).clamp(0, 1), out)
        return occ, area(ff512, 2) / 20


class StepEnc(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.e = net.enc

    def forward(self, I0, I1, R0, Rw, fl20):
        img = torch.cat([I0, I1, R0, Rw, fl20], 1).to(DT)
        p4, p8 = self.e(img)
        return p4[0].float(), p8[0].float()


def deform(dm, x, maps, centre, radius):
    N, d = x.shape
    h, k, L = dm.h, dm.k, dm.l
    off = dm.off(x).view(-1, h, L, k, 2).float() * radius[:, None, None, None, None]
    loc = centre[:, None, None, None, :] + off
    w = dm.w(x).view(-1, h, L * k).float().softmax(-1).view(-1, h, L, k).to(DT)
    out = 0
    for li, m in enumerate(maps):
        Hm, Wm = m.shape[-2:]
        v = m.view(h, d // h, Hm, Wm)
        g = loc[:, :, li].permute(1, 0, 2, 3).reshape(h, -1, 2)
        px = (g[..., 0] + 1) * Wm / 2 - 0.5
        py = (g[..., 1] + 1) * Hm / 2 - 0.5
        s = bilinear(v, px, py, False).view(h, d // h, -1, k)
        out = out + (s * w[:, :, li].permute(1, 0, 2)[:, None]).sum(-1)
    return dm.o(out.permute(2, 0, 1).reshape(-1, d))


def block(b, x, maps, centre, radius, nbr):
    N, d = x.shape
    hd = d // b.h
    qkv = b.qkv(b.n1(x))
    if nbr is None:
        outs = []
        for i in range(b.h):
            q = qkv[:, i * hd:(i + 1) * hd]
            k = qkv[:, d + i * hd:d + (i + 1) * hd]
            v = qkv[:, 2 * d + i * hd:2 * d + (i + 1) * hd]
            a = torch.softmax((q @ k.t()).float() / math.sqrt(hd), -1).to(DT)
            outs.append(a @ v)
        att = cat_small(outs, 1)
    else:
        q = qkv[:, :d].reshape(-1, b.h, 1, hd)                               # (N,h,1,hd)
        kn = qkv[:, d:2 * d][nbr].reshape(-1, nbr.shape[1], b.h, hd)          # (N,K,h,hd)
        vn = qkv[:, 2 * d:][nbr].reshape(-1, nbr.shape[1], b.h, hd)
        a = (q @ kn.permute(0, 2, 3, 1)).float() / math.sqrt(hd)              # (N,h,1,K)
        att = (a.softmax(-1).to(DT) @ vn.permute(0, 2, 1, 3)).reshape(-1, d)  # (N,h,1,hd) -> (N,d)
    x = x + b.ao(att)
    x = x + deform(b.deform, b.n2(x), maps, centre, radius)
    return x + b.mlp(b.n3(x))


class StepPart(nn.Module):
    def __init__(self, net, first, knn):
        super().__init__()
        self.net, self.first, self.knn = net, first, knn

    def forward(self, x, p4, p8, centre, radius, nbr=None):
        net = self.net
        maps = [p4.to(DT), p8.to(DT)]
        nb = nbr if self.knn else None
        x = x.to(DT)
        if self.first:
            x = net.inp(x)
            for b in net.blocks[:3]:
                x = block(b, x, maps, centre, radius, nb)
            return x.float()
        for b in net.blocks[3:]:
            x = block(b, x, maps, centre, radius, nb)
        out = net.head(net.norm(x)).float()
        return out[:, :-1], out[:, -1]


class Create(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.h = h

    def forward(self, I1, R, occ):
        h = self.h
        x = torch.cat([I1 * 2 - 1, R * 2 - 1, (I1 - R) * 2, occ * 2 - 1], 1).to(DT)
        f4 = h.s4(h.s2(x))
        f8 = h.s8(f4)
        f16 = h.ctx(h.s16(f8))
        f8 = h.up(torch.cat([f8, F.interpolate(f16, scale_factor=2.0, mode="nearest")], 1))
        f4b = F.gelu(h.up4(torch.cat([f4, F.interpolate(f8, scale_factor=2.0, mode="nearest")], 1)))
        ob = h.out_bias[None, :, None, None].float()
        err = ((I1 - R) ** 2).mean(1, keepdim=True)
        outs = [(h.h16(f16).float() + ob), (h.h8(f8).float() + ob), (h.h4(f4b).float() + ob)]
        cols = [area(I1, 256 // g) for g in (16, 32, 64)]
        pri = [torch.log(area(err, 256 // g) + 1e-5) for g in (16, 32, 64)]
        return (*outs, *cols, *pri)


# ---------------------------------------------------------------- load
fl = load_flowlite(os.path.join(W, "flowlite.pt"), "cpu")
ck = torch.load(NET, map_location="cpu")
cfg = dict(ck["cfg"])
if A.attn_k is not None:
    cfg["attn_k"] = A.attn_k
net = ShapeStep(**cfg).eval()
net.load_state_dict(ck["net"])
head = load_create(CRE, "cpu")
assert head.fine and head.occ and fl.cosine
knn = bool(cfg.get("attn_k"))
nfeat = N_FEAT + (N_GRAD if cfg.get("grad") else 0)
PRIOR_W = float(head.prior_w)
for m in (fl, net, head):
    m.to(DT)
import onnxruntime as ort
kw = dict(opset_version=17, do_constant_folding=True, dynamo=False)
meta = dict(n_feat=nfeat, attn_k=cfg.get("attn_k", 0), enc_once=cfg.get("enc_once", 0), grad=cfg.get("grad", 0), bounded=cfg.get("bounded", 0),
            prior_w=PRIOR_W, half=HALF, files={})
torch.manual_seed(0)
torch.set_grad_enabled(False)


def export(name, mod, args, inames, onames, dyn=None, ref=None):
    path = os.path.join(OUT, name + ".onnx")
    with torch.no_grad():
        torch.onnx.export(mod, args, path, input_names=inames, output_names=onames, dynamic_axes=dyn, **kw)
    meta["files"][name] = os.path.getsize(path)
    if ref is not None and not HALF:   # float32 graphs: check against torch on onnxruntime CPU
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        got = s.run(None, {n: a.numpy() for n, a in zip(inames, args)})
        with torch.no_grad():
            r = ref()
        r = r if isinstance(r, (tuple, list)) else [r]
        meta.setdefault("err", {})[name] = max(float(np.abs(g - x.numpy()).max()) for g, x in zip(got, r))
    print(name, meta["files"][name], meta.get("err", {}).get(name), flush=True)


I0 = torch.rand(1, 3, 512, 512)
I1 = (I0 + 0.05 * torch.randn_like(I0)).clamp(0, 1)
a256, b256 = area(I0, 2), area(I1, 2)
export("down", Down(), (I0,), ["I512"], ["I256"], ref=lambda: F.interpolate(I0, size=(256, 256), mode="area"))
export("flow_enc", FlowEnc(fl), (a256,), ["I256"], ["f4", "f8", "f16"], ref=lambda: fl.enc(a256))
fa, fb_ = fl.enc(a256.to(DT)), fl.enc(b256.to(DT))
fa, fb_ = [t.float() for t in fa], [t.float() for t in fb_]
from svgvideo.track import flows
export("flow_dec", FlowDec(fl), (*fa, *fb_), ["a4", "a8", "a16", "b4", "b8", "b16"], ["flow512"],
       ref=lambda: flows(fl, None, I0, I1))
with torch.no_grad():
    ff = flows(fl, None, I0, I1) if not HALF else torch.randn(1, 2, 512, 512)
    fbk = flows(fl, None, I1, I0) if not HALF else torch.randn(1, 2, 512, 512)


def ref_occ():
    o = MC.disocclusion(F.interpolate(ff, size=(256, 256), mode="area") / 2, F.interpolate(fbk, size=(256, 256), mode="area") / 2)
    return o, F.interpolate(ff, size=(256, 256), mode="area") / 20


export("occ", Occ(), (ff, fbk), ["ff512", "fb512"], ["occ", "fl20"], ref=ref_occ)
R0, Rw = torch.rand(1, 3, 256, 256), torch.rand(1, 3, 256, 256)
fl20 = torch.randn(1, 2, 256, 256) * 0.1
export("step_enc", StepEnc(net), (a256, b256, R0, Rw, fl20), ["I0", "I1", "R0", "Rw", "fl20"], ["p4", "p8"],
       ref=lambda: net.encode(torch.cat([a256, b256, R0, Rw, fl20], 1)[0]))
N = 700
feats = torch.randn(N, nfeat) * 0.5
cen = torch.rand(N, 2) * 2 - 1
rad = torch.rand(N) * 0.05 + 4 / 512
from svgvideo.net import knn as knn_fn
nbr = knn_fn(cen, rad, cfg["attn_k"]).int() if knn else None
with torch.no_grad():
    p4, p8 = [m.float() for m in net.encode(torch.cat([a256, b256, R0, Rw, fl20], 1)[0].to(DT))]
    xa = StepPart(net, True, knn)(feats, p4, p8, cen, rad, nbr)


def ref_blocks(x, rng, first):
    nb = nbr.long() if knn else None
    if first:
        x = net.inp(x)
    for b in net.blocks[rng]:
        x = b(x, [p4, p8], cen, rad, nb)
    if first:
        return x
    out = net.head(net.norm(x))
    return out[:, :-1], out[:, -1]


ins = ["x", "p4", "p8", "centre", "radius"] + (["nbr"] if knn else [])
dyn = {"x": {0: "N"}, "centre": {0: "N"}, "radius": {0: "N"}, **({"nbr": {0: "N", 1: "K"}} if knn else {})}
argsA = (feats, p4, p8, cen, rad) + ((nbr,) if knn else ())
export("step_a", StepPart(net, True, knn), argsA, ins, ["h"], {**dyn, "h": {0: "N"}}, ref=lambda: ref_blocks(feats, slice(0, 3), True))
argsB = (xa, p4, p8, cen, rad) + ((nbr,) if knn else ())
export("step_b", StepPart(net, False, knn), argsB, ins, ["delta", "keep"], {**dyn, "delta": {0: "N"}, "keep": {0: "N"}},
       ref=lambda: ref_blocks(xa, slice(3, 6), False))
R = torch.rand(1, 3, 256, 256)
occ = (torch.rand(1, 1, 256, 256) > 0.9).float()


def ref_create():
    x = torch.cat([b256 * 2 - 1, R * 2 - 1, (b256 - R) * 2, occ * 2 - 1], 1)
    h = head
    f4 = h.s4(h.s2(x)); f8 = h.s8(f4); f16 = h.ctx(h.s16(f8))
    f8 = h.up(torch.cat([f8, F.interpolate(f16, scale_factor=2, mode="nearest")], 1))
    f4b = F.gelu(h.up4(torch.cat([f4, F.interpolate(f8, scale_factor=2, mode="nearest")], 1)))
    ob = h.out_bias[None, :, None, None]
    err = ((b256 - R) ** 2).mean(1, keepdim=True)
    return (h.h16(f16) + ob, h.h8(f8) + ob, h.h4(f4b) + ob, *[F.adaptive_avg_pool2d(b256, g) for g in (16, 32, 64)],
            *[torch.log(F.adaptive_avg_pool2d(err, g) + 1e-5) for g in (16, 32, 64)])


export("create", Create(head), (b256, R, occ), ["I1", "R", "occ"],
       ["o16", "o8", "o4", "col16", "col8", "col4", "prior16", "prior8", "prior4"], ref=ref_create)
if knn and not HALF:   # a different N through the dynamic graph
    s = ort.InferenceSession(os.path.join(OUT, "step_a.onnx"), providers=["CPUExecutionProvider"])
    n2 = 50
    nb2 = knn_fn(cen[:n2], rad[:n2], cfg["attn_k"])
    got = s.run(None, dict(x=feats[:n2].numpy(), p4=p4.numpy(), p8=p8.numpy(), centre=cen[:n2].numpy(), radius=rad[:n2].numpy(), nbr=nb2.int().numpy()))[0]
    with torch.no_grad():
        x = net.inp(feats[:n2])
        for b in net.blocks[:3]:
            x = b(x, [p4, p8], cen[:n2], rad[:n2], nb2)
    meta.setdefault("err", {})["step_a_N50"] = float(np.abs(got - x.numpy()).max())
with open(os.path.join(OUT, "meta.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
print(json.dumps(meta))
