"""Rebuild the svgpainter checkpoints from its browser export (enc.onnx, dec.onnx, head.bin, meta.json).

    python tools/painter_from_onnx.py --model_dir <svgpainter web/model> --out weights

Writes weights/painter.pt and weights/heads.pt. The export carries the `edge` offset head only, so
heads.pt is marked edge-only and the tracker paints the first frame with it (about 0.05 dB below the
`grad` head on photos). Named initializers map directly; bias-free Linear weights appear transposed
as onnx::MatMul_* and are identified by the bias Add after their MatMul, or by shape.
"""
import argparse, collections, json, os, re
from dataclasses import asdict
import numpy as np
import onnx
import torch
from onnx import numpy_helper as nh
from svg_painter.model import Config, Model
from svg_painter.offset import OffsetHeads

NOBIAS = {(32, 384): "enc.pos_proj.weight", (80, 384): "dec.f_in.weight", (289, 384): "dec.pix_in.weight",
          (384, 80): "dec.f_out.weight", (384, 384): "dec.gl_b.weight"}


def onnx_params(path):
    g = onnx.load(path).graph
    init = {i.name: nh.to_array(i) for i in g.initializer}
    users = collections.defaultdict(list)
    for n in g.node:
        for x in n.input:
            users[x].append(n)
    out = {}
    for name, a in init.items():
        if not name.startswith("onnx::"):
            out[name if name.startswith(("enc.", "dec.")) else "dec." + name] = torch.from_numpy(a.copy())
            continue
        mm = [n for n in users[name] if n.op_type == "MatMul"]
        assert len(mm) == 1, name
        bias = [x for n in users[mm[0].output[0]] if n.op_type == "Add" for x in n.input if x.endswith(".bias")]
        if bias:
            key = bias[0][:-5] + ".weight"
            key = key if key.startswith(("enc.", "dec.")) else "dec." + key
        else:
            key = NOBIAS[a.shape]
        assert key not in out, key
        out[key] = torch.from_numpy(a.T.copy())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", required=True)
    p.add_argument("--out", default="weights")
    a = p.parse_args()
    with open(os.path.join(a.model_dir, "meta.json")) as fh:
        mt = json.load(fh)
    got = {**onnx_params(os.path.join(a.model_dir, "enc.onnx")), **onnx_params(os.path.join(a.model_dir, "dec.onnx"))}
    if got["enc.stem.0.weight"].shape[1] == 12:   # the export feeds the stem one extra (constant) image
        got["enc.stem.0.weight"] = got["enc.stem.0.weight"][:, :9].contiguous()
    enc_layers = 1 + max(int(m.group(1)) for k in got for m in [re.match(r"enc\.blocks\.(\d+)\.", k)] if m)
    cfg = Config(img=mt["S"], d=mt["d"], heads=mt["heads"], enc_layers=enc_layers, dec_layers=mt["dec_layers"],
                 k_shapes=mt["K"], glimpse=int("glimpse" in mt))
    model = Model(cfg)
    sd = model.state_dict()
    extra = [k for k in got if k not in sd]
    missing = [k for k in sd if k not in got]
    assert not extra, extra
    assert all(k.startswith("aux.") for k in missing), missing   # training-only head, not exported
    for k, v in got.items():
        assert sd[k].shape == v.shape, (k, sd[k].shape, v.shape)
        sd[k] = v.to(sd[k].dtype)
    os.makedirs(a.out, exist_ok=True)
    torch.save({"model": sd, "cfg": asdict(cfg), "step": -1}, os.path.join(a.out, "painter.pt"))

    heads = OffsetHeads()
    raw = np.fromfile(os.path.join(a.model_dir, "head.bin"), dtype="<f4")
    o = 0
    for i in (0, 2, 4):
        for t in (heads.edge[i].weight, heads.edge[i].bias):
            t.data.copy_(torch.from_numpy(raw[o:o + t.numel()].reshape(t.shape)))
            o += t.numel()
    assert o == raw.size, (o, raw.size)
    torch.save({"heads": heads.state_dict(), "edge_only": True}, os.path.join(a.out, "heads.pt"))
    print(f"wrote {a.out}/painter.pt ({len(got)} tensors, {enc_layers} encoder layers) and {a.out}/heads.pt (edge head)")


if __name__ == "__main__":
    main()
