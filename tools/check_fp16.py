"""Compare the float16 graphs with the float32 graphs on identical random inputs (onnxruntime CPU).
usage: python tools/check_fp16.py web/model32 web/model16"""
import json
import sys
import numpy as np
import onnxruntime as ort

A, B = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)


def sess(d, n):
    return ort.InferenceSession(f"{d}/{n}.onnx", providers=["CPUExecutionProvider"])


def run(n, feed):
    a, b = sess(A, n).run(None, feed), sess(B, n).run(None, feed)
    errs = [(float(np.abs(x - y).max()), float(np.abs(x - y).mean()), float(np.abs(x).max())) for x, y in zip(a, b)]
    print(n, " ".join(f"max {e[0]:.3g} mean {e[1]:.3g} (|ref| {e[2]:.3g})" for e in errs[:3]))
    return a


img = lambda c, s=256: rng.random((1, c, s, s), dtype=np.float32)
I0 = img(3)
I1 = np.clip(I0 + 0.05 * rng.standard_normal(I0.shape).astype(np.float32), 0, 1)
fa = run("flow_enc", {"I256": I0})
fb = sess(A, "flow_enc").run(None, {"I256": I1})
ff = run("flow_dec", dict(zip(["a4", "a8", "a16", "b4", "b8", "b16"], fa + fb)))[0]
occ, fl20 = run("occ", {"ff512": ff, "fb512": -ff})
p4, p8 = run("step_enc", {"I0": I0, "I1": I1, "R0": img(3), "Rw": img(3), "fl20": fl20})

with open(f"{A}/meta.json") as fh:
    meta = json.load(fh)
N = 2000
cen = rng.random((N, 2), dtype=np.float32) * 2 - 1
rad = (rng.random(N, dtype=np.float32) * 0.05 + 0.008).astype(np.float32)
x = (rng.standard_normal((N, meta["n_feat"])) * 0.5).astype(np.float32)
feed = {"x": x, "p4": p4, "p8": p8, "centre": cen, "radius": rad}
if meta["attn_k"]:
    d = np.linalg.norm(cen[:, None] - cen[None], axis=-1) - rad[:, None] - rad[None]
    np.fill_diagonal(d, -1e9)
    feed["nbr"] = np.argsort(d, 1)[:, :meta["attn_k"]].astype(np.int32)
h = run("step_a", feed)[0]
run("step_b", {**feed, "x": h})
run("create", {"I1": I1, "R": img(3), "occ": occ})
