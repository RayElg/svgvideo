"""Rewrite every Concat with more than 7 inputs as a tree of Concats of at most 7 (same axis, same
result): onnxruntime-web binds each input as a storage buffer and WebGPU's default is 8 per shader."""
import os, sys, onnx
from onnx import helper
import numpy as np, onnxruntime as ort

for path in sys.argv[1:]:
    m = onnx.load(path)
    g = m.graph
    out, k = [], 0
    for n in g.node:
        if n.op_type != "Concat" or len(n.input) <= 7:
            out.append(n); continue
        axis = [a.i for a in n.attribute if a.name == "axis"][0]
        xs = list(n.input)
        while len(xs) > 7:
            nxt = []
            for i in range(0, len(xs), 7):
                grp = xs[i:i + 7]
                if len(grp) == 1:
                    nxt.append(grp[0]); continue
                name = f"{n.output[0]}__split{k}"; k += 1
                out.append(helper.make_node("Concat", grp, [name], axis=axis, name=name))
                nxt.append(name)
            xs = nxt
        out.append(helper.make_node("Concat", xs, list(n.output), axis=axis, name=n.name))
    del g.node[:]
    g.node.extend(out)
    onnx.checker.check_model(m)
    onnx.save(m, path + ".tmp")
    # same outputs as before on random inputs
    def feeds(s):
        f = {}
        for i in s.get_inputs():
            shp = [d if isinstance(d, int) else 32 for d in i.shape]
            if "int32" in i.type:
                f[i.name] = np.zeros(shp, np.int32)
            else:
                f[i.name] = np.random.rand(*shp).astype(np.float32) * (0.1 if i.name == "radius" else 1)
        return f
    a = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(path + ".tmp", providers=["CPUExecutionProvider"])
    fd = feeds(a)
    err = max(float(np.abs(x - y).max()) for x, y in zip(a.run(None, fd), b.run(None, fd)))
    os.replace(path + ".tmp", path)
    mx = max((len(n.input) for n in m.graph.node if n.op_type == "Concat"), default=0)
    print(path.split("/")[-1], "split", k, "max inputs now", mx, "max diff", err)
