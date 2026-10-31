"""Replay robust_sweep shapes by index (same seeds) in one process: args layer.py 'i,j,k,...'"""
import os, sys, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
shapes = []
for B in (2, 3, 5, 8, 11, 12, 13, 14, 17, 18, 20, 22, 24, 25, 28, 33, 36, 40):
    for Lq in (8, 1):
        for layer in ("full", "sliding"):
            shapes.append((B, Lq, layer, 4000))
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
for grp in sys.argv[2].split("|"):
    out_s = []
    for i in [int(x) for x in grp.split(",")]:
        B, Lq, layer, ctx = shapes[i]
        case = {"batch": B, "ctx": ctx, "layer": layer, "q_len": Lq, "page": 1, "spread": "agentic", "dist": "soft"}
        data = H.gen(ref, {**case, "seed": 4321 + i}, w, 4321 + i)
        out = L.kernel_fn(data, st); torch.cuda.synchronize()
        r = H.check(ref, data, out, w)
        out_s.append(f"{i}({B},{Lq},{layer[0]}):{'ok' if r[0] else 'BAD'}")
    print("GRP", " ".join(out_s), flush=True)
