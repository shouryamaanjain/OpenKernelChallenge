"""Shape sequences in one process: does shape X leave state that breaks shape Y? args: layer.py 'B,L,layer;B,L,layer;...' (ctx 4000)"""
import os, sys, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
for seq in sys.argv[2].split("|"):
    res = []
    for k, sp in enumerate(seq.split(";")):
        B, Lq, layer = sp.split(",")
        case = {"batch": int(B), "ctx": 4000, "layer": layer, "q_len": int(Lq), "page": 1, "spread": "agentic", "dist": "soft"}
        data = H.gen(ref, {**case, "seed": 777 + k}, w, 777 + k)
        out = L.kernel_fn(data, st); torch.cuda.synchronize()
        r = H.check(ref, data, out, w)
        res.append(f"{sp}:{'ok' if r[0] else 'BAD ' + str(r[1])[:60]}")
    print("SEQ", " -> ".join(res), flush=True)
