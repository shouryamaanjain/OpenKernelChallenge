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
nbad = 0; n = 0
for B, Lq, layer in ((40, 1, "full"), (32, 1, "full"), (40, 1, "sliding"), (16, 8, "full")):
    for seed in range(777, 777 + 12):
        case = {"batch": B, "ctx": 4000, "layer": layer, "q_len": Lq, "page": 1, "spread": "agentic", "dist": "soft"}
        data = H.gen(ref, {**case, "seed": seed}, w, seed)
        out = L.kernel_fn(data, st); torch.cuda.synchronize()
        r = H.check(ref, data, out, w); n += 1
        if not r[0]:
            nbad += 1
            print(B, Lq, layer, seed, r[1][:240], flush=True)
print("ROUTE DONE bad", nbad, "of", n, flush=True)
