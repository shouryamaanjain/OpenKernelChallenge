import os, sys, json, importlib.util, fcntl, math
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
for c in cases:
    if c["load"] not in ("verify 32", "verify 16", "decode 32"): continue
    for k in range(2):
        cc = {kk: v for kk, v in c.items() if kk not in ("load", "weight", "repeats")}
        data = H.gen(ref, {**cc, "seed": c["seed"] + 977 * k}, w, c["seed"])
        ids = L.kernel_fn(data, st)[2]; torch.cuda.synchronize()
        ls = int(data["local_start"].item())
        loc = (ids.long() - ls) % 256
        loc = loc[loc < 32]
        cnt = sorted(torch.bincount(loc, minlength=32).tolist(), reverse=True)
        cnt = [x for x in cnt if x]
        def nv8(ne):
            P = (ne + 71) // 72; return P, max(16, ((ne + P - 1) // P + 7) // 8 * 8)
        def nv16(ne):
            P = (ne + 63) // 64; return P, ((ne + P - 1) // P + 15) // 16 * 16
        print(c["load"], c["layer"], "seed", k, "counts", cnt, "| W step8", [nv8(x) for x in cnt if x >= 9], "| old", [nv16(x) for x in cnt if x >= 9], flush=True)
