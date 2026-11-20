"""correctness of a layer file on chosen scored shapes (eager + graph replay), judge-like routing, several seeds.
python check_shapes.py layer.py "verify 1:sliding,verify 16:sliding" [seeds]"""
import os, sys, json, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401  (patches generate_weights' router seed through H.load_module)
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
sel = [tuple(x.split(":")) for x in sys.argv[2].split(",")]
nseed = int(sys.argv[3]) if len(sys.argv) > 3 else 3
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
for c in cases:
    if (c["load"], c["layer"]) not in sel:
        continue
    for k in range(nseed):
        cc = {kk: v for kk, v in c.items() if kk not in ("load", "weight", "repeats")}
        data = H.gen(ref, {**cc, "seed": c["seed"] + 977 * k}, w, c["seed"])
        out = L.kernel_fn(data, st)
        torch.cuda.synchronize()
        r1 = H.check(ref, data, out, w)
        g, outg = H.capture(lambda d: L.kernel_fn(d, st), data)
        g.replay(); torch.cuda.synchronize()
        r2 = H.check(ref, data, outg, w)
        print(c["load"], c["layer"], "seed", k, "| eager:", str(r1)[:150], "| graph:", str(r2)[:150], flush=True)
