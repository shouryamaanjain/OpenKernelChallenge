"""Bitwise A/B of the decode layer with the MOENEW A-path port: same inputs, _MOEX = 16 (production) vs 144 (MOENEW),
every output tensor compared with torch.equal; plus the reference check of the MOENEW output (eager and graph).
usage (okc container): python scratch/layer_moenew_bitwise.py [seeds]"""
import os, sys, json, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", "/work/muse_moe_w4a16/scratch/layer_moenew.py")
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
nseed = int(sys.argv[1]) if len(sys.argv) > 1 else 4
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
L._MOEX_PRE = [16 | 128]
st = L.prepare(w)
sel = {("verify 1", "sliding"), ("verify 1", "full"), ("decode 16", "sliding"), ("decode 16", "full")}
nbad = neq = n = 0
def flat(o):
    return [t.clone() for t in (o if isinstance(o, (tuple, list)) else (o,)) if isinstance(t, torch.Tensor)]
for c in cases:
    if (c["load"], c["layer"]) not in sel:
        continue
    for k in range(nseed):
        cc = {kk: v for kk, v in c.items() if kk not in ("load", "weight", "repeats")}
        data = H.gen(ref, {**cc, "seed": c["seed"] + 977 * k}, w, c["seed"])
        L._MOEX = 16
        o16 = flat(L.kernel_fn(data, st)); torch.cuda.synchronize()
        L._MOEX = int(os.environ.get("B_MOEX", "144"))
        out = L.kernel_fn(data, st); torch.cuda.synchronize()
        o144 = flat(out)
        eq = len(o16) == len(o144) and all(torch.equal(a, b) for a, b in zip(o16, o144))
        r1 = H.check(ref, data, out, w)
        g, outg = H.capture(lambda d: L.kernel_fn(d, st), data)
        g.replay(); torch.cuda.synchronize()
        r2 = H.check(ref, data, outg, w)
        eqg = all(torch.equal(a, b) for a, b in zip(o16, flat(outg)))
        n += 1; neq += (not eq) or (not eqg)
        ok1 = str(r1).startswith("(True") or "PASS" in str(r1) or (isinstance(r1, tuple) and r1[0])
        print(c["load"], c["layer"], "seed", k, "| bitwise eager", eq, "graph", eqg, "| check:", str(r1)[:90], "| graph:", str(r2)[:60], flush=True)
print("DONE cases %d, not bitwise-identical %d" % (n, neq), flush=True)
