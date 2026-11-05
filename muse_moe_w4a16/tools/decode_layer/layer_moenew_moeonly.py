"""MoE-only bitwise check of the MOENEW port inside the decode layer: every A-path call (b = 8 / 16) runs the
production build (_MOEX 16) and the MOENEW build (_MOEX 144) back to back on the SAME inputs; the MoE output tensor
(moe_forward arg 11) is compared with torch.equal. usage: python scratch/layer_moenew_moeonly.py [seeds]"""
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
orig = L._moe_mod
stats = {"calls": 0, "equal": 0, "maxdiff": 0.0}


class Both:
    def __init__(self, b):
        self.b = b

    def moe_forward(self, *args):
        out = args[11]
        orig(self.b, None, 16).moe_forward(*args); torch.cuda.synchronize(); o1 = out.clone()
        orig(self.b, None, 144).moe_forward(*args); torch.cuda.synchronize(); o2 = out.clone()
        stats["calls"] += 1
        stats["equal"] += int(torch.equal(o1, o2))
        stats["maxdiff"] = max(stats["maxdiff"], (o1.float() - o2.float()).abs().max().item())


def wrapped(b=0, v=None, x=None):
    return Both(b) if b in (8, 16) else orig(b, v, x)


L._moe_mod = wrapped
sel = {("verify 1", "sliding"), ("verify 1", "full"), ("decode 16", "sliding"), ("decode 16", "full")}
for c in cases:
    if (c["load"], c["layer"]) not in sel:
        continue
    for k in range(nseed):
        cc = {kk: v for kk, v in c.items() if kk not in ("load", "weight", "repeats")}
        data = H.gen(ref, {**cc, "seed": c["seed"] + 977 * k}, w, c["seed"])
        out = L.kernel_fn(data, st); torch.cuda.synchronize()
        r = H.check(ref, data, out, w)
        print(c["load"], c["layer"], "seed", k, "| moe calls so far", stats["calls"], "equal", stats["equal"],
              "maxdiff %.3g" % stats["maxdiff"], "| check", str(r)[:70], flush=True)
print("DONE A-path calls %d, bitwise equal %d, max |diff| %.3g" % (stats["calls"], stats["equal"], stats["maxdiff"]), flush=True)
