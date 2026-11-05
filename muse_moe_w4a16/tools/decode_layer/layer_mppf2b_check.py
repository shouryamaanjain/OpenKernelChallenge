"""MPPF2 MoE-only bitwise check inside the decode layer (scratch/layer_mppf2b.py, MUSE_MPPF2=K, MUSE_MPPF2_STAT=1).
Every A-path call (b 8 / 16) runs the MPPF2 build IN the layer flow (right after moeprep published its flag, so the
pre-wait prefetch path is exercised), then the baseline build (MPPF2 off) on the SAME inputs; the MoE output tensor
(moe_forward arg 11) is compared with torch.equal. Also prints the MPPF2 counters: flag seen at first poll / later /
timeouts, and whether the prefetched first unit equals the unit build_order's early TMA loads.
usage: MUSE_MPPF2=2 MUSE_MPPF2_STAT=1 python scratch/layer_mppf2_check.py [seeds]"""
import os, sys, json, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
assert int(os.environ.get("MUSE_MPPF2", "0")) > 0
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
spec = importlib.util.spec_from_file_location("lay", "/work/muse_moe_w4a16/scratch/layer_mppf2b.py")
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
K = L._MPPF2
nseed = int(sys.argv[1]) if len(sys.argv) > 1 else 4
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
orig = L._moe_mod
# compile everything before taking the GPU lock
L._load()
for b in (8, 16):
    orig(b)
    L._MPPF2 = 0; orig(b); L._MPPF2 = K
print("built", flush=True)
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
stats = {"calls": 0, "equal": 0, "maxdiff": 0.0}


class Both:
    def __init__(self, b):
        self.b = b

    def moe_forward(self, *args):
        out = args[11]
        orig(self.b).moe_forward(*args); torch.cuda.synchronize(); o1 = out.clone()
        L._MPPF2 = 0
        try:
            orig(self.b).moe_forward(*args); torch.cuda.synchronize(); o2 = out.clone()
        finally:
            L._MPPF2 = K
        stats["calls"] += 1
        stats["equal"] += int(torch.equal(o1, o2))
        stats["maxdiff"] = max(stats["maxdiff"], (o1.float() - o2.float()).abs().max().item())


def wrapped(b=0, v=None, x=None):
    return Both(b) if (b in (8, 16) and v is None and x is None) else orig(b, v, x)


L._moe_mod = wrapped
sel = {("verify 1", "sliding"), ("verify 1", "full"), ("decode 16", "sliding"), ("decode 16", "full")}
for c in cases:
    if (c["load"], c["layer"]) not in sel:
        continue
    for k in range(nseed):
        cc = {kk: v for kk, v in c.items() if kk not in ("load", "weight", "repeats")}
        data = H.gen(ref, {**cc, "seed": c["seed"] + 977 * k}, w, c["seed"])
        st["mctrl"][1003:1008].zero_()
        out = L.kernel_fn(data, st); torch.cuda.synchronize()
        r = H.check(ref, data, out, w)
        cnt = st["mctrl"][1003:1008].tolist()
        print(c["load"], c["layer"], "T", data["x"].shape[0] if "x" in data else "?", "seed", k,
              "| A calls", stats["calls"], "equal", stats["equal"], "maxdiff %.3g" % stats["maxdiff"],
              "| flag first-poll %d later %d timeout %d | plan match %d miss %d" % tuple(cnt), "| check", str(r)[:60], flush=True)
print("DONE A-path calls %d, bitwise equal %d, max |diff| %.3g" % (stats["calls"], stats["equal"], stats["maxdiff"]), flush=True)
