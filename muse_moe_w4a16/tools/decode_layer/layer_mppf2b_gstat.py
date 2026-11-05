"""MPPF2 graph-mode diagnostics: capture the layer with the MPPF2=K STAT build, replay with cold L2, and read the
counters (flag seen at first poll / later / timeout; prefetched first unit == build_order's early unit).
usage: MUSE_MPPF2=2 MUSE_MPPF2_STAT=1 python scratch/layer_mppf2_gstat.py [reps]"""
import os, sys, json, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
spec = importlib.util.spec_from_file_location("lay", "/work/muse_moe_w4a16/scratch/layer_mppf2b.py")
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
assert L._MPPF2 and L._MPPF2_STAT
L._load()
for b in (8, 16):
    L._moe_mod(b)
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
sel = [("verify 1", "sliding"), ("verify 1", "full"), ("decode 16", "sliding"), ("decode 16", "full")]
for c in cases:
    if (c["load"], c["layer"]) not in sel:
        continue
    cc = {kk: v for kk, v in c.items() if kk not in ("load", "weight", "repeats")}
    data = H.gen(ref, {**cc, "seed": c["seed"]}, w, c["seed"])
    for _ in range(2):
        L.kernel_fn(data, st)
    torch.cuda.synchronize()
    g, _ = H.capture(lambda d: L.kernel_fn(d, st), data)
    torch.cuda.synchronize()
    st["mctrl"][1003:1008].zero_()
    for r in range(reps):
        flush.zero_()
        g.replay()
    torch.cuda.synchronize()
    cnt = st["mctrl"][1003:1008].tolist()
    print("%s %s graph x%d: flag first-poll %d later %d timeout %d | plan match %d miss %d (per replay: %.1f / %.1f / %.1f)" % (
        c["load"], c["layer"], reps, *cnt, cnt[0] / reps, cnt[1] / reps, cnt[2] / reps), flush=True)
