"""Paired timing of the decode layer with MPPF2 off vs on (scratch/layer_mppf2b.py): CUDA graphs captured per setting
on the same inputs, alternating replays, cold L2 (256 MB flush) before each. usage: python scratch/layer_mppf2_pair.py
[K] [seeds] [reps]"""
import os, sys, json, importlib.util, fcntl, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
K = int(sys.argv[1]) if len(sys.argv) > 1 else 2
nseed = int(sys.argv[2]) if len(sys.argv) > 2 else 3
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
spec = importlib.util.spec_from_file_location("lay", "/work/muse_moe_w4a16/scratch/layer_mppf2b.py")
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
assert not L._MPPF2_STAT
L._load()
for mp in (0, K):
    L._MPPF2 = mp
    for b in (8, 16):
        L._moe_mod(b)
L._MPPF2 = 0
print("built", flush=True)
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
sel = [("verify 1", "sliding"), ("verify 1", "full"), ("decode 16", "sliding"), ("decode 16", "full")]
summ = []
for c in cases:
    if (c["load"], c["layer"]) not in sel:
        continue
    rat, offs, ons = [], [], []
    for k in range(nseed):
        cc = {kk: v for kk, v in c.items() if kk not in ("load", "weight", "repeats")}
        data = H.gen(ref, {**cc, "seed": c["seed"] + 977 * k}, w, c["seed"])
        gs = {}
        for mp in (0, K):
            L._MPPF2 = mp
            for _ in range(2):
                L.kernel_fn(data, st)
            torch.cuda.synchronize()
            g, _ = H.capture(lambda d: L.kernel_fn(d, st), data)
            gs[mp] = g
        L._MPPF2 = 0
        t = {0: [], K: []}
        for r in range(reps):
            for mp in ((0, K) if r % 2 == 0 else (K, 0)):
                flush.zero_()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); gs[mp].replay(); e1.record(); torch.cuda.synchronize()
                t[mp].append(e0.elapsed_time(e1) * 1e3)
        m0, m1 = statistics.median(t[0]), statistics.median(t[K])
        rat.append(m0 - m1); offs.append(m0); ons.append(m1)
        print("%s %s seed %d: off %.2f | MPPF2=%d %.2f us | saved %.2f us" % (c["load"], c["layer"], k, m0, K, m1, m0 - m1), flush=True)
    summ.append("== %s %s: off %.2f on %.2f us, median saved %.2f us (%.2f%%)" % (
        c["load"], c["layer"], statistics.median(offs), statistics.median(ons), statistics.median(rat),
        100 * statistics.median(rat) / statistics.median(offs)))
    print(summ[-1], flush=True)
print("\n".join(summ), flush=True)
