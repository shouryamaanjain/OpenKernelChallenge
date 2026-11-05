"""Where does the A-path grid (mgrid) change time in the decode layer (sub_final62d.py)? CUPTI kernel timelines of graph
replays for grid 132 (shared state), 132 with private A-path scratch, 130 and 128 (private scratch), cold L2.
Prints per-kernel median durations / ends relative to the replay start, and the A path's output check.
usage: python scratch/layer_gridprof.py"""
import os, sys, json, importlib.util, fcntl, statistics, collections
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
from torch.profiler import profile, ProfilerActivity
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
spec = importlib.util.spec_from_file_location("lay", "/work/muse_decode_layer/sub_final62d.py")
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
ASCR = ("minter", "mzbuf", "mctrl", "mxp", "mip", "mprevr", "mss")
st0 = {k: st[k].clone() for k in ASCR}
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")


def mk(grid, private):
    if not private:
        return st
    s2 = dict(st); s2["mgrid"] = grid
    for k in ASCR:
        s2[k] = st0[k].clone()
    return s2


for want in (("verify 1", "sliding"), ("decode 16", "sliding")):
    c = [c for c in cases if (c["load"], c["layer"]) == want][0]
    cc = {kk: v for kk, v in c.items() if kk not in ("load", "weight", "repeats")}
    data = H.gen(ref, {**cc, "seed": c["seed"]}, w, c["seed"])
    res = {}
    for name, grid, private in (("g132", 132, False), ("g132p", 132, True), ("g130p", 130, True), ("g128p", 128, True)):
        stv = mk(grid, private)
        for _ in range(2):
            out = L.kernel_fn(data, stv)
        torch.cuda.synchronize()
        chk = H.check(ref, data, out, w)
        g, _ = H.capture(lambda d: L.kernel_fn(d, stv), data)
        per = collections.defaultdict(list)
        spans = []
        for r in range(10):
            flush.zero_(); torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                g.replay(); torch.cuda.synchronize()
            ks = sorted((e.time_range.start, e.time_range.end, e.name) for e in prof.events()
                        if e.device_type == torch.autograd.DeviceType.CUDA)
            ks = [k for k in ks if "fill" not in k[2].lower() and "zero" not in k[2].lower()]
            t0 = ks[0][0]
            spans.append(max(k[1] for k in ks) - t0)
            cnt = collections.Counter()
            for s0, e0, n in ks:
                cnt[n] += 1
                per[(n[:48], cnt[n])].append((s0 - t0, e0 - t0, e0 - s0))
        res[name] = (statistics.median(spans), per, str(chk)[:40])
    print("== %s %s: span " % want + " | ".join("%s %.1f us" % (n, res[n][0]) for n in res) + "  checks " +
          " ".join(res[n][2][:5] for n in res), flush=True)
    keys = list(res["g132"][1].keys())
    for k in keys:
        row = []
        for n in res:
            v = res[n][1].get(k)
            if v:
                row.append("%s dur %6.1f end %6.1f" % (n, statistics.median(x[2] for x in v), statistics.median(x[1] for x in v)))
        print("  %-52s %s" % ("%s#%d" % k, " | ".join(row)), flush=True)
