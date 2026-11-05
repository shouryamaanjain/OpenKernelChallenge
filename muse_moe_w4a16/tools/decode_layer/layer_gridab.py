"""Event-timed A/B of the A-path grid only (base 132 shared state, 132 private, 128 private), interleaved, cold L2,
plus the same graphs timed as 8 back-to-back replays per event pair (no flush) to see where an event-only gain lives."""
import os, sys, json, importlib.util, fcntl, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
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
for want in (("verify 1", "sliding"), ("decode 16", "sliding")):
    c = [c for c in cases if (c["load"], c["layer"]) == want][0]
    cc = {kk: v for kk, v in c.items() if kk not in ("load", "weight", "repeats")}
    data = H.gen(ref, {**cc, "seed": c["seed"]}, w, c["seed"])
    gs = {}
    for name, grid, priv in (("g132", 132, False), ("g132p", 132, True), ("g128p", 128, True)):
        stv = st
        if priv:
            stv = dict(st); stv["mgrid"] = grid
            for k in ASCR:
                stv[k] = st0[k].clone()
        for _ in range(2):
            L.kernel_fn(data, stv)
        torch.cuda.synchronize()
        g, _ = H.capture(lambda d, s=stv: L.kernel_fn(d, s), data)
        gs[name] = g
    t = {n: [] for n in gs}; tb = {n: [] for n in gs}
    for r in range(40):
        for n in (list(gs) if r % 2 == 0 else list(gs)[::-1]):
            flush.zero_()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); gs[n].replay(); e1.record(); torch.cuda.synchronize()
            t[n].append(e0.elapsed_time(e1) * 1e3)
            flush.zero_()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(8):
                gs[n].replay()
            e1.record(); torch.cuda.synchronize()
            tb[n].append(e0.elapsed_time(e1) * 1e3 / 8)
    print("%s %s: single-replay events " % want + " | ".join("%s %.2f" % (n, statistics.median(t[n])) for n in t)
          + "   || 8 back-to-back per replay " + " | ".join("%s %.2f" % (n, statistics.median(tb[n])) for n in tb), flush=True)
