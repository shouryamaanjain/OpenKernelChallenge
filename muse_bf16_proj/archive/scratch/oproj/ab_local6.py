"""Local in-layer paired A/B of a layer file's module-global knob variants (judge-like flush + alternating order).
usage: python ab_local.py LAYER REPS 'load:layer,...'   (variants hard-coded below)"""
import os, sys, json, importlib.util, fcntl, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
reps = int(sys.argv[2])
sel = [tuple(x.split(":")) for x in sys.argv[3].split(",")]
VARS = [("A", {"_OFK": 0}), ("R8_8", {"_OFK": 12, "_OFK_PC": [2, 2, 4, 4], "_OFK_NWG": 2, "_OFK_RING": 12, "_OFK_R": [0, 0, 8, 8]}), ("R10_8", {"_OFK": 12, "_OFK_PC": [2, 2, 4, 4], "_OFK_NWG": 2, "_OFK_RING": 12, "_OFK_R": [0, 0, 10, 8]}),
        ("A2", {"_OFK": 0}), ("R12_10", {"_OFK": 12, "_OFK_PC": [2, 2, 4, 4], "_OFK_NWG": 2, "_OFK_RING": 12, "_OFK_R": [0, 0, 12, 10]}), ("R14_12", {"_OFK": 12, "_OFK_PC": [2, 2, 4, 4], "_OFK_NWG": 2, "_OFK_RING": 12, "_OFK_R": [0, 0, 14, 12]})]
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
fixed = H.graph_fixed_cost()
for c in cases:
    if (c["load"], c["layer"]) not in sel:
        continue
    cc = {k: v for k, v in c.items() if k not in ("load", "weight", "repeats")}
    data = H.gen(ref, cc, w, c["seed"])
    graphs = []
    for nm, kv in VARS:
        old = {k: getattr(L, k) for k in kv}
        for k, v in kv.items(): setattr(L, k, v)
        g, out = H.capture(lambda d: L.kernel_fn(d, st), data)
        g.replay(); torch.cuda.synchronize()
        ok, msg = H.check(ref, data, out, w)
        for k, v in old.items(): setattr(L, k, v)
        graphs.append(g)
        if not ok: print("CHECK FAIL", nm, msg[:200], flush=True)
    ts = H.time_pair(graphs, reps, fixed)
    med = [statistics.median(t) for t in ts]
    base = ts[0]
    rat = [statistics.median([b / x for b, x in zip(base, t)]) for t in ts]
    print(f"{c['load']:9s} {c['layer']:7s} " + "  ".join(f"{nm} {m:7.2f} ({r:.4f})" for (nm, _), m, r in zip(VARS, med, rat)), flush=True)
