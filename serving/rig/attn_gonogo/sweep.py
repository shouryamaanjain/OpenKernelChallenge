# (K, C) plan sweep for the tierA build (attn8 / attn8w, LLX=0): same timing method as bench.py; every candidate is
# also checked with the harness check. Usage: python sweep.py --shapes 1s,2s,...,1f,2f --layouts b --tag sweep
import argparse
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen  # noqa: E402
import reference as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shapes", default="1s,2s,4s,8s,16s,32s,1f,2f")
ap.add_argument("--layouts", default="b")
ap.add_argument("--reps", type=int, default=60)
ap.add_argument("--tag", default="sweep")
args = ap.parse_args()
impls, mods = gen.load_impls(["tierA_a8"])
m = mods["tierA.py"]
fn = impls["tierA_a8"]
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")

SLIDE = [(1, 16), (1, 8), (1, 4), (1, 2), (2, 8), (2, 4), (2, 2), (4, 4), (4, 2), (8, 2), (1, 12), (1, 6), (1, 3)]
FULL = [(15, 8), (7, 16), (16, 4), (15, 4), (8, 8), (16, 2), (30, 4)]


def graph(f):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        f()
        f()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    torch.cuda.synchronize()
    return g


x = torch.zeros(1, device="cuda")
g_empty = graph(lambda: x.add_(1))
res = []
for layout in args.layouts.split(","):
    for batch, layer in gen.parse_shapes(args.shapes):
        data = gen.generate(**gen.case(batch, layer), layout=layout)
        cands = []
        for K, C in (SLIDE if layer == "sliding" else FULL):
            if layer == "full" and batch * K * C > 264:
                continue
            m.SPLIT = (K, C)
            try:
                out = fn(data)
                torch.cuda.synchronize()
                ok, msg = R.check_implementation(data, R.collect(data, out))
            except Exception as e:  # noqa: BLE001
                ok, msg = False, repr(e)[:120]
            if not ok:
                print(f"{layout} B{batch} {layer} K{K} C{C} FAIL {msg}", flush=True)
                res.append(dict(layout=layout, batch=batch, layer=layer, K=K, C=C, ok=False, msg=msg))
                continue
            cands.append(((K, C), graph(lambda: fn(data))))
        m.SPLIT = None
        ts = {kc: [] for kc, _ in cands}
        te = []
        for rep in range(args.reps):
            order = cands[rep % len(cands):] + cands[:rep % len(cands)] + [(None, g_empty)]
            for kc, g in order:
                flush.sum()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                g.replay()
                b.record()
                torch.cuda.synchronize()
                (te if kc is None else ts[kc]).append(a.elapsed_time(b) * 1e3)
        base = statistics.median(te)
        line = []
        for kc, t in sorted(ts.items(), key=lambda kv: statistics.median(kv[1])):
            med = statistics.median(t) - base
            res.append(dict(layout=layout, batch=batch, layer=layer, K=kc[0], C=kc[1], ok=True, median_us=med))
            line.append(f"K{kc[0]}C{kc[1]} {med:.2f}")
        print(f"{layout} B{batch:<2d} {layer:7s} | " + "  ".join(line), flush=True)
        del cands, data
        torch.cuda.empty_cache()
        json.dump(res, open(os.path.join(HERE, "raw", f"{args.tag}.json"), "w"), indent=1)
