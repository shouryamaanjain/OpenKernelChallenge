# Cold-L2 CUDA-graph timing, as tools/abtime.py does it (and the judge): each impl's kernel_fn captured as a graph,
# replays interleaved (impl order rotated every rep), a 256 MB read before every replay (L2 is 50 MB), an empty
# graph's median replay time subtracted. Usage:
#   python bench.py --shapes all|1s,16f,... --layouts a,b --impls baseline,final,tierA,tierA_a8 --reps 100 --tag NAME
import argparse
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shapes", default="all")
ap.add_argument("--layouts", default="a,b")
ap.add_argument("--impls", default="baseline,final,tierA,tierA_a8")
ap.add_argument("--reps", type=int, default=100)
ap.add_argument("--tag", default="bench")
args = ap.parse_args()

names = args.impls.split(",")
impls, mods = gen.load_impls(names)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")


def graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


x = torch.zeros(1, device="cuda")
g_empty = graph(lambda: x.add_(1))
results = []
out_path = os.path.join(HERE, "raw", f"{args.tag}.json")
for layout in args.layouts.split(","):
    for batch, layer in gen.parse_shapes(args.shapes):
        c = gen.case(batch, layer)
        t0 = time.time()
        data = gen.generate(**c, layout=layout)
        tgen = time.time() - t0
        gs = {}
        for n in names:
            if n == "tierA_a8" and not (batch == 1 and layer == "sliding"):
                continue   # identical to tierA except batch-1 sliding
            gs[n] = graph(lambda n=n: impls[n](data))
        keys = list(gs)
        ts = {n: [] for n in keys}
        te = []
        for rep in range(args.reps):
            order = keys[rep % len(keys):] + keys[:rep % len(keys)] + ["_empty"]
            for n in order:
                g = g_empty if n == "_empty" else gs[n]
                flush.sum()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                g.replay()
                b.record()
                torch.cuda.synchronize()
                (te if n == "_empty" else ts[n]).append(a.elapsed_time(b) * 1e3)
        base = statistics.median(te)
        row = {"layout": layout, "batch": batch, "layer": layer, "case": c, "empty_us": base,
               "median_us": {n: statistics.median(ts[n]) - base for n in keys},
               "p10_us": {n: sorted(ts[n])[len(ts[n]) // 10] - base for n in keys},
               "p90_us": {n: sorted(ts[n])[9 * len(ts[n]) // 10] - base for n in keys},
               "raw_us": ts, "raw_empty_us": te}
        if "tierA.py" in mods:
            row["tierA_plan"] = {str(k): v for k, v in mods["tierA.py"].TIERA_LOG.items()}
            mods["tierA.py"].TIERA_LOG.clear()
        results.append(row)
        print(f"{layout} B{batch:<2d} {layer:7s} gen {tgen:5.1f}s empty {base:5.2f} | " +
              "  ".join(f"{n}: {row['median_us'][n]:7.2f} [{row['p10_us'][n]:6.2f},{row['p90_us'][n]:6.2f}]" for n in keys)
              + (f"  plan {row.get('tierA_plan')}" if "tierA_plan" in row else ""), flush=True)
        del gs, data
        torch.cuda.empty_cache()
        json.dump(results, open(out_path, "w"), indent=1)
print("wrote", out_path)
