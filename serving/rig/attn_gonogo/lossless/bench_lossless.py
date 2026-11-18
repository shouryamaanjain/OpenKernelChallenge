# Timing: baseline (stock chain) vs lossless Tier A (tierA_lossless.cu), plus the earlier Tier A build (final entry with
# LLX=0 + forced attn8/attn8w dispatch, f16 cluster partials, ones-column row sums: ../tierA.py) to attribute the cost of
# the lossless edits. Same method as ../bench.py: CUDA-graph replays, 256 MB read before each (cold L2), interleaved with
# rotating order, median, empty-graph replay subtracted. Inputs: harness recipe (ctx 80,000, +-7.5% for B > 1, soft /
# coherent), layout "b" (each request on consecutive cache rows). "lossless_w131k" = the same kernel with the page table
# padded to 131,072 columns (as in the server).
# Usage: python bench_lossless.py --batches 1,2,4,8,16,32 --impls baseline,lossless,lossless_w131k,tierA_old --tag NAME
import argparse
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import gen  # noqa: E402
import tierA_lossless as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--batches", default="1,2,4,8,16,32")
ap.add_argument("--layers", default="sliding,full")
ap.add_argument("--layout", default="b")
ap.add_argument("--impls", default="baseline,lossless,lossless_w131k,tierA_old")
ap.add_argument("--reps", type=int, default=100)
ap.add_argument("--tag", default="bench_lossless")
args = ap.parse_args()
names = args.impls.split(",")
old = {}
if any(n.startswith("tierA_old") for n in names) or "baseline" in names:
    want = (["baseline"] if "baseline" in names else []) + (["tierA", "tierA_a8"] if any(n.startswith("tierA_old") for n in names) else [])
    old, _ = gen.load_impls(want)
VAR = {}
for n in names:
    if n.startswith("v_"):   # timing-only attribution variants (variants/mkvar.py), swapped in at capture time
        sys.path.insert(0, os.path.join(HERE, "variants"))
        import build_var
        VAR[n] = build_var.get(n)


def var_fn(mod, data):
    keep = T._mod
    T._mod = mod
    try:
        return T.kernel_fn(data)
    finally:
        T._mod = keep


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
res = []
out_path = os.path.join(HERE, f"{args.tag}.json")
for b in [int(v) for v in args.batches.split(",")]:
    for layer in args.layers.split(","):
        data = gen.generate(**gen.case(b, layer), layout=args.layout)
        pt = data["page_table"]
        data_w = dict(data)
        data_w["page_table"] = torch.cat([pt, torch.zeros((b, 131072 - pt.shape[1]), dtype=pt.dtype, device=pt.device)], 1)
        fns = {}
        for n in names:
            if n == "baseline":
                fns[n] = lambda: old["baseline"](data)
            elif n == "lossless":
                fns[n] = lambda: T.kernel_fn(data)
            elif n == "lossless_w131k":
                fns[n] = lambda: T.kernel_fn(data_w)
            elif n in VAR:
                fns[n] = (lambda m: (lambda: var_fn(m, data)))(VAR[n])
            elif n == "tierA_old":
                fns[n] = lambda: old["tierA"](data)
                if b == 1 and layer == "sliding":
                    fns["tierA_old_a8"] = lambda: old["tierA_a8"](data)
        gs = {n: graph(f) for n, f in fns.items()}
        keys = list(gs)
        ts = {n: [] for n in keys}
        te = []
        for rep in range(args.reps):
            order = keys[rep % len(keys):] + keys[:rep % len(keys)] + ["_e"]
            for n in order:
                g = g_empty if n == "_e" else gs[n]
                flush.sum()
                a0 = torch.cuda.Event(enable_timing=True)
                a1 = torch.cuda.Event(enable_timing=True)
                a0.record()
                g.replay()
                a1.record()
                torch.cuda.synchronize()
                (te if n == "_e" else ts[n]).append(a0.elapsed_time(a1) * 1e3)
        base = statistics.median(te)
        med = {n: statistics.median(ts[n]) - base for n in keys}
        kern, K, C = T.plan(b, layer == "sliding")
        row = dict(batch=b, layer=layer, layout=args.layout, median_us=med, plan=(["attn8", "attn8w", "lean8s"][kern], K, C),
                   p10_us={n: sorted(ts[n])[len(ts[n]) // 10] - base for n in keys},
                   p90_us={n: sorted(ts[n])[9 * len(ts[n]) // 10] - base for n in keys})
        res.append(row)
        print(f"B{b:<2d} {layer:7s} plan {row['plan']} | " + "  ".join(f"{n}: {med[n]:7.2f}" for n in keys), flush=True)
        json.dump(res, open(out_path, "w"), indent=1)
        del gs, data, data_w
        torch.cuda.empty_cache()
print("wrote", out_path)
