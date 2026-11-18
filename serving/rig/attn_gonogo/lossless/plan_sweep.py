# (kernel, K, C) sweep for the lossless kernels on chosen full-layer batches (layout b, harness recipe), same timing
# method as bench_lossless.py; each candidate is checked against the default plan's output (rel L2 < 2e-2).
# Usage: python plan_sweep.py --batches 3,4,5 --tag plan_sweep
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
ap.add_argument("--batches", default="3,4,5")
ap.add_argument("--layer", default="full")
ap.add_argument("--reps", type=int, default=60)
ap.add_argument("--tag", default="plan_sweep")
args = ap.parse_args()
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
CANDS = [(k, K, C) for k in (0, 1) for (K, C) in ((16, 2), (8, 2), (8, 4), (7, 4), (4, 8), (5, 8), (3, 8), (16, 1), (10, 2), (12, 2))]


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


res = []
orig_plan = T.plan
for b in [int(v) for v in args.batches.split(",")]:
    sliding = args.layer == "sliding"
    data = gen.generate(**gen.case(b, args.layer), layout="b")
    ref = T.kernel_fn(data).clone()
    gs = {}
    cands = [(0, 1, c) for c in (16, 12, 8, 6, 4, 3)] if sliding else CANDS + [tuple(orig_plan(b, False))]
    for cand in dict.fromkeys(cands):
        if cand[1] * cand[2] * b > 264:
            continue
        T.plan = (lambda c: (lambda *a, **k: c))(cand)
        out = T.kernel_fn(data)
        torch.cuda.synchronize()
        rel = float((out.float() - ref.float()).norm() / ref.float().norm())
        if rel > 2e-2 or not torch.isfinite(out.float()).all():
            print(f"B{b} {cand} mismatch rel {rel:.3e}", flush=True)
            continue
        gs[cand] = graph(lambda: T.kernel_fn(data))
    T.plan = orig_plan
    keys = list(gs)
    ts = {k: [] for k in keys}
    for rep in range(args.reps):
        for k in keys[rep % len(keys):] + keys[:rep % len(keys)]:
            flush.sum()
            a0 = torch.cuda.Event(enable_timing=True)
            a1 = torch.cuda.Event(enable_timing=True)
            a0.record()
            gs[k].replay()
            a1.record()
            torch.cuda.synchronize()
            ts[k].append(a0.elapsed_time(a1) * 1e3)
    med = sorted(((statistics.median(v), k) for k, v in ts.items()))
    print(f"B{b} {args.layer} default {orig_plan(b, sliding)} | " + "  ".join(f"{['attn8', 'attn8w'][k[0]]} K{k[1]} C{k[2]}: {t:.1f}" for t, k in med[:8]), flush=True)
    res.append(dict(batch=b, layer=args.layer, default=list(orig_plan(b, sliding)), times={f"{k}": t for t, k in med}))
    json.dump(res, open(os.path.join(HERE, f"{args.tag}.json"), "w"), indent=1)
    del gs, data
    torch.cuda.empty_cache()
