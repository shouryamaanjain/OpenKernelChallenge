"""A/B timing of several submissions on the scored shapes (judge-like routing seed), harness method:
graph replays, cold L2, alternating order, paired ratios.  usage: python ab.py a.py b.py [...] [--idx 0,1,..] [--reps N]"""
import argparse, json, os, sys, math, statistics as st
import torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module, capture, time_pair, graph_fixed_cost, gpu_lock  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("impls", nargs="+"); ap.add_argument("--idx", default=None); ap.add_argument("--reps", type=int, default=30)
args = ap.parse_args()
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
impls = [Impl(os.path.abspath(p), f"impl{i}", weights) for i, p in enumerate(args.impls)]
idxs = [int(i) for i in args.idx.split(",")] if args.idx else list(range(len(cases)))
res = {}
with gpu_lock():
    fixed = graph_fixed_cost()
    for ci in idxs:
        case = cases[ci]
        data = gen(ref, case, weights, seed=case.get("seed", 1))
        graphs = [capture(im, data)[0] for im in impls]
        ts = time_pair(graphs, args.reps, fixed)
        meds = [st.median(t) for t in ts]
        ratios = [st.median(t0 / t1 for t0, t1 in zip(ts[0], t)) for t in ts]
        res[ci] = meds
        print(f"{ci:2d} {case.get('load', '')[:10]:10s} {case.get('layer', '')[:7]:7s} " +
              "  ".join(f"{m:7.1f}" for m in meds) + "   ratio(a/x) " + " ".join(f"{r:.3f}" for r in ratios[1:]), flush=True)
        del graphs, data
        torch.cuda.empty_cache()
if len(idxs) == len(cases):
    loads = {}
    for ci, case in enumerate(cases):
        loads.setdefault(case["load"], []).append((ci, case["weight"]))
    for k in range(1, len(impls)):
        lg = 0
        for ld, items in loads.items():
            a = sum(w * res[ci][0] for ci, w in items); b = sum(w * res[ci][k] for ci, w in items)
            lg += math.log(a / b)
        print(f"impl{k} vs impl0: geomean load speedup {math.exp(lg / len(loads)):.4f}")
