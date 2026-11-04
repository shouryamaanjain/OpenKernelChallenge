# Local judge-style pairs (order [sub, base] on even reps, [base, sub] on odd): even/odd medians per side.
import sys, os, json, statistics as st
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_attention_decode")
import torch
from run import Impl, capture, gen, graph_fixed_cost, load_module, time_pair
pdir = "/work/muse_attention_decode"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
sub = Impl(os.path.abspath(sys.argv[1]), "submission", None)
base = Impl(os.path.join(pdir, "baseline.py"), "baseline", None)
fixed = graph_fixed_cost()
for ci in [int(x) for x in sys.argv[2].split(",")]:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight", "repeats")}
    data = gen(ref, case, None, seed=case.get("seed", 1))
    gs = []
    for impl in (sub, base):
        impl(data); torch.cuda.synchronize(); g, _ = capture(impl, data); gs.append(g)
    t = time_pair(gs, 120, fixed)
    s, b = t
    print(f"case {ci:2d}: sub even(first, after own) {st.median(s[0::2]):6.2f} odd(second, after base) {st.median(s[1::2]):6.2f} | "
          f"base even(second, after sub) {st.median(b[0::2]):6.2f} odd(first, after own) {st.median(b[1::2]):6.2f}", flush=True)
    del gs, data; torch.cuda.empty_cache()
