# Judge-style interleaved timing of two submission files on chosen cases (ours only): python twofile.py A.py B.py cases [reps]
import sys, os, json, statistics as st
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_attention_decode")
import torch
from run import Impl, capture, gen, graph_fixed_cost, load_module
pdir = "/work/muse_attention_decode"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
A = Impl(os.path.abspath(sys.argv[1]), "subA", None); B = Impl(os.path.abspath(sys.argv[2]), "subB", None)
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 200
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
fixed = graph_fixed_cost()
for ci in [int(x) for x in sys.argv[3].split(",")]:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight", "repeats")}
    ds = [gen(ref, case, None, seed=case.get("seed", 1) + 13 * s) for s in range(3)]
    gs = []
    for impl in (A, B):
        row = []
        for d in ds:
            impl(d); torch.cuda.synchronize(); g, _ = capture(impl, d); row.append(g)
        gs.append(row)
    t = [[], []]
    for rep in range(reps):
        si = rep % 3
        for k in ((0, 1) if rep % 2 == 0 else (1, 0)):
            flush.sum()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(); gs[k][si].replay(); e1.record(); torch.cuda.synchronize()
            t[k].append(e0.elapsed_time(e1) * 1e3 - fixed)
    print(f"case {ci:2d} {cases[ci]['load']:>9s} {case['layer']:7s}: A {st.median(t[0]):7.2f}  B {st.median(t[1]):7.2f}  B-A {st.median(t[1]) - st.median(t[0]):+.2f}", flush=True)
    del gs, ds; torch.cuda.empty_cache()
