# How much does cold CODE cost? Regimes (timing only graph G1 on data1):
#  A: flush -> SGLang graph (other data) -> flush -> G1   (code cold in L2 + SM i-caches evicted by big foreign code)
#  B: flush -> G2 (same kernel, other data) -> flush -> G1 (code cold in L2, warm in SM i-cache)
#  C: flush -> G2 -> G1                                     (code warm in L2 + i-cache; G1's data cold)
#  D: flush -> G1  (plain judge regime, previous replay of anything)
import sys, os, json, statistics
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_attention_decode")
import torch
from run import Impl, capture, gen, load_module
pdir = "/work/muse_attention_decode"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
sub = Impl(os.path.abspath(sys.argv[1]), "submission", None)
base = Impl(os.path.join(pdir, "baseline.py"), "baseline", None)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for ci in [int(x) for x in sys.argv[2].split(",")]:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight", "repeats")}
    d1 = gen(ref, case, None, seed=case.get("seed", 1)); d2 = gen(ref, case, None, seed=case.get("seed", 1) + 77)
    sub(d1); sub(d2); base(d2); torch.cuda.synchronize()
    g1, _ = capture(sub, d1); g2, _ = capture(sub, d2); gb, _ = capture(base, d2)
    res = {k: [] for k in "ABCD"}
    for rep in range(160):
        for k in ("ABCD" if rep % 2 == 0 else "DCBA"):
            flush.sum()
            if k == "A": gb.replay(); flush.sum()
            if k == "B": g2.replay(); flush.sum()
            if k == "C": g2.replay()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g1.replay(); b.record(); torch.cuda.synchronize()
            res[k].append(a.elapsed_time(b) * 1e3)
    m = {k: statistics.median(v) for k, v in res.items()}
    print(f"case {ci:2d} {cases[ci]['load']:>9s} {case['layer']:7s}: A(foreign code) {m['A']:7.2f} | B(L2-cold code) {m['B']:7.2f} | C(warm code) {m['C']:7.2f} | D(judge-like) {m['D']:7.2f}   A-C {m['A']-m['C']:+.2f}  B-C {m['B']-m['C']:+.2f}", flush=True)
    del g1, g2, gb, d1, d2; torch.cuda.empty_cache()
