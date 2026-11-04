# Our time only (judge-style graph replay after L2 flush) for one case at several batch sizes: python bsweep.py SUB CASE b1,b2,...
import sys, os, json, statistics as st
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_attention_decode")
import torch
from run import Impl, capture, gen, graph_fixed_cost, load_module
pdir = "/work/muse_attention_decode"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
sub = Impl(os.path.abspath(sys.argv[1]), "submission", None)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
fixed = graph_fixed_cost()
ci = int(sys.argv[2])
gs = {}
for bsz in [int(x) for x in sys.argv[3].split(",")]:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight", "repeats")}
    case["batch"] = bsz
    data = gen(ref, case, None, seed=case.get("seed", 1))
    sub(data); torch.cuda.synchronize()
    g, _ = capture(sub, data); gs[bsz] = (g, data)
res = {b: [] for b in gs}
for rep in range(200):
    for b in (list(gs) if rep % 2 == 0 else list(gs)[::-1]):
        flush.sum()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); gs[b][0].replay(); e1.record()
        res[b].append((e0, e1))
    if rep % 20 == 19: torch.cuda.synchronize()
torch.cuda.synchronize()
for b in gs:
    print(f"case {ci} batch {b:3d}: {st.median(e0.elapsed_time(e1) * 1e3 - fixed for e0, e1 in res[b]):7.2f} us", flush=True)
