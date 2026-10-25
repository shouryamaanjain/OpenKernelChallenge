"""Run one graph replay (cold L2, judge router) of an instrumented submission and print per-CTA moe6 stamps."""
import json, os, sys, statistics as stt
import torch
sys.path.insert(0, "/work/harness")
from run import Impl, capture, flush_l2, gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
_g = ref.generate_weights
ref.generate_weights = lambda seed, device="cuda", router_seed=None: _g(seed, device=device, router_seed=7566792160692502263)
cases = json.load(open(os.path.join(pdir, "cases.json")))
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
case = cases["benchmarks"][int(sys.argv[2])]
data = gen(ref, case, weights, seed=case.get("seed", 1))
g, _ = capture(impl, data)
for _ in range(3): g.replay()
torch.cuda.synchronize()
ext = impl.mod._load()
buf = torch.zeros(8 * 264, dtype=torch.int64)
rows = []
for rep in range(5):
    flush_l2(); g.replay(); torch.cuda.synchronize()
    ext.tl_read(buf)
    t = buf.view(264, 8)[:132].double()
    t0 = t[:, 0].min()
    rows.append(((t - t0) / 1000.0))
names = ["entry", "routed", "pdl_wait", "staged", "first_stage", "exit"]
r = rows[-1]
for k, n in enumerate(names):
    col = r[:, k]
    print(f"{n:12s} min {col.min():6.2f}  med {col.median():6.2f}  max {col.max():6.2f} us")
