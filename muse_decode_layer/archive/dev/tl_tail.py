"""Per-CTA consumer_done and last item times for a large-T case (MOE_TRACE build): who finishes late and why."""
import json, os, sys
import torch
sys.path.insert(0, "/work/harness")
from run import Impl, capture, flush_l2, gen, load_module, gpu_lock  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
_g = ref.generate_weights
ref.generate_weights = lambda seed, device="cuda", router_seed=None: _g(seed, device=device, router_seed=7566792160692502263)
cases = json.load(open(os.path.join(pdir, "cases.json")))
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
lock = gpu_lock(); lock.__enter__()
ci = int(sys.argv[2])
case = cases["benchmarks"][ci]
data = gen(ref, case, weights, seed=case.get("seed", 1))
g, _ = capture(impl, data)
for _ in range(3): g.replay()
torch.cuda.synchronize()
mod = impl.mod._moe_mod()
flush_l2(); g.replay(); torch.cuda.synchronize()
t = mod.get_trace().cpu().view(132, 128).double()
t0 = t[:, 0].min()
r = (t - t0) / 1000.0
cd = r[:, 5]
order = torch.argsort(cd, descending=True)
print("case", ci, case["load"], "consumer_done median", float(cd.median()), "max", float(cd.max()))
for cta in order[:6].tolist() + order[-3:].tolist():
    its = sorted([(r[cta, 10 + k].item()) for k in range(88) if t[cta, 10 + k] > 0])
    gaps = [round(b - a, 1) for a, b in zip(its, its[1:])]
    print(f" cta {cta:3d} done {cd[cta]:6.1f} first_w2 {r[cta, 3]:6.1f} items {len(its)} last gaps {gaps[-12:]}")
