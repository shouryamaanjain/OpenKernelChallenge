"""Per-CTA MoE trace (MOE_TRACE build): consumer done / end vs this CTA's unit counts (TRACEV 120-123)."""
import json, os, sys
import torch
sys.path.insert(0, "/work/harness")
from run import Impl, capture, flush_l2, gen, load_module, gpu_lock  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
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
t = mod.get_trace().cpu().view(132, 128)
t0 = t[:, 0].min().double()
r = lambda k: ((t[:, k].double() - t0) / 1000.0)
cd, en, fs = r(5), r(7), r(2)
items0, items1, nw0, nw1 = t[:, 120], t[:, 121], t[:, 122], t[:, 123]
order = torch.argsort(cd)
print(f"case {ci} {case['load']} {case['layer']}: consumer_done min {cd.min():.1f} med {cd.median():.1f} max {cd.max():.1f}")
print(" cta  first  c_done   end  items0 items1 nW0 nW1")
for i in list(order[:6]) + list(order[-14:]):
    i = int(i)
    print(f" {i:3d} {fs[i]:6.1f} {cd[i]:7.1f} {en[i]:6.1f}  {int(items0[i]):5d} {int(items1[i]):5d} {int(nw0[i]):3d} {int(nw1[i]):3d}")
w = nw0 + nw1 > 0
print(f"CTAs with W units: {int(w.sum())}, their c_done median {cd[w].median():.1f}; without: median {cd[~w].median():.1f}")
def items(i):
    v = [(k - 10, (t[i, k].double() - t0) / 1000.0) for k in range(10, 110) if t[i, k] > 0]
    return v
for i in [int(order[0]), int(order[-1]), 2]:
    v = items(i)
    print(f"cta {i}: " + " ".join(f"{k}:{x:.1f}" for k, x in v[:60]))
print("W CTAs: stage0 ready, stage23 ready, stages done (118), W13 item end, last A end, W2 item end, c_done")
for i in [int(x) for x in torch.nonzero(w).flatten()[:12]]:
    rr = lambda k: (t[i, k].double() - t0) / 1000.0
    ni0 = int(items0[i])
    print(f" cta {i:3d}: {rr(71):6.1f} epi {rr(106):6.1f} ack {rr(107):6.1f} post {rr(108):6.1f} {rr(118):6.1f}  W13 end {rr(10 + 2):6.1f}  last A {rr(10 + ni0 - 1):6.1f}  W2 end {rr(10 + ni0):6.1f}  done {cd[i]:6.1f}")
