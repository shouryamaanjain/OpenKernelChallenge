import json, os, sys, statistics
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
case = cases["benchmarks"][int(sys.argv[2])]
data = gen(ref, case, weights, seed=case.get("seed", 1))
g, _ = capture(impl, data)
for _ in range(3): g.replay()
torch.cuda.synchronize()
ext = impl.mod._load()
buf = torch.zeros(132 * 8, dtype=torch.int64)
flush_l2(); g.replay(); torch.cuda.synchronize()
ext.rtr_read(buf)
v = buf.view(132, 8).double()
t0 = v[:, 0].min()
def st(col, rows=range(132)):
    xs = [((v[r, col] - t0) / 1000).item() for r in rows if v[r, col] > 0]
    return (round(min(xs), 2), round(statistics.median(xs), 2), round(max(xs), 2)) if xs else None
print("entry", st(0), "publish(router CTAs)", st(1, range(32)), "publish(others)", st(1, range(32, 132)))
print("routed", st(2, range(32)), "side done", st(3), "consumers done (router CTAs)", st(4, range(32)), "(others)", st(4, range(32, 132)))
print("side done router CTAs", st(3, range(32)), "others", st(3, range(32, 132)))
