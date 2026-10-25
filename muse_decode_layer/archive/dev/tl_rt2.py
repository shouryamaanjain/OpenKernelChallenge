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
    return (round(min(xs), 1), round(statistics.median(xs), 1), round(max(xs), 1)) if xs else None
R, N = range(32), range(32, 132)
print("router CTAs: router-seg flushed", st(6, R), "publish", st(1, R), "routed", st(2, R), "escapes done", st(5, R), "consumers done", st(4, R), "side done", st(3, R))
print("other CTAs: publish", st(1, N), "escapes done", st(5, N), "consumers done", st(4, N), "side done", st(3, N))
