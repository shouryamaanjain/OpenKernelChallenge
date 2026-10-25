"""Per-CTA moeprep stamps (entry, after PDL wait, after reduce/loads, end) of one cold replay."""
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
case = cases["benchmarks"][int(sys.argv[2])]
data = gen(ref, case, weights, seed=case.get("seed", 1))
T = case["batch"] * case.get("q_len", 1)
lock = gpu_lock(); lock.__enter__()
g, _ = capture(impl, data)
for _ in range(3): g.replay()
torch.cuda.synchronize()
ext = impl.mod._load()
buf = torch.zeros(8 * 264, dtype=torch.int64)
for rep in range(3):
    flush_l2(); g.replay(); torch.cuda.synchronize()
    ext.tl_read(buf)
t = buf.view(264, 8)[: T + (T + 15) // 16, :4].double()
t0 = t[:, 0].min()
r = (t - t0) / 1000.0
for i in range(r.shape[0]):
    if i < 3 or i >= T - 1: print(i, " ".join(f"{v:7.2f}" for v in r[i].tolist()))
