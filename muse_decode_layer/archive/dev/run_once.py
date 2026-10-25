"""Run kernel_fn a few times on one benchmark case (for ncu). usage: run_once.py <impl> <bench_index>"""
import json, os, sys
import torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
if os.environ.get("MUSE_RS"):
    _g = ref.generate_weights
    ref.generate_weights = lambda seed, device="cuda", router_seed=None: _g(seed, device=device, router_seed=int(os.environ["MUSE_RS"]))
cases = json.load(open(os.path.join(pdir, "cases.json")))
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
case = cases["benchmarks"][int(sys.argv[2])]
data = gen(ref, case, weights, seed=case.get("seed", 1))
for _ in range(3):
    impl(data)
torch.cuda.synchronize()
