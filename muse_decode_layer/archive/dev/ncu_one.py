"""Run a layer file's kernel_fn eagerly on one judge-like case (for ncu --kernel-name filtering).
usage: python dev/ncu_one.py layer.py CASE_IDX [iters]"""
import sys, os, json
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
import torch
from run import Impl, gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
impl = Impl(os.path.abspath(sys.argv[1]), "x", weights)
case = cases[int(sys.argv[2])]
data = gen(ref, case, weights, seed=case.get("seed", 1))
n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
for _ in range(n):
    impl.mod.kernel_fn(data, impl.state)
torch.cuda.synchronize()
print("done", case.get("load"), case.get("layer"))
