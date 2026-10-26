# one case through an implementation (for ncu): warm-up calls, then one more call to capture
import json, os, sys, torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
ci = int(sys.argv[2])
data = gen(ref, cases[ci], weights, seed=cases[ci].get("seed", 1))
for _ in range(int(os.environ.get("NWARM", "3"))):
    impl(data)
torch.cuda.synchronize()
impl(data)
torch.cuda.synchronize()
print("done")
