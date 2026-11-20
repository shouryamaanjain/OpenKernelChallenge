"""Run one test case (index) of a submission once, eagerly; print the outcome."""
import json, os, sys, time
import torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
case = cases["tests"][int(sys.argv[2])]
print("case", case, flush=True)
data = gen(ref, case, weights, seed=case.get("seed", 1))
for rep in range(4):
    t = time.time()
    out = impl(data)
    torch.cuda.synchronize()
    print("rep", rep, "done in", time.time() - t, flush=True)
