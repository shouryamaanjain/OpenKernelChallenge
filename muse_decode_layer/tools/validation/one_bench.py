"""Run one benchmark case (index) of a submission eagerly and check it against the reference (judge routing seed)."""
import json, os, sys, time
import torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module, check  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
for idx in sys.argv[2].split(","):
    case = cases["benchmarks"][int(idx)]
    print("case", case, flush=True)
    ls = ref.case_fields(case, weights)["local_start"] if hasattr(ref, "case_fields") else None
    data = gen(ref, case, weights, seed=case.get("seed", 1))
    for rep in range(2):
        t = time.time()
        out = impl(data)
        torch.cuda.synchronize()
        print("rep", rep, "done in", time.time() - t, flush=True)
    print(check(ref, data, out, weights))
