# compare the layer outputs (hid, s2, ids) of two implementations on given case indices (benchmarks) or test indices (t:i)
import json, os, sys, torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cj = json.load(open(os.path.join(pdir, "cases.json")))
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
a = Impl(sys.argv[1], "a", weights)
b = Impl(sys.argv[2], "b", weights)
rel = lambda x, y: ((x.float() - y.float()).norm() / y.float().norm()).item()
for spec in sys.argv[3].split(","):
    case = cj["tests"][int(spec[2:])] if spec.startswith("t:") else cj["benchmarks"][int(spec)]
    data = gen(ref, case, weights, seed=case.get("seed", 1))
    oa = a(data); torch.cuda.synchronize(); oa = [x.clone() for x in oa]
    for rep in range(3):
        ob = b(data); torch.cuda.synchronize()
    print(spec, {k: case.get(k) for k in ("batch", "q_len", "layer")}, f"hid {rel(ob[0], oa[0]):.2e} s2 {rel(ob[1], oa[1]):.2e} ids equal {bool((ob[2] == oa[2]).all())}", flush=True)
