"""Compare the fused kernel's pooler output / logits / routing / pn with v94's separate pooler wgemmc + moeprep."""
import json, os, sys, torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = 7566792160692502263
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
a = Impl("/work/muse_decode_layer/sub_v94.py", "a", weights)
b = Impl("/work/muse_decode_layer/sub_v100.py", "b", weights)
for ci in [int(x) for x in sys.argv[1].split(",")]:
    case = cases[ci]
    data = gen(ref, case, weights, seed=case.get("seed", 1))
    oa = [t.clone() for t in a(data)]; torch.cuda.synchronize()
    ob = [t.clone() for t in b(data)]; torch.cuda.synchronize()
    fr = ref.ref_front(data, weights)
    ids_a, ids_b = oa[2], ob[2]
    same_rows = (ids_a.sort(1).values == ids_b.sort(1).values).all(1)
    rel = lambda x, y: ((x.float() - y.float()).norm() / y.float().norm()).item()
    print(f"case {ci}: hid diff {rel(ob[0], oa[0]):.2e}  stream diff {rel(ob[1], oa[1]):.2e}  routing rows equal {int(same_rows.sum())}/{len(same_rows)}")
