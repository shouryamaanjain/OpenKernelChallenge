import json, os, sys, torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
a = Impl("/work/muse_decode_layer/dev/fuse/sub_v94_dbg.py", "a", weights)
b = Impl(os.environ.get("BIMPL", "/work/muse_decode_layer/dev/fuse/sub_v100_dbg.py"), "b", weights)
rel = lambda x, y: ((x.float() - y.float()).norm() / y.float().norm()).item()
for ci in [int(x) for x in sys.argv[1].split(",")]:
    data = gen(ref, cases[ci], weights, seed=cases[ci].get("seed", 1))
    a(data); torch.cuda.synchronize(); da = {k: v.clone() for k, v in a.mod._DBG.items()}
    b(data); torch.cuda.synchronize(); db = {k: v.clone() for k, v in b.mod._DBG.items()}
    T = da["p"].shape[0]
    print(f"case {ci} T={T}: p {rel(db['p'], da['p']):.2e}  logits {rel(db['logits'], da['logits']):.2e}  pn {rel(db['pn'], da['pn']):.2e}  moe {rel(db['moe'], da['moe']):.2e}")
    print("   ids a", da["ids"][0].tolist(), "\n   ids b", db["ids"][0].tolist())
    print("   wts a", [round(x, 5) for x in da["wts"][0].tolist()], "\n   wts b", [round(x, 5) for x in db["wts"][0].tolist()])
    for t in range(min(T, 3)):
        print(f"   token {t}: p row {rel(db['p'][t], da['p'][t]):.2e}  pn row {rel(db['pn'][t], da['pn'][t]):.2e}  |p| a {da['p'][t].norm():.3f} b {db['p'][t].norm():.3f}")
