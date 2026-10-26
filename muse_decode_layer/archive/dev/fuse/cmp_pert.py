# sensitivity of the moe output to bf16 LSB flips in pn (FZ=0 path)
import json, os, sys, torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
b = Impl("/work/muse_decode_layer/dev/fuse/sub_v100_dbg5.py", "b", weights)
rel = lambda x, y: ((x.float() - y.float()).norm() / y.float().norm()).item()
b.mod._FZ = 0
for ci in [int(x) for x in sys.argv[1].split(",")]:
    data = gen(ref, cases[ci], weights, seed=cases[ci].get("seed", 1))
    os.environ.pop("PERTURB", None)
    b(data); torch.cuda.synchronize(); da = {k: v.clone() for k, v in b.mod._DBG.items()}
    for pr in ("0.001", "0.01"):
        os.environ["PERTURB"] = pr
        b(data); torch.cuda.synchronize(); db = {k: v.clone() for k, v in b.mod._DBG.items()}
        print(f"case {ci} perturb {pr}: pn {rel(db['pn'], da['pn']):.2e} moe {rel(db['moe'], da['moe']):.2e}")
