# v100 FZ=0 vs FZ=N in one module, same inputs: where does the moe output differ?
import json, os, sys, torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
b = Impl(os.environ.get("BIMPL", "/work/muse_decode_layer/dev/fuse/sub_v100_dbg.py"), "b", weights)
fz = int(os.environ.get("FZB", "2"))
rel = lambda x, y: ((x.float() - y.float()).norm() / y.float().norm()).item()
for ci in [int(x) for x in sys.argv[1].split(",")]:
    data = gen(ref, cases[ci], weights, seed=cases[ci].get("seed", 1))
    b.mod._FZ = 0
    b(data); torch.cuda.synchronize(); da = {k: v.clone() for k, v in b.mod._DBG.items()}
    b(data); torch.cuda.synchronize(); da2 = {k: v.clone() for k, v in b.mod._DBG.items()}
    b.mod._FZ = fz
    b(data); torch.cuda.synchronize(); db = {k: v.clone() for k, v in b.mod._DBG.items()}
    b(data); torch.cuda.synchronize(); db2 = {k: v.clone() for k, v in b.mod._DBG.items()}
    T = da["pn"].shape[0]
    print(f"case {ci} T={T}: fz0 vs fz0 moe {rel(da2['moe'], da['moe']):.2e}; fz{fz} vs fz{fz} moe {rel(db2['moe'], db['moe']):.2e}")
    print(f"   fz{fz} vs fz0: pn {rel(db['pn'], da['pn']):.2e} moe {rel(db['moe'], da['moe']):.2e}  ids equal {bool((db['ids'] == da['ids']).all())}  wts {rel(db['wts'], da['wts']):.2e}")
    d = (db["moe"].float() - da["moe"].float())
    for t in range(min(T, 4)):
        e = d[t].view(8, 512).norm(dim=1) / da["moe"][t].float().view(8, 512).norm(dim=1)
        print(f"   token {t}: rel {rel(db['moe'][t], da['moe'][t]):.2e}; per 512-slice", " ".join(f"{x:.1e}" for x in e.tolist()))
        r = (db["moe"][t].float() / da["moe"][t].float()).clamp(-5, 5)
        print(f"      ratio median {r.median().item():.4f}  mean {r.mean().item():.4f}  nonzero diffs {(d[t].abs() > 1e-3).sum().item()} / 4096")
        print("      ids", da["ids"][t].tolist(), "wts", [round(x, 4) for x in da["wts"][t].tolist()])
