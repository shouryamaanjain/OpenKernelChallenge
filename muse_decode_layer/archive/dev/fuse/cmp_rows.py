# FZ=0 vs FZ=4: compare the moe kernel's inter and z rows per pair (combine's sentinel reset disabled)
import json, os, sys, torch
os.environ["MUSE_NORESET"] = "1"
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
b = Impl("/work/muse_decode_layer/dev/fuse/" + os.environ.get("DBGV", "sub_v100_dbg6.py") + "", "b", weights)
st = b.state
rel = lambda x, y: ((x.float() - y.float()).norm() / max(y.float().norm().item(), 1e-30)).item()
fz = int(os.environ.get("FZB", "4"))
def run(data, mode):
    b.mod._FZ = mode
    b(data); torch.cuda.synchronize()
    d = {k: v.clone() for k, v in b.mod._DBG.items()}
    T = d["pn"].shape[0]
    d["inter"] = st["minter"][:T * 8].clone(); d["z"] = st["mzbuf"][:T * 8].clone()
    st["minter"].view(torch.int16).fill_(-1); st["mzbuf"].view(torch.int16).fill_(-1)
    return d
for ci in [int(x) for x in sys.argv[1].split(",")]:
    data = gen(ref, cases[ci], weights, seed=cases[ci].get("seed", 1))
    da = run(data, 0); db = run(data, fz); da2 = run(data, 0)
    T = da["pn"].shape[0]
    print(f"case {ci} T={T}: moe fz{fz} vs fz0 {rel(db['moe'], da['moe']):.2e}  fz0 vs fz0 {rel(da2['moe'], da['moe']):.2e}")
    ls = int(data["local_start"].item()) if torch.is_tensor(data["local_start"]) else int(data["local_start"])
    for t in range(min(T, 3)):
        for j in range(8):
            e = int(da["ids"][t, j]) - ls
            if not (0 <= e < 32): continue
            pr = t * 8 + j
            ia, ib, za, zb = da["inter"][pr], db["inter"][pr], da["z"][pr], db["z"][pr]
            sa = (ia.view(torch.int16) == -1).sum().item(); sb = (ib.view(torch.int16) == -1).sum().item()
            mt = ((ib.float() - ia.float()).view(512, 8).norm(dim=1) / ia.float().view(512, 8).norm(dim=1).clamp_min(1e-20))
            bad = (mt > 1e-2).nonzero().flatten().tolist()
            print(f"  t{t} slot{j} e{e}: inter {rel(ib, ia):.2e} (sent a {sa} b {sb}) z {rel(zb, za):.2e} (fz0 rerun inter {rel(da2['inter'][pr], ia):.2e} z {rel(da2['z'][pr], za):.2e}); bad m-tiles {len(bad)}: {bad[:12]}")
