# local-expert routing statistics of the scored shapes (v94's routing, judge-like router seed)
import json, os, sys, torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
b = Impl("/work/muse_decode_layer/sub_v94.py", "b", weights)
for ci in range(len(cases)):
    data = gen(ref, cases[ci], weights, seed=cases[ci].get("seed", 1))
    out = b(data); torch.cuda.synchronize()
    ids = out[2].long()
    ls = int(data["local_start"].item()) if torch.is_tensor(data["local_start"]) else int(data["local_start"])
    loc = ids - ls
    m = (loc >= 0) & (loc < 32)
    cnt = torch.bincount(loc[m], minlength=32)
    act = cnt[cnt > 0].sort(descending=True).values.tolist()
    T = ids.shape[0]
    mb = len(act) * 28.3
    print(f"{ci:2d} {cases[ci]['load']:10s} {cases[ci]['layer']:7s} T={T:3d} local pairs {int(m.sum()):4d} experts {len(act):2d} ({mb:5.0f} MB) per-expert {act}")
