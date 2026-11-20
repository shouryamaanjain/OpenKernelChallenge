"""Per scored case: local routing stats (distinct local experts, tokens per local expert, sorted) under the judge-like
router seed, over a few input seeds. usage: python dev/route_stats.py [nseeds]"""
import sys, os, json, torch
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import load_module  # noqa
pdir = "/work/muse_decode_layer"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
ns = int(sys.argv[1]) if len(sys.argv) > 1 else 3
with torch.no_grad():
    for c in cases:
        res = []
        for j in range(ns):
            seed = c["seed"] + 1000 * j
            kw = {k: v for k, v in c.items() if k not in ("load", "weight", "repeats", "seed")}
            d = ref.generate_input(**kw, seed=seed)
            h = ref.ref_front(d, w)["h"]
            ids = ref.route(h, w)[1].topk(ref.TOP_K, dim=-1).indices
            ls = 32 * int(torch.bincount((ids // 32).flatten(), minlength=8).argmax())
            loc = ids[(ids >= ls) & (ids < ls + ref.LOCAL_EXPERTS)] - ls
            cnt = torch.bincount(loc.flatten(), minlength=32)
            nz = sorted([int(x) for x in cnt[cnt > 0].tolist()], reverse=True)
            res.append((len(nz), int(cnt.sum()), nz[:6]))
        print(f"{c['load']:10s} {c['layer']:8s} " + " | ".join(f"E={e} routes={r} top={t}" for e, r, t in res), flush=True)
