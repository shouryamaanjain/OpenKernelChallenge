"""Sorted tokens-per-local-expert histograms (judge-like routing: router_seed RS, local_start = busiest range)
for each scored shape and a few input seeds. For the moe session's in-layer dispatch sweep."""
import sys, json, torch
sys.path.insert(0, "/work/muse_decode_layer")
import reference as R
RS = 7566792160692502263
W = R.generate_weights(R.WEIGHTS_SEED, device="cuda", router_seed=RS)
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
out = {}
with torch.no_grad():
    for c in cases:
        nm = ("d" if c.get("q_len", 1) == 1 else "v") + str(c["batch"]) + ("s" if c["layer"] == "sliding" else "f")
        rows = []
        for k in range(4):
            s = c["seed"] + 1000 * k
            cc = {kk: v for kk, v in c.items() if kk not in ("load", "weight", "repeats")}
            cc["seed"] = s
            data = R.generate_input(**{**cc, "local_start": 0})
            ids = R.ref_front(data, W)["biased"].topk(R.TOP_K, dim=-1).indices
            pairs = torch.bincount((ids // 32).flatten(), minlength=8)
            ls = 32 * int(pairs.argmax())
            loc = ids.long() - ls
            loc = loc[(loc >= 0) & (loc < 32)]
            cnt = torch.bincount(loc, minlength=32)
            h = sorted([int(x) for x in cnt.tolist() if x > 0], reverse=True)
            rows.append(h)
            print(f"{nm:5s} seed {s:5d} T {c['batch'] * c.get('q_len', 1):3d}: {len(h):2d}e/{sum(h):3d}r  {h}", flush=True)
        out[nm] = rows
json.dump(out, open("/work/muse_decode_layer/dev/hist/route_hist.json", "w"))
