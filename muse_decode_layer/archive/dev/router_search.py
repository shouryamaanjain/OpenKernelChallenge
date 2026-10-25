"""Find router seeds giving a target local load (routes, distinct, max per expert) for a benchmark case.
usage: python router_search.py <bench_index> [n_seeds]"""
import json, sys, torch
sys.path.insert(0, "/work/muse_decode_layer")
import reference as ref
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
c = cases[int(sys.argv[1])]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
d = ref.generate_input(**{**c, "local_start": 0})
h = ref.ref_front(d, w)["h"]
res = []
for i in range(1, n + 1):
    rs = (ref.WEIGHTS_SEED + i * 0x9E3779B97F4A7C15) % (2**63 - 1)
    router = ref._router(torch.Generator(device="cuda").manual_seed(rs), "cuda", w["pre_ffn_norm"])
    ids = ref.route(h, router)[1].topk(8, dim=-1).indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ls = 32 * int(pairs.argmax())
    loc = (ids - ls) % 256
    m = loc < 32
    cnt = torch.bincount(loc[m].flatten(), minlength=32)
    res.append((int(m.sum()), int((cnt > 0).sum()), int(cnt.max()), rs))
res.sort(key=lambda r: -r[2])
for r in res[:12]: print("routes %d distinct %d max %d seed %d" % r)
import statistics
print("median routes", statistics.median(r[0] for r in res), "median distinct", statistics.median(r[1] for r in res), "median max", statistics.median(r[2] for r in res))
