"""Pick one router seed whose per-benchmark local loads are close to the median over random seeds."""
import json, sys, torch, statistics
sys.path.insert(0, "/work/muse_decode_layer")
import reference as ref
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
hs = []
for c in cases:
    d = ref.generate_input(**{**c, "local_start": 0})
    hs.append(ref.ref_front(d, w)["h"])
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
stats = []
for i in range(1, N + 1):
    rs = (ref.WEIGHTS_SEED + i * 0x9E3779B97F4A7C15) % (2**63 - 1)
    router = ref._router(torch.Generator(device="cuda").manual_seed(rs), "cuda", w["pre_ffn_norm"])
    row = []
    for h in hs:
        ids = ref.route(h, router)[1].topk(8, dim=-1).indices
        pairs = torch.bincount((ids // 32).flatten(), minlength=8)
        ls = 32 * int(pairs.argmax())
        loc = (ids - ls) % 256
        m = loc < 32
        cnt = torch.bincount(loc[m].flatten(), minlength=32)
        row.append((int(m.sum()), int((cnt > 0).sum()), int(cnt.max())))
    stats.append((rs, row))
med = [[statistics.median(s[1][k][j] for s in stats) for j in range(3)] for k in range(len(cases))]
print("medians (routes, distinct, max):", med)
def score(row):
    return sum(abs(row[k][0] - med[k][0]) / med[k][0] + abs(row[k][1] - med[k][1]) / med[k][1] + 0.5 * abs(row[k][2] - med[k][2]) / med[k][2] for k in range(len(cases)))
best = sorted(stats, key=lambda s: score(s[1]))[:3]
for rs, row in best:
    print(rs, round(score(row), 3), row)
