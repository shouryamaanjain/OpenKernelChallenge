# Per-CTA end-time imbalance: which CTAs finish last, their SM, and whether it repeats across runs.
# usage: tl_imb.py impl.py case stamp_col
import sys, json, importlib.util, torch, statistics, collections
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci, col = int(sys.argv[2]), int(sys.argv[3])
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s)
with torch.cuda.graph(g): impl.kernel_fn(data)
runs = []
for r in range(7):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double()
    valid = (P[:, 0] > 0).nonzero().flatten().tolist()
    t0 = P[valid, 0].min()
    runs.append({i: ((P[i, col] - t0).item() / 1e3, int(P[i, 63].item()) - 1) for i in valid if P[i, col] > 0})
ctas = sorted(set.intersection(*[set(r) for r in runs]))
med = {i: statistics.median(r[i][0] for r in runs) for i in ctas}
sm = {i: runs[0][i][1] for i in ctas}
vals = sorted(med.values())
n = len(vals)
print(f"case {ci} stamp {col}: CTAs {n}; per-CTA median end: p10 {vals[n//10]:.2f} p50 {vals[n//2]:.2f} p90 {vals[9*n//10]:.2f} max {vals[-1]:.2f}")
# consistency: correlation of per-run rank
import itertools
def rank(r): 
    order = sorted(ctas, key=lambda i: r[i][0]); return {i: k for k, i in enumerate(order)}
rk = [rank(r) for r in runs]
cors = []
for a, b in itertools.combinations(range(len(runs)), 2):
    xa = [rk[a][i] for i in ctas]; xb = [rk[b][i] for i in ctas]
    ma, mb = sum(xa) / n, sum(xb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(xa, xb)); va = sum((x - ma) ** 2 for x in xa); vb = sum((y - mb) ** 2 for y in xb)
    cors.append(cov / (va * vb) ** 0.5)
print(f"rank correlation across runs: mean {statistics.mean(cors):.2f}")
slow = sorted(ctas, key=lambda i: -med[i])[:12]
print("slowest CTAs (index, sm, median end, per-run ends):")
for i in slow:
    print(f"  cta {i:4d} sm {sm[i]:3d} med {med[i]:7.2f}  runs " + " ".join(f"{r[i][0]:.1f}" for r in runs))
fast = sorted(ctas, key=lambda i: med[i])[:6]
print("fastest:", [(i, sm[i], round(med[i], 2)) for i in fast])
# by SM groups of 16 (rough GPC proxy)
bys = collections.defaultdict(list)
for i in ctas: bys[sm[i] // 16].append(med[i])
print("by sm//16:", {k: round(statistics.median(v), 2) for k, v in sorted(bys.items())})
