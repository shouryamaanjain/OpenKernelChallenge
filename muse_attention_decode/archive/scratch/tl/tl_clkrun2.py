# clock64 stamps relative to each CTA's stamp 0 (us at GHZ): tl_clkrun.py impl case names_json [ghz]
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
names = {int(k): v for k, v in json.loads(sys.argv[3]).items()}
FL = int(sys.argv[5]) if len(sys.argv) > 5 else 1
GHZ = float(sys.argv[4]) if len(sys.argv) > 4 else 1.83
ci = int(sys.argv[2])
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data); impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): impl.kernel_fn(data)
acc = {k: [] for k in names}
for r in range(25):
    (flush.sum() if FL else None); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double(); P = P[P[:, 0] > 0]
    for k in names:
        m = P[:, k] > 0
        if m.any(): acc[k].append(((P[m, k] - P[m, 0]) / (GHZ * 1000)).tolist())
print(f"case {ci}: per-CTA us since own start (min / p10 / p50 / p90 / max, median over reps)")
for k, n in names.items():
    if not acc[k]: continue
    def q(v, f): v = sorted(v); return v[min(len(v) - 1, int(f * len(v)))]
    row = [statistics.median(q(v, f) for v in acc[k]) for f in (0, 0.1, 0.5, 0.9, 1.0)]
    print(f"  {k:2d} {n:26s} " + " ".join(f"{x:7.3f}" for x in row) + f"  n={len(acc[k][0])}")
