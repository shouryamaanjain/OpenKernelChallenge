# per-stage spread (min/p10/p50/p90/max over CTAs, median of reps) for one benchmark case, instrumented v353 (tl21_mod)
import sys, json, statistics, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
ci = int(sys.argv[2]); st = int(sys.argv[3]); names = json.loads(sys.argv[4])
c = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
data = ref.generate_input(**c, device="cuda")
flush = torch.ones(96 << 20, dtype=torch.float32, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): m.kernel_fn(data); m.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): m.kernel_fn(data)
runs = []
for r in range(15):
    flush.sum(); m.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = m.PH.view(-1, 64).cpu().double()
    P = P[P[:, st] > 0]
    t0 = P[:, st].min(); rel = (P - t0) / 1000.0
    row = {}
    for k in names:
        kk = int(k); msk = P[:, kk] > 0
        if msk.any():
            v = rel[msk, kk].sort().values; n = len(v)
            row[k] = (v[0].item(), v[n // 10].item(), v[n // 2].item(), v[(9 * n) // 10].item(), v[-1].item(), n)
    runs.append(row)
print(f"case {ci} {cases[ci]['load']} {cases[ci]['layer']}: us after the earliest CTA start (min/p10/p50/p90/max, median of 15)")
for k in names:
    vals = [r[k] for r in runs if k in r]
    if not vals: continue
    print(f"  {int(k):2d} {names[k]:24s} " + " ".join(f"{statistics.median(v[i] for v in vals):7.2f}" for i in range(5)) + f" n={vals[0][5]}")
