# summarize globaltimer per-CTA stamps (instrumented impl with PH [CTA][64]): stamp -> min / p50 / max us after the earliest start
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci = int(sys.argv[2]); names = json.load(open(sys.argv[3]))
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s)
with torch.cuda.graph(g): impl.kernel_fn(data)
acc = {int(k): [] for k in names}
for r in range(21):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double()
    rows = [row for row in range(P.shape[0]) if P[row, 0] > 0]
    t0 = min(P[row, 0].item() for row in rows)
    for k in acc:
        v = [(P[row, k].item() - t0) / 1000.0 for row in rows if P[row, k] > 0]
        if v: acc[k].append((min(v), statistics.median(v), max(v)))
for k in sorted(acc, key=lambda k: statistics.median(x[1] for x in acc[k]) if acc[k] else 1e9):
    if not acc[k]: continue
    print(f"{k:2d} {names[str(k)]:24s} min {statistics.median(x[0] for x in acc[k]):6.2f}  p50 {statistics.median(x[1] for x in acc[k]):6.2f}  max {statistics.median(x[2] for x in acc[k]):6.2f}")
