# global-timer per-CTA stamps (ns, relative to the earliest CTA start): tl_cta_g.py impl case stamps(comma) [smid stamp 63]
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci = int(sys.argv[2]); stamps = [int(x) for x in sys.argv[3].split(",")]
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s)
with torch.cuda.graph(g): impl.kernel_fn(data)
acc = {}
for r in range(21):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double()
    rows = [row for row in range(P.shape[0]) if P[row, 0] > 0]
    t0 = min(P[row, 0].item() for row in rows)
    for row in rows:
        acc.setdefault(row, []).append([((P[row, c].item() - t0) / 1000.0 if c != 63 else P[row, c].item()) if P[row, c] > 0 else float('nan') for c in stamps])
print("row " + " ".join(f"s{c:>5d}" for c in stamps))
for row in sorted(acc):
    v = acc[row]
    med = [statistics.median(x[i] for x in v) for i in range(len(stamps))]
    print(f"{row:3d} " + " ".join(f"{m:6.3f}" for m in med))
