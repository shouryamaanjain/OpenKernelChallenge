# Per-CTA loop-end time vs how many CTAs share its SM (stamp 63 = smid + 1).
import sys, json, importlib.util, torch, statistics, collections
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci = int(sys.argv[2]); col = int(sys.argv[3])
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s)
with torch.cuda.graph(g): impl.kernel_fn(data)
by = collections.defaultdict(list)
for r in range(9):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double(); P = P[P[:, 0] > 0]
    t0 = P[:, 0].min()
    sms = collections.Counter(int(x) for x in P[:, 63].tolist())
    for row in P:
        n = sms[int(row[63])]
        by[n].append((row[col] - t0).item() / 1e3)
for n in sorted(by):
    v = sorted(by[n])
    print(f"CTAs sharing the SM: {n}: count/run {len(v) / 9:.0f}  stamp {col}: min {v[0]:.2f} p50 {v[len(v)//2]:.2f} max {v[-1]:.2f}")
