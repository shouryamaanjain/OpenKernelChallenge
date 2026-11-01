# critical-path view: the CTA(s) with the latest loop end, and the final CTA, per rep. crit_run.py impl case
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci = int(sys.argv[2]); GHZ = 1.83
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data); impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): impl.kernel_fn(data)
rows = []
for r in range(20):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double()
    idx = (P[:, 63] > 0).nonzero().flatten(); P = P[idx]
    gt0 = P[:, 63] - P[:, 63].min()
    T = lambda k: torch.where(P[:, k] > 0, (P[:, k] - P[:, 0]) / (GHZ * 1000) + gt0 / 1000, torch.full_like(gt0, float("nan")))
    le = torch.stack([T(5 + w) for w in range(4)], 1).nan_to_num(-1).max(1).values
    allT = torch.stack([T(k) for k in range(1, 30)], 1).nan_to_num(-1)
    endc = allT.max(1).values
    c_end = int(endc.argmax()); c_le = int(le.argmax())
    ks = [k for k in range(1, 30) if P[c_end, k] > 0]
    rows.append((le.max().item(), endc.max().item(), c_end == c_le, {k: round(T(k)[c_end].item() - le[c_end].item(), 3) for k in ks if k >= 9}))
for row in rows[:6]: print(f"le_max {row[0]:.2f} end {row[1]:.2f} tail {row[1]-row[0]:.2f} final CTA has latest loop end: {row[2]}  stamps rel. to its own loop end: {row[3]}")
print("median tail", statistics.median(r[1] - r[0] for r in rows))
