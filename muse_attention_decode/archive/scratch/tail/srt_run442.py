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
names = {10: "histogram done (all landed)", 11: "sorted (fill_idx)", 12: "first gathers issued"}
acc = {k: [] for k in list(names) + ["le"]}
for r in range(12):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double(); P = P[P[:, 0] > 0]
    for k in names:
        m = P[:, k] > 0
        if m.any(): acc[k].append(((P[m, k] - P[m, 0]) / (GHZ * 1000)).median().item())
    acc["le"].append(((P[:, 1:5].max(1).values - P[:, 0]) / (GHZ * 1000)).median().item())
for k, n in names.items():
    if acc[k]: print("  %-24s p50 %.3f us" % (n, statistics.median(acc[k])))
print("  loop end p50 %.2f us" % statistics.median(acc["le"]))
