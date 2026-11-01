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
names = {30: "s landed", 31: "G bar4 (inits seen)", 32: "G first entries landed", 33: "G prologue gathers issued", 34: "C rows landed", 35: "C q converted (bar1)", 36: "CTA syncthreads", 1: "WG0 first QK", 2: "WG1 first QK", 3: "WG2 first QK", 4: "WG3 first QK"}
acc = {k: [] for k in names}
for r in range(20):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double(); P = P[P[:, 0] > 0]
    for k in names:
        m = P[:, k] > 0
        if m.any(): acc[k].append(((P[m, k] - P[m, 0]) / (GHZ * 1000)).median().item())
for k, n in names.items():
    if acc[k]: print("  %-28s p50 %.3f us" % (n, statistics.median(acc[k])))
le = []
for r in range(10):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double(); P = P[P[:, 0] > 0]
    le.append(((P[:, 5:9].max(1).values - P[:, 0]) / (GHZ * 1000)).median().item())
print("  loop end p50 (median over reps) %.2f" % statistics.median(le))
