# per-phase consumer cycles of attn8g3 V1F (verify1 full): sums over iterations per WG, averaged per iteration
import sys, importlib.util, torch, json, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
FL = int(sys.argv[2])
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][7].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data); impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): impl.kernel_fn(data)
names = ["iter start..pre-softmax", "softmax", "V^T prmt+stmatrix", "fence+WG bar", "PV wgmma issue", "QK issue (after full wait)", "commit+wait0", "TOTAL", "", "full wait (tile it+3 landed)"]
tot = [[] for _ in range(10)]
for r in range(15):
    (flush.sum() if FL else None); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 10).cpu()
    P = P[P[:, 8] > 0]
    for i in list(range(8)) + [9]:
        tot[i].append((P[:, i].double() / P[:, 8].double()).median().item())
print(f"flush={FL}: per-iteration cycles (median over WGs, median of 15 reps)")
for i, n in enumerate(names):
    if not n: continue
    print(f"  {n:38s} {statistics.median(tot[i]):8.1f}")
