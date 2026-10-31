# loop-end distribution over CTAs (clock64 since own start, us) + absolute start skew via smid-free method: tl_end.py impl case stamp
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci, st = int(sys.argv[2]), int(sys.argv[3])
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data); impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): impl.kernel_fn(data)
qs = []
for r in range(9):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double(); P = P[P[:, 0] > 0]
    v = ((P[:, st] - P[:, 0]) / 1830.0).sort().values
    n = len(v)
    qs.append([v[int(f * (n - 1))].item() for f in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.97, 1.0)] + [v.mean().item(), n])
print(f"case {ci} stamp {st}: min p10 p25 p50 p75 p90 p97 max mean (us since own start, median of 9)")
print("  " + " ".join(f"{statistics.median(q[i] for q in qs):7.2f}" for i in range(9)) + f"  n={qs[0][9]}")
