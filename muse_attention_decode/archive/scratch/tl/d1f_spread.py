# per-cluster loop-end spread of decode1 full (attn_kernel D1F, grid 16 x 14): within-cluster vs across clusters
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
GHZ = float(sys.argv[2]) if len(sys.argv) > 2 else 1.755
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][1].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data); impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): impl.kernel_fn(data)
within, across, overall, lo, hi = [], [], [], [], []
for r in range(25):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64)[: 16 * 14].cpu().double()
    le = ((P[:, 1] - P[:, 0]) / (GHZ * 1000)).view(14, 16)   # [cluster][rank]
    within.append(statistics.median((le.max(1).values - le.min(1).values).tolist()))
    meds = le.median(1).values
    across.append((meds.max() - meds.min()).item())
    overall.append((le.max() - le.median()).item())
    lo.append(le.median().item()); hi.append(le.max().item())
print(f"loop end: median {statistics.median(lo):.3f}  max {statistics.median(hi):.3f} us  (max - median {statistics.median(overall):.3f})")
print(f"within-cluster spread (max-min, median over clusters) {statistics.median(within):.3f} us; across-cluster spread of medians {statistics.median(across):.3f} us")
