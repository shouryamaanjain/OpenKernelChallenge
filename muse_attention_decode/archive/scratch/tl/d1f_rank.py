# decode1 full: mean loop end per cluster rank and per cluster (14 x 16 grid), is the within-cluster spread systematic?
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
GHZ = 1.755
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][1].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data); impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): impl.kernel_fn(data)
acc = torch.zeros(14, 16, dtype=torch.float64); slow = torch.zeros(14, 16)
R = 30
for r in range(R):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64)[: 16 * 14].cpu().double()
    le = ((P[:, 1] - P[:, 0]) / (GHZ * 1000)).view(14, 16)
    acc += le
    slow[le == le.max()] += 1
m = acc / R
print("mean loop end per rank (avg over clusters):", " ".join(f"{v:.2f}" for v in m.mean(0).tolist()))
print("mean loop end per cluster (avg over ranks):", " ".join(f"{v:.2f}" for v in m.mean(1).tolist()))
print("rank of the overall slowest CTA (counts over reps):", slow.sum(0).int().tolist())
print("cluster of the overall slowest CTA:", slow.sum(1).int().tolist())
