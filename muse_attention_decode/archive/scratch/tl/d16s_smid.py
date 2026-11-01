# decode16 sliding: per-CTA loop end vs the number of CTAs sharing its SM
import sys, json, importlib.util, torch, statistics, collections
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
GHZ = 1.755
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][2].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data); impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): impl.kernel_fn(data)
alone, shared = [], []
for r in range(15):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double()
    P = P[P[:, 62] > 0]
    sm = P[:, 62].long().tolist()
    cnt = collections.Counter(sm)
    le = ((P[:, 1] - P[:, 0]) / (GHZ * 1000)).tolist()
    for x, m in zip(le, sm):
        (alone if cnt[m] == 1 else shared).append(x)
    if r == 0: print("CTAs", len(sm), "SMs used", len(cnt), "SMs with 2 CTAs", sum(1 for v in cnt.values() if v > 1))
def st(v):
    v = sorted(v); return f"n={len(v)} p50 {v[len(v)//2]:.3f} p90 {v[int(.9*len(v))]:.3f} max {v[-1]:.3f}" if v else "none"
print("loop end, CTA alone on its SM :", st(alone))
print("loop end, CTA sharing its SM  :", st(shared))
