# Sweep DECODE1_FULL_SPLIT (K, C) for the batch-1 full decode case: cold-L2 graph replays.
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci = int(sys.argv[2])
cfgs = [tuple(int(v) for v in s.split("x")) for s in sys.argv[3].split(",")]
attr = sys.argv[4] if len(sys.argv) > 4 else "DECODE1_FULL_SPLIT"
case = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci]
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device="cuda")
gb = graph(lambda: x.add_(1))
gs = []
for c in cfgs:
    setattr(impl, attr, c)
    gs.append(graph(lambda: impl.kernel_fn(data)))
ts = [[] for _ in gs]; tb = []
for rep in range(60):
    for k, g in enumerate(gs + [gb]):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        (ts[k] if k < len(gs) else tb).append(a.elapsed_time(b) * 1e3)
base = statistics.median(tb)
for c, t in zip(cfgs, ts): print(f"{case['load']} {case['layer']} {c}: {statistics.median(t) - base:7.2f}")
