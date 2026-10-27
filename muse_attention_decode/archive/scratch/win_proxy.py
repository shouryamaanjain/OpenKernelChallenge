# Proxy for one-KV-head-per-CTA decode1 sliding: same kernel, window 1024 (half the keys per CTA, same merge).
import sys, json, importlib.util, statistics, torch, copy
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
ci = int(sys.argv[2]) if len(sys.argv) > 2 else 0
data = ref.generate_input(**cases[ci], device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device="cuda"); gb = graph(lambda: x.add_(1))
variants = {}
CFGS = eval(sys.argv[3]) if len(sys.argv) > 3 else ((2048, 16), (1024, 16), (1024, 8), (2048, 8))
for w, c in CFGS:
    d = dict(data); d["config"] = dict(data["config"]); d["config"]["window"] = w
    impl.SPLIT = (1, c)
    variants[f"window {w} C {c}"] = graph(lambda d=d: impl.kernel_fn(d))
impl.SPLIT = None
ts = {k: [] for k in variants}; tb = []
for rep in range(80):
    for k, g in list(variants.items()) + [("base", gb)]:
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        (ts[k] if k != "base" else tb).append(a.elapsed_time(b) * 1e3)
base = statistics.median(tb)
for k, t in ts.items(): print(f"{k}: {statistics.median(t) - base:.2f} us")
