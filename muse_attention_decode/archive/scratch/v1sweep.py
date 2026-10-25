# verify1 full: compare head kernel (HEADF) vs attn8w (FORCE_WIDE) at several splits; cold-L2 graph replays
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci = int(sys.argv[2])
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
variants = []
for spec_s in sys.argv[3].split(","):
    kind, kc = spec_s.split(":")
    k, c = (int(v) for v in kc.split("x"))
    variants.append((kind, k, c))
gs = []
for kind, k, c in variants:
    if kind == "headf":
        impl.FORCE_WIDE = False; impl.HEADF_SPLITS = {1: (k, c)}; impl.SPLIT = None
    else:
        impl.FORCE_WIDE = True; impl.HEADF_SPLITS = {}; impl.SPLIT = (k, c)
    out = impl.kernel_fn(data); torch.cuda.synchronize()
    raw = ref.collect(data, out); ok, msg = ref.check_implementation(data, raw)
    print(kind, k, c, "PASS" if ok else "FAIL", msg[:60], flush=True)
    gs.append(graph(lambda: impl.kernel_fn(data)))
ts = [[] for _ in gs]; tb = []
for rep in range(50):
    for kk, g in enumerate(gs + [gb]):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        (ts[kk] if kk < len(gs) else tb).append(a.elapsed_time(b) * 1e3)
base = statistics.median(tb)
for v, t in zip(variants, ts): print(f"{case['load']} {case['layer']} {v}: {statistics.median(t) - base:7.2f}")
