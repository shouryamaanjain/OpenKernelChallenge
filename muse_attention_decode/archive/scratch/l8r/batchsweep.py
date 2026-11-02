# verify sliding timing at several batch sizes (real inputs): attn8g3 FX vs attn8ys (same module)
import sys, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[2]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device="cuda"); gb = graph(lambda: x.add_(1))
def mk(flag):
    def f(d):
        old = m.G3_WS; m.G3_WS = flag
        try: return m.kernel_fn(d)
        finally: m.G3_WS = old
    return f
for B in [int(c) for c in sys.argv[1].split(",")]:
    d = ref.generate_input(batch=B, ctx=80000, heads="tp8", layer="sliding", seed=5, q_len=8, page=1, spread="agentic", dist="soft")
    fns = [mk(False), mk(True), mk(False), mk(True)]
    gs = [graph(lambda f=f: f(d)) for f in fns]
    ts = [[] for _ in gs]; tb = []
    for rep in range(40):
        order = list(range(len(gs))) if rep % 2 == 0 else list(reversed(range(len(gs))))
        for k in order + [-1]:
            g = gs[k] if k >= 0 else gb
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            (ts[k] if k >= 0 else tb).append(a.elapsed_time(b) * 1e3)
    base = statistics.median(tb)
    md = [statistics.median(t) - base for t in ts]
    print(f"v{B}s: attn8g3 {md[0]:6.2f} {md[2]:6.2f} | attn8ys {md[1]:6.2f} {md[3]:6.2f}", flush=True)
