# Our kernel vs SGLang's (baseline.py) on shapes near the scored ones: cold-L2 graph replays, interleaved; speedup per shape
import sys, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("base", "/work/muse_attention_decode/baseline.py")
base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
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
shapes = []
for B in (8, 12, 20, 24):
    for layer in ("sliding", "full"):
        for L in (1, 8):
            shapes.append(dict(batch=B, ctx=80000, heads="tp8", layer=layer, page=1, q_len=L, spread="agentic", dist="soft", seed=900 + B))
for ctx in (60000, 100000):
    for layer in ("sliding", "full"):
        for L in (1, 8):
            for B in (1, 16):
                shapes.append(dict(batch=B, ctx=ctx, heads="tp8", layer=layer, page=1, q_len=L, spread="agentic" if B > 1 else "fixed", dist="soft", seed=700 + B))
for case in shapes:
    try:
        data = ref.generate_input(**case, device="cuda")
        g1 = graph(lambda: impl.kernel_fn(data)); g0 = graph(lambda: base.kernel_fn(data))
        t1, t0, tb = [], [], []
        reps = 30 if case["layer"] == "sliding" or case["batch"] == 1 else 8
        for r in range(reps):
            for k, g in enumerate((g1, g0, gb) if r % 2 == 0 else (g0, g1, gb)):
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); g.replay(); b.record(); torch.cuda.synchronize()
                (t1 if g is g1 else t0 if g is g0 else tb).append(a.elapsed_time(b) * 1e3)
        bb = statistics.median(tb)
        o, s = statistics.median(t1) - bb, statistics.median(t0) - bb
        print(f"B{case['batch']:3d} ctx{case['ctx']:7d} {case['layer']:8s} L{case['q_len']}  ours {o:8.2f}  sglang {s:8.2f}  speedup {s / o:5.2f}", flush=True)
        del data, g1, g0
        torch.cuda.empty_cache()
    except Exception as e:
        print("ERR", case, repr(e)[:200], flush=True)
