# attn8v decomposition (normal / consumers-only / producers-only / neither) for given impls, verify16 full
import importlib.util, sys, json, statistics, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
flush = torch.ones(96 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
xb = torch.zeros(1, device="cuda"); gb = graph(lambda: xb.add_(1))
for ci in [int(c) for c in sys.argv[1].split(",")]:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    data = ref.generate_input(**case, seed=seed, device="cuda")
    rows = []
    for path in sys.argv[2:]:
        spec = importlib.util.spec_from_file_location("m" + str(abs(hash(path))), path)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        orig = m._module().run
        gs = []
        for f in (0, 1, 2, 3):
            def fn(f=f):
                def run(*a):
                    a = list(a); a[22] = a[22] | (f << 20); return orig(*a)
                m._module().run = run
                try:
                    return m.kernel_fn(data)
                finally:
                    m._module().run = orig
            gs.append(graph(fn))
        ts = [[] for _ in gs]; tb = []
        for rep in range(20):
            for k, g in enumerate(gs + [gb]):
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); g.replay(); b.record(); torch.cuda.synchronize()
                (ts[k] if k < len(gs) else tb).append(a.elapsed_time(b) * 1e3)
        base = statistics.median(tb)
        r = [statistics.median(t) - base for t in ts]
        print(f"{cases[ci]['load']} {path.split('/')[-1]:16s} normal {r[0]:7.1f} consumers-only {r[1]:7.1f} producers-only {r[2]:7.1f} neither {r[3]:7.1f}", flush=True)
