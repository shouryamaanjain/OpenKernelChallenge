# A/B timing with a diagnostic mode: python abdbg.py <cases> <dbgf> impl1.py impl2.py ...
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
dbgf = int(sys.argv[2])
impls = []
for k, path in enumerate(sys.argv[3:]):
    spec = importlib.util.spec_from_file_location(f"impl{k}", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); m.DBGF = dbgf; impls.append((path.split("/")[-1], m))
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
for ci in [int(v) for v in sys.argv[1].split(",")]:
    data = ref.generate_input(**cases[ci], device="cuda")
    gs = [graph(lambda m=m: m.kernel_fn(data)) for _, m in impls]
    ts = [[] for _ in impls]
    for rep in range(40):
        for k, g in enumerate(gs):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            ts[k].append(a.elapsed_time(b) * 1e3)
    print(f"{cases[ci]['load']:>10s} {cases[ci]['layer']:8s} dbgf {dbgf} " + "  ".join(f"{n}: {statistics.median(t):7.2f}" for (n, _), t in zip(impls, ts)))
