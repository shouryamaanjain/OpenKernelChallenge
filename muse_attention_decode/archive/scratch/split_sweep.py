# Time one benchmark case for several (K, C) splits (cold L2, graph replays, judge-style fixed cost).
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
x = torch.zeros(1, device="cuda")
def gt(fn, reps=50):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize(); return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ts)
base = gt(lambda: x.add_(1))
i = int(sys.argv[2])
data = ref.generate_input(**cases[i], device="cuda")
for spl in sys.argv[3].split(";"):
    impl.SPLIT = tuple(int(v) for v in spl.split(",")) if spl != "auto" else None
    out = impl.kernel_fn(data); torch.cuda.synchronize()
    ok, msg = ref.check_implementation(data, ref.collect(data, out))
    print(f"{cases[i]['load']:>10s} {cases[i]['layer']:8s} split {spl:8s}: {gt(lambda: impl.kernel_fn(data)) - base:7.2f} us  {'ok' if ok else 'FAIL ' + msg}")
