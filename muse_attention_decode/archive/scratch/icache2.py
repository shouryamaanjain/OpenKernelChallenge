# Code-warm vs fully-cold timing: flush L2, run kernel on input A (warms code), then time input B (cold data).
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for ci in [int(v) for v in sys.argv[2].split(",")]:
    a = ref.generate_input(**{**cases[ci], "seed": 1}, device="cuda")
    b = ref.generate_input(**{**cases[ci], "seed": 2}, device="cuda")
    def graph(fn):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn(); fn()
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        return g
    ga = graph(lambda: impl.kernel_fn(a)); gb = graph(lambda: impl.kernel_fn(b))
    x = torch.zeros(1, device="cuda"); ge = graph(lambda: x.add_(1))
    cold, warm, base = [], [], []
    for _ in range(40):
        flush.sum()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); gb.replay(); e1.record(); torch.cuda.synchronize(); cold.append(e0.elapsed_time(e1) * 1e3)
        flush.sum(); ga.replay()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); gb.replay(); e1.record(); torch.cuda.synchronize(); warm.append(e0.elapsed_time(e1) * 1e3)
        flush.sum()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); ge.replay(); e1.record(); torch.cuda.synchronize(); base.append(e0.elapsed_time(e1) * 1e3)
    bm = statistics.median(base)
    print(f"{cases[ci]['load']:>10s} {cases[ci]['layer']:8s} fully cold {statistics.median(cold) - bm:6.2f} us   code warm (data cold) {statistics.median(warm) - bm:6.2f} us")
