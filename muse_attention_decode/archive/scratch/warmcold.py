# Graph replay time of kernel_fn with cold L2 (flush before each replay) vs warm (no flush).
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
small = torch.ones(1024, dtype=torch.float32, device="cuda")
x = torch.zeros(1, device="cuda")
def gt(fn, fl, reps=60):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        (flush if fl else small).sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize(); return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ts)
base_c = gt(lambda: x.add_(1), True); base_w = gt(lambda: x.add_(1), False); print(f"trivial graph: cold {base_c:.2f} us, warm {base_w:.2f} us")
for i in [int(v) for v in sys.argv[2].split(",")]:
    data = ref.generate_input(**cases[i], device="cuda")
    c = gt(lambda: impl.kernel_fn(data), True) - base_c
    w = gt(lambda: impl.kernel_fn(data), False) - base_w
    print(f"{cases[i]['load']:>10s} {cases[i]['layer']:8s} cold {c:6.2f} us  warm {w:6.2f} us  (absolute cold {c+base_c:6.2f} warm {w+base_w:6.2f})")
