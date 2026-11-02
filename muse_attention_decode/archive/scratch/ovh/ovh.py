# Event-to-event vs CUPTI kernel time per shape: where does the non-kernel part of a replay go?
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
path = sys.argv[2]
spec = importlib.util.spec_from_file_location("impl", path)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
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
x = torch.zeros(1, device="cuda")
gb = graph(lambda: x.add_(1))
from torch.profiler import ProfilerActivity, profile
for ci in [int(v) for v in sys.argv[1].split(",")]:
    data = ref.generate_input(**cases[ci], device="cuda")
    g = graph(lambda: m.kernel_fn(data))
    ts, tb = [], []
    for rep in range(100):
        for k, gg in enumerate((g, gb)):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gg.replay(); b.record(); torch.cuda.synchronize()
            (ts if k == 0 else tb).append(a.elapsed_time(b) * 1e3)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(30):
            flush.sum(); g.replay(); flush.sum(); gb.replay()
        torch.cuda.synchronize()
    dur = {}
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA and "reduce_kernel" not in ev.name:
            dur.setdefault(ev.name[:60], []).append(ev.device_time_total)
    print(f"case {ci} {cases[ci]['load']} {cases[ci]['layer']}: e2e ours {statistics.median(ts):.2f}  tiny {statistics.median(tb):.2f}  diff {statistics.median(ts)-statistics.median(tb):.2f}")
    for n, v in dur.items():
        print(f"    {statistics.median(v):7.2f} us x{len(v)}  {n}")
