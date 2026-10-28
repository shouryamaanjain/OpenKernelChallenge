# Instruction/constant-cache coldness test: time our replay after (a) flush only, (b) flush + SGLang baseline + flush
# (the judge's alternation), (c) flush + another of our kernels (different template instance) + flush.
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
ref = load("reference", "/work/muse_attention_decode/reference.py")
sub = load("impl0", sys.argv[2])
base = load("baseline", "/work/muse_attention_decode/baseline.py")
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
other = int(sys.argv[3]) if len(sys.argv) > 3 else 9
dother = ref.generate_input(**cases[other], device="cuda")
go = graph(lambda: sub.kernel_fn(dother))
for ci in [int(v) for v in sys.argv[1].split(",")]:
    data = ref.generate_input(**cases[ci], device="cuda")
    g = graph(lambda: sub.kernel_fn(data))
    gbase = graph(lambda: base.kernel_fn(data))
    res = {"flush": [], "base": [], "other": [], "triv": []}
    for rep in range(80):
        for mode in ("flush", "base", "other", "triv"):
            if mode == "base":
                flush.sum(); gbase.replay()
            elif mode == "other":
                flush.sum(); go.replay()
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); (gb if mode == "triv" else g).replay(); b.record(); torch.cuda.synchronize()
            res[mode].append(a.elapsed_time(b) * 1e3)
    t0 = statistics.median(res["triv"])
    print(f"{cases[ci]['load']:>10s} {cases[ci]['layer']:8s} flush-only {statistics.median(res['flush']) - t0:7.2f}"
          f"  after-sglang {statistics.median(res['base']) - t0:7.2f}  after-other {statistics.median(res['other']) - t0:7.2f}", flush=True)
