# balance potential: agentic vs equal lengths (same mean) for given cases: eqlen.py impl cases
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py"); ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device="cuda"); gb = graph(lambda: x.add_(1))
for ci in [int(v) for v in sys.argv[2].split(",")]:
    c = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}; seed = c.pop("seed")
    d1 = ref.generate_input(**c, seed=seed, device="cuda")
    mean = int(d1["seq_lens"].float().mean().item())
    c2 = dict(c); c2["spread"] = "fixed"; c2["ctx"] = mean
    d2 = ref.generate_input(**c2, seed=seed, device="cuda")
    g1 = graph(lambda: m.kernel_fn(d1)); g2 = graph(lambda: m.kernel_fn(d2))
    t1, t2, tb = [], [], []
    for r in range(40):
        for k, g in ((0, g1), (1, g2), (2, gb)):
            flush.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize(); (t1, t2, tb)[k].append(a.elapsed_time(b) * 1e3)
    base = statistics.median(tb)
    print(f"case {ci}: agentic {statistics.median(t1) - base:.2f}  equal(mean {mean}) {statistics.median(t2) - base:.2f}")
