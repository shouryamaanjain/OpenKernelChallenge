# BAL potential in the L2-resident proxy: agentic case vs equal lengths (same mean) -- balproxy.py impl pool
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
pool = int(sys.argv[2])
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
for ci in (9, 11):
    c = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    d1 = ref.generate_input(**c, device="cuda")
    mean = int(d1["seq_lens"].float().mean().item())
    c2 = dict(c); c2.pop("spread", None); c2["ctx"] = mean
    d2 = ref.generate_input(**c2, device="cuda")
    res = {}
    for nm, d in (("agentic", d1), ("equal", d2)):
        pt = d["page_table"]; d["page_table"] = torch.where(pt >= 0, pt % pool, pt)
        g = graph(lambda d=d: impl.kernel_fn(d))
        ts, tb = [], []
        for r in range(30):
            for gg, lst in ((g, ts), (gb, tb)):
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); gg.replay(); b.record(); torch.cuda.synchronize(); lst.append(a.elapsed_time(b) * 1e3)
        res[nm] = statistics.median(ts) - statistics.median(tb)
    print(f"case {ci} pool {pool}: agentic {res['agentic']:.2f} us, equal lengths (mean {mean}) {res['equal']:.2f} us -> {100 * (1 - res['equal'] / res['agentic']):.1f}% less", flush=True)
