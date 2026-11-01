# free-sort potential for sliding shapes: each request's window entries [s - 2048 + 1, s) sorted (order-free attention)
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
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
    c = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    d1 = ref.generate_input(**c, device="cuda")
    d2 = dict(d1); pt = d1["page_table"].clone(); seq = d1["seq_lens"].tolist()
    for b in range(pt.shape[0]):
        a0, a1 = max(0, seq[b] - 2047), seq[b]
        pt[b, a0:a1] = torch.sort(pt[b, a0:a1]).values
    d2["page_table"] = pt
    o1 = impl.kernel_fn(d1).float(); o2 = impl.kernel_fn(d2).float()
    err = ((o1 - o2).norm() / o1.norm()).item()
    res = {}
    for nm, d in (("random", d1), ("sorted", d2)):
        g = graph(lambda d=d: impl.kernel_fn(d))
        ts, tb = [], []
        for r in range(40):
            for gg, lst in ((g, ts), (gb, tb)):
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); bb = torch.cuda.Event(enable_timing=True)
                a.record(); gg.replay(); bb.record(); torch.cuda.synchronize(); lst.append(a.elapsed_time(bb) * 1e3)
        res[nm] = statistics.median(ts) - statistics.median(tb)
    print(f"case {ci} {cases[ci]['load']} {cases[ci]['layer']}: random {res['random']:.2f} us, window-sorted {res['sorted']:.2f} us ({100 * (1 - res['sorted'] / res['random']):.1f}% less), out diff {err:.1e}", flush=True)
