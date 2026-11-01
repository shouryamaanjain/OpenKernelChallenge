# Sorted-gather potential for attn8q: page table sorted within each CTA chunk (max_pages-based chunks, K*C per request),
# cached keys only (positions < s); attention is order-free. sortproxy.py impl nparts16 nparts32
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
NP = {9: int(sys.argv[2]), 11: int(sys.argv[3])}
WIN = int(sys.argv[4])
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
    d2 = dict(d1); pt = d1["page_table"].clone(); seq = d1["seq_lens"].tolist()
    mp = pt.shape[1]; chunk = -(-mp // NP[ci])
    for b in range(pt.shape[0]):
        for q in range(NP[ci]):
            a0, a1 = q * chunk, min((q + 1) * chunk, seq[b])
            for w0 in range(a0, a1, WIN):
                w1 = min(w0 + WIN, a1)
                pt[b, w0:w1] = torch.sort(pt[b, w0:w1]).values
    d2["page_table"] = pt
    o1 = impl.kernel_fn(d1).float(); o2 = impl.kernel_fn(d2).float()
    err = ((o1 - o2).norm() / o1.norm()).item()
    res = {}
    for nm, d in (("random", d1), ("sorted", d2)):
        g = graph(lambda d=d: impl.kernel_fn(d))
        ts, tb = [], []
        for r in range(30):
            for gg, lst in ((g, ts), (gb, tb)):
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); bb = torch.cuda.Event(enable_timing=True)
                a.record(); gg.replay(); bb.record(); torch.cuda.synchronize(); lst.append(a.elapsed_time(bb) * 1e3)
        res[nm] = statistics.median(ts) - statistics.median(tb)
    print(f"case {ci}: random {res['random']:.2f} us, chunk-sorted {res['sorted']:.2f} us ({100 * (1 - res['sorted'] / res['random']):.1f}% less), out diff {err:.1e}", flush=True)
