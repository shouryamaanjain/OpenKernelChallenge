# Does processing each CTA's keys in page-index bucket order speed up the real kernel? (host-side reorder of the page
# table within each CTA's chunk of positions < s: same key set per chunk -> same output)
import sys, json, importlib.util, torch, statistics, math
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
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
x = torch.zeros(1, device="cuda"); gb = graph(lambda: x.add_(1))
NB = int(sys.argv[3]) if len(sys.argv) > 3 else 64
for ci in [int(v) for v in sys.argv[2].split(",")]:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    d0 = ref.generate_input(**case, seed=seed, device="cuda")
    d1 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d0.items()}
    pt = d1["page_table"]; B, MP = pt.shape
    seq = d1["seq_lens"].tolist()
    total = d1["k_cache"].shape[0]
    nchunk = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    chunk = -(-MP // nchunk)
    for b in range(B):
        for q in range(nchunk):
            lo, hi = q * chunk, min((q + 1) * chunk, seq[b])
            if hi - lo < 2: continue
            SEGK = int(sys.argv[5]) if len(sys.argv) > 5 else 1 << 30
            for slo in range(lo, hi, SEGK):
                shi = min(hi, slo + SEGK)
                seg = pt[b, slo:shi]
                key = (seg.long() * NB // total) * (1 << 24) + torch.arange(shi - slo, device="cuda")
                pt[b, slo:shi] = seg[torch.sort(key).indices]
    o0 = impl.kernel_fn(d0).float(); o1 = impl.kernel_fn(d1).float(); torch.cuda.synchronize()
    print("max rel diff", ((o0 - o1).norm() / o0.norm()).item())
    g0 = graph(lambda: impl.kernel_fn(d0)); g1 = graph(lambda: impl.kernel_fn(d1))
    ts = [[], [], []]
    for rep in range(40):
        for k, g in enumerate([g0, g1, gb]):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); bb = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); bb.record(); torch.cuda.synchronize()
            ts[k].append(a.elapsed_time(bb) * 1e3)
    base = statistics.median(ts[2])
    print(f"{cases[ci]['load']:>10s} {cases[ci]['layer']:8s} original {statistics.median(ts[0]) - base:8.2f}  bucketed(NB={NB}, {nchunk} chunks) {statistics.median(ts[1]) - base:8.2f}", flush=True)
