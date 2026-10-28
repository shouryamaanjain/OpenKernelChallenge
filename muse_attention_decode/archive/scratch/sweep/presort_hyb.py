# Overlapped-sort proxy: each CTA chunk's first U tiles stay in position order, the rest is bucket-sorted offline
# (kernel's own 3-stage bucket width); timed with SORT_L1=False vs the in-kernel sort. presort_hyb.py cases impl U1,U2,..
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
def load(path, name, **kw):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for k, v in kw.items(): setattr(m, k, v)
    return m
m_srt = load(sys.argv[2], "imp_srt")
m_uns = load(sys.argv[2], "imp_uns", SORT_L1=False)
Us = [int(u) for u in sys.argv[3].split(",")]
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device="cuda")
gb = graph(lambda: x.add_(1))
for ci in [int(v) for v in sys.argv[1].split(",")]:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    data = ref.generate_input(**case, seed=seed, device="cuda")
    cfg = data["config"]; pt = data["page_table"]; B, MP = pt.shape
    K, C = m_srt._split(B, cfg["q_len"], cfg, MP, cfg["num_kv_heads"] // 2)
    chunk = -(-MP // (K * C))
    tp = data["k_cache"].shape[0]; sh = 0
    while (tp >> sh) >= 256: sh += 1
    seq = data["seq_lens"].tolist()
    variants = [("insort", m_srt, pt), ("unsorted", m_uns, pt)]
    for U in [0] + Us:
        srt = pt.clone()
        for b in range(B):
            for q in range(K * C):
                lo, hi = q * chunk + 64 * U, min((q + 1) * chunk, seq[b])
                hi = lo + (hi - lo) // 64 * 64 if hi > lo else hi   # whole tiles only (the kernel's partial tile keeps order)
                if hi - lo > 1:
                    seg = srt[b, lo:hi]
                    srt[b, lo:hi] = seg[torch.sort((seg >> sh).long(), stable=True).indices]
        variants.append((f"pre U={U}", m_uns, srt))
    gs = []
    for name, m, ptab in variants:
        d = dict(data); d["page_table"] = ptab
        gs.append((name, graph(lambda m=m, d=d: m.kernel_fn(d))))
    ts = [[] for _ in gs]; tb = []
    for rep in range(30):
        for k, (_, g) in enumerate(gs + [("triv", gb)]):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b_ = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b_.record(); torch.cuda.synchronize()
            (ts[k] if k < len(gs) else tb).append(a.elapsed_time(b_) * 1e3)
    base = statistics.median(tb)
    print(f"{cases[ci]['load']:>10s} K={K} C={C} chunk={chunk} sh={sh}: " + "  ".join(f"{n}: {statistics.median(t) - base:7.2f}" for (n, _), t in zip(gs, ts)), flush=True)
print("DONE")
