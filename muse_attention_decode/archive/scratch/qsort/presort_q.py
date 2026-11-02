# attn8q (verify16/32 full) sorted-gather proxy: each CTA chunk's whole tiles below the length are reordered by page
# index offline (timing only; outputs are wrong). Variants: unsorted | full sort | B buckets (top bits) | first U tiles unsorted.
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
def load(path, name, **kw):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for k, v in kw.items(): setattr(m, k, v)
    return m
m = load(sys.argv[2], "imp", Q_BAL=False)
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
    K, C = m._split(B, cfg["q_len"], cfg, MP, cfg["num_kv_heads"] // 2)
    chunk = -(-MP // (K * C))
    tp = data["k_cache"].shape[0]
    seq = data["seq_lens"].tolist()
    def presort(mode, U=0):
        srt = pt.clone()
        for b in range(B):
            for q in range(K * C):
                lo, hi = q * chunk + 64 * U, min((q + 1) * chunk, seq[b])
                hi = lo + (hi - lo) // 64 * 64 if hi > lo else hi
                if hi - lo > 1:
                    seg = srt[b, lo:hi]
                    key = seg.long() if mode == 0 else (seg.long() * mode) // tp
                    srt[b, lo:hi] = seg[torch.sort(key, stable=True).indices]
        return srt
    variants = [("unsorted", pt), ("sorted", presort(0)), ("16 buckets", presort(16)), ("64 buckets", presort(64)), ("sorted U=8", presort(0, 8))]
    gs = []
    for name, ptab in variants:
        d = dict(data); d["page_table"] = ptab
        gs.append((name, graph(lambda d=d: m.kernel_fn(d))))
    ts = [[] for _ in gs]; tb = []
    for rep in range(20):
        order = list(range(len(gs))) if rep % 2 == 0 else list(reversed(range(len(gs))))
        for k in order + [-1]:
            g = gs[k][1] if k >= 0 else gb
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b_ = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b_.record(); torch.cuda.synchronize()
            (ts[k] if k >= 0 else tb).append(a.elapsed_time(b_) * 1e3)
    base = statistics.median(tb)
    print(f"{cases[ci]['load']:>10s} {cases[ci]['layer']} K={K} C={C} chunk={chunk}: " + "  ".join(f"{n}: {statistics.median(t) - base:7.2f}" for (n, _), t in zip(gs, ts)), flush=True)
print("DONE")
