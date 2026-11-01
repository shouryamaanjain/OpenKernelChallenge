# Locality of windowed sorts (host-pre-sorted page tables, kernel sort off): each CTA's whole tiles sorted by page id
# within W windows. usage: winsort.py IMPL   (decode16/32 full, official benchmark cases 3 and 5)
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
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
for ci, nparts in ((3, 16), (5, 8)):
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    d0 = ref.generate_input(**case, seed=seed, device="cuda")
    pt0 = d0["page_table"]; seq = d0["seq_lens"].tolist(); mp = pt0.shape[1]; chunk = -(-mp // nparts)
    variants = [("in-kernel", d0, True), ("random", d0, False)]
    for W in (1, 2, 4, 8):
        pt = pt0.clone()
        for b in range(pt.shape[0]):
            for q in range(nparts):
                a0 = q * chunk
                ns = max(0, min(chunk, seq[b] - a0)) // 64 * 64      # whole tiles of cached keys
                if ns <= 0: continue
                wl = -(-ns // W)
                for w in range(W):
                    s0, s1 = a0 + w * wl, min(a0 + (w + 1) * wl, a0 + ns)
                    if s1 > s0: pt[b, s0:s1] = torch.sort(pt[b, s0:s1]).values
        e = dict(d0); e["page_table"] = pt
        variants.append((f"sorted W={W}", e, False))
    gs = []
    for nm, d, srt in variants:
        m.SORT_L1 = srt
        gs.append((nm, graph(lambda d=d: m.kernel_fn(d))))
    m.SORT_L1 = True
    ts = {nm: [] for nm, _ in gs}; tb = []
    for r in range(40):
        for nm, g in gs + [("base", gb)]:
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            (tb if nm == "base" else ts[nm]).append(a.elapsed_time(b) * 1e3)
    base = statistics.median(tb)
    print(f"{cases[ci]['load']} full: " + "  ".join(f"{nm} {statistics.median(v) - base:.2f}" for nm, v in ts.items()), flush=True)
