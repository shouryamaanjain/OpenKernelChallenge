# Per-SM vs GPU-wide locality: host-arranged page tables, kernel sort off. Variants per request row: random | slice-split
# (chunk q holds only pages from address slice q, random order inside) | slice-split sorted | chunk-sorted (lockstep sweep).
# usage: slicesplit.py IMPL CASE NPARTS   (decode cases run with SORT_L1 off)
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ci, nparts = int(sys.argv[2]), int(sys.argv[3])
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
case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
seed = case.pop("seed")
d0 = ref.generate_input(**case, seed=seed, device="cuda")
pt0 = d0["page_table"]; seq = d0["seq_lens"].tolist(); mp = pt0.shape[1]; chunk = -(-mp // nparts)
tp = d0["k_cache"].shape[0]
L = case.get("q_len", 1)
def arrange(mode):
    pt = pt0.clone()
    for b in range(pt.shape[0]):
        n = seq[b] // 64 * 64                      # whole tiles of cached keys (the rest stays in place)
        row = pt[b, :n]
        if mode == "slice":
            sl = (row.long() * nparts) // tp       # address slice of each page
            perm = torch.argsort(sl * (1 << 24) + torch.randperm(n, device=row.device), stable=True)
            pt[b, :n] = row[perm]
        elif mode == "slice_sorted":
            pt[b, :n] = torch.sort(row).values      # sorted row: chunk q ~ slice q AND sorted inside
        elif mode == "chunk_sorted":
            for q in range(nparts):
                a0, a1 = q * chunk, min((q + 1) * chunk, n)
                if a1 > a0: pt[b, a0:a1] = torch.sort(pt[b, a0:a1]).values
    e = dict(d0); e["page_table"] = pt
    return e
variants = [(md, arrange(md)) for md in ("random", "slice", "slice_sorted", "chunk_sorted")]
if L == 1: m.SORT_L1 = False
gs = [(nm, graph(lambda d=d: m.kernel_fn(d))) for nm, d in variants]
ts = {nm: [] for nm, _ in gs}; tb = []
for r in range(30):
    for nm, g in gs + [("base", gb)]:
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b_ = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b_.record(); torch.cuda.synchronize()
        (tb if nm == "base" else ts[nm]).append(a.elapsed_time(b_) * 1e3)
base = statistics.median(tb)
print(f"{cases[ci]['load']} {case['layer']} nparts {nparts}: " + "  ".join(f"{nm} {statistics.median(v) - base:.2f}" for nm, v in ts.items()), flush=True)
