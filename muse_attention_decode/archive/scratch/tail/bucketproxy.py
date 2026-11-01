# Locality of COARSE bucket orders for decode full: each CTA chunk's entries stably sorted by (page >> shift) for NB
# buckets (offline, test only), the kernel run with SORT_L1 off (position order) -> loop rate vs bucket count.
# bucketproxy.py impl case nparts NB1,NB2,...
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
impl.SORT_L1 = False
ci, nparts = int(sys.argv[2]), int(sys.argv[3])
nbs = [int(x) for x in sys.argv[4].split(",")]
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
c = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
d0 = ref.generate_input(**c, device="cuda")
pt0 = d0["page_table"]; seq = d0["seq_lens"].tolist(); mp = pt0.shape[1]; chunk = -(-mp // nparts)
tp = d0["k_cache"].shape[0]
variants = [("random", pt0)]
for nb in nbs:
    sh = 0
    while (tp >> sh) >= nb: sh += 1
    pt = pt0.clone()
    for b in range(pt.shape[0]):
        for q in range(nparts):
            a0, a1 = q * chunk, min((q + 1) * chunk, seq[b])
            if a1 > a0:
                seg = pt[b, a0:a1]
                key = (seg >> sh).long() * (1 << 22) + torch.arange(seg.numel(), device=seg.device)   # stable
                pt[b, a0:a1] = seg[torch.argsort(key)]
    variants.append((f"{nb} buckets", pt))
res = {}
for nm, pt in variants:
    d = dict(d0); d["page_table"] = pt
    g = graph(lambda d=d: impl.kernel_fn(d))
    ts, tb = [], []
    for r in range(25):
        for gg, lst in ((g, ts), (gb, tb)):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); bb = torch.cuda.Event(enable_timing=True)
            a.record(); gg.replay(); bb.record(); torch.cuda.synchronize(); lst.append(a.elapsed_time(bb) * 1e3)
    res[nm] = statistics.median(ts) - statistics.median(tb)
print(f"case {ci} (no in-kernel sort): " + "  ".join(f"{k} {v:.2f}" for k, v in res.items()), flush=True)
