# HS overhead vs order: decode full with host pre-bucketed (256-bucket, stable, per CTA chunk) page tables, run with the
# hidden sort ON (SORT_L1 True: the in-kernel sort re-sorts an already sorted chunk -> same order as the host's) and OFF.
# hsproxy.py impl case nparts reps
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci, nparts, reps = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
for kv in filter(None, (sys.argv[5] if len(sys.argv) > 5 else "").split("|")):
    k, v = kv.split("=", 1); setattr(impl, k, eval(v))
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
sh = 0
while (tp >> sh) >= 256: sh += 1
pts = pt0.clone()
for b in range(pts.shape[0]):
    for q in range(nparts):
        a0, a1 = q * chunk, min((q + 1) * chunk, seq[b])
        if a1 > a0:
            seg = pts[b, a0:a1]
            key = (seg >> sh).long() * (1 << 22) + torch.arange(seg.numel(), device=seg.device)
            pts[b, a0:a1] = seg[torch.argsort(key)]
ref_out = None
graphs = {}
for hs in (True, False):
    for nm, pt in (("random", pt0), ("pre256", pts)):
        impl.SORT_L1 = hs
        d = dict(d0); d["page_table"] = pt
        o = impl.kernel_fn(d).float(); torch.cuda.synchronize()
        if ref_out is None: ref_out = o
        err = ((o - ref_out).norm() / ref_out.norm()).item()
        graphs[(hs, nm)] = (graph(lambda d=d: impl.kernel_fn(d)), err)
res = {k: [] for k in graphs}
base = []
for r in range(reps):
    for k, (g, _) in graphs.items():
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); bb = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); bb.record(); torch.cuda.synchronize(); res[k].append(a.elapsed_time(bb) * 1e3)
    flush.sum()
    a = torch.cuda.Event(enable_timing=True); bb = torch.cuda.Event(enable_timing=True)
    a.record(); gb.replay(); bb.record(); torch.cuda.synchronize(); base.append(a.elapsed_time(bb) * 1e3)
b0 = statistics.median(base)
print(f"case {ci} nparts {nparts}: " + "  ".join(f"HS={'on' if k[0] else 'off'} {k[1]} {statistics.median(v) - b0:.2f} (err {graphs[k][1]:.1e})" for k, v in res.items()), flush=True)
