# Time our own kernel_fn on one benchmark case under different page-table layouts of the attended window
# (same graph, page_table rewritten in place between replays; outputs are not checked -- timing only).
# usage: python pglayout.py impl.py case_idx groups_per_request [reps]
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci, G = int(sys.argv[2]), int(sys.argv[3]); R = int(sys.argv[4]) if len(sys.argv) > 4 else 40
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
for k, v in data.items():
    if torch.is_tensor(v): print(k, tuple(v.shape), v.dtype)
pt = data["page_table"]; sl = data["seq_lens"].long().cpu(); B = pt.shape[0]
L = case.get("q_len", 1); W = 2048
npages = data["k_cache"].shape[0]
print("pages", npages, "B", B, "L", L, "groups", G)
orig = pt.clone()
gen = torch.Generator().manual_seed(1)
def window(b):   # cached positions attended by request b (sliding: [s + L - W, s))
    s = int(sl[b]); return max(0, s + L - W), s
def build(mode):
    t = orig.clone().cpu()
    slices = torch.randperm(npages, generator=gen)   # pool order for random draws
    used = torch.zeros(npages, dtype=torch.bool)
    for b in range(B):
        lo, hi = window(b); n = hi - lo; per = (n + G - 1) // G
        for gi in range(G):
            a, e = lo + gi * per, min(hi, lo + (gi + 1) * per)
            if a >= e: continue
            m = e - a
            if mode == "sorted":
                t[b, a:e] = torch.sort(t[b, a:e])[0]
            elif mode in ("bucket", "bucket_sorted"):
                s0, s1 = gi * npages // G, (gi + 1) * npages // G
                cand = torch.randperm(s1 - s0, generator=gen) + s0
                cand = cand[~used[cand]][:m]; used[cand] = True
                t[b, a:e] = torch.sort(cand)[0] if mode == "bucket_sorted" else cand
            elif mode == "contig":
                base = (b * G + gi) * per
                t[b, a:e] = torch.arange(base, base + m)
    return t.to(pt.device)
modes = ["random", "sorted", "bucket", "bucket_sorted", "contig"]
tabs = {m: (orig.clone() if m == "random" else build(m)) for m in modes}
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device="cuda")
gb = graph(lambda: x.add_(1))
g = graph(lambda: impl.kernel_fn(data))
ts = {m: [] for m in modes}; tb = []
for rep in range(R):
    for m in modes + ["_base"]:
        if m != "_base": pt.copy_(tabs[m])
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        a.record(); (gb if m == "_base" else g).replay(); e.record(); torch.cuda.synchronize()
        (tb if m == "_base" else ts[m]).append(a.elapsed_time(e) * 1e3)
base = statistics.median(tb)
print(f"{case.get('batch')} q_len {L} layer {case.get('layer')}")
for m in modes: print(f"  {m:14s} {statistics.median(ts[m]) - base:7.2f}")
