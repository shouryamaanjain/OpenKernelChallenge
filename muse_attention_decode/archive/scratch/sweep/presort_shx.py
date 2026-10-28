# "Free sort" calibration: each CTA's chunk of page-table entries (positions < s) bucket-sorted offline (test only),
# then the unmodified kernel timed on it vs the original table. presort.py cases impl[:K=V|...] ...
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
impls = []
for k, arg in enumerate(sys.argv[2:]):
    path, _, sets = arg.partition(":")
    spec = importlib.util.spec_from_file_location(f"impl{k}", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for kv in filter(None, sets.split("|")):
        kk, vv = kv.split("=", 1); setattr(m, kk, eval(vv))
    impls.append((arg.split("/")[-1], m))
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
    m0 = impls[0][1]
    K, C = m0._split(B, cfg["q_len"], cfg, MP, cfg["num_kv_heads"] // 2)
    chunk = -(-MP // (K * C))
    tp = data["k_cache"].shape[0]; sh = 0
    while (tp >> sh) >= 32: sh += 1
    sh += int(__import__("os").environ.get("SHX", "0"))
    srt = pt.clone()
    seq = data["seq_lens"].tolist()
    for b in range(B):
        for q in range(K * C):
            lo, hi = q * chunk, min((q + 1) * chunk, seq[b])
            if hi - lo > 1:
                seg = srt[b, lo:hi]
                srt[b, lo:hi] = seg[torch.sort((seg >> sh).long(), stable=True).indices]
    for lname, ptab in (("orig", pt), ("presorted", srt)):
        d = dict(data); d["page_table"] = ptab
        gs = [graph(lambda m=m, d=d: m.kernel_fn(d)) for _, m in impls]
        ts = [[] for _ in impls]; tb = []
        for rep in range(30):
            for k, g in enumerate(gs + [gb]):
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); b_ = torch.cuda.Event(enable_timing=True)
                a.record(); g.replay(); b_.record(); torch.cuda.synchronize()
                (ts[k] if k < len(gs) else tb).append(a.elapsed_time(b_) * 1e3)
        base = statistics.median(tb)
        print(f"{cases[ci]['load']:>10s} {cfg['window'] and 'sliding' or 'full':8s} K={K} C={C} {lname:10s} " + "  ".join(f"{n}: {statistics.median(t) - base:7.2f}" for (n, _), t in zip(impls, ts)), flush=True)
print("DONE")
