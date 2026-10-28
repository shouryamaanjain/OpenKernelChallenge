# Sliding-window "free sort" calibration: each request's cached window entries [s-W+1.., s) sorted by row (test only; the
# attended set is unchanged, cached keys carry their RoPE) -> does address order speed up the batched sliding bursts?
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[2]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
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
for ci in [int(v) for v in sys.argv[1].split(",")]:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
    cfg = data["config"]; W = cfg["window"]; pt = data["page_table"]
    srt = pt.clone(); seq = data["seq_lens"].tolist()
    for b in range(pt.shape[0]):
        lo, hi = max(0, seq[b] - W + 1), seq[b]
        seg = srt[b, lo:hi]; srt[b, lo:hi] = torch.sort(seg).values
    out = []
    for lname, ptab in (("orig", pt), ("sorted", srt), ("orig", pt), ("sorted", srt)):
        d = dict(data); d["page_table"] = ptab
        g = graph(lambda d=d: impl.kernel_fn(d))
        ts, tb = [], []
        for rep in range(40):
            for which, gr in (("k", g), ("b", gb)):
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); b_ = torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b_.record(); torch.cuda.synchronize()
                (ts if which == "k" else tb).append(a.elapsed_time(b_) * 1e3)
        out.append(f"{lname}: {statistics.median(ts) - statistics.median(tb):.2f}")
    print(f"{cases[ci]['load']:>10s} {cases[ci]['layer']:8s} " + "  ".join(out), flush=True)
print("DONE")
