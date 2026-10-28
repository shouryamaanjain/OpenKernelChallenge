# Balance potential: the same kernel on the agentic case vs a fixed-length case with the same mean length (all CTAs of
# every request then get ~mean/parts keys instead of the max-length chunk). balproxy2.py cases impl
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[2]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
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
    seed = case.pop("seed")
    d1 = ref.generate_input(**case, seed=seed, device="cuda")
    mean = int(d1["seq_lens"].float().mean().item())
    case2 = dict(case); case2["spread"] = "fixed"; case2["ctx"] = mean
    d2 = ref.generate_input(**case2, seed=seed, device="cuda")
    gs = [graph(lambda: m.kernel_fn(d1)), graph(lambda: m.kernel_fn(d2))]
    ts = [[], []]; tb = []
    for rep in range(30):
        for k, g in enumerate(gs + [gb]):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            (ts[k] if k < 2 else tb).append(a.elapsed_time(b) * 1e3)
    base = statistics.median(tb)
    k1, k2 = d1["seq_lens"].sum().item(), d2["seq_lens"].sum().item()
    t1, t2 = statistics.median(ts[0]) - base, statistics.median(ts[1]) - base
    print(f"{cases[ci]['load']:>10s} {cases[ci]['layer']}: agentic {t1:8.2f} us ({k1} keys, max {d1['seq_lens'].max().item()})  fixed@mean {t2:8.2f} us ({k2} keys)  per-key ratio {(t2 / k2) / (t1 / k1):.3f}", flush=True)
print("DONE")
