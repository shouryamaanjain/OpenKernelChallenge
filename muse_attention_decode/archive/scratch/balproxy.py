# Balance potential of the batched full-attention shapes: agentic lengths (mean ctx, chunks sized for ctx*1.075) vs every
# request at the longest length (same page-table width, so the same chunks): if the second costs little more, the
# agentic case leaves ~7% of its CTA time idle.
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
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
for ci in [int(v) for v in sys.argv[2].split(",")]:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    d_ag = ref.generate_input(**case, seed=seed, device="cuda")
    longest = ref._longest(case["ctx"], case["spread"])
    c2 = dict(case); c2["spread"] = "fixed"; c2["ctx"] = longest
    d_fx = ref.generate_input(**c2, seed=seed, device="cuda")
    assert d_fx["page_table"].shape == d_ag["page_table"].shape, (d_fx["page_table"].shape, d_ag["page_table"].shape)
    gs = {"agentic": graph(lambda: impl.kernel_fn(d_ag)), "all longest": graph(lambda: impl.kernel_fn(d_fx))}
    ts = {k: [] for k in gs}; tb = []
    for rep in range(30):
        for k, g in list(gs.items()) + [("b", gb)]:
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            (ts[k] if k != "b" else tb).append(a.elapsed_time(b) * 1e3)
    base = statistics.median(tb)
    tok_ag = int(d_ag["seq_lens"].sum()); tok_fx = int(d_fx["seq_lens"].sum())
    t_ag = statistics.median(ts["agentic"]) - base; t_fx = statistics.median(ts["all longest"]) - base
    print(f"{cases[ci]['load']:>10s} {cases[ci]['layer']}: agentic {t_ag:7.2f} us ({tok_ag} keys)  all-longest {t_fx:7.2f} us ({tok_fx} keys)"
          f"  time ratio {t_fx / t_ag:.3f}  work ratio {tok_fx / tok_ag:.3f}")
