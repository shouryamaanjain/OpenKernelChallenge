# clock64 per-CTA timeline (us since each CTA's own start, 1.98 GHz): tl_clk.py impl case names.json
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
names = json.loads(open(sys.argv[3]).read())
for ci in [int(x) for x in sys.argv[2].split(",")]:
    case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    pt = data["page_table"]; data["page_table"] = torch.where(pt >= 0, pt % 150000, pt)
    impl.kernel_fn(data); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): impl.kernel_fn(data)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g): impl.kernel_fn(data)
    runs = []
    for r in range(9):
        flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        P = impl.PH.view(-1, 64).cpu().double(); P = P[P[:, 0] > 0]
        rel = (P - P[:, :1]) / 1980.0
        row = {}
        for c in range(64):
            m = P[:, c] > 0
            if m.any(): v = rel[m, c]; row[c] = (v.min().item(), v.median().item(), v.max().item(), int(m.sum()))
        runs.append(row)
    print(f"case {ci}: per-CTA us since own start (min/p50/max)")
    for c in sorted(set().union(*[r.keys() for r in runs])):
        vals = [r[c] for r in runs if c in r]
        print(f"  {c:2d} {names.get(str(c), str(c)):24s} {statistics.median(v[0] for v in vals):7.3f} {statistics.median(v[1] for v in vals):7.3f} {statistics.median(v[2] for v in vals):7.3f}")
