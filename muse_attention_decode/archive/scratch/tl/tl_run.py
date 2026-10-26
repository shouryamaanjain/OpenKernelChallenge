import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
names = json.loads(open(sys.argv[3]).read()) if len(sys.argv) > 3 else {}
for ci in [int(x) for x in sys.argv[2].split(",")]:
    case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    data = ref.generate_input(**case, seed=seed, device="cuda")
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    impl.kernel_fn(data); torch.cuda.synchronize()
    # CUDA graph like the judge
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        impl.kernel_fn(data)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        impl.kernel_fn(data)
    runs = []
    for r in range(9):
        flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        P = impl.PH.view(-1, 64).cpu().double()
        P = P[P[:, 0] > 0]
        t0 = P[:, 0].min()
        row = []
        for c in range(64):
            v = P[:, c]; v = v[v > 0]
            row.append(None if v.numel() == 0 else (((v - t0) / 1e3).median().item(), ((v - t0) / 1e3).max().item(), ((v - t0) / 1e3).min().item(), v.numel()))
        runs.append(row)
    print(f"case {ci} ({case.get('layer')}, batch {case['batch']}, q_len {case.get('q_len', 1)}): median over runs of (min / p50 / max over CTAs) us")
    for c in range(64):
        vals = [r[c] for r in runs if r[c] is not None]
        if not vals: continue
        nm = names.get(str(c), str(c))
        print(f"  {c:2d} {nm:22s} min {statistics.median(v[2] for v in vals):6.2f}  p50 {statistics.median(v[0] for v in vals):6.2f}  max {statistics.median(v[1] for v in vals):6.2f}  (n={vals[0][3]})")
