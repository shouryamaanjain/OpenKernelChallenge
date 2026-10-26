import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
names = ["start", "rows landed", "idx landed", "prep done", "loop end", "push start", "rx landed", "merged(K=1 end)", "last arriver", "end", "gathers issued", "rows prepped", "patched", "tile0 landed", "tile1 landed", "last tile landed"]
for ci in [int(x) for x in sys.argv[2].split(",")]:
    case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    data = ref.generate_input(**case, seed=seed, device="cuda")
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    impl.kernel_fn(data); torch.cuda.synchronize()
    runs = []
    for r in range(7):
        flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); impl.kernel_fn(data); torch.cuda.synchronize()
        P = impl.PH.view(-1, 16).cpu().double()
        P = P[P[:, 0] > 0]
        t0 = P[:, 0].min()
        row = []
        for c in range(16):
            v = P[:, c]; v = v[v > 0]
            row.append(None if v.numel() == 0 else (((v - t0) / 1e3).median().item(), ((v - t0) / 1e3).max().item(), v.numel()))
        runs.append(row)
    print(f"case {ci} ({case.get('layer')}, batch {case['batch']}): median over runs of (p50 / max over CTAs) us")
    for c in range(16):
        vals = [r[c] for r in runs if r[c] is not None]
        if not vals: continue
        print(f"  {names[c]:16s} p50 {statistics.median(v[0] for v in vals):6.2f}  max {statistics.median(v[1] for v in vals):6.2f}  (n={vals[0][2]})")
