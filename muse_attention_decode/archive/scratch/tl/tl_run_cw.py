# Timeline runner, judge-like: between our stamped replays, a flush, the SGLang baseline replay, a flush (as the judge
# alternates the two sides, each after an L2 flush). usage: tl_run_j.py impl.py cases names.json [solo|judge]
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
spec = importlib.util.spec_from_file_location("base", "/work/muse_attention_decode/baseline.py")
base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
names = json.loads(open(sys.argv[3]).read()) if len(sys.argv) > 3 else {}
mode = sys.argv[4] if len(sys.argv) > 4 else "judge"
def graph(fn, data):
    fn(data); torch.cuda.synchronize()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(data)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn(data)
    torch.cuda.synchronize()
    return g
for ci in [int(x) for x in sys.argv[2].split(",")]:
    case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    data = ref.generate_input(**case, seed=seed, device="cuda")
    data2 = ref.generate_input(**case, seed=seed, device="cuda")
    dataB = ref.generate_input(**case, seed=seed + 1, device="cuda")
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    g = graph(impl.kernel_fn, data)
    gb = graph(base.kernel_fn, data2)
    gB = graph(impl.kernel_fn, dataB)
    runs = []
    for r in range(11):
        if mode == "judge":
            g.replay(); flush.sum(); gb.replay()
        if mode == "codewarm":
            flush.sum(); gB.replay(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        else:
            flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        P = impl.PH.view(-1, 64).cpu().double()
        P = P[P[:, 0] > 0]
        if r == 0 and (P[:, 63] > 0).any():
            sms = P[:, 63].long().tolist()
            from collections import Counter
            cnt = Counter(sms)
            print('SM ids (CTA order):', [x - 1 for x in sms[:40]], ' CTAs per SM histogram:', Counter(cnt.values()))
        P[:, 63] = 0
        t0 = P[:, 0].min()
        row = []
        for c in range(64):
            v = P[:, c]; v = v[v > 0]
            row.append(None if v.numel() == 0 else (((v - t0) / 1e3).median().item(), ((v - t0) / 1e3).max().item(), ((v - t0) / 1e3).min().item(), v.numel()))
        runs.append(row)
    print(f"[{mode}] case {ci} ({case.get('layer')}, batch {case['batch']}, q_len {case.get('q_len', 1)}): median over runs of (min / p50 / max over CTAs) us")
    for c in range(64):
        vals = [r[c] for r in runs if r[c] is not None]
        if not vals: continue
        nm = names.get(str(c), str(c))
        print(f"  {c:2d} {nm:22s} min {statistics.median(v[2] for v in vals):6.2f}  p50 {statistics.median(v[0] for v in vals):6.2f}  max {statistics.median(v[1] for v in vals):6.2f}  (n={vals[0][3]})")
