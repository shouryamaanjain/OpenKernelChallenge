# clock64 timeline: slot 0 = globaltimer at start, slot 62 = clock64 at start, slot 63 = smid+1, others clock64.
# usage: tl_run_ck.py impl.py cases names.json [judge|solo] [GHz]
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
ghz = float(sys.argv[5]) if len(sys.argv) > 5 else 1.755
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
    for r in range(15):
        if mode == "judge":
            g.replay(); flush.sum(); gb.replay()
        if mode == "twice":
            flush.sum(); impl.PH.zero_(); g.replay(); g.replay(); torch.cuda.synchronize()
        elif mode == "codewarm":
            flush.sum(); impl.PH.zero_(); gB.replay(); impl.PH.zero_(); g.replay(); torch.cuda.synchronize()
        else:
            flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        P = impl.PH.view(-1, 64).cpu().double()
        P = P[P[:, 0] > 0]
        gt0 = P[:, 0] - P[:, 0].min()
        row = []
        for c in range(1, 62):
            v = P[:, c]; ok = v > 0
            if ok.sum() == 0: row.append(None); continue
            t = gt0[ok] / 1e3 + (v[ok] - P[ok, 62]) / ghz / 1e3
            row.append((t.median().item(), t.max().item(), t.min().item(), int(ok.sum())))
        runs.append(row)
    print(f"[{mode}] case {ci} ({case.get('layer')}, batch {case['batch']}, q_len {case.get('q_len', 1)}): clock64 phases, median over runs of (min / p50 / max over CTAs) us")
    order = sorted(range(61), key=lambda c: statistics.median([r[c][0] for r in runs if r[c] is not None]) if any(r[c] is not None for r in runs) else 1e9)
    for c in order:
        vals = [r[c] for r in runs if r[c] is not None]
        if not vals: continue
        nm = names.get(str(c + 1), str(c + 1))
        print(f"  {c+1:2d} {nm:22s} min {statistics.median(v[2] for v in vals):6.2f}  p50 {statistics.median(v[0] for v in vals):6.2f}  max {statistics.median(v[1] for v in vals):6.2f}  (n={vals[0][3]})")
