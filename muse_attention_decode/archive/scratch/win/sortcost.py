# Cost split of the in-kernel hidden sort (decode32/16 full): random / pre-sorted page tables x kernel sort off / on
# (on a pre-sorted table the in-kernel sort leaves the order unchanged -> P1 - P0 = pure machinery overhead).
# usage: sortcost.py IMPL [K=V ...]  (knobs applied for the 'sort on' variants)
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
knobs = [kv.split("=", 1) for kv in sys.argv[2:]]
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
def setk(on):
    m.SORT_L1 = on
    for k, v in knobs: setattr(m, k, eval(v) if on else getattr(m, "_dflt_" + k))
for k, _ in knobs: setattr(m, "_dflt_" + k, getattr(m, k))
for ci, nparts in ((3, 16), (5, 8)):
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    d0 = ref.generate_input(**case, seed=seed, device="cuda")
    pt0 = d0["page_table"]; seq = d0["seq_lens"].tolist(); mp = pt0.shape[1]; chunk = -(-mp // nparts)
    pt = pt0.clone()
    for b in range(pt.shape[0]):
        for q in range(nparts):
            a0 = q * chunk; ns = max(0, min(chunk, seq[b] - a0)) // 64 * 64
            if ns > 0: pt[b, a0:a0 + ns] = torch.sort(pt[b, a0:a0 + ns]).values
    dp = dict(d0); dp["page_table"] = pt
    variants = [("R0 random/off", d0, False), ("R1 random/on", d0, True), ("P0 sorted/off", dp, False), ("P1 sorted/on", dp, True)]
    gs = []
    for nm, d, on in variants:
        setk(on); gs.append((nm, graph(lambda d=d: m.kernel_fn(d))))
    setk(True)
    ts = {nm: [] for nm, _ in gs}; tb = []
    for r in range(40):
        for nm, g in gs + [("base", gb)]:
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            (tb if nm == "base" else ts[nm]).append(a.elapsed_time(b) * 1e3)
    base = statistics.median(tb)
    print(f"{cases[ci]['load']} full {sys.argv[2:]}: " + "  ".join(f"{nm} {statistics.median(v) - base:.2f}" for nm, v in ts.items()), flush=True)
