# per-CTA lean1s phases: which CTA is the critical one (last push), averaged over runs
import sys, json, importlib.util, torch, statistics, collections
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][0].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
ph = torch.zeros(32 * 64, dtype=torch.int64, device="cuda"); impl._module().set_ph(ph)
impl.kernel_fn(data); torch.cuda.synchronize()
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
GHZ = 1.755
last = collections.Counter(); kvlast = collections.Counter(); pv_by_cta = collections.defaultdict(list); push_by_cta = collections.defaultdict(list)
for rep in range(40):
    flush.sum(); torch.cuda.synchronize(); ph.zero_(); flush.sum()
    impl.kernel_fn(data); torch.cuda.synchronize()
    P = ph.view(32, 64).cpu().double()
    g = P[:, 63]; t0 = g.min()
    # convert each CTA's clock stamps to us relative to its own start, then shift by its globaltimer start
    rows = {}
    for c in range(32):
        base = P[c, 0]
        off = (g[c] - t0) / 1e3
        kv = float(max(((P[c, 10 + w] - base) / GHZ / 1e3) for w in range(8)) + off)
        pv = float(max(((P[c, 18 + w] - base) / GHZ / 1e3) for w in range(8)) + off)
        pu = float(max(((P[c, 34 + w] - base) / GHZ / 1e3) for w in range(8)) + off)
        rows[c] = (kv, pv, pu)
        pv_by_cta[c].append(pv); push_by_cta[c].append(pu)
    cl = max(rows, key=lambda c: rows[c][2]); last[cl] += 1
    ck = max(rows, key=lambda c: rows[c][0]); kvlast[ck] += 1
print("last pusher (cta = kh*16 + rank):", last.most_common(6))
print("last K/V landed:", kvlast.most_common(6))
med = {c: statistics.median(push_by_cta[c]) for c in range(32)}
print("median push time per CTA (us), slowest 6:", sorted(((round(v, 2), c) for c, v in med.items()), reverse=True)[:6])
print("median push time, fastest 3:", sorted(((round(v, 2), c) for c, v in med.items()))[:3])
