# run a lean8s timeline build on benchmark case 6 (cold L2 like the judge); per stamp p50 / max over CTAs of us from CTA start
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
benches = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
case = {k: v for k, v in benches[6].items() if k not in ("load", "weight")}; seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
NC = 64
ph = torch.zeros(NC * 64, dtype=torch.int64, device="cuda")
impl._module().set_ph(ph)
impl.kernel_fn(data); torch.cuda.synchronize()
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
runs = []
for rep in range(40):
    flush.sum(); torch.cuda.synchronize(); ph.zero_(); flush.sum()
    impl.kernel_fn(data); torch.cuda.synchronize()
    runs.append(ph.view(NC, 64).cpu().clone())
# clock rate from globaltimer: stamp 63 (ns) vs 0 (clk) across CTAs is per CTA start only -> use the nominal clock
GHZ = float(sys.argv[2]) if len(sys.argv) > 2 else 1.98
names = [(1, "P landed", 1), (2, "entries", 8), (10, "K/V landed", 8), (18, "sync2", 8), (26, "QK done", 8), (34, "max done", 8),
         (42, "PV done", 8), (50, "merged (push)", 8), (58, "owner rx", 1), (59, "end", 1)]
def stat(idx):
    p50s, maxs = [], []
    for r in runs:
        vals = []
        for c in range(NC):
            t0 = r[c, 0].item()
            for i in idx:
                v = r[c, i].item()
                if v: vals.append((v - t0) / GHZ / 1000)
        if vals: p50s.append(statistics.median(vals)); maxs.append(max(vals))
    return (statistics.median(p50s), statistics.median(maxs)) if p50s else (float("nan"), float("nan"))
for k, nm, n in names:
    a, b = stat(list(range(k, k + n)))
    print(f"{nm:16s} p50 {a:6.2f}  max {b:6.2f} us")
