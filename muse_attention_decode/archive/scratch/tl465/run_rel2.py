# per-CTA stamps relative to the CTA's own stamp 0 (clock64 is per SM): run_rel.py impl.py case names.json
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
names = json.loads(open(sys.argv[3]).read())
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
for kv in sys.argv[4:]:
    kk, vv = kv.split("=", 1); setattr(impl, kk, eval(vv))
impl.kernel_fn(data); torch.cuda.synchronize()
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
res = {}
for r in range(9):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); impl.kernel_fn(data); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double(); P = P[P[:, 0] > 0]
    for c in names:
        ci = int(c)
        v = P[:, ci]; ok = v > 0
        d = ((v[ok] - P[ok, 0]) / 1.755e3).tolist()   # us at ~1.755 GHz
        if d: res.setdefault(c, []).append(sorted(d))
def q(v, f): return v[min(len(v) - 1, int(f * len(v)))]
for c, runs in sorted(res.items(), key=lambda kv: statistics.median(statistics.median(r) for r in kv[1])):
    print(f"  {c:>2s} {names[c]:16s} " + "  ".join(f"{statistics.median(q(r, f) for r in runs):6.2f}" for f in (0, 0.1, 0.5, 0.9, 1.0)) + f"  n={len(runs[0])}")
