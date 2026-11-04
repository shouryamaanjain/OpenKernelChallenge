# run a lean1s timeline build on benchmark case 0 (cold L2 like the judge), print per-stamp p50/max over CTAs (us from CTA start)
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
benches = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
case = {k: v for k, v in benches[0].items() if k not in ("load", "weight")}
seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
import os
FOLD = int(os.environ.get("FOLD", "0"))
if FOLD:
    pt = data["page_table"]
    data["page_table"] = torch.where(pt >= 0, pt % FOLD, pt)
ph = torch.zeros(32 * 64, dtype=torch.int64, device="cuda")
impl._module().set_ph(ph)
impl.kernel_fn(data); torch.cuda.synchronize()
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
import importlib.util as _u
_sp = _u.spec_from_file_location("warmer_mod", "/work/muse_attention_decode/scratch/coresid/warmer_mod.py")
COLD = int(os.environ.get("COLD", "0"))
if COLD:
    from torch.utils.cpp_extension import load_inline
    _ev = load_inline("attn_warmer_probe_v1", cpp_sources="void run(torch::Tensor chain, torch::Tensor out, torch::Tensor st, int64_t warmer); void evict(torch::Tensor out);",
                      cuda_sources=open("/work/muse_attention_decode/scratch/coresid/warmer_src.cu").read(), functions=["run", "evict"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    _evo = torch.zeros(4, dtype=torch.float32, device="cuda")
GHZ = float(sys.argv[2]) if len(sys.argv) > 2 else 1.755
names = {1: "P", 2: "ent w0-7", 44: "sincos w0-3", 48: "issued w0-3", 52: "kr0 w0-3", 56: "vr1(after kr0) w0-3", 10: "kv w0-7", 18: "pv w0-7", 26: "merged w0-7", 34: "pushed w0-7", 42: "rx(owner)", 43: "end"}
runs = []
for rep in range(30):
    flush.sum(); torch.cuda.synchronize()
    ph.zero_()
    if COLD: _ev.evict(_evo)
    flush.sum()
    impl.kernel_fn(data); torch.cuda.synchronize()
    runs.append(ph.view(32, 64).cpu().clone())
# per stamp: per CTA (t - t0) / GHz, p50 over runs of per-run p50 / max over CTAs
def stat(idx_list):
    p50s, maxs = [], []
    for r in runs:
        vals = []
        for c in range(32):
            t0 = r[c, 0].item()
            for i in idx_list:
                v = r[c, i].item()
                if v: vals.append((v - t0) / GHZ / 1000)
        if vals:
            p50s.append(statistics.median(vals)); maxs.append(max(vals))
    return statistics.median(p50s) if p50s else float("nan"), statistics.median(maxs) if maxs else float("nan")
for k, nm in names.items():
    idx = [k + w for w in range(8)] if "w0-7" in nm else ([k + w for w in range(4)] if "w0-3" in nm else [k])
    a, b = stat(idx)
    print(f"{nm:14s} p50 {a:6.3f}  max {b:6.3f} us")
# CTA start spread (globaltimer)
sp = [ (r[:, 63].max() - r[:, 63].min()).item() / 1000 for r in runs]
print("CTA start spread (globaltimer) p50 %.3f us" % statistics.median(sp))
