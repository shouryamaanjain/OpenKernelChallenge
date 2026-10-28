# fl timelines (FL_TL build): per-CTA globaltimer stamps after an L2 flush (H100 globaltimer resolution is coarse, ~256 ns:
# read medians over CTAs). usage (container, GPU lock): python scratch/agent_fl/fl_tl.py layer m "NW,SPC,UPS,R,XM,ESR,SO,OB" [...]
import hashlib, os, sys, statistics, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_fl')
import reference as ref
from flpack import fl_stream, fl_cfg
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
_h = lambda t: hashlib.md5(str(t).encode()).hexdigest()[:10]   # stable extension names (hash() is salted per process)
layer, m = sys.argv[1], int(sys.argv[2])
cfgs = [tuple(int(v) for v in a.split(',')) for a in sys.argv[3:] if a != 'buildonly']
KBL = {"qkv_gate": 128, "pooler": 128, "o": 16}
fll = " ".join(f"X({c[0]}, {c[1]}, {KBL[layer] * c[1] // c[0]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}, {c[6]}, {c[7]}, {c[8] if len(c) > 8 else 0}, {c[9] if len(c) > 9 else 0})" for c in cfgs)
extra = os.environ.get('FLFLAGS', '').split()
ext = load_inline("fltl_" + _h(fll + " ".join(extra)),
                  cpp_sources="void fl_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t base, int64_t cfg);\n"
                              "torch::Tensor fl_tl_get(int64_t n);\nvoid fl_tl_reset();",
                  cuda_sources="#define FL_LIST(X) " + fll + "\n" + open('/work/muse_bf16_proj/src/fl.cu').read(),
                  functions=["fl_run", "fl_tl_get", "fl_tl_reset"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-DFL_TL"] + extra, verbose=False)
if 'buildonly' in sys.argv: sys.exit(0)
dev = 'cuda'
W = ref.generate_weights(ref.WEIGHTS_SEED)
w = W[layer].contiguous(); N, K = w.shape
comp = sub.compress_bf16(w)
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
x = torch.randn((m, K), device=dev).to(torch.bfloat16)
out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
def pct(v, ps=(0, 50, 90, 100)):
    v = sorted(v)
    return "/".join(f"{v[min(len(v) - 1, int(p / 100 * len(v)))]:.2f}" for p in ps)
for c in cfgs:
    NW, SPC, UPS, R, XM, ESR, SO, OB = c[:8]
    st = fl_stream(comp, NW, SPC, UPS, ESR, SO, c[9] if len(c) > 9 else 0).to(dev)
    cfg = fl_cfg(*c)
    G = (N // 16) // SPC
    NS = (KBL[layer] * SPC // NW) // UPS
    for _ in range(3): ext.fl_run(st, x, out, comp["base"], cfg)
    torch.cuda.synchronize()
    acc = {}
    for rep in range(7):
        ext.fl_tl_reset(); FL.sum(); torch.cuda.synchronize()
        ext.fl_run(st, x, out, comp["base"], cfg); torch.cuda.synchronize()
        t = ext.fl_tl_get(G).double()
        t0 = float(t[:, 0].min())
        sm = t[:, 5].long()
        cnt = torch.bincount(sm, minlength=200)
        dbl = cnt[sm] > 1
        rel = lambda k: ((t[:, k] - t0) / 1e3).tolist()
        acc.setdefault("start", []).extend(rel(0))
        for s in range(NS):
            acc.setdefault(f"arr{s}", []).extend(rel(8 + s))
            acc.setdefault(f"iss{s}", []).extend(rel(24 + s))
        acc.setdefault("c0done", []).extend(rel(1))
        acc.setdefault("loop0", []).extend(rel(2))
        acc.setdefault("loopmax", []).extend(rel(6))
        acc.setdefault("bar", []).extend(rel(3))
        acc.setdefault("end", []).extend(rel(4))
        e = (t[:, 4] - t0) / 1e3
        acc.setdefault("end_single", []).extend(e[~dbl].tolist())
        if dbl.any(): acc.setdefault("end_double", []).extend(e[dbl].tolist())
    print(f"== {layer} m={m} fl{c}: G={G} NS={NS} (us from first CTA start; min/med/p90/max over CTAs x 7 runs)")
    for k, v in acc.items():
        print(f"  {k:11s} {pct(v)}")
