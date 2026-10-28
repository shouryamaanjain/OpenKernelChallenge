# fl ablations (diagnostic builds, inexact) timed in one loop with the exact build and the matching pure TMA ring.
# usage (container, GPU lock): python scratch/agent_fl/ablate.py layer m "NW,SPC,UPS,R,XM,ESR,SO,OB" abl1,abl2,...
#   env RING: "A,B,C,ctas,nper,so" of the reference rp::tma ring
import hashlib, os, sys, statistics, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_fl')
import reference as ref
from flpack import fl_stream, fl_cfg
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
_h = lambda t: hashlib.md5(str(t).encode()).hexdigest()[:10]   # stable extension names (hash() is salted per process)
layer, m = sys.argv[1], int(sys.argv[2])
cfgs = [tuple(int(v) for v in a.split(',')) for a in sys.argv[3].split(';')]
abls = [int(v) for v in sys.argv[4].split(',')]
KBL = {"qkv_gate": 128, "pooler": 128, "o": 16}
fll = " ".join(f"X({c[0]}, {c[1]}, {KBL[layer] * c[1] // c[0]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}, {c[6]}, {c[7]}, {c[8] if len(c) > 8 else 0}, {c[9] if len(c) > 9 else 0})" for c in cfgs)
FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"]
exts = {}
for a in abls:
    exts[a] = load_inline(f"flab{a}_" + _h(fll), cpp_sources="void fl_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t base, int64_t cfg);",
                          cuda_sources=f"#define FL_ABL {a}\n#define FL_LIST(X) " + fll + "\n" + open('/work/muse_bf16_proj/src/fl.cu').read(),
                          functions=["fl_run"], extra_cuda_cflags=FLAGS, verbose=False)
ring = [int(v) for v in os.environ.get('RING', '0,0,0,0,0,0').split(',')]
rpext = None
if ring[0]:
    spsrc = open('/work/muse_bf16_proj/probe/sp_kernels.cu').read()
    rpext = load_inline("flrp_" + _h(str(ring)), cpp_sources="void rp_run(torch::Tensor w, torch::Tensor out, int64_t kind, int64_t A, int64_t B, int64_t C, int64_t ctas, int64_t nper, int64_t so);",
                        cuda_sources=f"#define SP_LIST(X) X(1, 0, 8)\n#define RP_TMA_LIST(X) X({ring[0]}, {ring[1]}, {ring[2]})\n#define RP_LDG_LIST(X) X(8, 16)\n" + spsrc,
                        functions=["rp_run"], extra_cuda_cflags=FLAGS, verbose=False)
dev = 'cuda'
W = ref.generate_weights(ref.WEIGHTS_SEED)
w = W[layer].contiguous(); N, K = w.shape
comp = sub.compress_bf16(w)
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
WB = torch.zeros(64 << 20, dtype=torch.uint8, device=dev); RO = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    gg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gg): fn()
    torch.cuda.synchronize(); return gg
def tg(gs, reps):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
x = torch.randn((m, K), device=dev).to(torch.bfloat16)
gs, names, keep = [], [], []
for c in cfgs:
    st_ = fl_stream(comp, c[0], c[1], c[2], c[5], c[6], c[9] if len(c) > 9 else 0).to(dev); keep += [st_]
    for a, ext in exts.items():
        out = torch.empty((m, N), dtype=torch.bfloat16, device=dev); keep.append(out)
        gs.append(graph(lambda ext=ext, out=out, st_=st_, cfg=fl_cfg(*c): ext.fl_run(st_, x, out, comp["base"], cfg)))
        names.append(f"fl{c} abl {a}")
if rpext is not None:
    gs.append(graph(lambda: rpext.rp_run(WB, RO, 0, ring[0], ring[1], ring[2], ring[3], ring[4], ring[5]))); names.append(f"ring tma {ring}")
z = torch.zeros(1, device=dev); gfix = graph(lambda: z.add_(1))
allg = gs + [gfix]
tg(allg, 5)
res = [tg(allg, 41) for _ in range(5)]
for i, n_ in enumerate(names):
    v = sorted(r[i] - r[-1] for r in res)
    print(f"{layer} m={m}: {statistics.median(v):6.2f} us [{v[0]:.2f}..{v[-1]:.2f}]  {n_}", flush=True)
