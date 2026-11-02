# Launch / completion gaps of real kernels vs a tiny one (H100): graph = [stamp A] -> [B] -> [stamp C], replayed after
# a 256 MB read flush. A writes globaltimer at its end, C at its start; B = an rd pick of a probe build (its CTAs stamp
# globaltimer at start (RDT 0) and end (RDT 4)) or a tiny add kernel. launch gap = B first CTA start - A end,
# completion gap = C start - B last CTA end. If a big kernel's gaps exceed the tiny kernel's, the judge pays it on every
# shape (it subtracts a one-tiny-kernel graph).
#   (container, under the GPU lock) python scratch/runs31/launch_gap.py scratch/runs31/probe_v143mxstl.py
import importlib.util, sys, os, statistics, torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
st_src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void stamp_k(long long* o, int i) { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); o[i] = t; }
void stamp(torch::Tensor o, int64_t i) { stamp_k<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>((long long*)o.data_ptr(), (int)i); }
'''
S = load_inline("lgap_stamp", cpp_sources="void stamp(torch::Tensor o, int64_t i);", cuda_sources=st_src, functions=["stamp"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
JOBS = [('qkv_gate', 1), ('pooler', 1), ('o', 1), ('unpooler', 1), ('pooler', 16)]
M.LAYER_NAMES = sorted({l for l, _ in JOBS})
M.CANDS = {k: v for k, v in M.CANDS.items() if k in JOBS}
M._tl4 = lambda st, w: None
st = M.prepare(W)
ext = M._get_ext()
ts = torch.zeros(4, dtype=torch.int64, device='cuda')
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
z = torch.zeros(1, device='cuda')
g_tiny = graph(lambda: (S.stamp(ts, 0), z.add_(1), S.stamp(ts, 1)))
rows = []
for _ in range(41):
    FL.sum(); g_tiny.replay(); torch.cuda.synchronize()
    v = ts.cpu().tolist(); rows.append((v[1] - v[0]) / 1e3)
print(f"tiny add kernel: A end -> C start {statistics.median(rows):.2f} us (incl. the tiny kernel)", flush=True)
for layer, m in JOBS:
    ch = st['choice'][(layer, m)]
    if ch[0] != 'rd':
        print(f"{layer} m={m}: pick {ch} not rd", flush=True); continue
    N, K = W[layer].shape
    n = 1024 if (layer == 'unpooler' and m <= 8) else N
    x = torch.randn(m, K, device='cuda').to(torch.bfloat16); out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
    g = graph(lambda: (S.stamp(ts, 0), M._run(st, layer, ch, x, out), S.stamp(ts, 1)))
    lg, cg, sp, tot = [], [], [], []
    for r in range(41):
        before = ext.rd_tl_get(16384).view(16384, 8)[:, 0].clone()
        FL.sum(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        tl = ext.rd_tl_get(16384).view(16384, 8)
        sel = (tl[:, 0] != before) & (tl[:, 0] > 0)
        a_end, c_start = ts.cpu().tolist()[:2]
        s0 = int(tl[sel, 0].min()); e4 = int(tl[sel, 4].max())
        lg.append((s0 - a_end) / 1e3); cg.append((c_start - e4) / 1e3); sp.append((e4 - s0) / 1e3); tot.append((c_start - a_end) / 1e3)
    med = lambda v: statistics.median(v)
    print(f"{layer} m={m} {ch}: ctas {int(sel.sum())} | launch gap {med(lg):.2f} | span {med(sp):.2f} | completion gap {med(cg):.2f} | "
          f"A end -> C start {med(tot):.2f} us", flush=True)
