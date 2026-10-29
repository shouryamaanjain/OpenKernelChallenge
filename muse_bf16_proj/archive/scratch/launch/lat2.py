# Launch latency vs kernel parameter size (judge style: flush outside, one graph replay timed by events)
import torch, statistics
from torch.utils.cpp_extension import load_inline
SRC = r'''
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/types.h>
template <int NB> struct P { int v[NB / 4]; };
template <int NB> __global__ void __launch_bounds__(128) k(const __grid_constant__ P<NB> p, int* out) { if (threadIdx.x == 0 && blockIdx.x == 0 && p.v[NB / 4 - 1] == 12345) out[0] = p.v[0]; }
void launch(torch::Tensor o, int64_t nb, int64_t grid) {
  int* op = (int*)o.data_ptr();
  if (nb == 16) { P<16> p = {}; k<16><<<grid, 128>>>(p, op); }
  else if (nb == 256) { P<256> p = {}; k<256><<<grid, 128>>>(p, op); }
  else if (nb == 1024) { P<1024> p = {}; k<1024><<<grid, 128>>>(p, op); }
  else if (nb == 4000) { P<4000> p = {}; k<4000><<<grid, 128>>>(p, op); }
}
'''
ext = load_inline("lat2_v1", cpp_sources="void launch(torch::Tensor o, int64_t nb, int64_t grid);\n", cuda_sources=SRC, functions=["launch"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
o = torch.zeros(4, dtype=torch.int32, device="cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize(); return g
cfgs = [(nb, grid) for nb in (16, 256, 1024, 4000) for grid in (132, 264)]
gs = [(c, graph(lambda c=c: ext.launch(o, c[0], c[1]))) for c in cfgs]
res = {c: [] for c, _ in gs}
for r in range(61):
    order = gs if r % 2 == 0 else list(reversed(gs))
    for c, g in order:
        FL.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record()
        res[c].append((a, b))
torch.cuda.synchronize()
for c, _ in gs:
    v = sorted(a.elapsed_time(b) * 1e3 for a, b in res[c])
    print(f"params {c[0]:5d} B grid {c[1]:4d}: median {v[len(v)//2]:6.2f}  p25 {v[len(v)//4]:6.2f}  p75 {v[3*len(v)//4]:6.2f} us", flush=True)
