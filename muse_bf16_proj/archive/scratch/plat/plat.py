# Does the cold kernel-parameter fetch sit on the critical path of a cold-L2 graph replay? Stream kernel: every CTA
# loads its slice of W (LDG.128, all in flight) and xors it; W base from (P) a kernel parameter, (H) a literal compiled
# into the code. Also: trivial kernel (no loads) and a literal-address kernel that waits for x from a parameter first.
import torch, os, sys, statistics as stt
from torch.utils.cpp_extension import load_inline
MB = int(os.environ.get("MB", "6"))
nbytes = MB << 20
w = torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device='cuda')
out = torch.zeros(132 * 512, dtype=torch.int32, device='cuda')
addr = w.data_ptr()
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#define WLIT ((const uint4*)WADDR)
// 0: W base and unit count from params; 1: W literal, count compile-time, params touched only after the loads issue;
// 2: trivial (no loads, no params); 3: trivial that reads one param (out) at the start
template <int MODE>
__global__ void __launch_bounds__(512, 1) stream(const uint4* __restrict__ wp, int* __restrict__ out, int perp) {
  const uint4* w = MODE == 1 ? WLIT : wp;
  const int per = MODE == 1 ? PER : perp;
  uint32_t acc = 0;
  if (MODE == 3) acc = (uint32_t)(size_t)out;
  if (MODE < 2) {
    const uint4* p = w + (size_t)blockIdx.x * per * 512 + threadIdx.x;
    uint4 v[16];
#pragma unroll
    for (int i = 0; i < 16; i++) if (i < per) { asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[i].x), "=r"(v[i].y), "=r"(v[i].z), "=r"(v[i].w) : "l"(p + (size_t)i * 512)); }
#pragma unroll
    for (int i = 0; i < 16; i++) if (i < per) acc ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;
  }
  if (acc == 0x12345679u) out[blockIdx.x * 512 + threadIdx.x] = acc;
}
void run(int mode, torch::Tensor w, torch::Tensor out, int per) {
  auto s = at::cuda::getCurrentCUDAStream();
  if (mode == 0) stream<0><<<132, 512, 0, s>>>((const uint4*)w.data_ptr(), out.data_ptr<int>(), per);
  if (mode == 1) stream<1><<<132, 512, 0, s>>>((const uint4*)w.data_ptr(), out.data_ptr<int>(), per);
  if (mode == 2) stream<2><<<132, 512, 0, s>>>((const uint4*)w.data_ptr(), out.data_ptr<int>(), per);
  if (mode == 3) stream<3><<<132, 512, 0, s>>>((const uint4*)w.data_ptr(), out.data_ptr<int>(), per);
}
'''
ext = load_inline(f"plat_{addr:x}_{MB}", cpp_sources="void run(int mode, torch::Tensor w, torch::Tensor out, int per);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", f"-DWADDR=0x{addr:x}ULL", f"-DPER={max(1, nbytes // (132 * 512 * 16))}", "-gencode=arch=compute_90a,code=sm_90a"])
per = max(1, nbytes // (132 * 512 * 16))
assert per <= 16, per
flush = torch.empty(512 << 20, dtype=torch.uint8, device='cuda')
def tgraph(mode, reps=200):
    fn = lambda: ext.run(mode, w, out, per)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for r in range(reps):
        flush.view(torch.int64).sum()
        e0.record(); g.replay(); e1.record(); e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000)
    return stt.median(ts[10:])
res = {}
for rnd in range(3):
    for mode, name in ((2, "trivial"), (3, "trivial+param"), (0, "param"), (1, "literal")):
        res.setdefault(name, []).append(tgraph(mode))
print(f"{MB} MB ({per} x 16 B per thread): " + " | ".join(f"{k} {stt.median(v):.3f} us" for k, v in res.items()), flush=True)
