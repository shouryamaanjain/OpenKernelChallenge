# Launch / completion gaps of EMPTY kernels with rd-like launch shapes (H100): graph = [stamp A] -> [B] -> [stamp C]
# after a 256 MB read flush; B stamps globaltimer per CTA at its first and last instruction (thread 0) and does nothing
# else (optionally a dummy 64-register / big-smem footprint). Compare with the real rd kernels (launch_gap.py):
# launch gap 1.47-1.57, completion gap 1.06-1.12 us.
import os, statistics, torch
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void stamp_k(long long* o, int i) { o[i] = gt(); }
template <int REGS>
__global__ void __launch_bounds__(512, 2) body_k(long long* tl, float* sink, int spin) {
  extern __shared__ float sm[];
  long long t0 = gt();
  float a = threadIdx.x;
  if (REGS) {   // keep a big register footprint alive
    float r[48];
#pragma unroll
    for (int i = 0; i < 48; i++) r[i] = a * (i + 1);
    for (int s = 0; s < spin; s++)
#pragma unroll
      for (int i = 0; i < 48; i++) r[i] = r[i] * 1.0001f + 0.5f;
#pragma unroll
    for (int i = 0; i < 48; i++) a += r[i];
  }
  if (a == -1.f) sink[threadIdx.x] = a + sm[threadIdx.x];
  __syncthreads();
  if (threadIdx.x == 0) { tl[blockIdx.x * 2] = t0; tl[blockIdx.x * 2 + 1] = gt(); }
}
void stamp(torch::Tensor o, int64_t i) { stamp_k<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>((long long*)o.data_ptr(), (int)i); }
void body(torch::Tensor tl, torch::Tensor sink, int64_t grid, int64_t block, int64_t smem, int64_t regs, int64_t spin) {
  auto st = at::cuda::getCurrentCUDAStream();
  if (regs) {
    if (smem > 48 * 1024) cudaFuncSetAttribute(body_k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    body_k<1><<<(int)grid, (int)block, (int)smem, st>>>((long long*)tl.data_ptr(), sink.data_ptr<float>(), (int)spin);
  } else {
    if (smem > 48 * 1024) cudaFuncSetAttribute(body_k<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    body_k<0><<<(int)grid, (int)block, (int)smem, st>>>((long long*)tl.data_ptr(), sink.data_ptr<float>(), (int)spin);
  }
}
'''
E = load_inline("lgap2", cpp_sources="void stamp(torch::Tensor o, int64_t i);\nvoid body(torch::Tensor tl, torch::Tensor sink, int64_t grid, int64_t block, int64_t smem, int64_t regs, int64_t spin);",
                cuda_sources=src, functions=["stamp", "body"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
ts = torch.zeros(4, dtype=torch.int64, device='cuda')
tl = torch.zeros(1024 * 2, dtype=torch.int64, device='cuda')
sink = torch.zeros(1024, device='cuda')
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
CFG = [(1, 32, 0, 0, 0), (144, 512, 8192, 0, 0), (256, 512, 8192, 0, 0), (512, 256, 8192, 0, 0), (144, 512, 8192, 1, 0),
       (144, 512, 100 * 1024, 1, 0), (144, 512, 8192, 1, 200)]
for grid, block, smem, regs, spin in CFG:
    g = graph(lambda: (E.stamp(ts, 0), E.body(tl, sink, grid, block, smem, regs, spin), E.stamp(ts, 1)))
    lg, cg, sp = [], [], []
    for r in range(41):
        tl.zero_(); FL.sum(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        a_end, c_start = ts.cpu().tolist()[:2]
        v = tl.view(-1, 2)[:grid].cpu()
        s0, e1 = int(v[:, 0].min()), int(v[:, 1].max())
        lg.append((s0 - a_end) / 1e3); cg.append((c_start - e1) / 1e3); sp.append((e1 - s0) / 1e3)
    m = statistics.median
    print(f"grid {grid:4d} block {block:4d} smem {smem // 1024:4d} KB regs {regs} spin {spin:3d}: launch gap {m(lg):.2f} | span {m(sp):.2f} | completion gap {m(cg):.2f} | sum {m(lg) + m(cg):.2f} us", flush=True)
