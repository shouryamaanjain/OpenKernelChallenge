# SM -> L2 write bandwidth (H100): every CTA streams B bytes of st.global.v4 (coalesced, distinct lines) into a buffer
# that stays L2-resident (total <= 40 MB) or spills to DRAM (> 50 MB); judge-style timing (256 MB read flush + graph
# replay - 1-kernel graph). Also a "partial exchange" pattern: CTA c writes its slice, then a grid barrier (atomic
# counter), then reads CTA c^1's slice (the split-K reduce-scatter's traffic through L2).
import statistics, torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void wk(uint4* __restrict__ buf, size_t per, int mode, int* __restrict__ ctl, uint4* __restrict__ sink) {
  uint4* p = buf + (size_t)blockIdx.x * (per / 16);
  const uint4 v = make_uint4(threadIdx.x, blockIdx.x, 1u, 2u);
  for (size_t i = threadIdx.x; i < per / 16; i += blockDim.x) p[i] = v;
  if (mode == 1) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      const int ep = atomicAdd(ctl, 1);   // epoch counter: value / gridDim.x = call index
      const int target = (ep / (int)gridDim.x + 1) * (int)gridDim.x;
      while (atomicAdd(ctl, 0) < target) {}
    }
    __syncthreads();
    const uint4* q = buf + (size_t)(blockIdx.x ^ 1) * (per / 16);
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = threadIdx.x; i < per / 16; i += blockDim.x) { const uint4 u = q[i]; acc.x ^= u.x; acc.y ^= u.y; acc.z += u.z; acc.w += u.w; }
    sink[blockIdx.x * blockDim.x + threadIdx.x] = acc;
  }
}
void wrun(torch::Tensor buf, int64_t ctas, int64_t per, int64_t mode, torch::Tensor ctl, torch::Tensor sink) {
  wk<<<(unsigned)ctas, 1024, 0, at::cuda::getCurrentCUDAStream()>>>((uint4*)buf.data_ptr(), (size_t)per, (int)mode, (int*)ctl.data_ptr(), (uint4*)sink.data_ptr());
}
'''
ext = load_inline("wbw1", cpp_sources="void wrun(torch::Tensor buf, int64_t ctas, int64_t per, int64_t mode, torch::Tensor ctl, torch::Tensor sink);",
                  cuda_sources=src, functions=["wrun"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
buf = torch.empty(132 * (2 << 20), dtype=torch.uint8, device="cuda")
ctl = torch.zeros(1, dtype=torch.int32, device="cuda")
sink = torch.empty(132 * 1024 * 4, dtype=torch.int32, device="cuda")
fl = torch.ones(64 << 20, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def timeit(gs, reps=51):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            fl.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(x.elapsed_time(y) * 1e3 for x, y in e) for e in ev]
z = torch.zeros(1, device="cuda"); gz = graph(lambda: z.add_(1))
cfgs = [(128, 16 << 10, 0), (128, 64 << 10, 0), (128, 256 << 10, 0), (128, 1 << 20, 0), (32, 1 << 20, 0), (128, 16 << 10, 1), (128, 64 << 10, 1)]
gs = [graph(lambda c=c: ext.wrun(buf, c[0], c[1], c[2], ctl, sink)) for c in cfgs]
fx = timeit([gz])[0]
ts = timeit(gs)
for c, t in zip(cfgs, ts):
    tot = c[0] * c[1]
    print(f"ctas {c[0]:3d} x {c[1] >> 10:5d} KB mode {c[2]} ({'write' if c[2] == 0 else 'write+barrier+read partner'}): {t - fx:7.2f} us | "
          f"{tot / 1e6:6.2f} MB -> {tot / ((t - fx) * 1e-6) / 1e12:5.2f} TB/s aggregate, {c[1] / ((t - fx) * 1e-6) / 1e9:6.1f} GB/s per CTA", flush=True)
