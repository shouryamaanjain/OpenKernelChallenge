"""PDL notification latency vs a flag handoff (graph replays, globaltimer stamps).
Producer A: G CTAs, each spins ~work_us, writes a value, (flag mode: fence + atomicAdd counter), exits; records its
exit time. Consumer B (PDL secondary, launched early): records entry, then either griddepcontrol.wait (pdl mode) or
spins on the counter (flag mode, ld.acquire.gpu), records the wait-return time, reads A's data, exits.
Prints: last A exit -> B wait return (min / median / max over B's CTAs), median over reps."""
import torch, statistics, sys
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
__device__ unsigned long long g_aex[1024], g_bwt[1024], g_ben[1024];
__device__ unsigned int g_ctr;
__device__ float g_data[1024];
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void kA(int work_ns, int flag) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const unsigned long long t0 = gt();
  while (gt() - t0 < (unsigned long long)work_ns) { }
  if (threadIdx.x == 0) {
    g_data[blockIdx.x] = (float)blockIdx.x;
    if (flag) { __threadfence(); atomicAdd(&g_ctr, 1u); }
    g_aex[blockIdx.x] = gt();
  }
}
__global__ void kB(int nA, int flag, unsigned int target) {
  if (threadIdx.x == 0) g_ben[blockIdx.x] = gt();
  if (flag) {
    if (threadIdx.x == 0) { unsigned int v; do { asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(&g_ctr)); } while (v < target); }
    __syncthreads();
  } else {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  if (threadIdx.x == 0) { g_bwt[blockIdx.x] = gt(); volatile float x = g_data[(blockIdx.x * 7) % nA]; (void)x; }
}
void run(int64_t gA, int64_t gB, int64_t work_ns, int64_t flag, int64_t target) {
  auto st = at::cuda::getCurrentCUDAStream();
  kA<<<(unsigned)gA, 128, 0, st>>>((int)work_ns, (int)flag);
  cudaLaunchConfig_t c = {}; c.gridDim = dim3((unsigned)gB); c.blockDim = dim3(128); c.stream = st;
  cudaLaunchAttribute a[1]; a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = a; c.numAttrs = 1;
  cudaLaunchKernelEx(&c, kB, (int)gA, (int)flag, (unsigned)target);
}
void readout(torch::Tensor out) {
  cudaMemcpyFromSymbol(out.data_ptr(), g_aex, 8 * 1024);
  cudaMemcpyFromSymbol((char*)out.data_ptr() + 8 * 1024, g_bwt, 8 * 1024);
  cudaMemcpyFromSymbol((char*)out.data_ptr() + 16 * 1024, g_ben, 8 * 1024);
}
"""
m = load_inline("pdl_lat", cpp_sources="void run(int64_t gA, int64_t gB, int64_t work_ns, int64_t flag, int64_t target);\nvoid readout(torch::Tensor out);",
                cuda_sources=SRC, functions=["run", "readout"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
buf = torch.zeros(3 * 1024, dtype=torch.int64)
ctr = 0
for gA, gB in ((132, 132), (132, 16), (16, 132)):
    for flag in (0, 1):
        res = []
        for rep in range(12):
            # counter target grows by gA per launch (never reset; graph-free here, eager launches)
            target = ctr + gA if flag else 0
            m.run(gA, gB, 3000, flag, target)
            torch.cuda.synchronize()
            if flag: ctr += gA
            m.readout(buf)
            v = buf.view(3, 1024)
            aex = v[0, :gA].double(); bwt = v[1, :gB].double(); ben = v[2, :gB].double()
            last = float(aex.max())
            d = sorted(((bwt - last) / 1e3).tolist())
            res.append((d[0], d[len(d) // 2], d[-1], float((ben.min() - aex.min()) / 1e3)))
        res = res[2:]
        med = [statistics.median(r[i] for r in res) for i in range(4)]
        print(f"A {gA:3d} CTAs -> B {gB:3d} CTAs, {'flag' if flag else 'PDL '}: last A exit -> B wait return min {med[0]:6.2f} med {med[1]:6.2f} max {med[2]:6.2f} us | B entry - A entry {med[3]:6.2f}", flush=True)
