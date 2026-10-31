# Throughput of FP32 reductions into global memory (L2): 128 CTAs x NB bytes each.
# mode 0: plain st.global.v4 (baseline write), 1: red.global.add.v4.f32, 2: cp.reduce.async.bulk.global.shared::cta.add.f32
# (TMA bulk reduce from smem), 3: cp.async.bulk.global.shared::cta (bulk plain copy smem -> global).
# overlap: P CTAs reduce into the same destination region (P = 1: distinct regions, P = 4: 4-way split-K style).
import sys, statistics, fcntl, torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
extern __shared__ __align__(1024) uint8_t smem[];
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__global__ void __launch_bounds__(256) bred(float* dst, int NB, int mode, int P) {
  const int c = blockIdx.x, t = threadIdx.x;
  float* d = dst + (size_t)(c / P) * (NB / 4);
  float4* s4 = (float4*)smem;
  for (int i = t; i < NB / 16; i += 256) s4[i] = make_float4(1.f, 2.f, 3.f, (float)c);
  __syncthreads();
  if (mode == 0) {
    for (int i = t; i < NB / 16; i += 256) { float4 v = s4[i]; asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(d + 4 * i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory"); }
  } else if (mode == 1) {
    for (int i = t; i < NB / 16; i += 256) { float4 v = s4[i]; asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(d + 4 * i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory"); }
  } else {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (t < 8) {
      const int CHB = NB / 8;
      if (mode == 2)
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" :: "l"((char*)d + t * CHB), "r"(sa(smem) + t * CHB), "r"(CHB) : "memory");
      else
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"((char*)d + t * CHB), "r"(sa(smem) + t * CHB), "r"(CHB) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  }
}
void run(torch::Tensor dst, int64_t NB, int64_t mode, int64_t P, int64_t G) {
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(bred, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024); init = true; }
  bred<<<(int)G, 256, (int)NB, c10::cuda::getCurrentCUDAStream()>>>((float*)dst.data_ptr(), (int)NB, (int)mode, (int)P);
}
"""
CPP = "void run(torch::Tensor dst, int64_t NB, int64_t mode, int64_t P, int64_t G);"
ext = load_inline("bred1", cpp_sources=CPP, cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
dst = torch.zeros(128 * 65536 // 4 * 2, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
x0 = torch.zeros(1, device="cuda")
gfix = graph(lambda: x0.add_(1))
lk = open('/work/.gpu.lock', 'w')
fcntl.flock(lk, fcntl.LOCK_EX)
names = {0: "st.v4", 1: "red.v4", 2: "bulk-reduce", 3: "bulk-copy"}
for NB in (16384, 65536):
    for P in (1, 4):
        res = {}
        for mode in (0, 1, 2, 3):
            g = graph(lambda: ext.run(dst, NB, mode, P, 128))
            ts = []
            for r in range(21):
                FL.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); g.replay(); b.record()
                FL.sum()
                a2, b2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a2.record(); gfix.replay(); b2.record()
                ts.append((a, b, a2, b2))
            torch.cuda.synchronize()
            res[mode] = statistics.median(a.elapsed_time(b) * 1e3 - a2.elapsed_time(b2) * 1e3 for a, b, a2, b2 in ts)
        tot = 128 * NB / 4 / 1e6
        print(f"NB {NB // 1024:3d} KB/CTA, P {P} (CTAs per dst region): " + "  ".join(f"{names[m]} {res[m]:.2f} us ({tot / max(res[m], 1e-3):.2f} Gfl/us)" for m in res), flush=True)
fcntl.flock(lk, fcntl.LOCK_UN)
