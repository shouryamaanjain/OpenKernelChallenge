"""What does a release / ordering primitive cost the issuing warp right after it wrote global memory, while the SM
streams weights through a TMA ring (the WGS kernel's unit-end flush: epilogue stores, then bar.sync + red.release.gpu)?

Per SM: warp 8 lane 0 streams 36 KB TMA bulk loads through a 4-slot ring (each slot re-issued as soon as it lands);
warp 0 (test) loops: 4 scattered 2-byte global stores per lane (an epilogue), then the primitive, timed with
globaltimer, then a 3 us pause; warp 1 is the partner of the barrier modes.
modes: 0 none | 1 bar.arrive (partner bar.sync) | 2 st.release.cta.shared (lane 0) | 3 fence.acq_rel.cta |
       4 red.release.gpu (lane 0) | 5 fence.acq_rel.gpu | 6 mbarrier.arrive (release.cta) | 7 mbarrier.arrive.relaxed |
       8 red.relaxed.gpu (lane 0) | 9 bar.sync of the test warp alone | 10 bar.sync with the partner
usage: python bench/relcost.py"""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline

STG = 36864
NSLOT = 4
ITERS = 40
CU = r'''
#include <stdint.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#define STG ''' + str(STG) + r'''
#define NSLOT ''' + str(NSLOT) + r'''
#define ITERS ''' + str(ITERS) + r'''
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ bool mtry(uint32_t bar, uint32_t ph) {
  uint32_t ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
  return ok;
}
__device__ __forceinline__ void issue(uint32_t dst, const char* g, uint32_t bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar), "r"(STG) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(g), "r"(STG), "r"(bar) : "memory");
}
__global__ void __launch_bounds__(320, 1) k(int mode, int stream, const char* src, size_t nchunks, __nv_bfloat16* scr,
                                             unsigned long long* out, int* stop) {
  extern __shared__ __align__(128) unsigned char ring[];
  __shared__ __align__(8) unsigned long long full[NSLOT], mb;
  __shared__ int flag, rel;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(sa(&full[s])));
    asm volatile("mbarrier.init.shared.b64 [%0], 1000000;" :: "r"(sa(&mb)));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    flag = 0;
    rel = 0;
  }
  __syncthreads();
  if (warp == 8) {  // the stream: one thread re-issues each slot as soon as it lands
    if (lane == 0 && stream) {
      size_t c = (size_t)blockIdx.x * 977;
      for (int s = 0; s < NSLOT; s++, c++) issue(sa(ring + s * STG), src + (c % nchunks) * STG, sa(&full[s]));
      for (int i = 0;; i++, c++) {
        const int s = i % NSLOT;
        while (!mtry(sa(&full[s]), (i / NSLOT) & 1)) {}
        if (*(volatile int*)&flag) {  // drain the other in-flight slots, then stop
          for (int q = 1; q < NSLOT; q++) {
            const int i2 = i + q;
            while (!mtry(sa(&full[i2 % NSLOT]), (i2 / NSLOT) & 1)) {}
          }
          break;
        }
        issue(sa(ring + s * STG), src + (c % nchunks) * STG, sa(&full[s]));
      }
    }
    return;
  }
  if (warp == 1) {  // partner
    if (mode == 1 || mode == 10)
      for (int it = 0; it < ITERS; it++) asm volatile("bar.sync 1, 64;" ::: "memory");
    return;
  }
  if (warp != 0) return;
  { const unsigned long long t0 = gt(); while (gt() - t0 < 20000) __nanosleep(1000); }  // stream at steady state
  __nv_bfloat16* my = scr + (size_t)blockIdx.x * 65536;
  int* cnt = stop + 64 + blockIdx.x * 32;
  for (int it = 0; it < ITERS; it++) {
#pragma unroll
    for (int q = 0; q < 4; q++) my[((it * 4 + q) * 997 + lane * 131) & 65535] = __float2bfloat16((float)(it + q));
    const unsigned long long ta = gt();
    switch (mode) {
      case 1: asm volatile("bar.arrive 1, 64;" ::: "memory"); break;
      case 2: if (lane == 0) asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" :: "r"(sa(&rel)), "r"(it) : "memory"); break;
      case 3: asm volatile("fence.acq_rel.cta;" ::: "memory"); break;
      case 4: if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cnt) : "memory"); break;
      case 5: asm volatile("fence.acq_rel.gpu;" ::: "memory"); break;
      case 6: if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(sa(&mb)) : "memory"); break;
      case 7: if (lane == 0) asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" :: "r"(sa(&mb)) : "memory"); break;
      case 8: if (lane == 0) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(cnt) : "memory"); break;
      case 9: asm volatile("bar.sync 2, 32;" ::: "memory"); break;
      case 10: asm volatile("bar.sync 1, 64;" ::: "memory"); break;
      case 11: { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory"); if (v == -7) out[0] = 1; } break;
      case 12: { int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory"); if (v == -7) out[0] = 1; } break;
      case 13: asm volatile("fence.proxy.async.global;" ::: "memory"); break;
      case 14: asm volatile("fence.sc.gpu;" ::: "memory"); break;
      case 15: { int v; asm volatile("ld.acquire.cta.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory"); if (v == -7) out[0] = 1; } break;
      default: break;
    }
    __syncwarp();
    const unsigned long long tb = gt();
    if (lane == 0) out[blockIdx.x * ITERS + it] = tb - ta;
    { const unsigned long long t0 = gt(); while (gt() - t0 < 3000) __nanosleep(500); }
  }
  if (lane == 0) *(volatile int*)&flag = 1;
}
void run(int64_t mode, int64_t stream, torch::Tensor src, torch::Tensor scr, torch::Tensor out, torch::Tensor stop) {
  const int smem = NSLOT * STG;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k<<<132, 320, smem>>>((int)mode, (int)stream, (const char*)src.data_ptr(), (size_t)(src.numel() / STG),
                        (__nv_bfloat16*)scr.data_ptr(), (unsigned long long*)out.data_ptr(), (int*)stop.data_ptr());
}
'''
mod = load_inline("relcost_v3", cpp_sources="void run(int64_t mode, int64_t stream, torch::Tensor src, torch::Tensor scr, torch::Tensor out, torch::Tensor stop);",
                  cuda_sources=CU, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
src = torch.zeros(2 << 30, dtype=torch.uint8, device="cuda")
scr = torch.zeros(132 * 65536, dtype=torch.bfloat16, device="cuda")
out = torch.zeros(132 * ITERS, dtype=torch.int64, device="cuda")
stop = torch.zeros(64 + 132 * 32, dtype=torch.int32, device="cuda")
names = ["none", "bar.arrive", "st.release.cta", "fence.acq_rel.cta", "red.release.gpu", "fence.acq_rel.gpu",
         "mbar.arrive(rel)", "mbar.arrive.relaxed", "red.relaxed.gpu", "bar.sync(1 warp)", "bar.sync(partner)",
         "ld.acquire.gpu", "ld.relaxed.gpu", "fence.proxy.async.gl", "fence.sc.gpu", "ld.acquire.cta"]
with open("/work/.gpu.lock", "w") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    for stream in (1, 0):
        for mode in range(16):
            out.zero_()
            mod.run(mode, stream, src, scr, out, stop)
            torch.cuda.synchronize()
            v = sorted(out.view(132, ITERS)[:, 2:].flatten().tolist())
            print(f"stream {stream} {names[mode]:>20}: median {v[len(v) // 2]:6d} ns  p90 {v[int(len(v) * 0.9)]:6d}  max {v[-1]:6d}", flush=True)
