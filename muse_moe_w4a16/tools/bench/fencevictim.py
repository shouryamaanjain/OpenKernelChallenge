"""Does one warp's GPU-scope fence slow the REST of the SM? Per SM: warp 8 streams 36 KB TMA stages through a 4-slot
ring and counts landed stages; warp 0 (fencer) loops {4 scattered bf16 stores per lane; primitive} for the whole
window; warp 1 (victim) runs a fixed ALU loop and records its duration; warp 2 runs a fixed shared-memory load loop.
modes: 0 fencer idle | 1 fence.acq_rel.gpu | 2 red.release.gpu | 3 st.release.cta (shared) | 4 fence.acq_rel.cta
usage: python bench/fencevictim.py"""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <stdint.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#define STG 36864
#define NSLOT 4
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
__global__ void __launch_bounds__(320, 1) k(int mode, const char* src, size_t nchunks, __nv_bfloat16* scr, unsigned long long* out, int* cnt) {
  extern __shared__ __align__(128) unsigned char ring[];
  __shared__ __align__(8) unsigned long long full[NSLOT];
  __shared__ int flag, rel, landed;
  __shared__ float sbuf[1024];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(sa(&full[s])));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    flag = 0; rel = 0; landed = 0;
  }
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) sbuf[i] = (float)i;
  __syncthreads();
  if (warp == 8) {
    if (lane == 0) {
      size_t c = (size_t)blockIdx.x * 977;
      for (int s = 0; s < NSLOT; s++, c++) issue(sa(ring + s * STG), src + (c % nchunks) * STG, sa(&full[s]));
      int n = 0;
      const unsigned long long tk0 = gt();
      for (int i = 0;; i++, c++) {
        const int s = i % NSLOT;
        while (!mtry(sa(&full[s]), (i / NSLOT) & 1)) {}
        { const unsigned long long tn = gt() - tk0; if (tn >= 20000 && tn < 80000) ++n; }
        if (*(volatile int*)&flag) {
          for (int q = 1; q < NSLOT; q++) { const int i2 = i + q; while (!mtry(sa(&full[i2 % NSLOT]), (i2 / NSLOT) & 1)) {} }
          break;
        }
        issue(sa(ring + s * STG), src + (c % nchunks) * STG, sa(&full[s]));
      }
      out[blockIdx.x * 8 + 5] = n;
    }
    return;
  }
  // window: 60 us after the 8th landed stage (approximate: start after 20 us)
  { const unsigned long long t0 = gt(); while (gt() - t0 < 20000) __nanosleep(500); }
  if (warp == 0) {  // fencer
    __nv_bfloat16* my = scr + (size_t)blockIdx.x * 65536;
    int* cp = cnt + 64 + blockIdx.x * 32;
    const unsigned long long t0 = gt();
    int it = 0;
    while (gt() - t0 < 60000) {
#pragma unroll
      for (int q = 0; q < 4; q++) my[((it * 4 + q) * 997 + lane * 131) & 65535] = __float2bfloat16((float)(it + q));
      switch (mode) {
        case 1: asm volatile("fence.acq_rel.gpu;" ::: "memory"); break;
        case 2: if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cp) : "memory"); break;
        case 3: if (lane == 0) asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" :: "r"(sa(&rel)), "r"(it) : "memory"); break;
        case 4: asm volatile("fence.acq_rel.cta;" ::: "memory"); break;
        default: __nanosleep(200); break;
      }
      __syncwarp();
      ++it;
    }
    if (lane == 0) { out[blockIdx.x * 8 + 2] = it; *(volatile int*)&flag = 1; }
    return;
  }
  if (warp == 1) {  // ALU victim: fixed work
    uint32_t a = threadIdx.x, b = 7;
    const unsigned long long t0 = gt();
#pragma unroll 1
    for (int i = 0; i < 400; i++) {
#pragma unroll
      for (int q = 0; q < 16; q++) { a = a * 1664525u + b; b ^= a >> 7; }
    }
    const unsigned long long t1 = gt();
    if (lane == 0) { out[blockIdx.x * 8 + 0] = t1 - t0; out[blockIdx.x * 8 + 6] = a ^ b; }
    return;
  }
  if (warp == 2) {  // shared-memory victim
    float acc = 0.f;
    const unsigned long long t0 = gt();
#pragma unroll 1
    for (int i = 0; i < 4000; i++) acc += sbuf[(i * 33 + lane * 17) & 1023];
    const unsigned long long t1 = gt();
    if (lane == 0) { out[blockIdx.x * 8 + 1] = t1 - t0; out[blockIdx.x * 8 + 7] = (unsigned long long)acc; }
    return;
  }
}
void run(int64_t mode, torch::Tensor src, torch::Tensor scr, torch::Tensor out, torch::Tensor cnt) {
  const int smem = NSLOT * STG;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k<<<132, 320, smem>>>((int)mode, (const char*)src.data_ptr(), (size_t)(src.numel() / STG), (__nv_bfloat16*)scr.data_ptr(),
                        (unsigned long long*)out.data_ptr(), (int*)cnt.data_ptr());
}
'''
mod = load_inline("fencevictim_v2", cpp_sources="void run(int64_t mode, torch::Tensor src, torch::Tensor scr, torch::Tensor out, torch::Tensor cnt);",
                  cuda_sources=CU, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
src = torch.zeros(2 << 30, dtype=torch.uint8, device="cuda")
scr = torch.zeros(132 * 65536, dtype=torch.bfloat16, device="cuda")
out = torch.zeros(132 * 8, dtype=torch.int64, device="cuda")
cnt = torch.zeros(64 + 132 * 32, dtype=torch.int32, device="cuda")
names = ["idle", "fence.acq_rel.gpu", "red.release.gpu", "st.release.cta", "fence.acq_rel.cta"]
with open("/work/.gpu.lock", "w") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    for mode in (0, 1, 2, 3, 4, 0):
        out.zero_()
        mod.run(mode, src, scr, out, cnt)
        torch.cuda.synchronize()
        o = out.view(132, 8).double()
        med = lambda c: o[:, c].median().item()
        print(f"{names[mode]:>18}: fencer iters {med(2):8.0f} | ALU victim {med(0)/1000:7.1f} us | LDS victim {med(1)/1000:7.1f} us"
              f" | stream stages {med(5):6.0f}", flush=True)
