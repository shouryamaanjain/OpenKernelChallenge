# Random 128B-row gathers with cp.async.bulk (TMA 1D bulk copies) + mbarriers, warp-specialized:
# one producer warp issues one bulk copy per row (K and V), consumer warps wait and XOR the data.
import torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <cstdint>
#include <torch/extension.h>
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt)); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx)); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b))); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, int phase) {
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(smem_u32(b)), "r"(phase)); }
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory"); }

template<int TOK, int STAGES, int CWARPS>
__global__ void __launch_bounds__(32 * (CWARPS + 1)) tma_kernel(const int* __restrict__ idx, const char* __restrict__ K, const char* __restrict__ V,
                           int ntok, int tok_per_cta, unsigned* out) {
  extern __shared__ __align__(128) char smem[];
  uint64_t* full = (uint64_t*)smem;
  uint64_t* empty = full + STAGES;
  char* data = smem + 1024;
  int t0 = blockIdx.x * tok_per_cta;
  int t1 = min(t0 + tok_per_cta, ntok);
  int nst = (t1 - t0 + TOK - 1) / TOK;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], CWARPS); }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();
  if (warp == CWARPS) {  // producer
    // prefetch indices for stage 0
    int pg[TOK / 32];
    #pragma unroll
    for (int j = 0; j < TOK / 32; j++) { int t = t0 + j * 32 + lane; pg[j] = t < t1 ? __ldg(idx + t) : 0; }
    for (int s = 0; s < nst; s++) {
      int slot = s % STAGES;
      if (s >= STAGES) mbar_wait(&empty[slot], ((s / STAGES) - 1) & 1);
      int cnt = min(TOK, t1 - t0 - s * TOK);
      if (lane == 0) mbar_expect_tx(&full[slot], cnt * 256);
      __syncwarp();
      char* dst = data + slot * TOK * 256;
      int pn[TOK / 32];
      #pragma unroll
      for (int j = 0; j < TOK / 32; j++) { int t = t0 + (s + 1) * TOK + j * 32 + lane; pn[j] = (t < t1) ? __ldg(idx + t) : 0; }
      #pragma unroll
      for (int j = 0; j < TOK / 32; j++) {
        int tk = j * 32 + lane;
        if (tk < cnt) {
          bulk_g2s(dst + tk * 256, K + (size_t)pg[j] * 128, 128, &full[slot]);
          bulk_g2s(dst + tk * 256 + 128, V + (size_t)pg[j] * 128, 128, &full[slot]);
        }
      }
      #pragma unroll
      for (int j = 0; j < TOK / 32; j++) pg[j] = pn[j];
    }
  } else {
    uint32_t acc = 0;
    for (int s = 0; s < nst; s++) {
      int slot = s % STAGES;
      mbar_wait(&full[slot], (s / STAGES) & 1);
      const uint4* src = (const uint4*)(data + slot * TOK * 256);
      for (int c = threadIdx.x; c < TOK * 16; c += 32 * CWARPS) { uint4 v = src[c]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[slot]);
    }
    if (acc == 0x12345678) out[0] = acc;
  }
}
void run(torch::Tensor idx, torch::Tensor K, torch::Tensor V, int ntok, int blocks, int tok, int stages, torch::Tensor out) {
  int tpc = (ntok + blocks - 1) / blocks;
  #define L(T, S) if (tok == T && stages == S) { auto f = tma_kernel<T, S, 4>; int sm = 1024 + T*256*S; \
     cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); \
     f<<<blocks, 160, sm>>>(idx.data_ptr<int>(), (const char*)K.data_ptr(), (const char*)V.data_ptr(), ntok, tpc, (unsigned*)out.data_ptr()); return; }
  L(32, 4) L(32, 8) L(64, 4) L(64, 6) L(128, 3) L(128, 4) L(64, 3) L(32, 6) L(64, 2) L(128, 2)
  TORCH_CHECK(false, "bad config");
}
'''
mod = load_inline("tma_bench", cpp_sources="void run(torch::Tensor idx, torch::Tensor K, torch::Tensor V, int ntok, int blocks, int tok, int stages, torch::Tensor out);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
ntok = 32 * 80000
pool = ntok + ntok // 10
K = torch.randint(0, 255, (pool, 128), dtype=torch.uint8, device="cuda")
V = torch.randint(0, 255, (pool, 128), dtype=torch.uint8, device="cuda")
idx = torch.randperm(pool, device="cuda")[:ntok].to(torch.int32).contiguous()
out = torch.zeros(4, dtype=torch.int32, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
nbytes = ntok * 256
def bench(fn, reps=10):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    ts.sort(); return ts[len(ts) // 2]
for bps in (1, 2, 3, 4):
    for tok, st in ((32, 4), (32, 8), (64, 4), (64, 6), (128, 3), (128, 4), (64, 2), (128, 2)):
        sm = 1024 + tok * 256 * st
        if sm * bps > 227 * 1024: continue
        t = bench(lambda: mod.run(idx, K, V, ntok, 132 * bps, tok, st, out))
        print(f"TMA bulk blocks/SM {bps} tok {tok} stages {st} (smem {sm//1024} KB): {t:.1f} us = {nbytes/t/1e6:.2f} TB/s")
