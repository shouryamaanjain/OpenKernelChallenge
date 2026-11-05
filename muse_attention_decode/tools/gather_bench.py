# Microbenchmark: random 128B-row gathers (K and V rows at the same random index), as the
# page_size=1 FP8 KV cache needs. Compares LDG.128-to-registers and cp.async-to-smem pipelines.
import torch, time, sys
from torch.utils.cpp_extension import load_inline

src = r'''
#include <cuda_runtime.h>
#include <cstdint>
#include <torch/extension.h>

// Variant A: LDG.128 to registers. Each warp handles chunks of 32 tokens; lane l loads
// 16B piece (l%8) of row (token 4*i + l/8), i = 0..7, for K and V: 16 LDG.128 per chunk.
template<int UNROLL>
__global__ void __launch_bounds__(256) ldg_kernel(const int* __restrict__ idx, const uint4* __restrict__ K, const uint4* __restrict__ V,
                           int ntok, int tok_per_warp, unsigned* out) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int t0 = warp * tok_per_warp;
  int t1 = min(t0 + tok_per_warp, ntok);
  uint32_t acc = 0;
  for (int t = t0; t < t1; t += 32 * UNROLL) {
    int pg[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; u++) pg[u] = (t + 32*u + lane < t1) ? __ldg(idx + t + 32*u + lane) : 0;
    uint4 kv[UNROLL][16];
    #pragma unroll
    for (int u = 0; u < UNROLL; u++) {
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int p = __shfl_sync(0xffffffff, pg[u], 4*i + (lane>>3));
        kv[u][i] = __ldg(K + (size_t)p * 8 + (lane & 7));
        kv[u][8+i] = __ldg(V + (size_t)p * 8 + (lane & 7));
      }
    }
    #pragma unroll
    for (int u = 0; u < UNROLL; u++)
      #pragma unroll
      for (int i = 0; i < 16; i++) acc ^= kv[u][i].x ^ kv[u][i].y ^ kv[u][i].z ^ kv[u][i].w;
  }
  if (acc == 0x12345678) out[0] = acc;
}

// Variant B: cp.async 16B into a multi-stage smem ring, page indices prefetched one stage ahead
// (in registers). Each CTA handles a contiguous token range, stage = TOK tokens. Threads: 256.
template<int TOK, int STAGES>
__global__ void __launch_bounds__(256) cpasync_kernel(const int* __restrict__ idx, const char* __restrict__ K, const char* __restrict__ V,
                               int ntok, int tok_per_cta, unsigned* out) {
  extern __shared__ __align__(128) char smem[];
  constexpr int PER = (TOK * 16 + 255) / 256;  // copies per thread per stage
  int t0 = blockIdx.x * tok_per_cta;
  int t1 = min(t0 + tok_per_cta, ntok);
  int nst = (t1 - t0 + TOK - 1) / TOK;
  int tid = threadIdx.x;
  uint32_t acc = 0;
  int pnext[PER];
  auto loadidx = [&](int s) {
    #pragma unroll
    for (int j = 0; j < PER; j++) {
      int c = tid + j * 256; int tk = c >> 4; int t = t0 + s * TOK + tk;
      pnext[j] = (c < TOK * 16 && s < nst && t < t1) ? __ldg(idx + t) : 0;
    }
  };
  auto issue = [&](int s) {
    if (s < nst) {
      char* dst = smem + (s % STAGES) * TOK * 256;
      #pragma unroll
      for (int j = 0; j < PER; j++) {
        int c = tid + j * 256;
        if (c < TOK * 16) {
          int tk = c >> 4, pc = c & 15;
          const char* src = (pc < 8 ? K : V) + (size_t)pnext[j] * 128 + (pc & 7) * 16;
          uint32_t d = (uint32_t)__cvta_generic_to_shared(dst + tk * 256 + pc * 16);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
        }
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };
  loadidx(0);
  #pragma unroll 1
  for (int s = 0; s < STAGES - 1; s++) { issue(s); loadidx(s + 1); }
  #pragma unroll 1
  for (int s = 0; s < nst; s++) {
    issue(s + STAGES - 1);
    loadidx(s + STAGES);
    asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 1));
    __syncthreads();
    const uint4* src = (const uint4*)(smem + (s % STAGES) * TOK * 256);
    #pragma unroll
    for (int c = tid; c < TOK * 16; c += 256) { uint4 v = src[c]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    __syncthreads();
  }
  if (acc == 0x12345678) out[0] = acc;
}

__global__ void seq_kernel(const uint4* __restrict__ a, size_t n, unsigned* out) {
  uint32_t acc = 0;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n; i += 4 * stride) {
    uint4 v0 = __ldg(a + i), v1 = __ldg(a + i + stride), v2 = __ldg(a + i + 2 * stride), v3 = __ldg(a + i + 3 * stride);
    acc ^= v0.x ^ v1.y ^ v2.z ^ v3.w ^ v0.w ^ v1.x ^ v2.y ^ v3.z;
  }
  for (; i < n; i += stride) { uint4 v = __ldg(a + i); acc ^= v.x ^ v.w; }
  if (acc == 0x12345678) out[0] = acc;
}
void run_seq(torch::Tensor a, int blocks, torch::Tensor out) {
  seq_kernel<<<blocks, 512>>>((const uint4*)a.data_ptr(), a.numel() * a.element_size() / 16, (unsigned*)out.data_ptr());
}

void run_ldg(torch::Tensor idx, torch::Tensor K, torch::Tensor V, int ntok, int blocks, int threads, int unroll, torch::Tensor out) {
  int warps = blocks * threads / 32;
  int tpw = (ntok + warps - 1) / warps;
  if (unroll == 1) ldg_kernel<1><<<blocks, threads>>>(idx.data_ptr<int>(), (const uint4*)K.data_ptr(), (const uint4*)V.data_ptr(), ntok, tpw, (unsigned*)out.data_ptr());
  else if (unroll == 2) ldg_kernel<2><<<blocks, threads>>>(idx.data_ptr<int>(), (const uint4*)K.data_ptr(), (const uint4*)V.data_ptr(), ntok, tpw, (unsigned*)out.data_ptr());
  else ldg_kernel<4><<<blocks, threads>>>(idx.data_ptr<int>(), (const uint4*)K.data_ptr(), (const uint4*)V.data_ptr(), ntok, tpw, (unsigned*)out.data_ptr());
}

void run_cpasync(torch::Tensor idx, torch::Tensor K, torch::Tensor V, int ntok, int blocks, int tok, int stages, torch::Tensor out) {
  int tpc = (ntok + blocks - 1) / blocks;
  #define L(T, S) if (tok == T && stages == S) { auto f = cpasync_kernel<T, S>; int sm = T*256*S; \
     cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); \
     f<<<blocks, 256, sm>>>(idx.data_ptr<int>(), (const char*)K.data_ptr(), (const char*)V.data_ptr(), ntok, tpc, (unsigned*)out.data_ptr()); return; }
  L(32, 4) L(32, 8) L(64, 4) L(64, 6) L(128, 3) L(128, 4) L(64, 3) L(32, 6) L(16, 8) L(16, 12)
  TORCH_CHECK(false, "bad config");
}
'''
cpp = '''
void run_ldg(torch::Tensor idx, torch::Tensor K, torch::Tensor V, int ntok, int blocks, int threads, int unroll, torch::Tensor out);
void run_cpasync(torch::Tensor idx, torch::Tensor K, torch::Tensor V, int ntok, int blocks, int tok, int stages, torch::Tensor out);
void run_seq(torch::Tensor a, int blocks, torch::Tensor out);
'''
mod = load_inline("gather_bench", cpp_sources=cpp, cuda_sources=src, functions=["run_ldg", "run_cpasync", "run_seq"],
                  extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)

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
    ts.sort()
    return ts[len(ts) // 2]

# sequential read reference
seq = torch.empty(nbytes // 4, dtype=torch.float32, device="cuda")
t = bench(lambda: seq.sum())
print(f"sequential torch.sum {nbytes/1e6:.0f} MB: {t:.1f} us = {nbytes/t/1e6:.2f} TB/s")
for bl in (132, 264, 528, 1056, 2112):
    t = bench(lambda: mod.run_seq(seq, bl, out))
    print(f"seq LDG.128 blocks {bl}x512: {t:.1f} us = {nbytes/t/1e6:.2f} TB/s")
for blocks_per_sm in (1, 2, 3, 4):
    for tok, st in ((32, 4), (32, 8), (64, 4), (64, 6), (128, 3), (128, 4), (16, 8), (16, 12)):
        smem = tok * 256 * st
        if smem * blocks_per_sm > 227 * 1024: continue
        blocks = 132 * blocks_per_sm
        t = bench(lambda: mod.run_cpasync(idx, K, V, ntok, blocks, tok, st, out))
        print(f"cp.async blocks/SM {blocks_per_sm} tok {tok} stages {st} (smem {smem//1024} KB): {t:.1f} us = {nbytes/t/1e6:.2f} TB/s")
