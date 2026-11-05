// Does a warpgroup's back-to-back wgmma pair with the SAME B descriptor read B from shared memory once or twice?
// Consumer warpgroup 0 issues RS m64n128k16 pairs (A0, B0) (A1, Bx): mode 0 Bx = B0 (shared), mode 1 Bx = B1 (a
// different tile), mode 2 no wgmma. Warps of warpgroup 1 stream LDS.128 over a separate 64 KB region and report
// their bytes / clk: if the shared-B pair reads B once, the LDS warps see more shared-memory bandwidth in mode 0.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
template <int TN> DEV void wg_rs128(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, %69;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(TN));
}
// sw: 1 = 128B, 2 = 64B, 3 = 32B, 0 = none; lbo / sbo in bytes
DEV uint64_t gdesc(uint32_t saddr, int sw, int lbo, int sbo) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)((lbo >> 4) & 0x3FFF) << 16;
  d |= (uint64_t)((sbo >> 4) & 0x3FFF) << 32;
  d |= (uint64_t)sw << 62;
  return d;
}
DEV uint64_t make_desc(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
template <int MODE, int LW>
__global__ void __launch_bounds__(128 + LW * 32, 1) bench4(long long* out, int iters) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t sb = smem_u32(sm), sa = (sb + 1023) & ~1023u;
  unsigned char* gsa = sm + (sa - sb);
  // [B0 16 KB][B1 16 KB][LDS region 64 KB][done flag]
  const uint32_t b0 = sa, b1 = sa + 16384, lr = sa + 32768;
  volatile int* done = (volatile int*)(gsa + 32768 + 65536);
  for (int i = threadIdx.x; i < (32768 + 65536) / 4; i += blockDim.x) ((uint32_t*)gsa)[i] = (i * 2654435761u) & 0x3f3f3f3f;
  if (threadIdx.x == 0) *done = 0;
  __syncthreads();
  if (threadIdx.x >= 128) {
    const int tid = threadIdx.x - 128;
    long long t0 = clock64(), n = 0;
    uint32_t acc = 0;
    while (*done == 0) {
#pragma unroll
      for (int u = 0; u < 16; u++) {
        uint32_t ad = lr + (((int)n * 16 + u) * LW * 32 + tid) * 16 % 65536, v0, v1, v2, v3;
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(ad) : "memory");
        acc ^= v0 ^ v1 ^ v2 ^ v3;
      }
      n++;
    }
    long long t1 = clock64();
    if ((tid & 31) == 0) { out[blockIdx.x * 16 + 8 + tid / 32] = n * 16 * 512; out[blockIdx.x * 16 + 4] = t1 - t0; }
    if (acc == 0x12345678u) out[0] = 0;
    return;
  }
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  uint32_t a0[4] = {0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u}, a1[4] = {0x3f803f81u, 0x3f803f80u, 0x3f803f80u, 0x3f803f82u};
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    if (MODE == 2) { __nanosleep(100); continue; }
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; k++) {
      if (MODE <= 1) {
        wg_rs128<0>(acc, a0, make_desc(b0 + k * 32));
        wg_rs128<0>(acc, a1, make_desc((MODE == 0 ? b0 : b1) + k * 32));
      } else if (MODE == 3) {        // 64B swizzle atoms: 8 rows x 64 B, k16 = 32 B inside one atom row
        wg_rs128<0>(acc, a0, gdesc(b0 + (k & 1) * 32 + (k >> 1) * 8192, 2, 16, 512));
        wg_rs128<0>(acc, a1, gdesc(b1 + (k & 1) * 32 + (k >> 1) * 8192, 2, 16, 512));
      } else if (MODE == 4) {        // 32B swizzle atoms: 8 rows x 32 B = one k16 slice
        wg_rs128<0>(acc, a0, gdesc(b0 + k * 4096, 3, 16, 256));
        wg_rs128<0>(acc, a1, gdesc(b1 + k * 4096, 3, 16, 256));
      } else if (MODE == 5) {        // no swizzle: core matrices 8 rows x 16 B, LBO = K-direction step, SBO = 8-row step
        wg_rs128<0>(acc, a0, gdesc(b0 + k * 4096, 0, 2048, 128));
        wg_rs128<0>(acc, a1, gdesc(b1 + k * 4096, 0, 2048, 128));
      } else if (MODE == 6) {        // MN-major (N contiguous) 128B swizzle: k16 slice = 16 k-rows x 256 B
        wg_rs128<1>(acc, a0, gdesc(b0 + k * 4096, 1, 1024, 2048));
        wg_rs128<1>(acc, a1, gdesc(b1 + k * 4096, 1, 1024, 2048));
      } else {                       // MN-major 64B swizzle
        wg_rs128<1>(acc, a0, gdesc(b0 + k * 4096, 2, 512, 1024));
        wg_rs128<1>(acc, a1, gdesc(b1 + k * 4096, 2, 512, 1024));
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  long long t1 = clock64();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 64; i++) s += acc[i];
  if (threadIdx.x == 0) { out[blockIdx.x * 16] = t1 - t0; if (s == 12345.f) out[0] = 0; *done = 1; }
}
void run4(torch::Tensor out, int64_t mode, int64_t lw, int64_t iters, int64_t blocks) {
  auto st = at::cuda::getCurrentCUDAStream();
#define B4(md, w) if (mode == md && lw == w) { auto kf = bench4<md, w>; int sm_ = 32768 + 65536 + 2048; \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_); \
    kf<<<blocks, 128 + w * 32, sm_, st>>>((long long*)out.data_ptr(), (int)iters); return; }
  B4(0, 8) B4(1, 8) B4(2, 8) B4(3, 8) B4(4, 8) B4(5, 8) B4(6, 8) B4(7, 8)
  TORCH_CHECK(false, "no config");
}
