// DSMEM push throughput: C CTAs per cluster, 256 threads; each CTA sends NB bytes in total, spread
// across the cluster's CTAs (row r -> CTA r % C), with different store widths. Receiver waits on an
// mbarrier (complete_tx) for the bytes it expects. Times (globaltimer, ns) from the post-barrier start.
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#define DEVI __device__ __forceinline__
DEVI unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint32_t map_rank(uint32_t a, int r) { uint32_t x; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(x) : "r"(a), "r"(r)); return x; }
DEVI void cl_sync() { asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void mbar_init(uint32_t b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEVI void mbar_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
DEVI void mbar_wait(uint32_t b, uint32_t ph) { uint32_t d; do { asm volatile("{.reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0,1,0,P;}" : "=r"(d) : "r"(b), "r"(ph) : "memory"); } while (!d); }
DEVI void sta2(uint32_t a, uint32_t x, uint32_t y, uint32_t b) { asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];" :: "r"(a), "r"(x), "r"(y), "r"(b) : "memory"); }
DEVI void sta4(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t b) { asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w), "r"(b) : "memory"); }
DEVI void stc4(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) { asm volatile("st.shared::cluster.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory"); }
DEVI void bulk(uint32_t dst, uint32_t src, uint32_t n, uint32_t b) { asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "r"(src), "r"(n), "r"(b) : "memory"); }

// rows: 128 rows of RB bytes per CTA (RB = 128 or 256), row r -> CTA r % C, slot rank.
template <int MODE>
__global__ void k(unsigned long long* out, int RB) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t bar;
  int rank, C; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank)); asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(C));
  const int tid = threadIdx.x;
  const int nmine = (128 + C - 1) / C;
  uint8_t* src = sm;                 // [128][RB] local data
  uint8_t* rx = sm + 128 * RB;       // [C][nmine][RB]
  for (int i = tid; i < 128 * RB / 4; i += blockDim.x) reinterpret_cast<uint32_t*>(src)[i] = i * 2654435761u;
  if (tid == 0) { mbar_init(smem_u32(&bar), 1); mbar_expect(smem_u32(&bar), (uint32_t)(C * nmine * RB)); }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  cl_sync();
  unsigned long long t0 = gt();
  const uint32_t rxb = smem_u32(rx), bb = smem_u32(&bar);
  if (MODE == 0 || MODE == 1 || MODE == 2) {
    // each row split over threads: chunk = 8 B (MODE 0) or 16 B (MODE 1, 2)
    const int cb = MODE == 0 ? 8 : 16;
    const int per_row = RB / cb;
    for (int i = tid; i < 128 * per_row; i += blockDim.x) {
      const int r = i / per_row, c = i % per_row;
      const int d = r % C, ri = r / C;
      const uint32_t dst = map_rank(rxb + ((rank * nmine + ri) * RB) + c * cb, d);
      const uint32_t* s = reinterpret_cast<const uint32_t*>(src + r * RB + c * cb);
      if (MODE == 0) sta2(dst, s[0], s[1], map_rank(bb, d));
      else if (MODE == 1) sta4(dst, s[0], s[1], s[2], s[3], map_rank(bb, d));
      else stc4(dst, s[0], s[1], s[2], s[3]);
    }
  } else if (MODE == 4) {
    // one bulk copy per destination CTA: rows for CTA d staged contiguously (src rows d, d+C, ... -> we
    // just copy a contiguous nmine*RB block from src)
    if (tid < C) {
      const int d = tid;
      bulk(map_rank(rxb + rank * nmine * RB, d), smem_u32(src + d * nmine * RB), nmine * RB, map_rank(bb, d));
    }
  } else {
    // MODE 3: one bulk copy per destination CTA run of rows? rows for CTA d are r = d, d+C, ... (strided):
    // one bulk copy per row (RB bytes)
    for (int r = tid; r < 128; r += blockDim.x) {
      const int d = r % C, ri = r / C;
      bulk(map_rank(rxb + ((rank * nmine + ri) * RB), d), smem_u32(src + r * RB), RB, map_rank(bb, d));
    }
  }
  unsigned long long t1 = gt();
  if (MODE == 2) { cl_sync(); }
  else mbar_wait(bb, 0);
  unsigned long long t2 = gt();
  if (tid == 0) { out[blockIdx.x * 4] = t1 - t0; out[blockIdx.x * 4 + 1] = t2 - t0; }
  cl_sync();
}
int main() {
  unsigned long long* out; cudaMalloc(&out, 4096 * 8);
  const char* nm[5] = {"st.async v2 (8B)", "st.async v4 (16B)", "st.cluster v4 + barrier", "bulk copy per row", "bulk copy per dest CTA"};
  for (int RB : {128, 136}) {
    for (int C : {2, 4, 8, 16}) {
      for (int mode = 0; mode < 5; mode++) {
        auto fn = mode == 0 ? k<0> : mode == 1 ? k<1> : mode == 2 ? k<2> : mode == 3 ? k<3> : k<4>;
        const int nmine = (128 + C - 1) / C;
        size_t smem = 128 * RB + C * nmine * RB;
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cudaLaunchConfig_t cfg = {}; cfg.gridDim = C * 8; cfg.blockDim = 256; cfg.dynamicSmemBytes = smem;
        cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
        cfg.attrs = at; cfg.numAttrs = 1;
        double s1 = 0, s2 = 0; int n = 0;
        for (int rep = 0; rep < 20; rep++) {
          cudaLaunchKernelEx(&cfg, fn, out, RB);
          cudaDeviceSynchronize();
          unsigned long long h[4096]; cudaMemcpy(h, out, C * 8 * 4 * 8, cudaMemcpyDeviceToHost);
          if (rep < 5) continue;
          for (int b = 0; b < C * 8; b++) { s1 += h[b * 4]; s2 += h[b * 4 + 1]; n++; }
        }
        cudaError_t e = cudaGetLastError();
        printf("RB %3d C %2d %-26s issue %7.0f ns  complete %7.0f ns %s\n", RB, C, nm[mode], s1 / n, s2 / n, e ? cudaGetErrorString(e) : "");
      }
    }
  }
  return 0;
}
