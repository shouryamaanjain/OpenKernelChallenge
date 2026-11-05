// wgmma throughput: per warpgroup a loop of {QK: 2x m64n64k32 SS e4m3, PV: 2x m64n72k32 RS e4m3} with
// commit/wait per group (like the attention consumer). Reports cycles per group for 1..4 warpgroups / SM.
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#define DEVI __device__ __forceinline__
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint64_t desc_sw64(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEVI void ss64(float (&d)[32], uint64_t da, uint64_t db, int sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "r"(sc));
}
DEVI void rs72(float (&d)[36], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(db));
}
template <int FL>   // QK + PV one group per iteration; FL bits: 1 fence.proxy.async x2, 2 named barrier, 4 mbarrier arrive+wait (own phase), 8 extra wg_fence
__global__ void k(int iters, float* out, long long* cyc) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const int wg = threadIdx.x >> 7;
  uint8_t* q = sm + wg * 16384; uint8_t* kk = q + 4096; uint8_t* vt = q + 8192;
  __shared__ __align__(8) uint64_t mb[4];
  for (int i = threadIdx.x & 127; i < 16384 / 16; i += 128) reinterpret_cast<uint4*>(q)[i] = make_uint4(0x30303030u, 0x30303030u, 0x30303030u, 0x30303030u);
  if ((threadIdx.x & 127) == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(&mb[wg])), "r"(4) : "memory");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  float s[32], o[36];
  for (int i = 0; i < 32; i++) s[i] = 0.f;
  for (int i = 0; i < 36; i++) o[i] = 0.f;
  uint32_t pa[4] = {0x30303030u, 0x30303030u, 0x30303030u, 0x30303030u};
  const uint64_t dq = desc_sw64(smem_u32(q)), dk = desc_sw64(smem_u32(kk)), dv = desc_sw64(smem_u32(vt));
  const uint32_t mbw = smem_u32(&mb[wg]);
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    if (FL & 4) {
      if ((threadIdx.x & 31) == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(mbw) : "memory");
      asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(mbw), "r"(it & 1) : "memory");
    }
    if (FL & 1) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    if (FL & 2) asm volatile("bar.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    wg_fence(); rs72(o, pa, dv); rs72(o, pa, dv + 2);
    if (FL & 1) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    if (FL & 8) wg_fence();
    ss64(s, dq, dk, 0); ss64(s, dq + 2, dk + 2, 1);
    wg_commit(); wg_wait0();
    pa[0] ^= __float_as_uint(s[it & 31]) & 1;   // keep a dependency on S
  }
  long long t1 = clock64();
  float acc = 0.f;
  for (int i = 0; i < 32; i++) acc += s[i];
  for (int i = 0; i < 36; i++) acc += o[i];
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
  if ((threadIdx.x & 127) == 0) cyc[blockIdx.x * 4 + wg] = t1 - t0;
}
int main() {
  float* out; long long* cyc; cudaMalloc(&out, 132 * 512 * 4); cudaMalloc(&cyc, 132 * 4 * 8);
  const int iters = 4000;
  for (int fl : {0, 1, 2, 4, 7, 8}) {
    for (int nwg = 1; nwg <= 4; nwg += 3) {
      auto fn = fl == 0 ? k<0> : fl == 1 ? k<1> : fl == 2 ? k<2> : fl == 4 ? k<4> : fl == 7 ? k<7> : k<8>;
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
      fn<<<132, 128 * nwg, 65536>>>(iters, out, cyc);
      cudaDeviceSynchronize();
      long long h[132 * 4]; cudaMemcpy(h, cyc, sizeof(h), cudaMemcpyDeviceToHost);
      double mx = 0; for (int i = 0; i < nwg; i++) mx = h[i] > mx ? h[i] : mx;
      printf("flags %d %d WG/SM: %7.1f cycles per iteration per WG  (%6.1f per iteration per SM)\n", fl, nwg, mx / iters, mx / iters / nwg); fflush(stdout);
    }
  }
  printf("%s\n", cudaGetErrorString(cudaGetLastError()));
  return 0;
}
