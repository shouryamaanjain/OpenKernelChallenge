#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
// ooo probe: does out-of-order unit consumption close the small-m streaming tail? Every warp streams KU units of 1536 B
// (stream order [KU][G][1536], as rd's units) and "processes" each one (3 x 16 B per lane + ALU dependent ops ~ decode);
// MODE 0 = register double buffer (rd ST = 1: LDG unit n + 1 while unit n is processed), MODE 1 = shared-memory ring of
// CP slots filled by one TMA bulk copy per unit (own mbarrier), consumed in order, MODE 2 = the same ring consumed in
// completion order (any slot whose mbarrier completed; refill it with the next unit).
#include <cuda.h>
#include <stdint.h>

namespace ooo {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory"); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV uint32_t mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{ .reg .pred P; mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
DEV void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(parity) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV uint4 ldg(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint4 lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
template <int ALU> DEV uint32_t work(uint32_t acc, uint4 a, uint4 b, uint4 c) {
  acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w;
#pragma unroll
  for (int i = 0; i < ALU; i++) acc = __byte_perm(acc, acc >> 3, 0x5140 + i) ^ (acc << 5);   // PRMT + SHF + LOP3
  return acc;
}

template <int NW, int CP, int MODE, int ALU>
__global__ void __launch_bounds__(NW * 32, 1) kern(const uint8_t* __restrict__ w, uint32_t* __restrict__ out, int KU) {
  extern __shared__ __align__(128) uint8_t sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int G = gridDim.x * NW, gw = blockIdx.x * NW + warp;
  const uint8_t* base = w + (size_t)gw * 1536 + lane * 16;
  const size_t stride = (size_t)G * 1536;
  uint32_t acc = 0;
  if constexpr (MODE == 0) {
    uint4 c0 = ldg(base), c1 = ldg(base + 512), c2 = ldg(base + 1024);
    for (int n = 0; n < KU; n++) {
      uint4 n0 = c0, n1 = c1, n2 = c2;
      if (n + 1 < KU) { const uint8_t* p = base + (size_t)(n + 1) * stride; n0 = ldg(p); n1 = ldg(p + 512); n2 = ldg(p + 1024); }
      acc = work<ALU>(acc, c0, c1, c2);
      c0 = n0; c1 = n1; c2 = n2;
    }
  } else {
    const uint32_t bar0 = s2u(sm) + warp * CP * 8;
    const uint32_t ring0 = s2u(sm) + ((NW * CP * 8 + 127) & ~127) + warp * CP * 1536;
    if (lane == 0) {
#pragma unroll
      for (int s = 0; s < CP; s++) mbar_init(bar0 + 8 * s, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    const uint8_t* gb = w + (size_t)gw * 1536;
    auto issue = [&](int s, int n) {
      if (lane == 0) {   // the slot's generic-proxy reads (LDS, ordered by the __syncwarp before) precede the async-proxy refill
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        mbar_expect_tx(bar0 + 8 * s, 1536); bulk_g2s(ring0 + s * 1536, gb + (size_t)n * stride, 1536, bar0 + 8 * s);
      }
    };
#pragma unroll
    for (int s = 0; s < CP; s++) if (s < KU) issue(s, s);
    if constexpr (MODE == 1) {
      for (int n = 0; n < KU; n++) {
        const int s = n % CP;
        mbar_wait(bar0 + 8 * s, (n / CP) & 1);
        const uint32_t a = ring0 + s * 1536 + lane * 16;
        const uint4 x0 = lds(a), x1 = lds(a + 512), x2 = lds(a + 1024);
        __syncwarp();
        if (n + CP < KU) issue(s, n + CP);
        acc = work<ALU>(acc, x0, x1, x2);
      }
    } else {
      // completion order: slot s holds unit un[s] (phase ph[s]); take the first completed slot, oldest first
      int un[CP]; uint32_t ph = 0u;
#pragma unroll
      for (int s = 0; s < CP; s++) un[s] = s;
      int nxt = CP, head = 0;
      for (int d = 0; d < KU; d++) {
        int sel = -1;
        while (sel < 0) {
#pragma unroll
          for (int q = 0; q < CP; q++) {
            const int s = (head + q) % CP;
            if (sel < 0 && un[s] < KU && mbar_test(bar0 + 8 * s, (ph >> s) & 1u)) sel = s;
          }
        }
        const uint32_t a = ring0 + sel * 1536 + lane * 16;
        const uint4 x0 = lds(a), x1 = lds(a + 512), x2 = lds(a + 1024);
        __syncwarp();
        ph ^= 1u << sel;
#pragma unroll
        for (int s = 0; s < CP; s++) if (s == sel) { un[s] = nxt < KU ? nxt : KU; if (nxt < KU) { issue(s, nxt); } nxt++; }
        if (sel == head) head = (head + 1) % CP;
        acc = work<ALU>(acc, x0, x1, x2);
      }
    }
  }
  out[(size_t)gw * 32 + lane] = acc;
}
}  // namespace ooo

#define OOO_LIST(X) \
  X(16, 2, 0, 0) X(16, 2, 0, 10) X(16, 2, 1, 0) X(16, 2, 1, 10) X(16, 2, 2, 0) X(16, 2, 2, 10) \
  X(16, 4, 1, 0) X(16, 4, 1, 10) X(16, 4, 2, 0) X(16, 4, 2, 10) \
  X(32, 2, 0, 0) X(32, 2, 0, 10) X(32, 2, 1, 0) X(32, 2, 1, 10) X(32, 2, 2, 0) X(32, 2, 2, 10) \
  X(32, 4, 1, 0) X(32, 4, 1, 10) X(32, 4, 2, 0) X(32, 4, 2, 10)

int64_t ooo_run(torch::Tensor w, torch::Tensor out, int64_t ctas, int64_t nw, int64_t cp, int64_t mode, int64_t alu, int64_t ku) {
  auto st = at::cuda::getCurrentCUDAStream();
#define X(nw_, cp_, mode_, alu_)                                                                                   \
  if (nw == nw_ && cp == cp_ && mode == mode_ && alu == alu_) {                                                    \
    const int smem = mode_ == 0 ? 0 : ((nw_ * cp_ * 8 + 127) & ~127) + nw_ * cp_ * 1536;                            \
    auto kf = ooo::kern<nw_, cp_, mode_, alu_>;                                                                    \
    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);              \
    kf<<<(unsigned)ctas, nw_ * 32, smem, st>>>((const uint8_t*)w.data_ptr(), (uint32_t*)out.data_ptr(), (int)ku);  \
    return 0;                                                                                                       \
  }
  OOO_LIST(X)
#undef X
  return -1;
}
