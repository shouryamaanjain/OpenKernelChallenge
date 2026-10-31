#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mwait(uint32_t b, uint32_t ph) { asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(b), "r"(ph) : "memory"); }
DEV void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(n), "r"(bar) : "memory");
}
// R = 64 row tiles at m = 128: every CTA streams its own W (wb bytes per step, DRAM) and the shared x (xb bytes per
// step, lockstep: all CTAs read the same x offsets) through an NS-slot ring; W and x issued by two lanes of different
// warps on one full barrier per slot; a consumer warp releases each slot as soon as it lands (no compute)
__global__ void __launch_bounds__(96, 1) x64_k(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, int steps, int wb, int xb, int ns, long long* out) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ __align__(8) uint64_t full[16], empty[16];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t sb = s2u(sm), slot = (uint32_t)(wb + xb);
  if (threadIdx.x == 0) {
    for (int i = 0; i < ns; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s2u(&full[i])));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s2u(&empty[i])));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  long long t0 = clock64();
  if (lane == 0 && warp < 2) {   // warp 0: W (+ arm), warp 1: x
    int s = 0; uint32_t ph = 0;
    for (int i = 0; i < steps; i++) {
      if (i >= ns) mwait(s2u(&empty[s]), ph);
      if (warp == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(s2u(&full[s])), "r"((uint32_t)(wb + xb)) : "memory");
        if (wb) bulk(sb + s * slot, w + ((size_t)blockIdx.x * steps + i) * wb, (uint32_t)wb, s2u(&full[s]));
      } else if (xb) {
        bulk(sb + s * slot + wb, x + (size_t)i * xb, (uint32_t)xb, s2u(&full[s]));
      }
      if (++s == ns) { s = 0; if (i >= ns) ph ^= 1u; }
    }
  } else if (warp == 2 && lane == 0) {   // consumer: wait full, release
    int s = 0; uint32_t ph = 0;
    for (int i = 0; i < steps; i++) {
      mwait(s2u(&full[s]), ph);
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(s2u(&empty[s])) : "memory");
      if (++s == ns) { s = 0; ph ^= 1u; }
    }
    out[blockIdx.x] = clock64() - t0;
  }
}
void x64_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t ctas, int64_t steps, int64_t wb, int64_t xb, int64_t ns) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int smem = (int)(ns * (wb + xb)) + 1024;
  cudaFuncSetAttribute(x64_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  x64_k<<<(unsigned)ctas, 96, smem, st>>>((const uint8_t*)w.data_ptr(), (const uint8_t*)x.data_ptr(), (int)steps, (int)wb, (int)xb, (int)ns, (long long*)out.data_ptr());
}
