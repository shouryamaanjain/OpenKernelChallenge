#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// one thread streams `total` bytes of an L2-resident buffer (src, `span` bytes, read cyclically from a per-CTA offset)
// into an NS-slot smem ring with CHUNK-byte bulk copies (NS in flight); reports clocks for the whole stream
__global__ void __launch_bounds__(128, 1) l2in_k(const uint8_t* __restrict__ src, long long span, long long total, int chunk, int ns, long long* out, int nis, int lockstep) {
  extern __shared__ __align__(1024) uint8_t sm[];
  // nis issuing threads (lane 0 of warps 0..nis-1), each with its own ns-slot ring and barriers; total split evenly
  const int is = threadIdx.x >> 5;
  if ((threadIdx.x & 31) != 0 || is >= nis) return;
  const uint32_t sb = s2u(sm) + is * ns * chunk, bars = s2u(sm) + nis * ns * chunk + is * ns * 8;
  total /= nis;
  const long long stride = lockstep ? (long long)nis * chunk : chunk;
  for (int i = 0; i < ns; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * i));
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  const int n = (int)(total / chunk);
  const uint32_t ustride = (uint32_t)(lockstep ? (long long)nis * chunk : chunk);
  const uint32_t uspan = (uint32_t)span, uchunk = (uint32_t)chunk;
  uint32_t off = (uint32_t)(lockstep ? ((long long)is * chunk) % span : (((long long)blockIdx.x * 4 + is) * (span / 528)) / chunk * chunk);
  const uint32_t off0 = lockstep ? off : 0u;
  long long t0 = clock64();
  int s = 0; uint32_t wph = 0;   // slot to (re)use and the parity of its previous completion
  for (int i = 0; i < n; i++) {
    if (i >= ns) asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(bars + 8 * s), "r"(wph) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bars + 8 * s), "r"(uchunk) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sb + s * uchunk), "l"(src + off), "r"(uchunk), "r"(bars + 8 * s) : "memory");
    off += ustride; if (off + uchunk > uspan) off = off0;
    if (++s == ns) { s = 0; if (i >= ns) wph ^= 1u; }
  }
  // drain: the last min(n, ns) copies (slot s onward, in issue order)
  {
    const int k0 = n > ns ? n - ns : 0;
    for (int i = k0; i < n; i++) {
      const int sl = i % ns;   // once per copy at the end only
      const uint32_t ph = (uint32_t)((i / ns) & 1);
      asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(bars + 8 * sl), "r"(ph) : "memory");
    }
  }
  if (is == 0) out[blockIdx.x] = clock64() - t0;
}
void l2in_run(torch::Tensor src, torch::Tensor out, int64_t ctas, int64_t total, int64_t chunk, int64_t ns, int64_t nis, int64_t lockstep) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int smem = (int)(nis * ns * chunk + 8 * ns * nis + 1024);
  cudaFuncSetAttribute(l2in_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  l2in_k<<<(unsigned)ctas, 128, smem, st>>>((const uint8_t*)src.data_ptr(), (long long)src.numel(), (long long)total, (int)chunk, (int)ns, (long long*)out.data_ptr(), (int)nis, (int)lockstep);
}
