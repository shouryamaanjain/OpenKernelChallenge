#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// one thread issues NC copies back-to-back (no waits in between) and records the issue time; then waits for all.
// mode 0: bulk copies, one expect_tx per copy (own barrier each); 1: bulk copies, one expect_tx for all (one barrier);
// mode 2: 2D tensor copies (box 64 x 32 bf16 = 4 KB, like mq's x tiles), one expect_tx for all
__global__ void __launch_bounds__(32, 1) issue_k(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ src, int nc, int bytes, int mode, long long* out) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ __align__(8) uint64_t bars[64];
  if (threadIdx.x != 0) return;
  for (int i = 0; i < 64; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s2u(&bars[i])));
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  const uint32_t sb = s2u(sm);
  if (mode != 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(s2u(&bars[0])), "r"(nc * bytes) : "memory");
  long long t0 = clock64();
  for (int i = 0; i < nc; i++) {
    if (mode == 0) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(s2u(&bars[i])), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(sb + i * bytes), "l"(src + (size_t)blockIdx.x * 1048576 + (size_t)i * bytes), "r"(bytes), "r"(s2u(&bars[i])) : "memory");
    } else if (mode == 1) {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(sb + i * bytes), "l"(src + (size_t)blockIdx.x * 1048576 + (size_t)i * bytes), "r"(bytes), "r"(s2u(&bars[0])) : "memory");
    } else {
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   :: "r"(sb + i * 4096), "l"((uint64_t)&xmap), "r"(i * 64), "r"(0), "r"(s2u(&bars[0])) : "memory");
    }
  }
  long long t1 = clock64();
  if (mode == 0) { for (int i = 0; i < nc; i++) asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra W;\n}\n" :: "r"(s2u(&bars[i])) : "memory"); }
  else asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra W;\n}\n" :: "r"(s2u(&bars[0])) : "memory");
  long long t2 = clock64();
  out[blockIdx.x * 2] = t1 - t0; out[blockIdx.x * 2 + 1] = t2 - t0;
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) { cudaDriverEntryPointQueryResult q; cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q); }
  return fn;
}
void issue_run(torch::Tensor src, torch::Tensor x, torch::Tensor out, int64_t ctas, int64_t nc, int64_t bytes, int64_t mode) {
  CUtensorMap xmap;
  cuuint64_t dims[2] = {(cuuint64_t)x.size(1), (cuuint64_t)x.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)x.size(1) * 2};
  cuuint32_t box[2] = {64, 32}; cuuint32_t estr[2] = {1, 1};
  get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  auto st = at::cuda::getCurrentCUDAStream();
  const int smem = (int)(nc * (mode == 2 ? 4096 : bytes)) + 1024;
  cudaFuncSetAttribute(issue_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  issue_k<<<(unsigned)ctas, 32, smem, st>>>(xmap, (const uint8_t*)src.data_ptr(), (int)nc, (int)bytes, (int)mode, (long long*)out.data_ptr());
}
