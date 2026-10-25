#include <cstdint>
#include <cuda_fp16.h>
__global__ void k(const uint32_t* in, uint32_t* out) {
  uint32_t x = in[threadIdx.x], r;
  asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
  uint32_t y;
  asm volatile("max.f16x2 %0, %1, %2;" : "=r"(y) : "r"(r), "r"(x));
  uint32_t z;
  asm volatile("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(z) : "r"(y), "r"(x), "r"(r));
  uint16_t e;
  asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e) : "r"(z));
  uint32_t pk;
  asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(pk) : "f"(__uint_as_float(x)), "f"(__uint_as_float(y)));
  out[threadIdx.x] = e + pk;
}
