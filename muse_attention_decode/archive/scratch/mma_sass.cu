#include <cstdint>
__global__ void k(const uint32_t* in, float* out) {
  uint32_t a0 = in[threadIdx.x], a1 = in[threadIdx.x+32], a2 = in[threadIdx.x+64], a3 = in[threadIdx.x+96], b0 = in[threadIdx.x+128], b1 = in[threadIdx.x+160];
  float c0=0,c1=0,c2=0,c3=0;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  out[threadIdx.x] = c0+c1+c2+c3;
}
