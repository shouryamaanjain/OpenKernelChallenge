#include <stdint.h>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
extern "C" __global__ void k_old(const uint32_t* q, const uint32_t* s, uint32_t* o, int n) {
  uint32_t x = 0, Sg = s[0], Sh = s[1];
  for (int i = threadIdx.x; i < n; i += 32) {
    uint32_t v = q[i];
    uint32_t a0 = hmul2(v & 0x81C081C0u, Sg);
    uint32_t a1 = hmul2((v << 3) & 0x81C081C0u, Sh);
    uint32_t a2 = hmul2((v << 6) & 0x81C081C0u, Sg);
    uint32_t a3 = hmul2(((v >> 3) & 0x01800180u) | ((v >> 7) & 0x00400040u) | ((v << 1) & 0x80008000u), Sh);
    x ^= a0 ^ a1 ^ a2 ^ a3;
  }
  o[threadIdx.x] = x;
}
extern "C" __global__ void k_new(const uint32_t* q, const uint32_t* s, uint32_t* o, int n) {
  uint32_t x = 0, Sg = s[0], Sh = s[1];
  for (int i = threadIdx.x; i < n; i += 32) {
    uint32_t v = q[i];
    uint32_t a0 = hmul2(v & 0x81C081C0u, Sg);
    uint32_t a1 = hmul2(__funnelshift_l(v, v, 10) & 0x81C081C0u, Sh);
    uint32_t a2 = hmul2(__funnelshift_l(v, v, 13) & 0x81C081C0u, Sg);
    uint32_t a3 = hmul2(((v & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
    x ^= a0 ^ a1 ^ a2 ^ a3;
  }
  o[threadIdx.x] = x;
}
extern "C" __global__ void k_v4(const uint32_t* q, const uint32_t* s, uint32_t* o, int n) {
  uint32_t x = 0, Sg = s[0], Sh = s[1];
  for (int i = threadIdx.x; i < n; i += 32) {
    uint32_t v = q[i];
    uint32_t a0 = hmul2(v & 0x81C081C0u, Sg);
    uint32_t a1 = hmul2((v << 3) & 0x81C081C0u, Sh);
    uint32_t a2 = hmul2((v << 6) & 0x81C081C0u, Sg);
    const uint64_t pr = (uint64_t)(v & 0x6C006C00u) * 0x42100u;
    uint32_t a3 = hmul2(((uint32_t)pr | (uint32_t)(pr >> 32)) & 0x81C081C0u, Sh);
    x ^= a0 ^ a1 ^ a2 ^ a3;
  }
  o[threadIdx.x] = x;
}
