"""Patch a hybrid submission's external WGS kernel with OKC_MS1X4 (off unless -DOKC_MS1X4=1, or default 1 with the third
argument): the MS1 path (8-token jobs: mma.sync per warp, B from the x slot by ldmatrix) loads the B fragments of a
commit group's two k16 steps with ONE ldmatrix.x4 instead of two .x2 (steps s, s + 1 are k8 core matrices 2s .. 2s + 3,
contiguous 128 B apart in the slot): 8 fewer instructions per warp per stage (the steady-state MS1 stage body is 278
SASS instructions, 15 per word of decode / scale / MMA + 38 per stage).
usage: python tools/patch_ms1x4.py in.py out.py [default]"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 0
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_DEBUG\n#define OKC_DEBUG 0\n#endif\n",
    "#ifndef OKC_DEBUG\n#define OKC_DEBUG 0\n#endif\n#ifndef OKC_MS1X4\n#define OKC_MS1X4 %d  // MS1: one ldmatrix.x4 per two k16 steps (tools/patch_ms1x4.py)\n#endif\n" % dflt)
rep("""__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\\n" : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}""", """__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\\n" : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}""")
rep("  const uint32_t ms1_off = (uint32_t)((((tid & 31) >> 3) & 1) * 128 + (tid & 7) * 16);",
    "  const uint32_t ms1_off = (uint32_t)((((tid & 31) >> 3) & 1) * 128 + (tid & 7) * 16);\n"
    "  // MS1X4: lanes 8 m .. 8 m + 7 address core matrix m of the step pair (k8 groups 2 s .. 2 s + 3, 128 B apart)\n"
    "  const uint32_t ms1_off4 = (uint32_t)(((tid & 31) >> 3) * 128 + (tid & 7) * 16);")
rep("""#pragma unroll
          for (int jj = 0; jj < GS; ++jj) {
            uint32_t b0, b1;
            ldsm_x2(xring_s + (uint32_t)(xs * WGS_XS) + (uint32_t)((lg * 4 + h * GS + jj) * 256) + ms1_off, b0, b1);
            mma_bf16(d[0], af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3], b0, b1);
          }""", """          if constexpr (OKC_MS1X4 && GS % 2 == 0) {
#pragma unroll
            for (int jj = 0; jj < GS; jj += 2) {
              uint32_t b0, b1, b2, b3;
              ldsm_x4(xring_s + (uint32_t)(xs * WGS_XS) + (uint32_t)((lg * 4 + h * GS + jj) * 256) + ms1_off4, b0, b1, b2, b3);
              mma_bf16(d[0], af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3], b0, b1);
              mma_bf16(d[0], af[ci & 1][jj + 1][0], af[ci & 1][jj + 1][1], af[ci & 1][jj + 1][2], af[ci & 1][jj + 1][3], b2, b3);
            }
          } else {
#pragma unroll
          for (int jj = 0; jj < GS; ++jj) {
            uint32_t b0, b1;
            ldsm_x2(xring_s + (uint32_t)(xs * WGS_XS) + (uint32_t)((lg * 4 + h * GS + jj) * 256) + ms1_off, b0, b1);
            mma_bf16(d[0], af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3], b0, b1);
          }
          }""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_MS1X4 =", dflt)
