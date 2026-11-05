"""Patch a hybrid submission's external WGS kernel with OKC_MS1MAX (default 1 = unchanged; -DOKC_MS1MAX=k or the third
argument): jobs with up to 8 k tokens (n-tiles NTT <= k) run the MS1 path (mma.sync per warp, B from the x slot by
ldmatrix: one .x4 per two n-tiles per k16 step) instead of RS-wgmma.

Why: the H200 per-stage times (xlab20, bs256) are N8 1.05 (MS1, = the DRAM time per 36 KB stage), but RS-wgmma
N16 1.12, N24 1.18, N32 1.27 us: the register-A wgmma stages do not overlap decode and tensor work (middle budget ~
decode + MMA serialized), while the bench cost of decode + k mma.sync per word is 20.8 / 25.0 / 26.4 / 32 cycles for
k = 1..4 (pipes5/6), i.e. below the DRAM time up to k = 3. The x slot layout ([n8][k8 32][8 rows][16 B]) and the
accumulator layout (per warp: rows g / g + 8, columns 8 nt + 2 t) are the same for both paths, so the epilogues and
the stream-K fixups are unchanged.
usage: python tools/patch_ms2.py in.py out.py [default]"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 1
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_MS1\n#define OKC_MS1 1\n",
    "#ifndef OKC_MS1MAX\n#define OKC_MS1MAX %d  // MS1 path (mma.sync + ldmatrix B) for jobs with up to 8 x this many tokens (tools/patch_ms2.py)\n#endif\n"
    "#ifndef OKC_MS1\n#define OKC_MS1 1\n" % dflt)
if "void ldsm_x4(" not in src:
    rep("""__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\\n" : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}""", """__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\\n" : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}""")
rep("  if constexpr (OKC_MS1 && NTT == 1) { d[0][0] = 0.f; d[0][1] = 0.f; d[0][2] = 0.f; d[0][3] = 0.f; }",
    "  if constexpr (OKC_MS1 && NTT <= OKC_MS1MAX) {\n#pragma unroll\n"
    "    for (int nt = 0; nt < NTT; ++nt) { d[nt][0] = 0.f; d[nt][1] = 0.f; d[nt][2] = 0.f; d[nt][3] = 0.f; }\n  }")
rep("  const uint32_t ms1_off = (uint32_t)((((tid & 31) >> 3) & 1) * 128 + (tid & 7) * 16);",
    "  const uint32_t ms1_off = (uint32_t)((((tid & 31) >> 3) & 1) * 128 + (tid & 7) * 16);\n"
    "  // MS1MAX: ldmatrix.x4 over two n-tiles (lanes 16-31: the next n-tile, 4 KB further in the slot)\n"
    "  const uint32_t ms2_off = ms1_off + (uint32_t)((((tid & 31) >> 4) & 1) * 4096);")
rep("        if constexpr (OKC_MS1 && NTT == 1) {", "        if constexpr (OKC_MS1 && NTT <= OKC_MS1MAX) {\n          if constexpr (NTT == 1) {")
rep("""            mma_bf16(d[0], af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3], b0, b1);
          }
        } else {""", """            mma_bf16(d[0], af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3], b0, b1);
          }
          } else {  // MS1MAX: NTT n-tiles, one ldmatrix.x4 per two
#pragma unroll
          for (int jj = 0; jj < GS; ++jj) {
            const uint32_t sb = xring_s + (uint32_t)(xs * WGS_XS) + (uint32_t)((lg * 4 + h * GS + jj) * 256);
#pragma unroll
            for (int nt = 0; nt + 1 < NTT; nt += 2) {
              uint32_t b0, b1, b2, b3;
              ldsm_x4(sb + (uint32_t)(nt * 4096) + ms2_off, b0, b1, b2, b3);
              mma_bf16(d[nt], af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3], b0, b1);
              mma_bf16(d[nt + 1], af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3], b2, b3);
            }
            if constexpr ((NTT & 1) != 0) {
              uint32_t b0, b1;
              ldsm_x2(sb + (uint32_t)((NTT - 1) * 4096) + ms1_off, b0, b1);
              mma_bf16(d[NTT - 1], af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3], b0, b1);
            }
          }
          }
        } else {""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_MS1MAX =", dflt)
