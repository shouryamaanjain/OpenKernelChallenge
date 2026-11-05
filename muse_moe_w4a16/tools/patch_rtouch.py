"""RTOUCH (A path): the L1 touches (LTOUCH in the loader warp, HTOUCH in the helper warp) use plain register loads
instead of cp.async.ca. Attention-session microbench (Nov 4, local H100): async copies into shared memory (cp.async,
small TMA) complete in order behind the SM's in-flight bulk copies (~6 us at 192 KB in flight), and a warp's later
plain loads are held behind its own pending cp.async; plain L2-hit loads are not held (~377 cycles) and L1 hits stay
63-82 cycles. So a cp.async.ca touch lands about when the consumer needs the row (later loads of the line merge into
the pending miss), and HTOUCH's count polls wait behind its own touches. RTOUCH issues every touch load of a row set
(up to LT_MAXR rows x 8 sectors per lane) before using any result (one L2 round trip per touch), x rows with
ld.global.nc (the consumers read them with __ldg), W2 rows with ld.global.ca (load_b's first try is __ldca).
Default off = unchanged. usage: python tools/patch_rtouch.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
ALT = src.index('_X_ALT_SRCS["helper0"]') if '_X_ALT_SRCS["helper0"]' in src else len(src)
END = src.index('_D1K_CUDA = r"""')  # the A path's source ends before D1K's


def rep(a, b, n=1):
    global src
    cnt = src[:END].count(a)
    assert cnt == n, (a[:80], cnt)
    head, tail = src[:END], src[END:]
    src = head.replace(a, b) + tail


rep("""__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const void* src) {""",
    """#ifdef RTOUCH
// RTOUCH: L1 touches by plain loads (results folded into a never-taken store so they are kept)
__device__ __forceinline__ uint32_t rt_ld_ca(const void* p) {
  uint32_t v;
  asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t rt_ld_nc(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
#endif
__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const void* src) {""")

LT_OLD = """          for (int i = lane; i < d.ncols * (HD * 2 / 32); i += 32) {
            const int r = i / (HD * 2 / 32), sct = i % (HD * 2 / 32);
            const int pair = S.pairs[S.off[d.e] + d.col0 + r];
            const char* row = reinterpret_cast<const char*>(d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD
                                                                         : p.inter + S.coff + (size_t)pair * HD);
            cp_async16_ca(smem_u32(S.tscr + lane), row + sct * 32);
          }
          asm volatile("cp.async.commit_group;" ::: "memory");"""
LT_NEW = """#ifdef RTOUCH
          {
            const char* rw[LT_MAXR];
#pragma unroll
            for (int r = 0; r < LT_MAXR; r++) {
              const int pair = r < d.ncols ? (int)S.pairs[S.off[d.e] + d.col0 + r] : 0;
              rw[r] = reinterpret_cast<const char*>(d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD
                                                               : p.inter + S.coff + (size_t)pair * HD);
            }
            uint32_t tv[LT_MAXR * 8];
            if (d.kind == 1) {
#pragma unroll
              for (int k = 0; k < LT_MAXR * 8; k++)
                tv[k] = (k >> 3) < d.ncols ? rt_ld_nc(rw[k >> 3] + (lane + 32 * (k & 7)) * 32) : 0u;
            } else {
#pragma unroll
              for (int k = 0; k < LT_MAXR * 8; k++)
                tv[k] = (k >> 3) < d.ncols ? rt_ld_ca(rw[k >> 3] + (lane + 32 * (k & 7)) * 32) : 0u;
            }
            uint32_t tacc = 0u;
#pragma unroll
            for (int k = 0; k < LT_MAXR * 8; k++) tacc ^= tv[k];
            if (tacc == 0x9e3779b9u) S.tscr[0].x = tacc;  // (never: keeps the touch loads)
          }
#else
""" + LT_OLD + """
#endif"""
rep(LT_OLD, LT_NEW, n=2)

HT_OLD = """  auto touch = [&](int e) {
    const int nc = min(S.cnt[e], 3), base = S.off[e];  // (L1 holds about 3 rows next to the weight ring)
    for (int t = 0; t < nc; t++) {
      const char* row = reinterpret_cast<const char*>(p.inter + S.coff + (size_t)S.pairs[base + t] * HD);
#pragma unroll 4
      for (int k = lane; k < HD * 2 / 32; k += 32) cp_async16_ca(smem_u32(S.tscr + lane), row + k * 32);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };"""
HT_NEW = """  auto touch = [&](int e) {
    const int nc = min(S.cnt[e], 3), base = S.off[e];  // (L1 holds about 3 rows next to the weight ring)
#ifdef RTOUCH
    const char* rw[3];
#pragma unroll
    for (int t = 0; t < 3; t++)
      rw[t] = reinterpret_cast<const char*>(p.inter + S.coff + (size_t)(t < nc ? (int)S.pairs[base + t] : 0) * HD);
    uint32_t tv[24];
#pragma unroll
    for (int k = 0; k < 24; k++) tv[k] = (k >> 3) < nc ? rt_ld_ca(rw[k >> 3] + (lane + 32 * (k & 7)) * 32) : 0u;
    uint32_t tacc = 0u;
#pragma unroll
    for (int k = 0; k < 24; k++) tacc ^= tv[k];
    if (tacc == 0x9e3779b9u) S.tscr[1].x = tacc;  // (never: keeps the touch loads)
#else
    for (int t = 0; t < nc; t++) {
      const char* row = reinterpret_cast<const char*>(p.inter + S.coff + (size_t)S.pairs[base + t] * HD);
#pragma unroll 4
      for (int k = lane; k < HD * 2 / 32; k += 32) cp_async16_ca(smem_u32(S.tscr + lane), row + k * 32);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
  };"""
rep(HT_OLD, HT_NEW)
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
