# v574 = v573 + attn8q PG template flag: the fast (asynchronously released, unchecked) tile path also for pages > 1
# (verify-full with page 64 ran every tile through the per-row checked path + synchronous release: 0.84x of SGLang).
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep1(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80])
    s = s.replace(a, b)
rep1("template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD, bool PIPE = false, bool SPEC = false>   // QPDT",
     "template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD, bool PIPE = false, bool SPEC = false, bool PG = false>   // PG: fast tiles with pages > 1; QPDT")
rep1("""    return p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
  };
  auto issue_gather = [&](int tl, bool with_new) {""",
     """    return (PG || p.page_shift == 0) && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
  };
  auto issue_gather = [&](int tl, bool with_new) {""")
rep1("""      if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so(k), kb_t + off);
          cp_async16f(vst + so(k), vb_t + off);
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = gbase + 16 * k, pos = base + tk;
          const uint32_t kd = kst + so(k), vd = vst + so(k);
          if (pos < p1 && pos < s && pos < maxpos) {""",
     """      if ((PG || p.page_shift == 0) && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          uint64_t off;
          if constexpr (PG) off = (uint64_t)((r[k] << p.page_shift) + (uint32_t)((base + gbase + 16 * k) & page_mask)) * (uint32_t)row_bytes;
          else off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so(k), kb_t + off);
          cp_async16f(vst + so(k), vb_t + off);
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = gbase + 16 * k, pos = base + tk;
          const uint32_t kd = kst + so(k), vd = vst + so(k);
          if (pos < p1 && pos < s && pos < maxpos) {""")
rep1("      const int nfast = (p.page_shift == 0 && p.window == 0) ? max(0, min(min(s, maxpos), p1) - p0) / TILE : 0;",
     "      const int nfast = ((PG || p.page_shift == 0) && p.window == 0) ? max(0, min(min(s, maxpos), p1) - p0) / TILE : 0;")
rep1("(((pt_prefetch >> 51) & 1) ? attn8q_kernel<104, 0, 0, 0, QPD, false, true> : attn8q_kernel<104>)))));   // bits 34-35: QPD 6 / 7 / 4",
     "(((pt_prefetch >> 51) & 1) ? (page_shift ? attn8q_kernel<104, 0, 0, 0, QPD, false, true, true> : attn8q_kernel<104, 0, 0, 0, QPD, false, true>) : (page_shift ? attn8q_kernel<104, 0, 0, 0, QPD, false, false, true> : attn8q_kernel<104>))))));   // bits 34-35: QPD 6 / 7 / 4; pages > 1: PG")
open(dst, "w").write(s)
print("wrote", dst, len(s))
# (appended) the lean loop's leading fast tiles: the page-aware row offset too
s = open(dst).read()
old = """          const int4 ra = *reinterpret_cast<const int4*>(idxr + si * TILE + 4 * gbase);
          const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
          #pragma unroll
          for (int k = 0; k < 4; k++) {
            const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
            cp_async16f(kst + so4[k], kb_t + off);
            cp_async16f(vst + so4[k], vb_t + off);
          }
          cp_commit();
          cp_async_arrive(full0 + 8 * sl);
        } else {
          const bool fast = fast_tile(tl);
          issue_gather(tl, true);"""
new = """          const int4 ra = *reinterpret_cast<const int4*>(idxr + si * TILE + 4 * gbase);
          const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
          #pragma unroll
          for (int k = 0; k < 4; k++) {
            uint64_t off;
            if constexpr (PG) off = (uint64_t)((r[k] << p.page_shift) + (uint32_t)((p0 + tl * TILE + gbase + 16 * k) & page_mask)) * (uint32_t)row_bytes;
            else off = (uint64_t)r[k] * (uint32_t)row_bytes;
            cp_async16f(kst + so4[k], kb_t + off);
            cp_async16f(vst + so4[k], vb_t + off);
          }
          cp_commit();
          cp_async_arrive(full0 + 8 * sl);
        } else {
          const bool fast = fast_tile(tl);
          issue_gather(tl, true);"""
assert s.count(old) == 1
s = s.replace(old, new)
s = s.replace('load_inline("muse_attn_v571"', 'load_inline("muse_attn_v574"')
open(dst, "w").write(s)
print("patched lean loop")
