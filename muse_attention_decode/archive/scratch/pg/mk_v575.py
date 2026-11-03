# v575 = v574 + attn8g3 PGF template flag: fast tiles (asynchronous release) with pages > 1 for the generic full-attention
# instance (verify1 full with pages > 1 ran every tile through the checked path + synchronous release: dp page 64 0.58x SGLang).
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep1(a, b, region=False):
    global s
    if region:   # inside attn8g3_kernel only (attn8g4 repeats its gather code)
        i0 = s.index("__global__ void __launch_bounds__(512, 1) attn8g3_kernel(")
        i1 = s.index("__global__ void __launch_bounds__(512, 1) attn8y_kernel(")
        mid = s[i0:i1]
        assert mid.count(a) == 1, (mid.count(a), a[:90])
        s = s[:i0] + mid.replace(a, b) + s[i1:]
        return
    assert s.count(a) == 1, (s.count(a), a[:90])
    s = s.replace(a, b)
rep1("bool SP = false, bool DC = false, int PD3 = G3PD, int FL3 = 0>   // F1: one proxy fence",
     "bool SP = false, bool DC = false, int PD3 = G3PD, int FL3 = 0, bool PGF = false>   // PGF: fast tiles with pages > 1; F1: one proxy fence")
rep1("""    return psh == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = ring_u + (tl % GS3) * G3SLOT, vst = kst + H_KT;""",
     """    return (PGF || psh == 0) && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = ring_u + (tl % GS3) * G3SLOT, vst = kst + H_KT;""", True)
rep1("""      if (psh == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16fp(kst + so[k], kb_t + off);
          cp_async16fp(vst + so[k], vb_t + off);
        }""",
     """      if ((PGF || psh == 0) && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          uint64_t off;
          if constexpr (PGF) off = (uint64_t)((r[k] << psh) + (uint32_t)((base + ftk + 32 * k) & page_mask)) * (uint32_t)row_bytes;
          else off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16fp(kst + so[k], kb_t + off);
          cp_async16fp(vst + so[k], vb_t + off);
        }""", True)
rep1("""    if (window != 0 && B == 1 && K == 1 && Hkv == 2 && page_shift == 0 && rope) k3 = attn8g3_kernel<false, true>;   // verify1 sliding""",
     """    if (window == 0 && page_shift != 0) k3 = attn8g3_kernel<true, false, false, 0, false, false, false, false, false, false, false, false, G3PD, 0, true>;   // pages > 1: PGF
    if (window != 0 && B == 1 && K == 1 && Hkv == 2 && page_shift == 0 && rope) k3 = attn8g3_kernel<false, true>;   // verify1 sliding""")
s = s.replace('load_inline("muse_attn_v574"', 'load_inline("muse_attn_v575"')
open(dst, "w").write(s)
print("wrote", dst, len(s))
