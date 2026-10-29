# p334 (on v331b): decode1 sliding (D1S) cluster merge: senders push the merge weight w = l 2^(m - OFFSET) (with l)
# instead of (m, l); each owner's row is summed by ONE warp, lane = 2 dims, all 32 contributions unrolled (no cross-warp
# shared-memory reduction, no named barrier, no exponentials on the owner), then RMS norm x gate.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, anchor=None):
    global s
    st = s.index(anchor) if anchor else 0
    i = s.index(old, st)
    s = s[:i] + new + s[i + len(old):]
A = "attn_kernel(Params p, int chunk) {"
rep("""      if (g == 0) st_async_v2(dst + 32 * 4, a1.m[c], l, bar);""",
    """      if (g == 0) st_async_v2(dst + 32 * 4, D1S ? l * ex2(a1.m[c] - OFFSET) : a1.m[c], l, bar);   // D1S: the weight itself""", A)
rep("""    if (nmine == 1) lean(std::integral_constant<int, 2>{});""",
"""    if (D1S) {   // one row per owner (ranks 0..7): warp 0 sums the 32 contributions, lane = dims 2 lane, 2 lane + 1
      if (warp == 0 && nmine == 1) {
        constexpr int NCD = 32;   // 16 CTAs x 2 warp pairs
        const int rstr2 = nmine_max * PSTR_H1;
        const float* rows = RX;
        const int row = orow(rank), j = row >> 4, qh = grp * 16 + (row & 15);
        const uint32_t gw = *reinterpret_cast<const uint32_t*>(gs + 4 * lane);   // gates of dims 2 lane, 2 lane + 1 (f16)
        __nv_bfloat16* op = p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 2 * lane;
        mbar_wait(smem_u32(rxbar), 0);
        float w[NCD];
        uint32_t hv[NCD];
        #pragma unroll
        for (int k = 0; k < NCD; k++) {
          w[k] = rows[k * rstr2 + 32];
          hv[k] = reinterpret_cast<const uint32_t*>(rows + k * rstr2)[lane];
        }
        float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}}, ws[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k = 0; k < NCD; k++) {
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hv[k]));
          acc[k & 3][0] = fmaf(w[k], f.x, acc[k & 3][0]);
          acc[k & 3][1] = fmaf(w[k], f.y, acc[k & 3][1]);
          ws[k & 3] += w[k];
        }
        float a0 = (acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0]), a1 = (acc[0][1] + acc[1][1]) + (acc[2][1] + acc[3][1]);
        const float lsum = (ws[0] + ws[1]) + (ws[2] + ws[3]);
        const float inv = vs * rcp_approx(lsum);
        a0 *= inv; a1 *= inv;
        float ss = fmaf(a0, a0, a1 * a1);
        #pragma unroll
        for (int sh = 1; sh < 32; sh <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw));
        const __nv_bfloat162 ob = __floats2bfloat162_rn(a0 * r * gf.x, a1 * r * gf.y);
        *reinterpret_cast<__nv_bfloat162*>(op) = ob;
      }
    } else if (nmine == 1) lean(std::integral_constant<int, 2>{});""", A)
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_v334"', s)
open(dst, "w").write(s)
print("ok")
