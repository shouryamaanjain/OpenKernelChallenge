# p325: attn8g3 epilogue rework + no useless trailing Q.K^T
#  (1) the consumer loop issues Q.K^T(it + 3) only when that tile exists (it read another warpgroup's slot and
#      lengthened the last wait)
#  (2) every consumer warpgroup stages its partial (rows normalized by their sums, f16, exactly the 16-byte vectors the
#      old push sent) in the ring slot of its own last tile, plus the rows' weights w = l 2^(m - OFFSET) in its V^T
#      buffer; then all 512 threads merge one (row, 16-byte chunk) each (fixed reference: plain weighted sums) and
#      push it with one st.async (no serial 3-way merge on warpgroup 0, no 4-warp push)
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
k0 = s.index("attn8g3_kernel(Params p, int chunk) {")
k1 = s.index("\n}\n", s.index("mbar_wait(rxbar, 0);", k0))
body = s[k0:k1]

def rep(b, old, new, cnt=1):
    assert b.count(old) == cnt, (old[:80], b.count(old))
    return b.replace(old, new)

body = rep(body, """    issue_qk(w);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {""", """    if (w < ntiles) issue_qk(w);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {""")
body = rep(body, """      issue_qk(it + 3);
      wg_commit();
      wg_wait0();""", """      if (it + 3 < ntiles) issue_qk(it + 3);
      wg_commit();
      wg_wait0();""")

i0 = body.index("    // ---- 4c. the three partials meet in the (free) ring")
i1 = body.index("  mbar_wait(rxbar, 0);", i0)
new_epi = r'''    // ---- 4c. each consumer warpgroup stages its partial in the ring slot of its own last tile (no other warpgroup
    // reads that slot, no gather refills it): rows normalized by their sums in f16 (|O/l| <= max |v|), as the 16-byte
    // vectors the push sends (thread pairs trade halves), chunks swizzled by row parity; the rows' weights
    // w = l 2^(m - OFFSET) (fixed reference) go to its V^T buffer
    if (w < ntiles) {
      const int itl = w + 3 * ((ntiles - 1 - w) / 3);
      uint8_t* stage = ring + (itl % GS3) * G3SLOT;
      float* wb = reinterpret_cast<float*>(vtp + w * H_VT);
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float lt = o[32 + 2 * hf];
        const float inv = lt > 0.f ? rcp_approx(lt) : 0.f;
        uint32_t x[4][2];
        #pragma unroll
        for (int mm = 0; mm < 4; mm++) {
          x[mm][0] = h2u(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
          x[mm][1] = h2u(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
        }
        const bool odd = t & 1;
        const int row = (2 * cwp + hf) * 8 + g;
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const uint32_t g0 = odd ? x[2 * k][0] : x[2 * k + 1][0], g1 = odd ? x[2 * k][1] : x[2 * k + 1][1];
          const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
          const uint32_t k0_ = odd ? x[2 * k + 1][0] : x[2 * k][0], k1_ = odd ? x[2 * k + 1][1] : x[2 * k][1];
          const uint4 v = odd ? make_uint4(y0, y1, k0_, k1_) : make_uint4(k0_, k1_, y0, y1);
          const int c = 4 * k + 2 * (odd ? 1 : 0) + (t >> 1);
          *reinterpret_cast<uint4*>(stage + row * 128 + ((c ^ ((row & 1) << 2)) << 4)) = v;
        }
        if (t == 0) wb[row] = lt * ex2(m[hf] - OFFSET);
      }
    }
  }
  __syncthreads();   // every warpgroup's partial staged (the gatherer joins here)
  cluster_wait();    // every CTA's receive barrier initialized, before any push
  {   // the CTA's merged rows: thread (row r, 16-byte chunk c) -> CTA r % C, one 16-byte st.async per thread
    const int r = tid >> 3, c = tid & 7;
    float acc[8], W = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; e++) acc[e] = 0.f;
    #pragma unroll
    for (int k = 0; k < 3; k++) {
      if (k < ntiles) {
        const int itl = k + 3 * ((ntiles - 1 - k) / 3);
        const float wk = reinterpret_cast<const float*>(vtp + k * H_VT)[r];
        const uint4 xv = *reinterpret_cast<const uint4*>(ring + (itl % GS3) * G3SLOT + r * 128 + ((c ^ ((r & 1) << 2)) << 4));
        W += wk;
        const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&xw[e]));
          acc[2 * e] = fmaf(wk, f.x, acc[2 * e]);
          acc[2 * e + 1] = fmaf(wk, f.y, acc[2 * e + 1]);
        }
      }
    }
    const float inv = W > 0.f ? rcp_approx(W) : 0.f;
    const uint4 ov = make_uint4(h2u(acc[0] * inv, acc[1] * inv), h2u(acc[2] * inv, acc[3] * inv),
                                h2u(acc[4] * inv, acc[5] * inv), h2u(acc[6] * inv, acc[7] * inv));
    const int d = r % C, ri = r / C;
    const uint32_t dst = map_rank(smem_u32(RX) + ((rank * nmine_max + ri) * PSTR_H1) * 4, d);
    const uint32_t bar = map_rank(rxbar, d);
    st_async_v4u(dst + c * 16, ov, bar);
    if (c == 0) st_async_v2(dst + 32 * 4, OFFSET, W, bar);   // the owner's weight l 2^(m - OFFSET) = W
  }

'''
body = body[:i0] + new_epi + body[i1:]
s = s[:k0] + body + s[k1:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_v325"', s)
open(dst, "w").write(s)
print("ok")
