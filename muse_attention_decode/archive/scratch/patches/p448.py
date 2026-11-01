# p448: attn8g3 in-CTA merge split: warpgroups 0 and 1 each merge and push one row half (hf 0 / hf 1) of the three consumers'
# partials (warpgroup 0 had merged and pushed both); warpgroup 2 only stages. Staging: [wg][hf][19][128] floats in the free ring.
# usage: p448.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
k0 = s.index("attn8g3_kernel(Params p, int chunk) {")
k1 = s.index("// ================================================================ lean verify1 sliding", k0)
body = s[k0:k1]
old = body[body.index("    // ---- 4c. the three partials meet in the (free) ring: consumers 1, 2 store (O, l, m), consumer 0 merges and pushes"):
           body.index("  if (!(tid < 128)) cluster_wait();   // consumer 0 waited before its push\n") + len("  if (!(tid < 128)) cluster_wait();   // consumer 0 waited before its push\n")]
new = """    // ---- 4c. the three partials meet in the (free) ring: warpgroup hf (0, 1) merges and pushes row half hf of all three
    // consumers' partials; each consumer stages the halves it does not merge itself ([wg][hf][19][128] floats)
    named_bar(7, 384);   // every tile consumed: the ring is free
    float* stg = reinterpret_cast<float*>(ring);
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      if (w == hf) continue;
      float* my = stg + ((w * 2 + hf) * 19) * 128;
      #pragma unroll
      for (int i = 0; i < 9; i++) {
        my[(2 * i) * 128 + wtid] = o[4 * i + 2 * hf];
        my[(2 * i + 1) * 128 + wtid] = o[4 * i + 2 * hf + 1];
      }
      my[18 * 128 + wtid] = m[hf];
    }
    named_bar(7, 384);
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) if (w == hf) {
      const int ka = hf == 0 ? 1 : 0, kb = 2;   // the other two consumers holding this half
      const float* sa = stg + ((ka * 2 + hf) * 19) * 128;
      const float* sb = stg + ((kb * 2 + hf) * 19) * 128;
      const float ma = sa[18 * 128 + wtid], mb = sb[18 * 128 + wtid];
      const float mm = fmaxf(fmaxf(m[hf], ma), mb);
      const float w0 = (m[hf] == -INFINITY) ? 0.f : ex2(m[hf] - mm), wa = (ma == -INFINITY) ? 0.f : ex2(ma - mm), wb = (mb == -INFINITY) ? 0.f : ex2(mb - mm);
      #pragma unroll
      for (int i = 0; i < 9; i++)
        #pragma unroll
        for (int e = 0; e < 2; e++) {
          const int c = 4 * i + 2 * hf + e;
          o[c] = fmaf(sb[(2 * i + e) * 128 + wtid], wb, fmaf(sa[(2 * i + e) * 128 + wtid], wa, o[c] * w0));
        }
      m[hf] = mm;
      // push: row (token 2*cwp + hf, head g) -> CTA row % C (thread pairs trade halves: 16-byte stores)
      cluster_wait();
      const uint32_t rx_base = smem_u32(RX);
      {
        const float lt = o[32 + 2 * hf];
        const float inv = lt > 0.f ? rcp_approx(lt) : 0.f;
        uint32_t x[4][2];
        #pragma unroll
        for (int mq = 0; mq < 4; mq++) {
          x[mq][0] = h2u(o[8 * mq + 2 * hf] * inv, o[8 * mq + 4 + 2 * hf] * inv);
          x[mq][1] = h2u(o[8 * mq + 1 + 2 * hf] * inv, o[8 * mq + 5 + 2 * hf] * inv);
        }
        const bool odd = t & 1;
        const int row = (2 * cwp + hf) * 8 + g;
        const int d = row % C, ri = row / C;
        const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR_H1) * 4, d);
        const uint32_t bar = map_rank(rxbar, d);
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const uint32_t g0 = odd ? x[2 * k][0] : x[2 * k + 1][0], g1 = odd ? x[2 * k][1] : x[2 * k + 1][1];
          const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
          const uint32_t k0 = odd ? x[2 * k + 1][0] : x[2 * k][0], k1 = odd ? x[2 * k + 1][1] : x[2 * k][1];
          const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
          st_async_v4u(dst + (16 * (2 * k + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
        }
        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
    }
  }
  if (!(tid < 256)) cluster_wait();   // consumers 0, 1 waited before their pushes
"""
body = body.replace(old, new)
s = s[:k0] + body + s[k1:]
open(dst, "w").write(s)
print("wrote", dst)
