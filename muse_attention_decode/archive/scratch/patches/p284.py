# v284 = v276 + attn8g3 epilogue: the 3-way consumer merge and the cluster push split between warpgroups 0 and 1
# (WG 0: dims 0..31 of every row + (m, l); WG 1: dims 32..63; WG 2 only contributes): ~half the shared-memory loads
# and DSMEM stores on the critical path.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index("__global__ void __launch_bounds__(512, 1) attn8g3_kernel"); z = s.index("def _module():")
k = s[a:z]
old = k[k.index("    // ---- 4c. the three partials meet in the (free) ring"):k.index("  if (!(tid < 128)) cluster_wait();   // consumer 0 waited before its push\n") + len("  if (!(tid < 128)) cluster_wait();   // consumer 0 waited before its push\n")]
new = r'''    // ---- 4c. the three partials meet in the (free) ring: warpgroups 0 and 1 each merge and push half of every row
    // (registers o[0..15] = dims 0..31 / o[16..31] = dims 32..63; both merge the row sums o[32..35]); WG 2 contributes.
    named_bar(7, 384);   // every tile consumed: the ring is free
    float* stg = reinterpret_cast<float*>(ring);   // [3][38][128]: (O, m) of warpgroup w, the part the others read
    {
      float* my = stg + w * 38 * 128;
      if (w == 2) {
        #pragma unroll
        for (int i = 0; i < 36; i++) my[i * 128 + wtid] = o[i];
      } else if (w == 0) {
        #pragma unroll
        for (int i = 16; i < 36; i++) my[i * 128 + wtid] = o[i];
      } else {
        #pragma unroll
        for (int i = 0; i < 16; i++) my[i * 128 + wtid] = o[i];
        #pragma unroll
        for (int i = 32; i < 36; i++) my[i * 128 + wtid] = o[i];
      }
      my[36 * 128 + wtid] = m[0];
      my[37 * 128 + wtid] = m[1];
    }
    named_bar(7, 384);
    auto merge_push = [&](auto W) {
      constexpr int WG = decltype(W)::value, K1 = WG == 0 ? 1 : 0;   // this warpgroup, the other merging one
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float m1 = stg[(K1 * 38 + 36 + hf) * 128 + wtid], m2 = stg[(2 * 38 + 36 + hf) * 128 + wtid];
        const float mm = fmaxf(fmaxf(m[hf], m1), m2);
        const float w0 = (m[hf] == -INFINITY) ? 0.f : ex2(m[hf] - mm), w1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm),
                    w2 = (m2 == -INFINITY) ? 0.f : ex2(m2 - mm);
        m[hf] = mm;
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          if (i < 8 && (i >> 2) != WG) continue;   // i 0..3: dims 0..31 (WG 0), 4..7: dims 32..63 (WG 1), 8: row sums
          #pragma unroll
          for (int e = 0; e < 2; e++) {
            const int c = 4 * i + 2 * hf + e;
            o[c] = fmaf(stg[(2 * 38 + c) * 128 + wtid], w2, fmaf(stg[(K1 * 38 + c) * 128 + wtid], w1, o[c] * w0));
          }
        }
      }
      // push: row (token 2*cwp + hf, head g) -> CTA row % C (thread pairs trade halves: 16-byte stores); this warpgroup's
      // half of the dims (key-chunk pair kk = WG), WG 0 also (m, l)
      cluster_wait();
      const uint32_t rx_base = smem_u32(RX);
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float lt = o[32 + 2 * hf];
        const float inv = lt > 0.f ? rcp_approx(lt) : 0.f;
        uint32_t x[2][2];
        #pragma unroll
        for (int q2 = 0; q2 < 2; q2++) {
          const int mm2 = 2 * WG + q2;
          x[q2][0] = h2u(o[8 * mm2 + 2 * hf] * inv, o[8 * mm2 + 4 + 2 * hf] * inv);
          x[q2][1] = h2u(o[8 * mm2 + 1 + 2 * hf] * inv, o[8 * mm2 + 5 + 2 * hf] * inv);
        }
        const bool odd = t & 1;
        const int row = (2 * cwp + hf) * 8 + g;
        const int d = row % C, ri = row / C;
        const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR_H1) * 4, d);
        const uint32_t bar = map_rank(rxbar, d);
        const uint32_t g0 = odd ? x[0][0] : x[1][0], g1 = odd ? x[0][1] : x[1][1];
        const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
        const uint32_t k0 = odd ? x[1][0] : x[0][0], k1 = odd ? x[1][1] : x[0][1];
        const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
        st_async_v4u(dst + (16 * (2 * WG + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
        if (WG == 0 && t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
    };
    if (w == 0) merge_push(std::integral_constant<int, 0>{});
    else if (w == 1) merge_push(std::integral_constant<int, 1>{});
  }
  if (!(tid < 256)) cluster_wait();   // consumers 0 and 1 waited before their pushes
'''
assert k.count(old) == 1
k = k.replace(old, new)
s = s[:a] + k + s[z:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
