# v527 = v501 + HS ballot sorter (host bit 49 -> p.hsu bit 9): the hidden-sort warps bucket the chunk's entries into 32 buckets
# (lane c owns bucket c) with warp ballots instead of shared-memory atomics (the atomics' smem traffic slowed the main warps ~4 us
# on decode32 full: scratch/hsx). Main-warp code untouched.
import re, sys
src = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v501.py').read()

anchor = "      // fast path: two passes over the entries (pass 2 re-reads them from L2), 8 groups per thread in flight, branch-free\n"
assert src.count(anchor) == 1
ballot = r'''      if ((p.hsu >> 9) & 1) {   // ballot sorter: 32 buckets (entry >> bsh < 32); lane c keeps bucket c's count, then its next slot
        const uint32_t ltm = (1u << lane) - 1u;
        const int nh = ga - glo, ntl = ghi - gb;   // singles: head [glo, ga), tail [gb, ghi) (<= 3 each), warp 0 lanes 0..5
        // me: lanes holding my bucket (invalid lanes: none); mc: lanes holding bucket `lane`
        auto masks = [&](bool ok, int e, uint32_t& me, uint32_t& mc) {
          const int bk = e >> bsh;
          const uint32_t a = __ballot_sync(0xffffffffu, ok);
          me = ok ? a : 0u; mc = a;
          #pragma unroll
          for (int i = 0; i < 5; i++) {
            const uint32_t bi = __ballot_sync(0xffffffffu, ok && ((bk >> i) & 1));
            me &= ((bk >> i) & 1) ? bi : ~bi;
            mc &= ((lane >> i) & 1) ? bi : ~bi;
          }
        };
        int cnt = 0;
        #pragma unroll 1
        for (int pass = 0; pass < 2; pass++) {
          int base = 0;
          if (pass == 1) {   // bucket-major slots: base(c, w) = k0 + sum_{c' < c} total(c') + sum_{w' < w} count(c, w')
            int tot = 0, pre = 0;
            #pragma unroll
            for (int w2 = 0; w2 < 4; w2++) { const int v = hs_all[32 * w2 + lane]; tot += v; pre += (w2 < sw) ? v : 0; }
            int inc = tot;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) { const int o = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += o; }
            base = k0 + inc - tot + pre;
          }
          if (sw == 0) {
            const bool ok = lane < nh + ntl;
            const int e = ok ? __ldg(ptab + (lane < nh ? glo + lane : gb + (lane - nh))) : 0;
            uint32_t me, mc;
            masks(ok, e, me, mc);
            if (pass == 0) cnt += __popc(mc);
            else {
              const int dst = __shfl_sync(0xffffffffu, base, (e >> bsh) & 31) + __popc(me & ltm);
              if (ok) sbuf_[dst] = e;
              base += __popc(mc);
            }
          }
          #pragma unroll 1
          for (int u0 = 32 * sw; u0 < n4; u0 += 8 * 128) {   // warp-uniform trip count; 8 int4 per lane in flight
            int4 v[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) { const int u = u0 + lane + 128 * i; v[i] = (u < n4) ? __ldg(p4 + u) : make_int4(-1, -1, -1, -1); }
            #pragma unroll
            for (int i = 0; i < 8; i++) {
              const int ev[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
              #pragma unroll
              for (int j = 0; j < 4; j++) {
                const bool ok = ev[j] >= 0;
                const int e = ok ? ev[j] : 0;
                uint32_t me, mc;
                masks(ok, e, me, mc);
                if (pass == 0) cnt += __popc(mc);
                else {
                  const int dst = __shfl_sync(0xffffffffu, base, (e >> bsh) & 31) + __popc(me & ltm);
                  if (ok) sbuf_[dst] = e;
                  base += __popc(mc);
                }
              }
            }
          }
          if (pass == 0) { hs_all[32 * sw + lane] = cnt; named_bar(13, NTHR); }
        }
        for (int kk = max(ns, k0) + st; kk < n; kk += NTHR) {   // tail tiles keep their order
          const int pos = p0_ + kk;
          sbuf_[kk] = pos < maxpos_ ? __ldg(ptab + pos) : 0;
        }
        named_arrive(14, 2 * NTHR);
        return;
      }
'''
src = src.replace(anchor, ballot + anchor)

h_old = "const int64_t tp = k_cache.size(0); int sh = 0; while ((tp >> sh) >= (l1s == 3 ? 256 : 32)) sh++; p.bshift = sh;"
assert src.count(h_old) == 1
h_new = "const bool hsb = (pt_prefetch >> 49) & 1;   // ballot sorter: 32 buckets\n    const int64_t tp = k_cache.size(0); int sh = 0; while ((tp >> sh) >= (l1s == 3 ? (hsb ? 32 : 256) : 32)) sh++; p.bshift = sh;"
src = src.replace(h_old, h_new)
u_old = "            (((pt_prefetch >> 44) & 1) ? 256 : 0);"
assert src.count(u_old) == 1
src = src.replace(u_old, "            (((pt_prefetch >> 44) & 1) ? 256 : 0) | (hsb ? 512 : 0);")

f_old = "HS_HSU = 12 # ... tiles streamed in position order before the sorted ones (multiple of 4; 0 = the kernel's 16; bits 36-39)\n"
assert src.count(f_old) == 1
src = src.replace(f_old, f_old + "HS_BALLOT = True  # ... sorter: 32 buckets by warp ballots, no shared-memory atomics (bit 49)\nHS_BALLOT_BATCHES = (32,)\n")
k_old = "                  | ((1 << 44) if (length == 1 and not cfg[\"window\"] and SORT_L1 and HIDDEN_SORT and HS_FAST) else 0)\n"
assert src.count(k_old) == 1
src = src.replace(k_old, k_old + "                  | ((1 << 49) if (length == 1 and not cfg[\"window\"] and SORT_L1 and HIDDEN_SORT and HS_BALLOT and batch in HS_BALLOT_BATCHES) else 0)\n")
assert src.count('"muse_attn_v501"') == 1
src = src.replace('"muse_attn_v501"', '"muse_attn_v527"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v527.py', 'w').write(src)
print("sub_v527.py", len(src.encode()))
