# p331 (on p329): verify1 full on 132 CTAs without clusters (V1F COOP, flag bit 30): each CTA's three-way-merged rows go to
# its own global slot (o / l in f16 as the push packs them, w = l 2^(m - OFFSET)); a ticket counter (never reset: every
# call adds 132, a CTA waits for the end of its call's block of tickets) replaces the red.add accumulation + last
# arriver; then CTA (head, split s < 64) finalizes row s of its head from the 66 slots (all 512 threads load in parallel).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, anchor=None):
    global s
    st = s.index(anchor) if anchor else 0
    i = s.index(old, st)
    s = s[:i] + new + s[i + len(old):]
G3 = "attn8g3_kernel(Params p, int chunk) {"
rep("template <bool FULL, bool V1S = false, bool V1F = false>   // full attention",
    "template <bool FULL, bool V1S = false, bool V1F = false, bool COOP = false>   // full attention")
rep("""  const int Kp = V1S ? 1 : (V1F ? 15 : p.K), Hkvp""", """  // COOP (verify1 full on 132 CTAs, clusters of 1): K = 66 per KV head, cooperative finalize
  constexpr int KCO = 66;
  const int Kp = V1S ? 1 : (V1F ? (COOP ? KCO : 15) : p.K), Hkvp""", G3)
rep("""  const int kc = V1S ? 0 : (V1F ? cid % 15 : cid % Kp), rest = V1S ? cid : (V1F ? cid / 15 : cid / Kp);""",
    """  const int kc = V1S ? 0 : (V1F ? cid % (COOP ? KCO : 15) : cid % Kp), rest = V1S ? cid : (V1F ? cid / (COOP ? KCO : 15) : cid / Kp);""", G3)
rep("""  if (Kp > 1 && tid == 32 && q == 0) {   // the head's accumulators and counters into L2""",
    """  if (!COOP && Kp > 1 && tid == 32 && q == 0) {   // the head's accumulators and counters into L2""", G3)
# consumer 0: slot stores instead of the push
rep("""      // push: row (token 2*cwp + hf, head g) -> CTA row % C (thread pairs trade halves: 16-byte stores)
      cluster_wait();
      const uint32_t rx_base = smem_u32(RX);""", """      if constexpr (COOP) {   // the merged rows -> this split's global slot (row: 128 B o / l, f16, as pushed; w at +128)
        uint8_t* slot = reinterpret_cast<uint8_t*>(p.gpart) + (size_t)(hkv * KCO + kc) * 64 * 144;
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
            const uint32_t k0 = odd ? x[2 * k + 1][0] : x[2 * k][0], k1 = odd ? x[2 * k + 1][1] : x[2 * k][1];
            const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
            *reinterpret_cast<uint4*>(slot + row * 144 + (16 * (2 * k + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2) = v;
          }
          if (t == 0) *reinterpret_cast<float*>(slot + row * 144 + 128) = lt * ex2(m[hf] - OFFSET);
        }
      } else {
      // push: row (token 2*cwp + hf, head g) -> CTA row % C (thread pairs trade halves: 16-byte stores)
      cluster_wait();
      const uint32_t rx_base = smem_u32(RX);""", G3)
rep("""        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
    }
  }
  if (!(tid < 128)) cluster_wait();   // consumer 0 waited before its push
""", """        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
      }
    }
  }
  if constexpr (COOP) {
    __syncthreads();   // consumer 0's slot stores precede the arrival (cumulativity through bar.sync)
    if (tid == 0) {    // ticket: every call adds 132; wait for the end of this call's block of tickets
      int old, v;
      asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;\\n" : "=r"(old) : "l"(p.counter) : "memory");
      const int target = (old / (2 * KCO) + 1) * (2 * KCO);
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(p.counter) : "memory");
        if (v - target >= 0) break;
        __nanosleep(32);
      }
    }
    __syncthreads();
    if (kc < 64) {   // row kc of this head from the 66 slots: thread (split group sg: splits sg, sg + 64; chunk c8)
      const int c8 = tid & 7, sg = tid >> 3;
      const uint8_t* base = reinterpret_cast<const uint8_t*>(p.gpart) + (size_t)hkv * KCO * 64 * 144 + (size_t)kc * 144;
      float acc[8], W = 0.f;
      #pragma unroll
      for (int e = 0; e < 8; e++) acc[e] = 0.f;
      #pragma unroll
      for (int u = 0; u < 2; u++) {
        const int sp = sg + 64 * u;
        if (sp < KCO) {
          const uint8_t* rp = base + (size_t)sp * 64 * 144;
          const float w = __ldcg(reinterpret_cast<const float*>(rp + 128));
          const uint4 xv = __ldcg(reinterpret_cast<const uint4*>(rp) + c8);
          W += w;
          const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&xw[e]));
            acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
            acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
          }
        }
      }
      #pragma unroll
      for (int sh = 8; sh <= 16; sh <<= 1) {
        W += __shfl_xor_sync(0xffffffffu, W, sh);
        #pragma unroll
        for (int e = 0; e < 8; e++) acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], sh);
      }
      float* red = reinterpret_cast<float*>(ring);   // [16 warps][8 chunks][9]
      if (lane < 8) {
        #pragma unroll
        for (int e = 0; e < 8; e++) red[(warp_id * 8 + c8) * 9 + e] = acc[e];
        red[(warp_id * 8 + c8) * 9 + 8] = W;
      }
      __syncthreads();
      if (warp_id == 0) {   // lane (warp quarter wq, chunk c8) sums warps wq, wq + 4, ...; the quarters join by shuffles
        const int wq = lane >> 3;
        float o8[8], lt = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; e++) o8[e] = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const float* rr = red + ((wq + 4 * k) * 8 + c8) * 9;
          #pragma unroll
          for (int e = 0; e < 8; e++) o8[e] += rr[e];
          lt += rr[8];
        }
        #pragma unroll
        for (int sh = 8; sh <= 16; sh <<= 1) {
          lt += __shfl_xor_sync(0xffffffffu, lt, sh);
          #pragma unroll
          for (int e = 0; e < 8; e++) o8[e] += __shfl_xor_sync(0xffffffffu, o8[e], sh);
        }
        const uint4 gv = *reinterpret_cast<const uint4*>(gs + kc * 128 + c8 * 16);
        finalize_row8s(p, lt, o8, vs, gv, tok0 + (kc >> 3), hkv * 8 + (kc & 7), c8, wq == 0);
      }
    }
    return;
  }
  if (!(tid < 128)) cluster_wait();   // consumer 0 waited before its push
""", G3)
rep("""    if (window == 0 && B == 1 && K == 15 && Hkv == 2 && page_shift == 0) k3 = attn8g3_kernel<true, false, true>;   // verify1 full""",
    """    if (window == 0 && B == 1 && K == 15 && Hkv == 2 && page_shift == 0) k3 = attn8g3_kernel<true, false, true>;   // verify1 full
    if (window == 0 && B == 1 && K == 66 && C == 1 && Hkv == 2 && page_shift == 0 && (pt_prefetch & 1073741824))
      k3 = attn8g3_kernel<true, false, true, true>;   // verify1 full, 132 CTAs, cooperative finalize (bit 30)""")
rep("""HEADF_K, HEADF_C = 15, 4   # q_len 8 full attention, batch 1 (head kernel): K clusters of C CTAs per KV head""",
    """HEADF_K, HEADF_C = 15, 4   # q_len 8 full attention, batch 1 (head kernel): K clusters of C CTAs per KV head
V1F_COOP = 1   # verify1 full on 132 CTAs (clusters of 1, cooperative finalize; needs 132 SMs) instead of HEADF_K x HEADF_C""")
rep("""    elif length == 8 and batch == 1:
        K, C = HEADF_K, HEADF_C""", """    elif length == 8 and batch == 1:
        K, C = HEADF_K, HEADF_C
        if V1F_COOP and hkv == 2 and page == 1 and torch.cuda.get_device_properties(dev).multi_processor_count >= 132:
            K, C = 66, 1""")
rep("""                  | (4194304 if oneh else 0)""", """                  | (4194304 if oneh else 0)
                  | (1073741824 if (length == 8 and not cfg["window"] and batch == 1 and K == 66 and C == 1) else 0)""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_v331"', s)
open(dst, "w").write(s)
print("ok")
