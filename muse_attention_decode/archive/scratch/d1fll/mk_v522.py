# v522 = v501 + D1F_LL (host bit 52): decode1 full's cross-cluster merge through flagged partial slots. Every cluster's row owner
# stores its merged row (64 dims + l, fixed reference) into slot [kc][row] of gpart (sentinel bits 0xffffffff = not written); the
# cluster holding the last early ticket polls the other 13 slots of its row, sums as they land, re-arms them, finalizes. No red.add,
# no release fence, no acquire spin, no separate read of the sums.
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v501.py").read()
def rep(old, new, cnt=1):
    global src
    n = src.count(old); assert n == cnt, (n, old[:100]); src = src.replace(old, new)
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool E2D = false, bool TLBW = false>   // TLBW",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool E2D = false, bool TLBW = false, bool LL = false>   // LL: flagged-slot cluster merge (D1F); TLBW")
rep("  if constexpr (E2D) { if (tid == 0) e2_ticket = atomicAdd(p.counter + (b * p.ngrp + grp) * C + rank, 1); }",
    "  if constexpr (E2D || LL) { if (tid == 0) e2_ticket = atomicAdd(p.counter + (b * p.ngrp + grp) * C + rank, 1); }")
rep("        if constexpr (E2D) { e2_a[0] = a0; e2_a[1] = a1; e2_a[2] = a2; e2_a[3] = a3; e2_a[4] = ls; e2_have = true; e2_ga = ga; }",
    "        if constexpr (E2D || LL) { e2_a[0] = a0; e2_a[1] = a1; e2_a[2] = a2; e2_a[3] = a3; e2_a[4] = ls; e2_have = true; e2_ga = ga; }")
rep("""  if (Kp == 1) return;
  if constexpr (E2D) {   // (nmine == 1: the lean merge's row sits in threads 0..15)""",
"""  if (Kp == 1) return;
  if constexpr (LL) {   // (nmine == 1: the row owner's merged row sits in threads 0..15: dims 4 d4..+3, l)
    float* slots = p.gpart + (size_t)(b * p.ngrp + grp) * Kp * ROWS * PSTR;
    const int row = orow(rank);
    if (tid == 0) s_flag[0] = e2_ticket == Kp - 1;
    csync();
    if (s_flag[0] == 0) {
      if (e2_have) {
        float* sl = slots + ((size_t)kc * ROWS + row) * PSTR;
        const int d4l = lane & 15;
        asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};\\n" :: "l"(sl + 4 * d4l), "f"(e2_a[0]), "f"(e2_a[1]), "f"(e2_a[2]), "f"(e2_a[3]) : "memory");
        if (d4l == 0) asm volatile("st.relaxed.gpu.global.f32 [%0], %1;\\n" :: "l"(sl + 64), "f"(e2_a[4]) : "memory");
      }
      return;
    }
    if (tid == 0) p.counter[(b * p.ngrp + grp) * C + rank] = 0;   // every ticket of this call was taken: re-arm
    if (warp != 0) return;
    const int d4l = lane & 15;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, al = 0.f;
    if (lane < 16) {
      if (e2_have) { a0 = e2_a[0]; a1 = e2_a[1]; a2 = e2_a[2]; a3 = e2_a[3]; al = e2_a[4]; }
      constexpr int KL = 14;   // D1F: 14 clusters per request
      unsigned pend = ((1u << KL) - 1u) & ~(1u << kc);
      int spins = 0;
      while (pend) {
        if (++spins > (1 << 22)) __trap();   // a missing slot would otherwise hang the GPU
        float v[KL][4], vl[KL];
        #pragma unroll
        for (int k = 0; k < KL; k++) {   // every pending slot's loads in flight at once (one L2 round trip per pass)
          const float* sl = slots + ((size_t)k * ROWS + row) * PSTR;
          if ((pend >> k) & 1u) {
            asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];\\n" : "=f"(v[k][0]), "=f"(v[k][1]), "=f"(v[k][2]), "=f"(v[k][3]) : "l"(sl + 4 * d4l));
            asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];\\n" : "=f"(vl[k]) : "l"(sl + 64));
          } else {
            v[k][0] = v[k][1] = v[k][2] = v[k][3] = vl[k] = 0.f;
          }
        }
        #pragma unroll
        for (int k = 0; k < KL; k++) {
          if (!((pend >> k) & 1u)) continue;
          const bool ok = __float_as_uint(v[k][0]) != 0xffffffffu && __float_as_uint(v[k][1]) != 0xffffffffu &&
                          __float_as_uint(v[k][2]) != 0xffffffffu && __float_as_uint(v[k][3]) != 0xffffffffu && __float_as_uint(vl[k]) != 0xffffffffu;
          if (__all_sync(0x0000ffffu, ok)) {
            a0 += v[k][0]; a1 += v[k][1]; a2 += v[k][2]; a3 += v[k][3]; al += vl[k];
            pend &= ~(1u << k);
            float* sl = slots + ((size_t)k * ROWS + row) * PSTR;
            const float sn = __uint_as_float(0xffffffffu);
            asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};\\n" :: "l"(sl + 4 * d4l), "f"(sn), "f"(sn), "f"(sn), "f"(sn) : "memory");
            if (d4l == 0) asm volatile("st.relaxed.gpu.global.f32 [%0], %1;\\n" :: "l"(sl + 64), "f"(sn) : "memory");
          }
        }
      }
    }
    __syncwarp();
    Part4 a;
    a.m = 0.f; a.l = al; a.o = make_float4(a0, a1, a2, a3);
    const bool act = lane < 16 && nmine > 0;
    const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + d4l * 8) : make_uint2(0, 0);
    finalize_row_s(p, a, vs, gv, tok0 + (row >> 4), grp * 16 + (row & 15), d4l, act);
    return;
  }
  if constexpr (E2D) {   // (nmine == 1: the lean merge's row sits in threads 0..15)""")
# host: D1F instance with LL (bit 52) before the E2 / TLB choices
rep("""    kern = ((pt_prefetch >> 31) & 1) ? (tcm ? attn_kernel<1, 3, true, false, false, false, true, 0, 0, true> : attn_kernel<1, 3, false, false, false, false, true, 0, 0, true>)""",
    """    kern = ((pt_prefetch >> 52) & 1) ? (tcm ? attn_kernel<1, 3, true, false, false, false, true, 0, 0, false, false, true> : attn_kernel<1, 3, false, false, false, false, true, 0, 0, false, false, true>) :
           ((pt_prefetch >> 31) & 1) ? (tcm ? attn_kernel<1, 3, true, false, false, false, true, 0, 0, true> : attn_kernel<1, 3, false, false, false, false, true, 0, 0, true>)""")
rep("D1F_E2 = False           # decode1 full (attn_kernel D1F): ticket merge across its 14 clusters (bit 31)",
    "D1F_E2 = False           # decode1 full (attn_kernel D1F): ticket merge across its 14 clusters (bit 31)\nD1F_LL = True            # decode1 full: flagged-slot cross-cluster merge (sentinel slots in gpart, last ticket polls; bit 52)")
rep("""                  | ((1 << 31) if (D1F_E2 and length == 1 and not cfg["window"] and batch == 1) else 0)""",
    """                  | ((1 << 31) if (D1F_E2 and length == 1 and not cfg["window"] and batch == 1) else 0)
                  | ((1 << 52) if (D1F_LL and length == 1 and not cfg["window"] and batch == 1) else 0)""")
rep("""        gpart = torch.zeros(max(1, batch * ngrp * K * length * 16 * 68 if K > 1 else 1), dtype=torch.float32, device=dev)""",
    """        gpart = torch.zeros(max(1, batch * ngrp * K * length * 16 * 68 if K > 1 else 1), dtype=torch.float32, device=dev)
        if D1F_LL and length == 1 and not cfg["window"] and batch == 1 and K > 1:
            gpart.view(torch.int32).fill_(-1)   # D1F_LL slots start as sentinels (not written)""")
rep('load_inline("muse_attn_v501"', 'load_inline("muse_attn_v522"')
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v522.py", "w").write(src)
print("ok", len(src))
