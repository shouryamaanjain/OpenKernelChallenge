# v493 = v492 + attn8g3 OV (template flag, host bit 48, Python G3_OV): consumer loop with Q.K^T(it + 3) issued into the S
# buffer before softmax(it) (copy to sc first) and P.V(it) left in flight across the next softmax (P staged in pn).
import sys
src = open("sub_v492.py").read()
def rep(a, b, cnt=1, region=None):
    global src
    if region:
        i0 = src.index(region[0]); i1 = src.index(region[1], i0)
        seg = src[i0:i1]
        assert seg.count(a) == cnt, (a[:90], seg.count(a))
        src = src[:i0] + seg.replace(a, b) + src[i1:]
        return
    assert src.count(a) == cnt, (a[:90], src.count(a))
    src = src.replace(a, b)
rep('muse_attn_v492', 'muse_attn_v493', src.count('muse_attn_v492'))
REG = ("attn8g3_kernel(Params p, int chunk) {", "\n__global__")
rep("bool E2G = false, bool PM3 = false, bool F1 = false>", "bool E2G = false, bool PM3 = false, bool F1 = false, int OV = 0>")
rep("DEVI void wg_wait0() { asm volatile(\"wgmma.wait_group.sync.aligned 0;\\n\" ::: \"memory\"); }",
    "DEVI void wg_wait0() { asm volatile(\"wgmma.wait_group.sync.aligned 0;\\n\" ::: \"memory\"); }\n"
    "DEVI void wg_wait1() { asm volatile(\"wgmma.wait_group.sync.aligned 1;\\n\" ::: \"memory\"); }")
OLD_HEAD = """    issue_qk(w, false);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      // V tile (64 keys x 64 dims) -> V^T"""
NEW_HEAD = """    if constexpr (OV == 1) {   // FA3 order: Q.K^T(it) and P.V(it - 3) in flight together, softmax(it) under P.V(it - 3).
      // ptxas serializes every wgmma if a non-wgmma instruction defines any wgmma input register while a group is in flight:
      // the softmax works on a copy of S (sc) and writes P to pn; pr (the P.V A operand) is set only after wait_group 0;
      // one P.V instruction site (the last tile's P.V runs in an extra trip with a dummy Q.K^T).
      auto mask_tile = [&](uint32_t (&sx)[16], int itx) {
        const int pos0 = p0 + ptile(itx) * TILE;
        if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {   // masked keys -> f16 -inf
          #pragma unroll
          for (int i = 0; i < 8; i++)
            #pragma unroll
            for (int r = 0; r < 2; r++) {
              const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
              const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && (window == 0 || kp > s + j - window);
              const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && (window == 0 || kp + 1 > s + j - window);
              const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
              sx[2 * i + r] = (sx[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
            }
        }
      };
      float alpha[2] = {1.f, 1.f};
      issue_qk(w, false);
      wg_commit();
      wg_wait0();
      fence_u16(sh);
      {
        uint32_t sc[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) sc[i] = sh[i];
        mask_tile(sc, w);
        float Rn[2] = {R[0], R[1]}, an[2];
        uint32_t pn[2][4];
        softmax_h(sc, Rn, cs8, a8, pn, an);
        if (w < ntiles) {   // (a warpgroup without tiles keeps R and O untouched)
          R[0] = Rn[0]; R[1] = Rn[1];
          #pragma unroll
          for (int kk = 0; kk < 2; kk++)
            #pragma unroll
            for (int i = 0; i < 4; i++) pr[kk][i] = pn[kk][i];
        }
      }
      fence_u4(pr[0]); fence_u4(pr[1]);
      #pragma unroll 1
      for (int it = w + 3; it < ntiles + 3; it += 3) {
        const bool more = it < ntiles;
        {   // rescale O, V^T(it - 3) -> this warpgroup's buffer, release the slot (no wgmma in flight)
          const int itx = it - 3;
          uint32_t tv[2][4];
          const uint32_t sV = ring_u + (itx % GS3) * G3SLOT + H_KT;
          #pragma unroll
          for (int ui = 0; ui < 2; ui++)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
                         : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 1024 * ui));
          if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
            #pragma unroll
            for (int i = 0; i < 9; i++) {
              o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
              o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
            }
          }
          #pragma unroll
          for (int ui = 0; ui < 2; ui++) {
            const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
            const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\\n"
                         :: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
          }
          fence_async_smem();
          named_bar(8 + w, 128);
          if (wtid == 0) mbar_arrive(empty0 + 8 * (itx % GS3));
        }
        uint64_t dv0 = dvt, dv1 = dvt + 2;
        asm volatile("" : "+l"(dv0), "+l"(dv1));
        fence_u4(pr[0]); fence_u4(pr[1]);
        fence_f(o);
        if (more) issue_qk(it, false);   // Q.K^T(it) -> sh; its wgmma.fence covers o and pr
        else wg_fence();
        wg_commit();
        wgmma_n72(o, pr[0], dv0);    // P.V(it - 3)
        wgmma_n72(o, pr[1], dv1);
        wg_commit();
        wg_wait1();                  // Q.K^T(it) done; P.V(it - 3) runs under the softmax
        fence_u16(sh);
        uint32_t sc[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) sc[i] = sh[i];
        float Rn[2] = {R[0], R[1]}, an[2] = {1.f, 1.f};
        uint32_t pn[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
        if (more) {
          mask_tile(sc, it);
          softmax_h(sc, Rn, cs8, a8, pn, an);
        }
        // block boundary that depends on P (never taken: e4m3 NaN bytes cannot come out of the satfinite conversion), so ptxas
        // cannot hoist the wait below above the softmax
        if (__any_sync(0xffffffffu, (pn[0][0] & pn[1][3]) == 0x7f7f7f7fu)) __trap();
        wg_wait0();                  // P.V(it - 3) done: o, pr and the V^T buffer free
        fence_f(o);
        fence_u4(pr[0]); fence_u4(pr[1]);
        if (more) {
          R[0] = Rn[0]; R[1] = Rn[1]; alpha[0] = an[0]; alpha[1] = an[1];
          #pragma unroll
          for (int kk = 0; kk < 2; kk++)
            #pragma unroll
            for (int i = 0; i < 4; i++) pr[kk][i] = pn[kk][i];
        }
        fence_u4(pr[0]); fence_u4(pr[1]);
      }
    } else {
    issue_qk(w, false);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      // V tile (64 keys x 64 dims) -> V^T"""
rep(OLD_HEAD, NEW_HEAD, region=REG)
OLD_TAIL = """      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
    }
    float m[2] = {R[0] * 0.125f, R[1] * 0.125f};"""
NEW_TAIL = """      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
    }
    }
    float m[2] = {R[0] * 0.125f, R[1] * 0.125f};"""
rep(OLD_TAIL, NEW_TAIL, region=REG)
# dispatch: V1F instance with OV when host bit 48 is set
rep("(f1 ? attn8g3_kernel<true, false, true, 0, false, false, false, false, true> : attn8g3_kernel<true, false, true>)));   // verify1 full",
    "(f1 ? attn8g3_kernel<true, false, true, 0, false, false, false, false, true> : (((pt_prefetch >> 48) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, 1> : attn8g3_kernel<true, false, true>))));   // verify1 full")
# Python flag
rep("LEAN_V1S = True         # verify1 sliding on the lean kernel (lean8s)",
    "LEAN_V1S = True         # verify1 sliding on the lean kernel (lean8s)\nG3_OV = 0               # verify1 full (attn8g3 V1F): 1 = FA3-order consumer loop, P.V(t - 3) under softmax(t) (bit 48)")
rep("                  | ((1 << 55) if (G3_E2 and headf and length == 8 and batch == 1) else 0)",
    "                  | ((1 << 55) if (G3_E2 and headf and length == 8 and batch == 1) else 0)\n"
    "                  | ((1 << (47 + G3_OV)) if (G3_OV and headf and length == 8 and batch == 1) else 0)")

# FX (batched sliding) instances with OV 1: host bit 49 (Python G3_OV_FX)
rep("(f1 ? attn8g3_kernel<false, false, false, 3, true, false, false, false, true> : attn8g3_kernel<false, false, false, 3, true>)))",
    "(f1 ? attn8g3_kernel<false, false, false, 3, true, false, false, false, true> : (((pt_prefetch >> 49) & 1) ? attn8g3_kernel<false, false, false, 3, true, false, false, false, false, 1> : attn8g3_kernel<false, false, false, 3, true>))))")
rep("(f1 ? attn8g3_kernel<false, false, false, 2, true, false, false, false, true> : attn8g3_kernel<false, false, false, 2, true>)))",
    "(f1 ? attn8g3_kernel<false, false, false, 2, true, false, false, false, true> : (((pt_prefetch >> 49) & 1) ? attn8g3_kernel<false, false, false, 2, true, false, false, false, false, 1> : attn8g3_kernel<false, false, false, 2, true>))))")
rep("G3_OV = 0               # verify1 full (attn8g3 V1F): 1 = FA3-order consumer loop, P.V(t - 3) under softmax(t) (bit 48)",
    "G3_OV = 0               # verify1 full (attn8g3 V1F): 1 = FA3-order consumer loop, P.V(t - 3) under softmax(t) (bit 48)\n"
    "G3_OV_FX = False        # ... also for verify16/32 sliding (attn8g3 FX instances, bit 49; local +0.1..0.2 us worse)")
rep("                  | ((1 << (47 + G3_OV)) if (G3_OV and headf and length == 8 and batch == 1) else 0)",
    "                  | ((1 << (47 + G3_OV)) if (G3_OV and headf and length == 8 and batch == 1) else 0)\n"
    "                  | ((1 << 49) if (G3_OV_FX and length == 8 and cfg[\"window\"] and G3 and batch in G3_BATCHES) else 0)")

# OV 9 = probe: base consumer loop, the gatherer skips every gather past the first ring pass (slots keep stale finite data) --
# consumer-only rate of verify1 full (WRONG output; check runs only). Host bit 50, Python G3_OV = 9.
rep("""      const bool fast = fast_tile(tl);
      issue_gather(tl, true);
      cp_commit();
      if (fast) cp_async_arrive(full0 + 8 * (tl % GS3));
      else { cp_wait<0>(); mbar_arrive(full0 + 8 * (tl % GS3)); }
      if (!V1F && tl + GIX - G3PD < ntiles) {""", """      if (OV == 9 && tl >= GS3) { mbar_arrive(full0 + 8 * (tl % GS3)); continue; }   // probe: consumers re-read stale slots
      const bool fast = fast_tile(tl);
      issue_gather(tl, true);
      cp_commit();
      if (fast) cp_async_arrive(full0 + 8 * (tl % GS3));
      else { cp_wait<0>(); mbar_arrive(full0 + 8 * (tl % GS3)); }
      if (!V1F && tl + GIX - G3PD < ntiles) {""", region=REG)
rep("(((pt_prefetch >> 48) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, 1> : attn8g3_kernel<true, false, true>))));",
    "(((pt_prefetch >> 48) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, 1> : (((pt_prefetch >> 50) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, 9> : attn8g3_kernel<true, false, true>)))));")
rep("                  | ((1 << (47 + G3_OV)) if (G3_OV and headf and length == 8 and batch == 1) else 0)",
    "                  | ((1 << (48 if G3_OV == 1 else 50)) if (G3_OV and headf and length == 8 and batch == 1) else 0)")

# OV 7 / 8 = probes (WRONG output): base consumer loop without the V^T transpose (8), also without the proxy fence + warpgroup
# barrier (7). Host bits 51 / 52.
rep("""      uint32_t tv[2][4];
      {
        const uint32_t sV = ring_u + (it % GS3) * G3SLOT + H_KT;
        #pragma unroll
        for (int ui = 0; ui < 2; ui++)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
                       : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 1024 * ui));
      }
      fence_u16(sh);""", """      uint32_t tv[2][4];
      if constexpr (OV != 7 && OV != 8) {
        const uint32_t sV = ring_u + (it % GS3) * G3SLOT + H_KT;
        #pragma unroll
        for (int ui = 0; ui < 2; ui++)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
                       : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 1024 * ui));
      }
      fence_u16(sh);""", region=REG)
rep("""      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
        const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\\n"
                     :: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
      if (F1 && it + 3 < ntiles) mbar_wait_cta(full0 + 8 * ((it + 3) % GS3), ((it + 3) / GS3) & 1);   // F1: tile it + 3 first,
      fence_async_smem();          // this warpgroup's V^T stores (F1: and tile it + 3's gathered K) -> async proxy (P.V, Q.K^T)
      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done""", """      if constexpr (OV != 7 && OV != 8) {
      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
        const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\\n"
                     :: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
      }
      if (F1 && it + 3 < ntiles) mbar_wait_cta(full0 + 8 * ((it + 3) % GS3), ((it + 3) / GS3) & 1);   // F1: tile it + 3 first,
      if constexpr (OV != 7) {
      fence_async_smem();          // this warpgroup's V^T stores (F1: and tile it + 3's gathered K) -> async proxy (P.V, Q.K^T)
      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
      }""", region=REG)
rep("(((pt_prefetch >> 50) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, 9> : attn8g3_kernel<true, false, true>)))));",
    "(((pt_prefetch >> 50) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, 9> : (((pt_prefetch >> 51) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, 7> : (((pt_prefetch >> 52) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, 8> : attn8g3_kernel<true, false, true>)))))));")
rep("                  | ((1 << (48 if G3_OV == 1 else 50)) if (G3_OV and headf and length == 8 and batch == 1) else 0)",
    "                  | ((1 << {1: 48, 9: 50, 7: 51, 8: 52}[G3_OV]) if (G3_OV and headf and length == 8 and batch == 1) else 0)")

# OV 5 / 6 = base loop with a one-time start offset of the consumer warpgroups (WG w sleeps w * 150 ns (6) / w * 300 ns (5) before its
# first Q.K^T): do out-of-phase warpgroups overlap better? Host bits 53 / 54.
rep("""    } else {
    issue_qk(w, false);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      // V tile (64 keys x 64 dims) -> V^T""", """    } else {
    if constexpr (OV == 5 || OV == 6) { if (w > 0) __nanosleep((OV == 6 ? 150 : 300) * w); }
    issue_qk(w, false);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      // V tile (64 keys x 64 dims) -> V^T""", region=REG)
rep("(((pt_prefetch >> 52) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, 8> : attn8g3_kernel<true, false, true>)))))));",
    "(((pt_prefetch >> 52) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, 8> : (((pt_prefetch >> 53) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, 5> : (((pt_prefetch >> 54) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, 6> : attn8g3_kernel<true, false, true>)))))))));")
rep("{1: 48, 9: 50, 7: 51, 8: 52}[G3_OV]", "{1: 48, 9: 50, 7: 51, 8: 52, 5: 53, 6: 54}[G3_OV]")
open("sub_v493.py", "w").write(src)
print("ok", len(src))
