"""D1_LQ (D1K): late-quarter B. Each expert's W13 queue runs its early 3/4 first (m-tiles 64 w + [0, 48), w = 0..7)
and its late quarter last (64 w + [48, 64)); the aux warp publishes phase-1 B in two stages (early: features
512 w + [0, 384); late: 512 w + [384, 512)), so every consumer warp's K slice is 3 granules early + 1 granule late
and only granule 3 of a W2 unit waits for the expert's last W13 units (was: warps 4-7's whole slice). Off by default.
usage: python tools/patch_d1lq.py in.py out.py"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
LIM = s.index('D8K_CUDA') if 'D8K_CUDA' in s else len(s)  # D1K source only (the D8K copy follows)


def rep1(old, new):
    global s
    i = s.find(old)
    assert i >= 0 and i < LIM, ('anchor not found in D1K part', old[:80])
    s = s[:i] + new + s[i + len(old):]


# 1. unit order
rep1("  if (q < 512 * E) { kind = 1; k = q >> 9; mt = q & 511; mt = (mt & 256) | ((mt * perm) & 255); }\n",
     """#ifdef D1_LQ
  if (q < 512 * E) {  // D1_LQ: the expert's early 3/4 (64 w + [0, 48)), then its late quarter (64 w + [48, 64))
    kind = 1; k = q >> 9;
    const int i = q & 511;
    if (i < 384) { const int j = (i * 37) % 384; mt = (j / 48) * 64 + (j % 48); }
    else { const int j = ((i - 384) * 37) & 127; mt = (j >> 4) * 64 + 48 + (j & 15); }
  }
#else
  if (q < 512 * E) { kind = 1; k = q >> 9; mt = q & 511; mt = (mt & 256) | ((mt * perm) & 255); }
#endif
""")
# 2. stage_mma with the late-granule hook
old_sm = "#ifdef D1_PAIR\n// D1_PAIR: this warp's 256 K of two units"
new_sm = """#ifdef D1_LQ
#if defined(D1_PAIR) || defined(D1_EARLY) || defined(D1_HOIST) || defined(D1_BPIPE) || defined(D1_NCW16)
#error "D1_LQ: the default 8-warp D1K only"
#endif
// D1_LQ: stage_mma, but granule GPW - 1's B fragments (the expert's late quarter) are fetched right before it when the
// unit's switch found them not yet published
__device__ __forceinline__ void stage_mma_lq(const unsigned char* st_smem, int warp, int lane, uint4 (&bq)[JPW][2],
                                             float (&acc)[4], bool late, const int* lflag, const uint4* bb, int g,
                                             int* wcp, int k, int* bwaitp) {
  const unsigned char* piece = st_smem + warp * GPW * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16: the multiply stays an IMAD)
#pragma unroll
  for (int G = 0; G < GPW; G++) {
    if (G == GPW - 1 && late) {
      if (!ld_acquire_cta(lflag)) {
        if (lane == 0) st_release_cta(bwaitp, 1);
        while (!ld_acquire_cta(lflag)) __nanosleep(32);
      }
#pragma unroll
      for (int j = 2 * G; j < 2 * G + 2; j++) {
        bq[j][0] = g == 0 ? bb[j * 8] : make_uint4(0u, 0u, 0u, 0u);
        bq[j][1] = g == 0 ? bb[j * 8 + 1] : make_uint4(0u, 0u, 0u, 0u);
      }
      __syncwarp();
      if (lane == 0) st_release_cta(wcp, k);  // the whole slice is copied: the buffer may be reused
    }
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sp = scale2p(sw, jj * 2, k16);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int kk = 0; kk < 4; kk++) acc[kk] += acc2[kk];
}
#endif

#ifdef D1_PAIR
// D1_PAIR: this warp's 256 K of two units"""
rep1(old_sm, new_sm)
# 3. aux warp: trigger threshold, source / destination and the poll per stage
rep1("        const int thr = 512 * k + 256 * h + 255;\n",
     "#ifdef D1_LQ\n        const int thr = 512 * k + (h ? 511 : 383);  // D1_LQ: stage h of expert k\n#else\n"
     "        const int thr = 512 * k + 256 * h + 255;\n#endif\n")
old_poll_head = "      const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(par * 8 + M.slot[k]) * HD + 2048 * h);\n"
new_poll_head = """#ifdef D1_LQ
      {
        // D1_LQ: stage 0 = features 512 w + [0, 384) (48 uint4 per warp slice), stage 1 = 512 w + [384, 512) (16)
        const uint4* srcq = reinterpret_cast<const uint4*>(p.inter + (size_t)(par * 8 + M.slot[k]) * HD);
        uint4* dstq = reinterpret_cast<uint4*>(bbuf + (size_t)(k % NBB) * HD * 2);
        WD_DECL
        if (h == 0) {
          uint4 v[12];
#pragma unroll 1
          for (int ns = 64;; ns = min(ns * 2, 512)) {
            WD_CHECK("aux-poll0");
#pragma unroll
            for (int i = 0; i < 12; i++) { const int u = lane + 32 * i; v[i] = __ldcg(srcq + (u / 48) * 64 + (u % 48)); }
            bool st = false;
#pragma unroll
            for (int i = 0; i < 12; i++) st |= has_sent4(v[i]);
            if (!__any_sync(FULL, st)) break;
            __nanosleep(ns);
          }
#pragma unroll
          for (int i = 0; i < 12; i++) { const int u = lane + 32 * i; dstq[(u / 48) * 64 + (u % 48)] = v[i]; }
        } else {
          uint4 v[4];
#pragma unroll 1
          for (int ns = 64;; ns = min(ns * 2, 512)) {
            WD_CHECK("aux-poll1");
#pragma unroll
            for (int i = 0; i < 4; i++) { const int u = lane + 32 * i; v[i] = __ldcg(srcq + (u >> 4) * 64 + 48 + (u & 15)); }
            bool st = false;
#pragma unroll
            for (int i = 0; i < 4; i++) st |= has_sent4(v[i]);
            if (!__any_sync(FULL, st)) break;
            __nanosleep(ns);
          }
#pragma unroll
          for (int i = 0; i < 4; i++) { const int u = lane + 32 * i; dstq[(u >> 4) * 64 + 48 + (u & 15)] = v[i]; }
        }
        __syncwarp();
        if (lane == 0) { st_release_cta(&M.bflag[kh], 1); if (kh == 2 * E - 1) TR(5); }
        continue;
      }
#endif
      const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(par * 8 + M.slot[k]) * HD + 2048 * h);
"""
rep1(old_poll_head, new_poll_head)
# 4. consumer: switch waits for stage 0 only; granule 3's B now or late
old_sw = """        if (!ld_acquire_cta(&M.bflag[2 * k + hw])) {
          if (warp == 0 && lane == 0) TR(6);"""
new_sw = """#ifdef D1_LQ
        if (!ld_acquire_cta(&M.bflag[2 * k])) {  // D1_LQ: the early stage (granules 0..GPW-2 of every slice)
          if (warp == 0 && lane == 0) TR(6);
          if (lane == 0) st_release_cta(&M.bwait, 1);
          WD_DECL
          while (!ld_acquire_cta(&M.bflag[2 * k])) { __nanosleep(32); WD_CHECK("cons-B0"); }
        }
        {
          const uint4* bb = reinterpret_cast<const uint4*>(smem + BBUF_OFF + (size_t)(k % NBB) * HD * 2) + kbase / 8;
          lq_late = !ld_acquire_cta(&M.bflag[2 * k + 1]);
#pragma unroll
          for (int j = 0; j < JPW; j++) {
            if (j < JPW - 2 || !lq_late) {
              bq[j][0] = g == 0 ? bb[j * 8] : make_uint4(0u, 0u, 0u, 0u);
              bq[j][1] = g == 0 ? bb[j * 8 + 1] : make_uint4(0u, 0u, 0u, 0u);
            }
          }
          lq_bb = bb;
          __syncwarp();
          if (lane == 0 && !lq_late) st_release_cta(&M.wc[warp], k);
        }
        if (false) {
#else
        if (!ld_acquire_cta(&M.bflag[2 * k + hw])) {
#endif
          if (warp == 0 && lane == 0) TR(6);"""
rep1(old_sw, new_sw)
# the original copy after the wait: skip it under D1_LQ
old_cp = """        const uint4* bb = reinterpret_cast<const uint4*>(smem + BBUF_OFF + (size_t)(k % NBB) * HD * 2) + kbase / 8;
#pragma unroll
        for (int j = 0; j < JPW; j++) {
          bq[j][0] = g == 0 ? bb[j * 8] : make_uint4(0u, 0u, 0u, 0u);
          bq[j][1] = g == 0 ? bb[j * 8 + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncwarp();
        if (lane == 0) st_release_cta(&M.wc[warp], k);  // this warp's copy is done: the buffer may be reused"""
new_cp = """#ifndef D1_LQ
        const uint4* bb = reinterpret_cast<const uint4*>(smem + BBUF_OFF + (size_t)(k % NBB) * HD * 2) + kbase / 8;
#pragma unroll
        for (int j = 0; j < JPW; j++) {
          bq[j][0] = g == 0 ? bb[j * 8] : make_uint4(0u, 0u, 0u, 0u);
          bq[j][1] = g == 0 ? bb[j * 8 + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncwarp();
        if (lane == 0) st_release_cta(&M.wc[warp], k);  // this warp's copy is done: the buffer may be reused
#endif"""
rep1(old_cp, new_cp)
# 5. the MMA call: late variant
old_mma = """#ifndef D1_NOMMA
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#else"""
new_mma = """#ifndef D1_NOMMA
#ifdef D1_LQ
      stage_mma_lq(ring + slot * STAGE, warp, lane, bq, acc, lq_late, &M.bflag[2 * curk + 1], lq_bb, g, &M.wc[warp],
                   curk, &M.bwait);
      lq_late = false;
#else
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#endif
#else"""
rep1(old_mma, new_mma)
# 6. consumer state
old_st = "    int curk = -1, n = 0;\n"
new_st = "    int curk = -1, n = 0;\n#ifdef D1_LQ\n    bool lq_late = false;  // the current expert's late-quarter B not yet in this warp's registers\n    const uint4* lq_bb = nullptr;\n#endif\n"
rep1(old_st, new_st)
open(dst, 'w').write(s)
print('patched', dst)
