"""APAIR: paired A units in the A path's consumer loop (sub_v226-style hybrid, CUDA_SRC only; default off).

The producer marks a unit "pair-first" (Desc.boff = 1, unused by A units) when the next static item continues the
same run (same kind / expert / token columns, so the same B fragments); the consumer warps then wait for the next slot
too and decode both units' K slices together (stage_mma2: two independent m-tile accumulator chains interleaved per
k-step), then post both. Unmarked units run alone, exactly as before. Aim: more ILP in the decode + mma loop (H200 microbench: 8 warps x paired units -6% cycles)
and one data wait + descriptor read per two units, so the A consumer gets slack against the DRAM stream.

usage: python tools/patch_apair.py in.py out.py   (then build with -DAPAIR in BASE_FLAGS or EXTRA_FLAGS)"""
import sys

src = open(sys.argv[1]).read()
a = src.index('\nCUDA_SRC = r"""') + 1
b = src.index('\n"""', a) + 1
cu = src[a:b]


def rep(old, new, cnt=1):
    global cu
    n = cu.count(old)
    assert n == cnt, (n, old[:120])
    cu = cu.replace(old, new)


# 1. stage_mma2 after stage_mma (default path: no PACKSC / ACC4)
rep("""#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
#endif
}

#ifdef CSC
// CSC: codes contiguous per granule (1 KB), this lane's scale word of granule G = sel4(csv, G)""",
    """#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
#endif
}

#ifdef APAIR
#if defined(ACC4) || defined(CSC) || defined(AEARLY) || defined(APROBE) || defined(A16S)
#error "APAIR: default A loop only"
#endif
// APAIR: two A units of one run (same B fragments) in one pass, k-step by k-step: unit a into acc / acc2, unit b into
// accb / accb2 (four independent HMMA chains instead of two)
__device__ __forceinline__ void stage_mma2(const unsigned char* sa, const unsigned char* sb, int warp, int lane,
                                           const uint4 (&bq)[8][2], float (&acc)[4], float (&accb)[4]) {
  const unsigned char* pa = sa + warp * GPW * GRAN;
  const unsigned char* pb = sb + warp * GPW * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f}, accb2[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef PACKSC
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16)
#endif
#pragma unroll
  for (int G = 0; G < GPW; G++) {
    const unsigned char* ga = pa + G * GRAN;
    const unsigned char* gb = pb + G * GRAN;
    const uint32_t swa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
    const uint32_t swb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 qa = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
      const uint4 qb = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
#ifdef PACKSC
      const uint32_t Spa = scale2p(swa, jj * 2, k16), Spb = scale2p(swb, jj * 2, k16);
#else
      const uint32_t Sga = scale2(swa, jj * 2), Sha = scale2(swa, jj * 2 + 1);
      const uint32_t Sgb = scale2(swb, jj * 2), Shb = scale2(swb, jj * 2 + 1);
#endif
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const uint4& bb = bq[j][s >> 1];
        const uint32_t b0 = (s & 1) ? bb.z : bb.x, b1 = (s & 1) ? bb.w : bb.y;
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
#ifdef PACKSC
        dequant_p(sel4(qa, s), Spa, a0, a1, a2, a3);
        dequant_p(sel4(qb, s), Spb, c0, c1, c2, c3);
#else
        dequant(sel4(qa, s), Sga, Sha, a0, a1, a2, a3);
        dequant(sel4(qb, s), Sgb, Shb, c0, c1, c2, c3);
#endif
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, b0, b1);
        mma16816((s & 1) ? accb2 : accb, c0, c1, c2, c3, b0, b1);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) { acc[k] += acc2[k]; accb[k] += accb2[k]; }
}
#endif

#ifdef CSC
// CSC: codes contiguous per granule (1 KB), this lane's scale word of granule G = sel4(csv, G)""")

# 2. the consumer's run loop: pair with the next slot when it has landed and continues the run
rep("""#else
        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#endif
#ifdef EDISP
        if (edry) break;
#endif""", """#elif defined(APAIR)
        // APAIR: a pair's two units in one pass
        // (the producer marks a pair's first unit, d.boff = 1: the next slot holds the next unit of the same run, same B
        // fragments; no probe here: any extra mbarrier / descriptor read in front of the unit cost 8-10% per unit)
        Desc d2;
        bool pair2 = false;
        if (__all_sync(FULL, d.boff == 1)) {
          const int n2 = n + 1, s2 = n2 % NSLOT;
#ifdef APAIRSEQ
          // APAIRSEQ (with NCW16): the first unit as soon as it lands (released at once), then the second; the same
          // stage_mma code twice (half-size with NCW16: the loop's code footprint stays that of the 8-warp build)
          stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
          mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
          mbar_wait(bars_s + s2 * 8, (n2 / NSLOT) & 1);  // the second unit's data and descriptor
          d2 = descs[s2];
          pair2 = true;
          stage_mma(ring + s2 * STAGE, warp, lane, bq, accb);
#else
          mbar_wait(bars_s + s2 * 8, (n2 / NSLOT) & 1);  // the second unit's data and descriptor
          d2 = descs[s2];
          pair2 = true;
          stage_mma2(ring + slot * STAGE, ring + s2 * STAGE, warp, lane, bq, acc, accb);
#endif
        } else {
          stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
        }
#else
        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#endif
#ifdef EDISP
        if (edry) break;
#endif""")

rep("""        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef MOE_WS
        const unsigned long long ws0 = gtime();
#endif""", """        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef APAIR
        float accb[4] = {0.f, 0.f, 0.f, 0.f};
#endif
#ifdef MOE_WS
        const unsigned long long ws0 = gtime();
#endif""")

rep("""#ifndef AEARLY
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
#endif
#ifdef MOE_WS
        const unsigned long long ws1 = gtime();
#endif""", """#if !defined(AEARLY) && !defined(APAIRSEQ)
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
#endif
#ifdef APAIRSEQ
        if (!pair2) mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);  // (a pair's first slot went back already)
#endif
#ifdef APAIR
        if (pair2) mbar_arrive_lane0(bars_s + (NSLOT + (n + 1) % NSLOT) * 8, lane);
#endif
#ifdef MOE_WS
        const unsigned long long ws1 = gtime();
#endif""")

rep("""#else
        post(S, part, bars_s, na++, d, acc, warp, lane);
#if defined(ROTRED) && defined(DBG_NOW)
        if ((na - 1) % NCW == warp) rot_reduce(p, S, part, bars_s, na - 1, lane);
#endif
#endif""", """#else
        post(S, part, bars_s, na++, d, acc, warp, lane);
#if defined(ROTRED) && defined(DBG_NOW)
        if ((na - 1) % NCW == warp) rot_reduce(p, S, part, bars_s, na - 1, lane);
#endif
#ifdef APAIR
        if (pair2) {
          post(S, part, bars_s, na++, d2, accb, warp, lane);
          n++;  // (the second unit's slot; the loop's own increment follows)
        }
#endif
#endif""")

# 3. the producer marks pair-first units (static items: the next item continues the run)
rep("""    for (int k = k0; k < ni; k++) {
      Desc d;
      get_item(S, ph, k, d);
      emit(d, ph);
    }
#ifdef LPOOL""", """#ifdef APAIR
    {
      Desc dn;
      bool second = false;
      if (k0 < ni) get_item(S, ph, k0, dn);
      for (int k = k0; k < ni; k++) {
        Desc d = dn;
        if (k + 1 < ni) get_item(S, ph, k + 1, dn);
        if (!second && k + 1 < ni && dn.kind == d.kind && dn.e == d.e && dn.col0 == d.col0 && dn.ncols == d.ncols) {
          d.boff = 1;  // APAIR: pair-first (the consumers take this unit and the next one together)
          second = true;
        } else {
          second = false;
        }
        emit(d, ph);
      }
    }
#else
    for (int k = k0; k < ni; k++) {
      Desc d;
      get_item(S, ph, k, d);
      emit(d, ph);
    }
#endif
#ifdef LPOOL""")

out = src[:a] + cu + src[b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
