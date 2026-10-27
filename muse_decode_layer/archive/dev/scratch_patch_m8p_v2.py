"""one-off: make_m8p.py v2 (escapes in the consumers, early routing, relaxed generation loads)"""
p = "/home/ubuntu/okc-work/muse_decode_layer/dev/make_m8p.py"
s = open(p).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:150])
    s = s.replace(old, new)


Q3 = '"' * 3   # triple double quote, for text that is itself python source in make_m8p.py

# (A) barrier count, Tab fields, ESB index, relaxed load + escape list capacity
rep('rep("constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1);", "constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1) + 1;")',
    'rep("constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1);", "constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1) + 2;")\n'
    'rep(' + Q3 + '  int ns;                   // this cluster\'s static units (S.ul[0 .. ns)); later entries are claimed (dynamic tail)' + Q3 + ',\n'
    '    ' + Q3 + '  int ns;                   // this cluster\'s static units (S.ul[0 .. ns)); later entries are claimed (dynamic tail)\n'
    '  unsigned pgen[2];         // pmode: router / pooler barrier generations at entry\n'
    '  int erng[4];              // pmode: this CTA\'s escape ranges (router tiles, pooler tiles)' + Q3 + ')')
rep('    "constexpr int RDN = IFR + NXB;   // pmode: every consumer warp\'s router partials are out")',
    '    "constexpr int RDN = IFR + NXB;   // pmode: every consumer warp\'s router partials are out\\n"\n'
    '    "constexpr int ESB = RDN + 1;     // pmode: this CTA\'s escape list landed (partials area + ESO)")')
rep('__device__ __forceinline__ unsigned ld_acq_u32(const unsigned* a) {',
    'constexpr int ESO = 16384, EMAX = 1024;      // pmode escape list in the partials area: up to 1024 x 16 B\n'
    '__device__ __forceinline__ unsigned ld_rlx_u32(const unsigned* a) {\n'
    '  unsigned v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v;\n'
    '}\n'
    '__device__ __forceinline__ unsigned ld_acq_u32(const unsigned* a) {')

# (B) thread 0: generations + escape ranges with the barrier inits
rep('''    mbar_init(bars_s + RDN * 8, NCW);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");""")''', '''    mbar_init(bars_s + RDN * 8, NCW);
    mbar_init(bars_s + ESB * 8, 1);
    if (p.pmode) {   // generations at entry (stable until this call's barriers complete) and our escape ranges
      const int G0 = (int)gridDim.x, b0 = (int)blockIdx.x;
      S.pgen[0] = ld_rlx_u32(p.pbar + 1);
      S.pgen[1] = ld_rlx_u32(p.pbar + 3);
      S.erng[0] = p.pesc_off[PRB * PKC + PRR * PKC * b0 / G0];
      S.erng[1] = p.pesc_off[PRB * PKC + PRR * PKC * (b0 + 1) / G0];
      S.erng[2] = p.pesc_off[PRB * PKC * b0 / G0];
      S.erng[3] = p.pesc_off[PRB * PKC * (b0 + 1) / G0];
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");""")''')

# (C) setup
rep('''  if (pm) {
    gR0 = ld_acq_u32(p.pbar + 1);
    gB0 = ld_acq_u32(p.pbar + 3);
    ppw = p.ppbuf + (size_t)(gB0 & 1) * (p.T * 4096);
    ppa = ppw;
    lga = p.lgbuf + (size_t)(gB0 & 1) * (p.T * 256);
    __syncthreads();   // barrier inits before any TMA
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // (inits visible cluster-wide; waits are later)
    if (warp == W_PROD && lane == 0) {
      polf = l2_evict_first();
      polk = l2_evict_normal();
      for (int i = 0; i < npre; i++) pm_issue_w(i);
    }
  }''', '''  int nesc = 0;   // pmode: escapes in the shared-memory list (router tiles' first)
  float rb_pre[8], gs1_pre = 0.f, gs2_pre = 0.f;   // pmode reducer: router bias and global scales (static)
  if (pm) {
    __syncthreads();   // barrier inits, generations and escape ranges
    gR0 = S.pgen[0];
    gB0 = S.pgen[1];
    ppw = p.ppbuf + (size_t)(gB0 & 1) * (p.T * 4096);
    ppa = ppw;
    lga = p.lgbuf + (size_t)(gB0 & 1) * (p.T * 256);
    {
      const int nr_e = S.erng[1] - S.erng[0], np_e = S.erng[3] - S.erng[2];
      const int cr = min(nr_e, EMAX), cp = min(np_e, EMAX - cr);
      nesc = cr + cp;
      if (warp == W_PROD && lane == 0) {
        polf = l2_evict_first();
        polk = l2_evict_normal();
        const uint32_t eb = bars_s + ESB * 8;
        mbar_expect_tx(eb, nesc * 16);
        if (cr) tma_load_ef(smem_u32(smem + PART_OFF + ESO), p.pesc + S.erng[0], cr * 16, eb, polk);
        if (cp) tma_load_ef(smem_u32(smem + PART_OFF + ESO + cr * 16), p.pesc + S.erng[2], cp * 16, eb, polk);
        for (int i = 0; i < npre; i++) pm_issue_w(i);
      }
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // (inits visible cluster-wide; waits are later)
    if (warp == W_RED) {
#pragma unroll
      for (int k = 0; k < 8; k++) rb_pre[k] = __ldg(p.rbias + k * 32 + lane);
      gs1_pre = __ldg(p.gs1 + lane);
      gs2_pre = __ldg(p.gs2 + lane);
    }
  }''')

# (D) consumers: escape list wait; per tile escapes by warp 0 of the group
rep('''      if (lastr < 0) {   // no router tile for this warp group
        __syncwarp();
        if (lane == 0) mbar_arrive(bars_s + RDN * 8);
      }''', '''      if (lastr < 0) {   // no router tile for this warp group
        __syncwarp();
        if (lane == 0) mbar_arrive(bars_s + RDN * 8);
      }
      const int4* esl = reinterpret_cast<const int4*>(smem + PART_OFF + ESO);
      if (wr == 0) mbar_wait(bars_s + ESB * 8, 0);''')
rep('''            mma16816(acc, A[s4_][0], A[s4_][1], A[s4_][2], A[s4_][3], b0, b1);
          }
          if (ti == lastr) {''', '''            mma16816(acc, A[s4_][0], A[s4_][1], A[s4_][2], A[s4_][3], b0, b1);
          }
          if (wr == 0) {   // this tile's escapes: out[t][row] += (w - stand-in) h[t][k] (h from the stage)
            const int kc_ = pm_tile(ti) & (PKC - 1);
            for (int e = lane; e < nesc; e += 32) {
              const int4 r = esl[e];
              if ((r.x >> 7) == rb && (r.y >> 6) == kc_) {
                const float dv = __int_as_float(r.z) - __int_as_float(r.w);
                float* o = r.x < PRB * 128 ? ppw : lga;
                const int ld = r.x < PRB * 128 ? 4096 : 256, r2 = r.x < PRB * 128 ? r.x : ((r.x - PRB * 128) & 255);
                const __nv_bfloat16* hk = reinterpret_cast<const __nv_bfloat16*>(hb + 64 + hh * 1024) + (r.y & 63);
                for (int t = 0; t < p.T; t++) atomicAdd(o + (size_t)t * ld + r2, dv * __bfloat162float(hk[t * 64]));
              }
            }
          }
          if (ti == lastr) {''')

# (E) reducer: straight to the router counter; escape overflow + zeroing after the tables
i = s.index('''    } else {   // reducer warp: escapes, router counter, routing, tables''')
j = s.index('''      {   // token 0's routing from the complete logits (moeprep's warp code)''', i)
s = s[:i] + '''    } else {   // reducer warp: router counter, routing, tables (the escapes are the consumers')
      const float gs1v = gs1_pre, gs2v = gs2_pre;
      mbar_wait(bars_s + RDN * 8, 0);   // our consumer warps' router partials (and their tiles' escapes) are out, fenced
      M8TR(50);
      if (lane == 0 && atomicAdd(p.pbar, 1u) == (unsigned)G_ - 1) { atomicExch(p.pbar, 0u); __threadfence(); atomicAdd(p.pbar + 1, 1u); }
      if (lane == 0) { while (ld_acq_u32(p.pbar + 1) == gR0) {} }
      __syncwarp();
      M8TR(58);
''' + s[j:]
rep('''      __syncwarp();
      M8TR(47);
      asm volatile("bar.arrive 9, 64;" ::: "memory");   // tables -> the producer
      asm volatile("bar.arrive 8, %0;" ::"n"(NCW * 32 + 32) : "memory");   // escapes + tables -> the consumers''',
    '''      __syncwarp();
      M8TR(47);
      asm volatile("bar.arrive 9, 64;" ::: "memory");   // tables -> the producer
      {   // escapes beyond the shared-memory list (none at the scored sizes): from global
        const int nr_e = S.erng[1] - S.erng[0], np_e = S.erng[3] - S.erng[2];
        const int cr = min(nr_e, EMAX), cp = min(np_e, EMAX - cr);
        auto esc_g = [&](int e0, int e1) {
          for (int e = e0 + lane; e < e1; e += 32) {
            const int4 r = p.pesc[e];
            const float dv = __int_as_float(r.z) - __int_as_float(r.w);
            float* o = r.x < PRB * 128 ? ppw : lga;
            const int ld = r.x < PRB * 128 ? 4096 : 256, r2 = r.x < PRB * 128 ? r.x : ((r.x - PRB * 128) & 255);
            for (int t = 0; t < p.T; t++) atomicAdd(o + (size_t)t * ld + r2, dv * __bfloat162float(p.ph[(size_t)t * 8192 + r.y]));
          }
        };
        esc_g(S.erng[0] + cr, S.erng[1]);   // (router-tile overflow would be late for the routing: EMAX >> any CTA's count)
        esc_g(S.erng[2] + cp, S.erng[3]);
      }
      {   // zero the other parity's accumulators (this CTA's share): the next call's
        float* zp = p.ppbuf + (size_t)((gB0 & 1) ^ 1) * (p.T * 4096);
        float* zl = p.lgbuf + (size_t)((gB0 & 1) ^ 1) * (p.T * 256);
        for (int i = b_ * 32 + lane; i < p.T * 4096; i += G_ * 32) zp[i] = 0.f;
        for (int i = b_ * 32 + lane; i < p.T * 256; i += G_ * 32) zl[i] = 0.f;
      }
      __threadfence();
      asm volatile("bar.arrive 8, %0;" ::"n"(NCW * 32 + 32) : "memory");   // escapes + tables -> the consumers''')
# routing: the bias from the pre-wait registers
rep('''route_code = route_code.replace("__ldcg(p.lg + k * 32 + lane)", "__ldcg(lga + k * 32 + lane)")''',
    '''route_code = route_code.replace("__ldcg(p.lg + k * 32 + lane)", "__ldcg(lga + k * 32 + lane)")
route_code = route_code.replace("bi[k] = __ldg(p.rbias + k * 32 + lane);", "bi[k] = rb_pre[k];")
assert "rb_pre" in route_code''')
open(p, "w").write(s)
print("patched")
