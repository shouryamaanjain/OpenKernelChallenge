"""moe8 pmode for T <= 8 (v197): dev/moe8_src_p.py (make_m8p.py's T = 1 pmode) -> dev/moe8_src_p8.py.
- routing of every token (the reducer loops over T), the tables from all 8 T pairs in shared memory
- token rows bf16(p[t] * gain) for the unit's token columns (FUSE2 path generalized)
- per-token RMS factors without a barrier: after the pooler barrier every CTA adds sum p^2 over its 1/G of the
  features into psum[parity][t] and counts (pbar[4], reset by the barrier's last arriver); the reducer waits for the
  count only at its first SwiGLU and scales each token column's W13 sums
- accumulator parities at a fixed stride (MAXT rows), so calls with different T share them safely
python make_m8p8.py"""
D = "/home/ubuntu/okc-work/muse_decode_layer/dev/"
s = open(D + "moe8_src_p.py").read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:200])
    s = s.replace(old, new)


def rep_in(a, b, old, new, cnt=1):   # replace inside the first span [a, b)
    global s
    i = s.index(a)
    j = s.index(b, i)
    seg = s[i:j]
    assert seg.count(old) == cnt, (seg.count(old), old[:200])
    s = s[:i] + seg.replace(old, new) + s[j:]


rep("""  int gids[TOPK];           // fused mode: token 0's experts (global ids) and routing weights
  float gwt[TOPK];""", """  int gids[MAXT * TOPK];    // fused / pmode: the tokens' experts (global ids) and routing weights
  float gwt[MAXT * TOPK];""")
rep("""  unsigned* pbar;            // [4]: router counter / generation, pooler counter / generation""",
    """  unsigned* pbar;            // [5]: router counter / generation, pooler counter / generation, sum-of-squares count
  float* psum;               // [2][MAXT] per-token sums of p^2 (parity as the accumulators)""")
# fixed parity strides
rep("""    ppw = p.ppbuf + (size_t)(gB0 & 1) * (p.T * 4096);
    ppa = ppw;
    lga = p.lgbuf + (size_t)(gB0 & 1) * (p.T * 256);""", """    ppw = p.ppbuf + (size_t)(gB0 & 1) * (MAXT * 4096);
    ppa = ppw;
    lga = p.lgbuf + (size_t)(gB0 & 1) * (MAXT * 256);""")
rep("""        float* zp = p.ppbuf + (size_t)((gB0 & 1) ^ 1) * (p.T * 4096);
        float* zl = p.lgbuf + (size_t)((gB0 & 1) ^ 1) * (p.T * 256);
        for (int i = b_ * 32 + lane; i < p.T * 4096; i += G_ * 32) zp[i] = 0.f;
        for (int i = b_ * 32 + lane; i < p.T * 256; i += G_ * 32) zl[i] = 0.f;""",
    """        float* zp = p.ppbuf + (size_t)((gB0 & 1) ^ 1) * (MAXT * 4096);
        float* zl = p.lgbuf + (size_t)((gB0 & 1) ^ 1) * (MAXT * 256);
        for (int i = b_ * 32 + lane; i < MAXT * 4096; i += G_ * 32) zp[i] = 0.f;
        for (int i = b_ * 32 + lane; i < MAXT * 256; i += G_ * 32) zl[i] = 0.f;
        if (b_ == 0 && lane < MAXT) p.psum[((gB0 & 1) ^ 1) * MAXT + lane] = 0.f;""")
# routing: every token (pmode block only)
A0, B0 = "      {   // token 0's routing from the complete logits (moeprep's warp code)", "      __syncwarp();   // S.gids before the table build"
rep_in(A0, B0, "__ldcg(lga + k * 32 + lane)", "__ldcg(lga + tt * 256 + k * 32 + lane)")
rep_in(A0, B0, "S.gids[lane] = eg;", "S.gids[tt * TOPK + lane] = eg;")
rep_in(A0, B0, "S.gwt[lane] = wv;", "S.gwt[tt * TOPK + lane] = wv;")
rep_in(A0, B0, "if (blockIdx.x == 0) { p.ids_out[lane] = eg; p.wts_out[lane] = wv; }",
       "if (blockIdx.x == 0) { p.ids_out[tt * TOPK + lane] = eg; p.wts_out[tt * TOPK + lane] = wv; }")
rep("""      {   // token 0's routing from the complete logits (moeprep's warp code)
""", """#pragma unroll 1
      for (int tt = 0; tt < p.T; tt++) {   // every token's routing from the complete logits (moeprep's warp code)
""")
# tables: both pair halves from shared memory (pmode block only)
A1, B1 = "      __syncwarp();   // S.gids before the table build", "asm volatile(\"bar.arrive 9, 64;\" ::: \"memory\");"
rep_in(A1, B1, "(fused ? S.gids[lane] : __ldg(p.ids + lane))", "S.gids[lane]")
rep_in(A1, B1, "__ldg(p.ids + lane + 32)", "S.gids[lane + 32]")
# token rows of the unit's token columns
rep("""        const float* pr = ppa + warp * KPW + 16 * c;
""", """        const float* pr = ppa + (size_t)(valid ? S.tok[e][idx] : 0) * HD + warp * KPW + 16 * c;
""")
# distributed sums of squares after the pooler barrier (replaces warps 1..8's full-row sums)
i = s.index("      if (warp >= 1 && warp <= 8) {   // the pooler row's sum of squares")
j = s.index("    } else {   // reducer warp: router counter, routing, tables", i)
s = s[:i] + """      if (warp < p.T) {   // token warp: sum p^2 over this CTA's 1/G of the features -> psum, then count
        const int f0 = 4096 * b_ / G_, f1 = 4096 * (b_ + 1) / G_;
        float ss = 0.f;
        for (int f = f0 + lane; f < f1; f += 32) { const float v = __ldcg(ppa + (size_t)warp * 4096 + f); ss += v * v; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
        if (lane == 0) { atomicAdd(p.psum + (gB0 & 1) * MAXT + warp, ss); __threadfence(); atomicAdd(p.pbar + 4, 1u); }
      }
""" + s[j:]
rep("""        if (atomicAdd(p.pbar + 2, 1u) == (unsigned)G_ - 1) { atomicExch(p.pbar + 2, 0u); __threadfence(); atomicAdd(p.pbar + 3, 1u); }""",
    """        if (atomicAdd(p.pbar + 2, 1u) == (unsigned)G_ - 1) {
          atomicExch(p.pbar + 2, 0u); atomicExch(p.pbar + 4, 0u); __threadfence(); atomicAdd(p.pbar + 3, 1u);
        }""")
# reducer: per-token-column RMS factors (pmode); FUSE2 (T = 1) keeps the shared-memory sums
rep("""      float gsc = S.gs1[e];
      if (fused) {   // r = rsqrt(mean p^2 + 1e-5) of the token row (bq held p * gain)
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) tot += S.ssp[w];
        gsc *= rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
      }""", """      float gsc = S.gs1[e], gsa, gsb;
      if (pm) {   // token columns 2c, 2c + 1: r = rsqrt(mean p^2 + 1e-5) of their token rows (bq held p * gain)
        if (!rr_ok) {
          if (lane == 0) { while (ld_acq_u32(p.pbar + 4) < (unsigned)(G_ * p.T)) {} }
          __syncwarp();
          rtok = lane < p.T ? rsqrtf(__ldcg(p.psum + (gB0 & 1) * MAXT + lane) * (1.f / 4096.f) + 1e-5f) : 1.f;
          rr_ok = true;
        }
        const int c_ = lane & 3, ch_ = (ui >> 16) & 255, nt_ = S.ntok[e] - MAXT * ch_;
        const float ra = __shfl_sync(FULL, rtok, S.tok[e][MAXT * ch_ + (2 * c_ < nt_ ? 2 * c_ : 0)]);
        const float rb2 = __shfl_sync(FULL, rtok, S.tok[e][MAXT * ch_ + (2 * c_ + 1 < nt_ ? 2 * c_ + 1 : 0)]);
        gsa = gsc * ra; gsb = gsc * rb2;
      } else {
        if (fused) {   // r = rsqrt(mean p^2 + 1e-5) of the token row (bq held p * gain)
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) tot += S.ssp[w];
          gsc *= rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
        }
        gsa = gsb = gsc;
      }""")
rep("""        const float ga = s4[i].x * gsc, gb = s4[i].y * gsc, ua = s4[i].z * gsc, ub = s4[i].w * gsc;""",
    """        const float ga = s4[i].x * gsa, gb = s4[i].y * gsb, ua = s4[i].z * gsa, ub = s4[i].w * gsb;""")
# the reducer's per-call state
rep("""    const int g = lane >> 2, c = lane & 3;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    for (int k = 0;; k++) {""", """    const int g = lane >> 2, c = lane & 3;
    bool rr_ok = false;   // pmode: per-token RMS factors loaded (lane t: token t's)
    float rtok = 1.f;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    for (int k = 0;; k++) {""")
# host: T <= 8, psum
rep("""                torch::Tensor pbar, int64_t nearly) {
  m8::Params p = {};
  TORCH_CHECK(h.size(0) == 1 && h.size(1) == 8192, "moe8 pmode: T = 1");""", """                torch::Tensor pbar, torch::Tensor psum, int64_t nearly) {
  m8::Params p = {};
  TORCH_CHECK(h.size(0) <= m8::MAXT && h.size(1) == 8192, "moe8 pmode: T <= 8");
  TORCH_CHECK(ppbuf.numel() >= 2 * m8::MAXT * 4096 && lgbuf.numel() >= 2 * m8::MAXT * 256 && psum.numel() >= 2 * m8::MAXT &&
              pbar.numel() >= 5, "moe8 pmode: buffers");
  p.psum = psum.data_ptr<float>();""")
rep("""  p.T = 1;
  p.w1 = w1.data_ptr<uint8_t>();""", """  p.T = (int)h.size(0);
  p.w1 = w1.data_ptr<uint8_t>();""")
rep("""                torch::Tensor pbar, int64_t nearly);""", """                torch::Tensor pbar, torch::Tensor psum, int64_t nearly);""")

# ---- gain prefetched into shared memory before the PDL wait (the first token-row load reads it there) ----
rep("""        mbar_expect_tx(eb, nesc * 16);""", """        mbar_expect_tx(eb, nesc * 16 + HD * 4);
        tma_load_ef(smem_u32(smem + PART_OFF + GSO), p.gain, HD * 4, eb, polk);""")
rep("""constexpr int ESO = 16384, EMAX = 1024;""", """constexpr int ESO = 16384, EMAX = 1024, GSO = 32768;   // (+ gain [4096] fp32 at GSO)""")
rep("""        const float* gr = p.gain + warp * KPW + 16 * c;""",
    """        const float* gr = (gsm ? reinterpret_cast<const float*>(smem + PART_OFF + GSO) : p.gain) + warp * KPW + 16 * c;""")
# first load_bq in pmode: the gain from shared memory (every consumer waits for the escape/gain copy once)
rep("""    {
      const int u_first = getu(0);
      if (u_first != UL_END && !early_bq) load_bq(u_first);
    }""", """    {
      const int u_first = getu(0);
      if (pm) { mbar_wait(bars_s + ESB * 8, 0); gsm = true; }
      if (u_first != UL_END && !early_bq) load_bq(u_first);
      gsm = false;   // later loads: the partials area is in use; gain from global (L2)
    }""")
rep("""    int n = pm ? npst : 0;
    // B of the W13 m-tiles for unit ui""", """    int n = pm ? npst : 0;
    bool gsm = false;   // pmode: the first token-row load takes the gain from shared memory
    // B of the W13 m-tiles for unit ui""")
# ---- the per-token sums of squares after the token-row loads (they gate the producer's bar 11) ----
i = s.index("      if (warp < p.T) {   // token warp: sum p^2 over this CTA's 1/G of the features -> psum, then count")
j = s.index("    } else {   // reducer warp: router counter, routing, tables", i)
ssq = s[i:j]
s = s[:i] + s[j:]
rep("""    else asm volatile("bar.arrive 11, %0;" ::"n"((NCW + 1) * 32) : "memory");""",
    """    else asm volatile("bar.arrive 11, %0;" ::"n"((NCW + 1) * 32) : "memory");
    if (pm) {
""" + ssq + """    }""")

# the gain may sit in shared memory (first load): generic loads there, __ldg only for global
rep("""              const float4 ga = __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh));
              const float4 gb = __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh + 4));""",
    """              const float4 ga = gsm ? *reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh) : __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh));
              const float4 gb = gsm ? *reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh + 4) : __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh + 4));""")
open(D + "moe8_src_p8.py", "w").write(s)
print("wrote", D + "moe8_src_p8.py", len(s))
