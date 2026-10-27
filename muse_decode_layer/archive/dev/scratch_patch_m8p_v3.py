"""one-off: make_m8p.py v3 (per-tile escape ranges, finer reducer stamps)"""
p = "/home/ubuntu/okc-work/muse_decode_layer/dev/make_m8p.py"
s = open(p).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:150])
    s = s.replace(old, new)


# Tab: per-tile escape ranges in the shared-memory list
rep("""  int erng[4];              // pmode: this CTA's escape ranges (router tiles, pooler tiles)""",
    """  int erng[4];              // pmode: this CTA's escape ranges (router tiles, pooler tiles)
  short es[40], ee[40];     // pmode: each tile's escapes in the shared-memory list [es, ee)""")
rep("""    mbar_init(bars_s + ESB * 8, 1);""", """    mbar_init(bars_s + ESB * 8, 2);   // the producer's expect_tx arrive + the reducer's (per-tile ranges)""")
# reducer: load the tiles' escape offsets before the TMA burst; ranges after the sync, then arrive on ESB
rep("""  if (pm) {
    __syncthreads();   // barrier inits, generations and escape ranges""", """  int eo_r = 0, eo_p0 = 0, eo_p1 = 0;   // pmode reducer: esc_off at its tiles' boundaries (lane-indexed)
  if (pm && warp == W_RED) {   // before the TMA burst (loads queue behind in-flight TMA bytes)
    if (lane <= nr) eo_r = p.pesc_off[PRB * PKC + pr0 + lane];
    const int np_ = ntl - nr;
    if (lane <= np_) eo_p0 = p.pesc_off[pp0 + lane];
    if (lane + 32 <= np_) eo_p1 = p.pesc_off[pp0 + lane + 32];
  }
  if (pm) {
    __syncthreads();   // barrier inits, generations and escape ranges""")
rep("""    if (warp == W_RED) {
#pragma unroll
      for (int k = 0; k < 8; k++) rb_pre[k] = __ldg(p.rbias + k * 32 + lane);""", """    if (warp == W_RED) {   // per-tile ranges of the escape list, then the static loads
      const int nr_e = S.erng[1] - S.erng[0], np_e = S.erng[3] - S.erng[2];
      const int cr = min(nr_e, EMAX), cp = min(np_e, EMAX - cr), np_ = ntl - nr;
      const int r0v = S.erng[0], p0v = S.erng[2];
      for (int it = 0; it < 2; it++) {   // (uniform trip count: the shuffles need every lane)
        const int ti = lane + 32 * it;
        const int rA = __shfl_sync(0xffffffffu, eo_r, min(ti, 31)), rB = __shfl_sync(0xffffffffu, eo_r, min(ti + 1, 31));
        const int j = max(ti - nr, 0);
        const int pA0 = __shfl_sync(0xffffffffu, eo_p0, j & 31), pA1 = __shfl_sync(0xffffffffu, eo_p1, j & 31);
        const int pB0 = __shfl_sync(0xffffffffu, eo_p0, (j + 1) & 31), pB1 = __shfl_sync(0xffffffffu, eo_p1, (j + 1) & 31);
        const int va = j < 32 ? pA0 : pA1, vb = j + 1 < 32 ? pB0 : pB1;
        int a, b;
        if (ti < nr) { a = min(rA - r0v, cr); b = min(rB - r0v, cr); }
        else { a = cr + min(va - p0v, cp); b = cr + min(vb - p0v, cp); }
        if (ti < ntl) { S.es[ti] = (short)a; S.ee[ti] = (short)b; }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bars_s + ESB * 8);
#pragma unroll
      for (int k = 0; k < 8; k++) rb_pre[k] = __ldg(p.rbias + k * 32 + lane);""")
rep("""            for (int e = lane; e < nesc; e += 32) {""", """            for (int e = S.es[ti] + lane; e < S.ee[ti]; e += 32) {""")
# finer reducer stamps: logits in, routing done
rep('''route_code = route_code.replace("bi[k] = __ldg(p.rbias + k * 32 + lane);", "bi[k] = rb_pre[k];")''',
    '''route_code = route_code.replace("bi[k] = __ldg(p.rbias + k * 32 + lane);", "bi[k] = rb_pre[k];")
route_code = route_code.replace("      uint32_t k0, k1, k2, k3, k4, k5, k6, k7;\\n", "      M8TR(51);\\n      uint32_t k0, k1, k2, k3, k4, k5, k6, k7;\\n", 1)''')
rep('''      __syncwarp();   // S.gids before the table build
      {''', '''      __syncwarp();   // S.gids before the table build
      M8TR(52);
      {''')
open(p, "w").write(s)
print("patched")
