# attn8ys = attn8z with sliding windows (verify16/32 sliding: K = 1, C = 3 / 2, RoPE, window masks, new-key tile first) ->
# scratch/l8r/attn8ys.cu; v498 = v496 + attn8ys (host bit 48, Python G3_WS)
body = open("scratch/l8r/attn8z.cu").read()
def rep(a, b, cnt=1):
    global body
    assert body.count(a) == cnt, (a[:100], body.count(a))
    body = body.replace(a, b)
hdr_end = body.index("template <int CC>")
body = body[hdr_end:]
rep("template <int CC>   // cluster size\n", "template <int CC, int FLX = 0>   // cluster size; FLX: tiles in flight (0: GSW - 1)\n")
rep("attn8z_kernel(Params p, int chunk) {", "attn8ys_kernel(Params p, int chunk) {")
rep("  constexpr int GWFL = GSW - 1, IDXN = 2 * GSW * TW, GWIX = 12;", "  constexpr int GWFL = FLX ? FLX : GSW - 1, IDXN = 2 * GSW * TW, GWIX = 12;")
rep("  const int Kp = p.K;", "  constexpr int Kp = 1;\n  const int window = p.window;")
rep("  constexpr int nmine_max = ROWS / C;", "  constexpr int nmine_max = (ROWS + C - 1) / C;")
rep("""  uint8_t* newkv = Q8 + 64 * 64;                                         // [8][128]: K 64 B, V 64 B""",
    """  float* sct = reinterpret_cast<float*>(Q8 + 64 * 64);                   // [8][32][2] RoPE (cos, sin) of positions s .. s + 7
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][128]: K 64 B, V 64 B""")
rep("""  uint8_t* gs = reinterpret_cast<uint8_t*>(scl + 8);                     // [nmine][128] gates (sigmoid, f16)""",
    """  float* sinv = reinterpret_cast<float*>(scl + 8);                       // [32] RoPE frequencies
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128] gates (sigmoid, f16)""")
rep("""      cp_async8(smem_u32(scl + (u - NKV * 8)), p.cache_loc + tok0 + (u - NKV * 8));
    }""", """      cp_async8(smem_u32(scl + (u - NKV * 8)), p.cache_loc + tok0 + (u - NKV * 8));
    } else if (u >= 160 && u < 168) {
      cp_async16f(smem_u32(sinv + 4 * (u - 160)), p.inv_freq + 4 * (u - 160));
    }""")
rep("""  int p0 = q * chunk, p1 = 0, ntiles = (chunk + TW - 1) / TW;""",
    """  int p0, p1, ntiles;
  {   // cached keys [lo, s) in whole 128-key tiles per CTA; the last CTA also takes the block's new keys
    const int lo = max(0, s - window + 1);
    const int per = ((s - lo + C - 1) / C + TW - 1) / TW * TW;
    p0 = min(lo + q * per, s);
    p1 = (q == C - 1) ? s + L : min(lo + (q + 1) * per, s);
    ntiles = (max(0, p1 - p0) + TW - 1) / TW;
  }
  const bool reord = ntiles > 1 && p0 + TW * (ntiles - 1) >= s;   // the new keys' (partial) tile first
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };""")
rep("""      const int tk = wtid, pos = p0 + tl * TW + tk;""", """      const int tk = wtid, pos = p0 + ptile(tl) * TW + tk;""")
rep("""    const int base = p0 + tl * TW;
    return base + TW <= min(s, maxpos) && tl * TW + TW <= p1 - p0;""", """    const int ptl = ptile(tl), base = p0 + ptl * TW;
    return base + TW <= min(s, maxpos) && ptl * TW + TW <= p1 - p0;""")
rep("""      const int base = p0 + tl * TW;""", """      const int ptl = ptile(tl), base = p0 + ptl * TW;""")
rep("""      if (base + TW <= min(s, maxpos) && tl * TW + TW <= p1 - p0) {""", """      if (base + TW <= min(s, maxpos) && ptl * TW + TW <= p1 - p0) {""")
rep("""  auto clip = [&]() {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TW - 1) / TW);
    has_new = p1 > s;
  };""", """  auto clip = [&]() { has_new = p1 > s; };""")
rep("""      reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)),
                                                            rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));
    }
    // 4 threads per row""", """      reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)),
                                                            rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));
    }
    for (int k = tid; k < L * 32; k += 384) {   // RoPE table of positions s .. s + 7
      const int j = k >> 5, i = k & 31;
      float sn, cn;
      sincosf((float)(s + j) * sinv[i], &sn, &cn);
      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
    named_bar(5, 384);
    // 4 threads per row""")
rep("""        if (kind != 2) {
          const float rn = rsqrtf(ssq * (1.f / 64.f) + 1e-5f);
          #pragma unroll
          for (int e = 0; e < 16; e++) x[e] *= rn;
        }""", """        if (kind != 2) {
          const float rn = rsqrtf(ssq * (1.f / 64.f) + 1e-5f);
          #pragma unroll
          for (int e = 0; e < 16; e++) x[e] *= rn;
          #pragma unroll
          for (int e = 0; e < 8; e++) {
            const float cn = sct[(j * 32 + 8 * u + e) * 2], sn = sct[(j * 32 + 8 * u + e) * 2 + 1];
            const float a = x[2 * e], bb = x[2 * e + 1];
            x[2 * e] = a * cn - bb * sn;
            x[2 * e + 1] = a * sn + bb * cn;
          }
        }""")
rep("""  const int safe_hi = min(p1, s + 1);""", """  const int safe_lo = s + L - window;
  const int safe_hi = min(p1, s + 1);""")
rep("""          const int tk = ftk + 32 * k, pos = p0 + tl * TW + tk;""", """          const int tk = ftk + 32 * k, pos = p0 + ptile(tl) * TW + tk;""")
rep("""      const int pos0 = p0 + it * TW;
      if (pos0 + TW > safe_hi) {   // masked keys -> f16 -inf""", """      const int pos0 = p0 + ptile(it) * TW;
      if ((pos0 + TW > safe_hi) || (pos0 < safe_lo)) {   // masked keys -> f16 -inf""")
rep("""            const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j;
            const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j;""", """            const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && kp > s + j - window;
            const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && kp + 1 > s + j - window;""")
assert "chunk +" not in body.replace("Params p, int chunk", ""), "leftover chunk use"
hdr = """// ---------------------------------------------------------------- batched verify sliding on 128-key tiles (attn8ys): attn8z with the
// 2048-key window (K = 1 cluster of C = 3 / 2 CTAs per request and head, RoPE on the queries and new keys, the new keys' tile first),
// so the three consumer warpgroups get even tile counts (2 / 2 / 2 instead of 4 / 4 / 3) and the per-tile costs halve per key.
"""
open("scratch/l8r/attn8ys.cu", "w").write(hdr + body)
print("attn8ys.cu", len(body))
v = open("sub_v496.py").read()
def rv(a, b, cnt=1):
    global v
    assert v.count(a) == cnt, (a[:100], v.count(a))
    v = v.replace(a, b)
rv('muse_attn_v496', 'muse_attn_v498', v.count('muse_attn_v496'))
anchor = "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false>   // attn8g3 with four consumer warpgroups"
rv(anchor, hdr + body + "\n" + anchor)
rv("""  if (L == 8 && (window != 0 || (pt_prefetch & 32)) && (pt_prefetch & 2097152)) {   // one KV head per CTA, three consumers""",
   """  if (((pt_prefetch >> 48) & 1) && L == 8 && window != 0 && K == 1 && (C == 3 || C == 2) && Hkv == 2 && page_shift == 0 && rope) {   // attn8ys
    const int nmx = (64 + C - 1) / C;
    const size_t smemy = (size_t)GSW * GWSLOT + 6 * H_VT + 2 * GSW * TW * 4 + 64 * 64 + 8 * 64 * 4 + 8 * 128 + (2 * GSW + 2) * 8 + 64 + 32 * 4
                         + nmx * 128 + (size_t)C * nmx * PSTR_H1 * 4;
    const int flx = ((pt_prefetch >> 49) & 1) ? 3 : ((pt_prefetch >> 50) & 1) ? 5 : 0;   // in-flight cap variants (G3_WS_FL)
    auto ky = C == 3 ? (flx == 3 ? attn8ys_kernel<3, 3> : flx == 5 ? attn8ys_kernel<3, 5> : attn8ys_kernel<3>)
                     : (flx == 3 ? attn8ys_kernel<2, 3> : flx == 5 ? attn8ys_kernel<2, 5> : attn8ys_kernel<2>);
    cfg.gridDim = dim3(C, K * Hkv * B, 1);
    cfg.blockDim = dim3(512, 1, 1);
    cfg.dynamicSmemBytes = smemy;
    p.pt_prefetch = pt_prefetch & 1;
    cudaFuncSetAttribute(ky, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemy);
    cudaFuncSetAttribute(ky, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, ky, p, (int)chunk);
    return;
  }
  if (L == 8 && (window != 0 || (pt_prefetch & 32)) && (pt_prefetch & 2097152)) {   // one KV head per CTA, three consumers""")
rv("G3_W128_S10 = False     # ... with the 10-slot ring even when the chunk's entries allow 11 slots (bit 46)",
   "G3_W128_S10 = False     # ... with the 10-slot ring even when the chunk's entries allow 11 slots (bit 46)\n"
   "G3_WS = False           # verify16/32 sliding on attn8ys (128-key tiles, K = 1, C = 3 / 2; bit 48)\n"
   "G3_WS_FL = 0            # ... tiles in flight: 0 = 9 (the ring), 3 (bit 49), 5 (bit 50)")
rv("                  | ((1 << 47) if (G3_W128 and headf and length == 8 and batch == 1) else 0)",
   "                  | ((1 << 47) if (G3_W128 and headf and length == 8 and batch == 1) else 0)\n"
   "                  | ((1 << 48) if (G3_WS and length == 8 and cfg[\"window\"] and page == 1 and hkv == 2 and cfg[\"rope_theta\"] and K == 1 and C in (2, 3)) else 0)\n"
   "                  | ((1 << {3: 49, 5: 50}[G3_WS_FL]) if (G3_WS_FL and G3_WS and length == 8 and cfg[\"window\"]) else 0)")
open("scratch/l8r/sub_v498fl.py", "w").write(v.replace("muse_attn_v498", "muse_attn_v498fl"))
print("v498", len(v))
