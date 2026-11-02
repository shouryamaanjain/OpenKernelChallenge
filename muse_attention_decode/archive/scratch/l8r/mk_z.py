# attn8z = attn8y generalized to batched verify full (batch > 1, runtime K, cluster size CC, page-table entries through a ring)
# -> scratch/l8r/attn8z.cu; then v497 = v496 + attn8z (host bit 48, Python G3_WF / G3_WF_SPLIT)
src = open("scratch/l8r/attn8w.cu").read()
k0 = src.index("template <int GSW_, int IDXN, bool ER = false>")
body = src[k0:]
def rep(a, b, cnt=1):
    global body
    assert body.count(a) == cnt, (a[:100], body.count(a))
    body = body.replace(a, b)
rep(body[:body.index("__global__")], "template <int CC>   // cluster size\n")
rep("attn8y_kernel(Params p, int chunk) {", "attn8z_kernel(Params p, int chunk) {")
rep("""  constexpr int GSW = GSW_, GWFL = GSW_ - 1;
  constexpr bool KVV = IDXN < 2 * GSW * TW;   // compact layout: the K/V staging lives in the V^T buffers (prologue only)
  constexpr int L = 8, ROWS = 64, NQ = 64, NKV = 16, C = 4, Kp = 15, Hkvp = 2, row_bytes = 128;""",
"""  constexpr int GWFL = GSW - 1, IDXN = 2 * GSW * TW, GWIX = 12;   // (GSW = 10 slots) entry ring: 2 GSW tiles, GWIX tiles ahead
  constexpr bool KVV = true, ER = false;        // the K/V staging lives in the V^T buffers (prologue only)
  constexpr int L = 8, ROWS = 64, NQ = 64, NKV = 16, C = CC, Hkvp = 2, row_bytes = 128;
  const int Kp = p.K;""")
rep("""  int* idxr = reinterpret_cast<int*>(vtp + 6 * H_VT);                    // the chunk's page-table entries (natural order)""",
    """  int* idxr = reinterpret_cast<int*>(vtp + 6 * H_VT);                    // [2 GSW][TW] entries: token tk at 4 (tk & 31) + (tk >> 5)""")
rep("""  __shared__ __align__(8) uint64_t ent_bar;                               // the chunk's page-table entries landed (bulk copy)""",
    """  __shared__ __align__(8) uint64_t idx_bar[2 * GSW];
  const uint32_t idxb0 = smem_u32(idx_bar);""")
i0 = body.index("  // the chunk's entries (positions q * chunk.., no length needed)")
i1 = body.index("  // ---- 1. barriers (the gatherer's first thread), loads")
body = body[:i0] + body[i1:]
rep("""      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(empty0 + 8 * i), "r"(1) : "memory");
    }
    mbar_init(rxbar, 1);""", """      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(empty0 + 8 * i), "r"(1) : "memory");
    }
    for (int i = 0; i < 2 * GSW; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(idxb0 + 8 * i), "r"(128) : "memory");
    mbar_init(rxbar, 1);""")
rep("""  if (tid == 32 && q == 0) {   // the head's accumulators and counters into L2""",
    """  if (Kp > 1 && tid == 32 && q == 0) {   // the head's accumulators and counters into L2""")
rep("""  const uint8_t* vb_t = p.v_cache + hkv * 64 + fc * 16;
  auto fast_tile = [&](int tl) {""", """  const uint8_t* vb_t = p.v_cache + hkv * 64 + fc * 16;
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  auto issue_idx = [&](int tl) {   // the tile's 128 entries, one per gatherer thread
    if (tl < ntiles) {
      const int tk = wtid, pos = p0 + tl * TW + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * GSW)) * TW + 4 * (tk & 31) + (tk >> 5)), ptab + (ok ? pos : 0), ok ? 4 : 0);
    }
  };
  auto fast_tile = [&](int tl) {""")
rep("""      uint32_t r[4];
      #pragma unroll
      for (int k = 0; k < 4; k++) r[k] = (uint32_t)idxr[esh + tl * TW + ftk + 32 * k];""",
    """      const int4 r4 = *reinterpret_cast<const int4*>(idxr + (tl % (2 * GSW)) * TW + 4 * ftk);
      const uint32_t r[4] = {(uint32_t)r4.x, (uint32_t)r4.y, (uint32_t)r4.z, (uint32_t)r4.w};""")
rep("""  if (is_gather) {
    if (wtid < env - ekb) idxr[esh + ekb + wtid] = __ldg(p.page_table + (size_t)b * p.max_pages + q * chunk + ekb + wtid);
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // barrier inits, tail entries
    clip();
    mbar_wait(smem_u32(&ent_bar), 0);                    // the chunk's entries
    for (int tl = 0; tl < GWPD; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % GSW));
    }
  } else {""", """  if (is_gather) {
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // barrier inits (thread 384) seen by the warpgroup
    for (int tl = 0; tl < GWPD; tl++) issue_idx(tl);
    cp_commit();
    for (int tl = GWPD; tl < GWIX; tl++) issue_idx(tl);
    cp_commit();
    clip();
    cp_wait<1>();
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // the first tiles' entries landed in every producer thread
    for (int tl = 0; tl < GWPD; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GSW)));   // one phase per tile, also the prologue's
    for (int tl = 0; tl < GWPD; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % GSW));
    }
    cp_wait<GWPD>();
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");
    for (int tl = GWPD; tl < GWIX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GSW)));
  } else {""")
rep("""      if (tl >= GWFL) mbar_wait_cta(full0 + 8 * ((tl - GWFL) % GSW), ((tl - GWFL) / GSW) & 1);  // tile tl - GWFL landed
      const bool fast = fast_tile(tl);
      issue_gather(tl, true);
      cp_commit();
      if (fast) cp_async_arrive(full0 + 8 * (tl % GSW));
      else { cp_wait<0>(); mbar_arrive(full0 + 8 * (tl % GSW)); }
    }""", """      if (tl >= GWFL) mbar_wait_cta(full0 + 8 * ((tl - GWFL) % GSW), ((tl - GWFL) / GSW) & 1);  // tile tl - GWFL landed
      mbar_wait_cta(idxb0 + 8 * (tl % (2 * GSW)), (tl / (2 * GSW)) & 1);                           // its page-table entries
      const bool fast = fast_tile(tl);
      issue_gather(tl, true);
      cp_commit();
      if (fast) cp_async_arrive(full0 + 8 * (tl % GSW));
      else { cp_wait<0>(); mbar_arrive(full0 + 8 * (tl % GSW)); }
      if (tl + GWIX - GWPD < ntiles) {
        issue_idx(tl + GWIX - GWPD);
        cp_commit();
        cp_async_arrive(idxb0 + 8 * ((tl + GWIX - GWPD) % (2 * GSW)));
      }
    }""")
# epilogue: C contributions; K = 1 finalizes right after the cluster merge
rep("""      #pragma unroll
      for (int u = 0; u < 4; u++) {
        ml[u] = *reinterpret_cast<const float2*>(rows + u * rstr + 32);
        hv[u] = reinterpret_cast<const uint4*>(rows + u * rstr)[d8];
      }""", """      #pragma unroll
      for (int u = 0; u < 4; u++) {
        if (u < C) {
          ml[u] = *reinterpret_cast<const float2*>(rows + u * rstr + 32);
          hv[u] = reinterpret_cast<const uint4*>(rows + u * rstr)[d8];
        } else {
          ml[u] = make_float2(-INFINITY, 0.f);
          hv[u] = make_uint4(0, 0, 0, 0);
        }
      }""")
rep("""      if (act) {   // add (sum w O, sum w l) 2^M to the request's accumulators
        float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;""", """      if (Kp == 1) {   // rms norm over the row's 64 dims (8 lanes x 8) x sigmoid(gate) -> bf16
        const float inv = lsum > 0.f ? vs * rcp_approx(lsum) : 0.f;
        float ss = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (act) {
          const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
          const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
          uint32_t ov[4];
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[e]));
            __nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * gf.x, acc[2 * e + 1] * rr * gf.y);
            ov[e] = *reinterpret_cast<uint32_t*>(&ob);
          }
          *reinterpret_cast<uint4*>(p.out + (tok0 + (row >> 3)) * p.Hq * 64 + (hkv * 8 + (row & 7)) * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
        }
      } else if (act) {   // add (sum w O, sum w l) 2^M to the request's accumulators
        float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;""")
rep("""  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C + rank, Kp);""", """  if (Kp == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C + rank, Kp);""")
assert "esh" not in body and "ent_bar" not in body, "leftover V1F entry code"
hdr = """// ---------------------------------------------------------------- batched verify full on 128-key tiles (attn8z): attn8y with runtime K,
// cluster size CC, and the page-table entries of each tile through a ring of 2 GSW tiles (GWIX tiles ahead) instead of one bulk copy.
// K = 1 (one cluster per request and head) finalizes right after the cluster merge.
"""
open("scratch/l8r/attn8z.cu", "w").write(hdr + body)
print("attn8z.cu", len(body))
# v497 = v496 + attn8z
v = open("sub_v496.py").read()
def rv(a, b, cnt=1):
    global v
    assert v.count(a) == cnt, (a[:100], v.count(a))
    v = v.replace(a, b)
rv('muse_attn_v496', 'muse_attn_v497', v.count('muse_attn_v496'))
anchor = "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false>   // attn8g3 with four consumer warpgroups"
rv(anchor, hdr + body + "\n" + anchor)
rv("""  if (L == 8 && (window != 0 || (pt_prefetch & 32)) && (pt_prefetch & 2097152)) {   // one KV head per CTA, three consumers""",
   """  if (((pt_prefetch >> 48) & 1) && L == 8 && window == 0 && Hkv == 2 && page_shift == 0 && C == 2 && chunk <= (1 << 30)) {   // attn8z
    const size_t smemz = (size_t)GSW * GWSLOT + 6 * H_VT + 2 * GSW * TW * 4 + 64 * 64 + 8 * 128 + (2 * GSW + 2) * 8 + 64 + 32 * 128
                         + 2 * 32 * PSTR_H1 * 4;
    cfg.gridDim = dim3(C, K * Hkv * B, 1);
    cfg.blockDim = dim3(512, 1, 1);
    cfg.dynamicSmemBytes = smemz;
    p.pt_prefetch = pt_prefetch & 1;
    cudaFuncSetAttribute(attn8z_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemz);
    cudaFuncSetAttribute(attn8z_kernel<2>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, attn8z_kernel<2>, p, (int)chunk);
    return;
  }
  if (L == 8 && (window != 0 || (pt_prefetch & 32)) && (pt_prefetch & 2097152)) {   // one KV head per CTA, three consumers""")
rv("G3_W128_S10 = False     # ... with the 10-slot ring even when the chunk's entries allow 11 slots (bit 46)",
   "G3_W128_S10 = False     # ... with the 10-slot ring even when the chunk's entries allow 11 slots (bit 46)\n"
   "G3_WF = False           # verify16/32 full on attn8z (one KV head per CTA, 128-key tiles, three consumer warpgroups; bit 48)\n"
   "G3_WF_SPLIT = {16: (2, 2), 32: (1, 2)}   # ... (K clusters, C CTAs) per (request, KV head)")
rv("""    elif length == 8 and not cfg["window"] and batch == 16 and F8_K16:""",
   """    elif length == 8 and not cfg["window"] and G3_WF and batch in G3_WF_SPLIT and page == 1 and hkv == 2 and caps1.get(2, 0) >= batch * hkv * G3_WF_SPLIT[batch][0]:
        K, C = G3_WF_SPLIT[batch]
        wf = True
    elif length == 8 and not cfg["window"] and batch == 16 and F8_K16:""")
rv("""    occ, headf, oneh = 0, False, False""", """    occ, headf, oneh, wf = 0, False, False, False""")
rv("                  | ((1 << 47) if (G3_W128 and headf and length == 8 and batch == 1) else 0)",
   "                  | ((1 << 47) if (G3_W128 and headf and length == 8 and batch == 1) else 0)\n"
   "                  | ((1 << 48) if wf else 0)")
open("sub_v497.py", "w").write(v)
print("v497", len(v))
