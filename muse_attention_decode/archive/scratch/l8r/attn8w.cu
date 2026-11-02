// ---------------------------------------------------------------- verify1 full with 128-key tiles (attn8y)
// attn8g3's V1F path (one request, K = 15 clusters of C = 4 per KV head, page 1, no RoPE) with every per-tile fixed cost of the
// consumer loop (warpgroup barrier, slot release, wgmma issue and waits, the max shuffles) spread over twice the keys. Ring: GSW
// slots of K [128][64] | V [128][64] (64B swizzle, same bytes as attn8g3's 20 x 64-key slots); each consumer warpgroup keeps V^T as
// two 64-key halves (each [72][64] with 8 rows of ones), so P.V is four m64n72k32 steps.
constexpr int TW = 128;                          // keys per tile
constexpr int GSW = 10;                          // ring slots (16 KB) of the generic instance (entries for chunks <= 2560)
constexpr int GSW11 = 11;                        // ring slots when the chunk's entries fit IDX11 ints (kvstg staged in V^T)
constexpr int IDX11 = 1664;                      // (a multiple of 128 ints: Q8 stays 512-byte aligned for the 64B-swizzle descriptor)
constexpr int GWPD = 3;                          // tiles gathered by the prologue (one per consumer warpgroup)
constexpr int GWSLOT = 2 * TW * 64;              // K + V tiles
DEVI void wgmma_ss_n128h(uint32_t (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    "%32, %33, p, 1, 1;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
    : "l"(da), "l"(db), "r"(scale_d));
}
DEVI void fence_u32a(uint32_t (&r)[32]) {
  asm volatile("" : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]), "+r"(r[4]), "+r"(r[5]), "+r"(r[6]), "+r"(r[7]),
                    "+r"(r[8]), "+r"(r[9]), "+r"(r[10]), "+r"(r[11]), "+r"(r[12]), "+r"(r[13]), "+r"(r[14]), "+r"(r[15]) :: "memory");
  asm volatile("" : "+r"(r[16]), "+r"(r[17]), "+r"(r[18]), "+r"(r[19]), "+r"(r[20]), "+r"(r[21]), "+r"(r[22]), "+r"(r[23]),
                    "+r"(r[24]), "+r"(r[25]), "+r"(r[26]), "+r"(r[27]), "+r"(r[28]), "+r"(r[29]), "+r"(r[30]), "+r"(r[31]) :: "memory");
}
// softmax_h over 128 keys: sh[2j + r] = row g + 8r, keys 8j + 2t, +1 (j = 0..15); pp[kk] = keys 32 kk .. 32 kk + 31 (e4m3 A fragments)
DEVI void softmax_w(const uint32_t (&sh)[32], float (&R)[2], float cs8, uint32_t a8, uint32_t (&pp)[4][4], float (&alpha)[2]) {
  uint32_t a0 = hmax2u(sh[0], sh[2]), a1 = hmax2u(sh[4], sh[6]), a2 = hmax2u(sh[8], sh[10]), a3 = hmax2u(sh[12], sh[14]);
  uint32_t a4 = hmax2u(sh[16], sh[18]), a5 = hmax2u(sh[20], sh[22]), a6 = hmax2u(sh[24], sh[26]), a7 = hmax2u(sh[28], sh[30]);
  uint32_t b0 = hmax2u(sh[1], sh[3]), b1 = hmax2u(sh[5], sh[7]), b2 = hmax2u(sh[9], sh[11]), b3 = hmax2u(sh[13], sh[15]);
  uint32_t b4 = hmax2u(sh[17], sh[19]), b5 = hmax2u(sh[21], sh[23]), b6 = hmax2u(sh[25], sh[27]), b7 = hmax2u(sh[29], sh[31]);
  a0 = hmax2u(hmax2u(hmax2u(a0, a1), hmax2u(a2, a3)), hmax2u(hmax2u(a4, a5), hmax2u(a6, a7)));
  b0 = hmax2u(hmax2u(hmax2u(b0, b1), hmax2u(b2, b3)), hmax2u(hmax2u(b4, b5), hmax2u(b6, b7)));
  uint32_t mm = hmax2u(__byte_perm(a0, b0, 0x5410), __byte_perm(a0, b0, 0x7632));
  mm = hmax2u(mm, __shfl_xor_sync(0xffffffffu, mm, 1));
  mm = hmax2u(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
  const float2 mf = __half22float2(*reinterpret_cast<const __half2*>(&mm));
  const float rn0 = fmaxf(R[0], ceilf(cs8 * mf.x)), rn1 = fmaxf(R[1], ceilf(cs8 * mf.y));
  alpha[0] = (rn0 == R[0]) ? 1.f : ex2((R[0] - rn0) * 0.125f);
  alpha[1] = (rn1 == R[1]) ? 1.f : ex2((R[1] - rn1) * 0.125f);
  R[0] = rn0; R[1] = rn1;
  const uint32_t c0 = f16x2(1720.f - rn0, 1720.f - rn0), c1 = f16x2(1720.f - rn1, 1720.f - rn1);
  #pragma unroll
  for (int hk = 0; hk < 2; hk++) {   // two 64-key halves (16 temporaries at a time)
    uint32_t tt[16];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
      tt[2 * j] = hmax2u(hfma2u(sh[16 * hk + 2 * j], a8, c0), 0x66006600u) * 128u + 0xffcd0000u;
      tt[2 * j + 1] = hmax2u(hfma2u(sh[16 * hk + 2 * j + 1], a8, c1), 0x66006600u) * 128u + 0xffcd0000u;
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      pp[2 * hk + kk][0] = cvt_e4m3x4_f16x2(tt[8 * kk], tt[8 * kk + 2]);
      pp[2 * hk + kk][1] = cvt_e4m3x4_f16x2(tt[8 * kk + 1], tt[8 * kk + 3]);
      pp[2 * hk + kk][2] = cvt_e4m3x4_f16x2(tt[8 * kk + 4], tt[8 * kk + 6]);
      pp[2 * hk + kk][3] = cvt_e4m3x4_f16x2(tt[8 * kk + 5], tt[8 * kk + 7]);
    }
  }
}

template <int GSW_, int IDXN, bool ER = false, bool F1Y = false, int CC = 4>   // ring slots (GSW_ - 1 in flight), entry buffer (ints);
                                                // ER: V^T built and the slot released BEFORE the softmax (more bytes in flight);
                                                // F1Y: wait for tile it + 3 before the V^T fence (one proxy fence per iteration)
__global__ void __launch_bounds__(512, 1) attn8y_kernel(Params p, int chunk) {
  constexpr int GSW = GSW_, GWFL = GSW_ - 1;
  constexpr bool KVV = IDXN < 2 * GSW * TW;   // compact layout: the K/V staging lives in the V^T buffers (prologue only)
  constexpr int L = 8, ROWS = 64, NQ = 64, NKV = 16, C = CC, Hkvp = 2, row_bytes = 128;   // CC: cluster size (4: K = 15, 2: K = 33)
  const int Kp = CC == 4 ? 15 : p.K;
  constexpr int nmine_max = ROWS / C;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;                                                  // [GSW][GWSLOT]
  uint8_t* vtp = ring + GSW * GWSLOT;                                    // [3 consumers][2 halves][72][64] e4m3 V^T + ones rows
  int* idxr = reinterpret_cast<int*>(vtp + 6 * H_VT);                    // the chunk's page-table entries (natural order)
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + IDXN);                 // [64][64] e4m3
  uint8_t* newkv = Q8 + 64 * 64;                                         // [8][128]: K 64 B, V 64 B
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 128);         // full[GSW], empty[GSW], rx
  int* s_flag = reinterpret_cast<int*>(bars + 2 * GSW + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * GSW + 2);
  uint8_t* gs = reinterpret_cast<uint8_t*>(scl + 8);                     // [nmine][128] gates (sigmoid, f16)
  uint8_t* kvstg = KVV ? vtp + 64 * 128 : gs + nmine_max * 128;          // [16][128] bf16 (KVV: in the V^T buffers, prologue only)
  uint8_t* qstg = vtp;                                                   // [64][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(gs + nmine_max * 128 + (KVV ? 0 : NKV * 128));   // [C][nmine_max][PSTR_H1]
  __shared__ __align__(8) uint64_t ent_bar;                               // the chunk's page-table entries landed (bulk copy)

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool is_gather = warp_id >= 12;   // warpgroup 3
  const int wtid = tid & 127;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % Kp, rest = cid / Kp;
  const int hkv = rest & 1, b = rest >> 1;
  const int q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + GSW), rxbar = smem_u32(bars + 2 * GSW);

  // the chunk's entries (positions q * chunk.., no length needed) at idxr[esh + k]: one bulk copy for the 16-byte aligned span,
  // plain loads for the (<= 3) entries after it
  int esh = 0, ekb = 0, env = 0;
  {
    const int* ptab0 = p.page_table + (size_t)b * p.max_pages;
    const int p00 = q * chunk;
    env = max(0, min((chunk + TW - 1) / TW * TW, p.max_pages - p00));
    const uintptr_t ea = reinterpret_cast<uintptr_t>(ptab0 + p00), ea0 = ea & ~(uintptr_t)15;
    const uintptr_t ea1 = reinterpret_cast<uintptr_t>(ptab0 + p00 + env) & ~(uintptr_t)15;
    esh = (int)((ea - ea0) >> 2);
    ekb = ea1 > ea ? (int)((ea1 - ea) >> 2) : 0;
    if (tid == 384) {
      mbar_init(smem_u32(&ent_bar), 1);
      if (ekb > 0) {
        mbar_arrive_expect_tx(smem_u32(&ent_bar), (uint32_t)(ea1 - ea0));
        bulk_g2s(smem_u32(idxr), reinterpret_cast<const void*>(ea0), (uint32_t)(ea1 - ea0), smem_u32(&ent_bar));
      } else {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(&ent_bar)) : "memory");
      }
    }
  }
  // ---- 1. barriers (the gatherer's first thread), loads
  if (tid == 384) {
    for (int i = 0; i < GSW; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full0 + 8 * i), "r"(128) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty0 + 8 * i), "r"(1) : "memory");
    }
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }
  if (tid < 384) {   // the consumers load the prologue rows
    const int u = tid;
    for (int k = u; k < NQ * 8; k += 384)
      cp_async16f(smem_u32(qstg + k * 16), p.qkv + (tok0 + (k >> 6)) * p.qkv_stride + hkv * 512 + (k & 63) * 8);
    if (u < NKV * 8) {   // new key / value rows rr = 2j + kind
      const int rr = u >> 3, c = u & 7, j = rr >> 1, kind = rr & 1;
      cp_async16f(smem_u32(kvstg + u * 16), p.qkv + (tok0 + j) * p.qkv_stride + p.Hq * 64 + kind * Hkvp * 64 + hkv * 64 + c * 8);
    } else if (u < NKV * 8 + L) {
      cp_async8(smem_u32(scl + (u - NKV * 8)), p.cache_loc + tok0 + (u - NKV * 8));
    }
    for (int k = u; k < nmine * 8; k += 384) {
      const int ri = k >> 3, c = k & 7, row = rank + C * ri;
      const int j = row >> 3, i = row & 7;
      cp_async16f(smem_u32(gs + ri * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (hkv * 8 + i) * 64 + c * 8);
    }
    cp_commit();
  }
  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (tid == 32 && q == 0) {   // the head's accumulators and counters into L2
    l2_warm(p.gpart + (size_t)(b * Hkvp + hkv) * ROWS * PSTR, ROWS * PSTR * 4);
    l2_warm(p.counter + (b * Hkvp + hkv) * C, (uint32_t)(C * 4));
  }
  cluster_arrive();
  const int maxpos = p.max_pages;
  int p0 = q * chunk, p1 = 0, ntiles = (chunk + TW - 1) / TW;
  const uint32_t ring_u = smem_u32(ring);
  // gatherer: thread wtid owns 16-byte chunk fc = wtid & 3 of the head's 64-byte K and V half rows of tokens ftk + 32 k (k < 4)
  const int fc = wtid & 3, ftk = wtid >> 2;
  uint32_t so[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) { const int tk = ftk + 32 * k; so[k] = tk * 64 + ((fc ^ ((tk >> 1) & 3)) << 4); }
  const uint8_t* kb_t = p.k_cache + hkv * 64 + fc * 16;
  const uint8_t* vb_t = p.v_cache + hkv * 64 + fc * 16;
  auto fast_tile = [&](int tl) {
    const int base = p0 + tl * TW;
    return base + TW <= min(s, maxpos) && tl * TW + TW <= p1 - p0;
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = ring_u + (tl % GSW) * GWSLOT, vst = kst + TW * 64;
      const int base = p0 + tl * TW;
      uint32_t r[4];
      #pragma unroll
      for (int k = 0; k < 4; k++) r[k] = (uint32_t)idxr[esh + tl * TW + ftk + 32 * k];
      if (base + TW <= min(s, maxpos) && tl * TW + TW <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16fp(kst + so[k], kb_t + off);
          cp_async16fp(vst + so[k], vb_t + off);
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 32 * k, pos = base + tk;
          const uint32_t kd = kst + so[k], vd = vst + so[k];
          if (pos < p1 && pos < s && pos < maxpos) {
            const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
            cp_async16fp(kd, kb_t + off);
            cp_async16fp(vd, vb_t + off);
          } else if (pos >= s && pos < s + L && pos < p1) {
            if (!with_new) continue;
            const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128)[fc];
            const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128 + 64)[fc];
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
          } else {
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
          }
        }
      }
    }
  };

  // ---- 2. gatherer: first tiles' entries and gathers; consumers: gates, query/key/value rows
  float cs = 0.f;
  bool has_new = false;
  auto clip = [&]() {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TW - 1) / TW);
    has_new = p1 > s;
  };
  if (is_gather) {
    if (wtid < env - ekb) idxr[esh + ekb + wtid] = __ldg(p.page_table + (size_t)b * p.max_pages + q * chunk + ekb + wtid);
    asm volatile("bar.sync 4, 128;\n" ::: "memory");   // barrier inits, tail entries
    clip();
    mbar_wait(smem_u32(&ent_bar), 0);                    // the chunk's entries
    for (int tl = 0; tl < GWPD; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % GSW));
    }
  } else {
    cs = p.qk_scale * ks * 1.4426950408889634f;
    clip();
    cp_wait<0>();
    named_bar(5, 384);   // the consumers' prologue rows landed
    for (int k = tid; k < nmine * 32; k += 384) {   // gates -> sigmoid (f16), off the tail
      const float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);
      reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)),
                                                            rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));
    }
    // 4 threads per row (16 dims each): rows 0..63 queries, 64..79 new keys/values (2j + kind)
    {
      const int rr0 = tid >> 2, u = tid & 3;
      if (rr0 < NQ + (has_new ? NKV : 0)) {
        const bool isq = rr0 < NQ;
        int j, kind = 0;
        if (isq) { j = rr0 >> 3; } else { j = (rr0 - NQ) >> 1; kind = 1 + ((rr0 - NQ) & 1); }
        const uint8_t* srow = isq ? qstg + rr0 * 128 : kvstg + (rr0 - NQ) * 128;
        float x[16];
        #pragma unroll
        for (int hv2 = 0; hv2 < 2; hv2++) {
          const uint4 uv = *reinterpret_cast<const uint4*>(srow + u * 32 + hv2 * 16);
          const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
          #pragma unroll
          for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[8 * hv2 + 2 * e] = f.x; x[8 * hv2 + 2 * e + 1] = f.y; }
        }
        float ssq = 0.f;
        #pragma unroll
        for (int e = 0; e < 16; e++) ssq = fmaf(x[e], x[e], ssq);
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
        if (kind != 2) {
          const float rn = rsqrtf(ssq * (1.f / 64.f) + 1e-5f);
          #pragma unroll
          for (int e = 0; e < 16; e++) x[e] *= rn;
        }
        const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
        uint4 w;
        w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
        w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
        w.z = e4m3x2(x[8] * sc, x[9] * sc) | (e4m3x2(x[10] * sc, x[11] * sc) << 16);
        w.w = e4m3x2(x[12] * sc, x[13] * sc) | (e4m3x2(x[14] * sc, x[15] * sc) << 16);
        if (isq) {   // Q8 row rr0, 16-byte chunk u of 4, 64B swizzle
          *reinterpret_cast<uint4*>(Q8 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4)) = w;
        } else {
          *reinterpret_cast<uint4*>(newkv + j * 128 + (kind - 1) * 64 + u * 16) = w;
          if (p1 == s + L) {
            const long long crow = scl[j];
            *reinterpret_cast<uint4*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + hkv * 64 + u * 16) = w;
          }
        }
      }
    }
  }
  named_bar(1, 512);   // the q staging (in the V^T buffers) is consumed
  for (int k = tid; k < 6 * 32; k += 512)   // V^T rows 64..71 of all six halves: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * H_VT + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();

  const int safe_hi = min(p1, s + 1);
  if (is_gather) {
    if (has_new) {   // the new rows of the tiles gathered before the prologue produced them
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, GWPD); tl++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 32 * k, pos = p0 + tl * TW + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(ring + (tl % GSW) * GWSLOT + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128)[fc];
            *reinterpret_cast<uint4*>(ring + (tl % GSW) * GWSLOT + TW * 64 + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128 + 64)[fc];
          }
        }
      }
    }
    {   // the prologue's tiles with plain stores (new rows, zero padding): release once their copies landed
      bool need_sync = false;
      for (int tl = 0; tl < min(ntiles, GWPD); tl++) need_sync |= !fast_tile(tl);
      if (need_sync) {
        cp_wait<0>();
        for (int tl = 0; tl < min(ntiles, GWPD); tl++)
          if (!fast_tile(tl)) mbar_arrive(full0 + 8 * (tl % GSW));
      }
    }
    #pragma unroll 1
    for (int tl = GWPD; tl < ntiles; tl++) {
      if (tl >= GSW) mbar_wait_cta(empty0 + 8 * ((tl - GSW) % GSW), ((tl - GSW) / GSW) & 1);   // its slot is free
      if (tl >= GWFL) mbar_wait_cta(full0 + 8 * ((tl - GWFL) % GSW), ((tl - GWFL) / GSW) & 1);  // tile tl - GWFL landed
      const bool fast = fast_tile(tl);
      issue_gather(tl, true);
      cp_commit();
      if (fast) cp_async_arrive(full0 + 8 * (tl % GSW));
      else { cp_wait<0>(); mbar_arrive(full0 + 8 * (tl % GSW)); }
    }
    cp_wait<0>();
  } else {
    // ---- 3c. consumers: warpgroup w takes tiles w, w + 3, ... Rows 16*cwp + g (+8): token 2*cwp (+1), head g.
    const int w = __shfl_sync(0xffffffffu, warp_id >> 2, 0);
    const int cwp = warp_id & 3;
    const uint64_t dq = desc_sw64(smem_u32(Q8));
    const uint32_t vtw0 = smem_u32(vtp) + (2 * w) * H_VT, vtw1 = vtw0 + H_VT;
    const uint64_t dvt0 = desc_sw64(vtw0), dvt1 = desc_sw64(vtw1);
    // transpose offsets of unit u = 2 cwp of a 64-key half (u + 1: ldo + 1024, sto ^ 16; second half: ldo + 4096, other buffer)
    uint32_t ldo0, sto0;
    {
      const int u = 2 * cwp, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      ldo0 = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
      sto0 = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
      asm volatile("" : "+r"(ldo0), "+r"(sto0));
    }
    float o[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) o[i] = 0.f;
    float R[2] = {-320.f, -320.f};   // [row half] reference, eighths of a log2 unit (P' = 2^(S cs - R / 8 + OFFSET))
    const float cs8 = 8.f * cs;
    const uint32_t a8 = f16x2(cs8, cs8);
    uint32_t sh[32];
    uint32_t pr[4][4];
    auto issue_qk = [&](int it, bool waited) {
      if (!waited) {
        if (it < ntiles) mbar_wait_cta(full0 + 8 * (it % GSW), (it / GSW) & 1);
        fence_async_smem();
      }
      const uint64_t dk = desc_sw64(ring_u + (it % GSW) * GWSLOT);
      fence_u32a(sh);
      wg_fence();
      wgmma_ss_n128h(sh, dq, dk, 0);
      wgmma_ss_n128h(sh, dq + 2, dk + 2, 1);
    };
    issue_qk(w, false);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      const uint32_t sV = ring_u + (it % GSW) * GWSLOT + TW * 64;
      auto vt_half = [&](int hk) {   // V tile half hk -> V^T (64 dim rows x 64 keys, K-major), keys in the S accumulator order
        uint32_t tv[2][4];
        #pragma unroll
        for (int ui = 0; ui < 2; ui++)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + 4096 * hk + ldo0 + 1024 * ui));
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
          const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"((hk ? vtw1 : vtw0) + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
        }
      };
      if constexpr (ER) {   // the slot's V is consumed right away: release it before the softmax
        vt_half(0);
        vt_half(1);
        fence_async_smem();
        named_bar(8 + w, 128);
        if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GSW));
      }
      // (not ER) V tile half 0: loads first (latency under the softmax), permutes and stores after it; half 1 after the softmax
      uint32_t tv[2][4];
      if constexpr (!ER) {
        #pragma unroll
        for (int ui = 0; ui < 2; ui++)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 1024 * ui));
      }
      fence_u32a(sh);
      const int pos0 = p0 + it * TW;
      if (pos0 + TW > safe_hi) {   // masked keys -> f16 -inf
        #pragma unroll
        for (int i = 0; i < 16; i++)
          #pragma unroll
          for (int r = 0; r < 2; r++) {
            const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
            const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j;
            const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j;
            const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
            sh[2 * i + r] = (sh[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
          }
      }
      float alpha[2];
      softmax_w(sh, R, cs8, a8, pr, alpha);
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
      }
      if constexpr (!ER) {
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
          const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(vtw0 + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
        }
        vt_half(1);
        if (F1Y && it + 3 < ntiles) mbar_wait_cta(full0 + 8 * ((it + 3) % GSW), ((it + 3) / GSW) & 1);   // F1Y: tile it + 3 first,
        fence_async_smem();          // this warpgroup's V^T stores (F1Y: and tile it + 3's gathered K) -> async proxy (P.V, Q.K^T)
        named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
        if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GSW));
      }
      fence_u4(pr[0]); fence_u4(pr[1]); fence_u4(pr[2]); fence_u4(pr[3]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pr[0], dvt0);
      wgmma_n72(o, pr[1], dvt0 + 2);
      wgmma_n72(o, pr[2], dvt1);
      wgmma_n72(o, pr[3], dvt1 + 2);
      issue_qk(it + 3, F1Y && !ER);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u32a(sh);
      fence_u4(pr[0]); fence_u4(pr[1]); fence_u4(pr[2]); fence_u4(pr[3]);
    }
    float m[2] = {R[0] * 0.125f, R[1] * 0.125f};   // the rows' references in log2 units (finite; empty rows have l = 0)
    // ---- 4c. the three partials meet in the (free) ring: consumers 1, 2 store (O, l, m), consumer 0 merges and pushes
    named_bar(7, 384);   // every tile consumed: the ring is free
    float* stg = reinterpret_cast<float*>(ring);   // [2][38][128]
    if (w > 0) {
      float* my = stg + (w - 1) * 38 * 128;
      #pragma unroll
      for (int i = 0; i < 36; i++) my[i * 128 + wtid] = o[i];
      my[36 * 128 + wtid] = m[0];
      my[37 * 128 + wtid] = m[1];
    }
    named_bar(7, 384);
    if (w == 0) {
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mk[3], wk[3];
        mk[0] = m[hf];
        #pragma unroll
        for (int k = 1; k < 3; k++) mk[k] = stg[((k - 1) * 38 + 36 + hf) * 128 + wtid];
        const float mm = fmaxf(fmaxf(mk[0], mk[1]), mk[2]);
        #pragma unroll
        for (int k = 0; k < 3; k++) wk[k] = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - mm);
        m[hf] = mm;
        #pragma unroll
        for (int i = 0; i < 9; i++)
          #pragma unroll
          for (int e = 0; e < 2; e++) {
            const int c = 4 * i + 2 * hf + e;
            float v = o[c] * wk[0];
            #pragma unroll
            for (int k = 1; k < 3; k++) v = fmaf(stg[((k - 1) * 38 + c) * 128 + wtid], wk[k], v);
            o[c] = v;
          }
      }
      // push: row (token 2*cwp + hf, head g) -> CTA row % C (thread pairs trade halves: 16-byte stores)
      cluster_wait();
      const uint32_t rx_base = smem_u32(RX);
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
        const int d = row % C, ri = row / C;
        const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR_H1) * 4, d);
        const uint32_t bar = map_rank(rxbar, d);
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const uint32_t g0 = odd ? x[2 * k][0] : x[2 * k + 1][0], g1 = odd ? x[2 * k][1] : x[2 * k + 1][1];
          const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
          const uint32_t k0 = odd ? x[2 * k + 1][0] : x[2 * k][0], k1 = odd ? x[2 * k + 1][1] : x[2 * k][1];
          const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
          st_async_v4u(dst + (16 * (2 * k + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
        }
        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
    }
  }
  if (!(tid < 128)) cluster_wait();   // the pushing consumers waited before their pushes
  mbar_wait(rxbar, 0);
  // ---- 5. merge this CTA's rows (C = 4 contributions, 8 lanes per row, 8 dims per lane); the cluster result goes to the
  // request's accumulators and the request's last cluster finalizes
  {
    const int d8 = tid & 7;
    #pragma unroll 1
    for (int ri0 = 0; ri0 < nmine; ri0 += 512 / 8) {
      const int ri = ri0 + (tid >> 3);
      const bool act = ri < nmine;
      const int row = rank + C * (act ? ri : 0);
      const float* rows = RX + (act ? ri : 0) * PSTR_H1;
      constexpr size_t rstr = (size_t)nmine_max * PSTR_H1;
      float2 ml[4];
      uint4 hv[4];
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        if (u < C) {
          ml[u] = *reinterpret_cast<const float2*>(rows + u * rstr + 32);
          hv[u] = reinterpret_cast<const uint4*>(rows + u * rstr)[d8];
        } else {
          ml[u] = make_float2(-INFINITY, 0.f);
          hv[u] = make_uint4(0, 0, 0, 0);
        }
      }
      float M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
      float lsum = 0.f, acc[8];
      #pragma unroll
      for (int e = 0; e < 8; e++) acc[e] = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        const float w = (ml[u].x == -INFINITY) ? 0.f : ml[u].y * ex2(ml[u].x - M);
        lsum += w;
        const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
          acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
          acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
        }
      }
      if (act) {   // add (sum w O, sum w l) 2^M to the request's accumulators
        float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
        const float sc = (M == -INFINITY) ? 0.f : ex2(M);
        red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
        red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
        if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
      }
    }
  }
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C + rank, Kp);
  __syncthreads();
  if (s_flag[0] == 0) return;
  {   // the request's last cluster: its rows' accumulated (sum w O, sum w l), 8 lanes per row; re-zeroed for the next call
    #pragma unroll 1
    for (int r0 = 0; r0 < nmine; r0 += 512 / 8) {
      const int ri = r0 + (tid >> 3), d8 = tid & 7;
      const bool act = ri < nmine;
      const int row = rank + C * (act ? ri : 0);
      float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
      float o[8], lt = 0.f;
      if (act) {
        const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
        lt = __ldcg(ga + 64);
        o[0] = a0.x; o[1] = a0.y; o[2] = a0.z; o[3] = a0.w; o[4] = a1.x; o[5] = a1.y; o[6] = a1.z; o[7] = a1.w;
        reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
        reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (d8 == 0) ga[64] = 0.f;
      } else {
        #pragma unroll
        for (int e = 0; e < 8; e++) o[e] = 0.f;
      }
      const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
      finalize_row8s(p, lt, o, vs, gv, tok0 + (row >> 3), hkv * 8 + (row & 7), d8, act);
    }
  }
}

