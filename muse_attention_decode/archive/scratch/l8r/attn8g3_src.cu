template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false, bool PG = false, bool E2G = false, bool PM3 = false, bool F1 = false, int OV = 0>   // F1: one proxy fence per consumer iteration (wait for tile it + 3 before the V^T fence)   // PM3: the in-CTA 3-way merge split over the three consumer warpgroups (units (hf, chunk) 0, 3 | 1 | 2)   // PG: consumers gather prologue tiles 1..3   // full attention / sliding windows compiled apart (a branch of one perturbed the other's code);
// V1S: verify1 sliding (one request, page 1, K = 1, 2 KV heads, RoPE) with those facts compile-time
__global__ void __launch_bounds__(512, 1) attn8g3_kernel(Params p, int chunk) {
  constexpr int GIX = FULL ? G3IDX_F : G3IDX;   // page-table entry look-ahead (tiles)
  const int window = FULL ? 0 : p.window;
  constexpr int GS3 = FULL ? G3S_FULL : G3S;   // ring slots: the full instance has the shared memory for a deeper ring
  constexpr int L = 8, ROWS = 64, NQ = 64, NKV = 16;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;                                                  // [GS3][G3SLOT]
  uint8_t* vtp = ring + GS3 * G3SLOT;                                    // [3][72][64] e4m3 V^T + ones rows, per consumer
  int* idxr = reinterpret_cast<int*>(vtp + 3 * H_VT);                    // [2*GS3][64]: token tk at 2*(tk&31) + (tk>>5)
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * GS3 * TILE);       // [QPL][64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + QPL * 64 * 64);             // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][128]: K 64 B, V 64 B
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 128);         // full[GS3], empty[GS3], rx
  int* s_flag = reinterpret_cast<int*>(bars + 2 * GS3 + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * GS3 + 2);
  float* sinv = reinterpret_cast<float*>(scl + 8);
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128] gates (sigmoid, f16)
  const int C = CC ? CC : cluster_size();
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = gs + nmine_max * 128;                                  // [16][128] bf16
  uint8_t* qstg = vtp;                                                   // [64][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [C][nmine_max][PSTR_H1]
  __shared__ __align__(8) uint64_t idx_bar[2 * GS3];
  const uint32_t idxb0 = smem_u32(idx_bar);
  __shared__ __align__(8) uint64_t ent_bar;   // V1F: the chunk's page-table entries landed (bulk copy)

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool is_gather = warp_id >= 12;   // warpgroup 3
  const int wtid = tid & 127;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  // V1F (verify1 full: one request, K = 15, 2 KV heads, page 1, no RoPE)
  // FX (batched sliding): K = 1, 2 KV heads, page 1, RoPE
  const int Kp = (V1S || FX) ? 1 : (V1F ? 15 : p.K), Hkvp = (V1S || V1F || FX) ? 2 : p.Hkv, psh = (V1S || V1F || FX) ? 0 : p.page_shift,
            rope = (V1S || FX) ? 1 : (V1F ? 0 : p.rope);
  const int kc = (V1S || FX) ? 0 : (V1F ? cid % 15 : cid % Kp), rest = (V1S || FX) ? cid : (V1F ? cid / 15 : cid / Kp);
  const int hkv = (V1S || V1F || FX) ? (rest & 1) : rest % Hkvp, b = (V1S || V1F || FX) ? (rest >> 1) : rest / Hkvp;
  const int row_bytes = Hkvp * 64;
  const int nparts = Kp * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + GS3), rxbar = smem_u32(bars + 2 * GS3);

  // V1F: the chunk's entries (positions q * chunk.., no length needed) in natural order at idxr[esh + k], one bulk copy for the
  // 16-byte aligned span, plain loads for the (<= 3) entries after it
  int esh = 0, ekb = 0, env = 0;
  if constexpr (V1F) {
    const int* ptab0 = p.page_table + (size_t)b * p.max_pages;
    const int p00 = q * chunk;
    env = max(0, min((chunk + TILE - 1) / TILE * TILE, p.max_pages - p00));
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
  // ---- 1. barriers (the gatherer's first thread, before any load: CTA-local barriers need no cluster fence), loads
  if (tid == 384) {
    for (int i = 0; i < GS3; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full0 + 8 * i), "r"(128) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty0 + 8 * i), "r"(1) : "memory");
    }
    if constexpr (!V1F)   // (V1F: the entries arrive by one bulk copy)
    for (int i = 0; i < 2 * GS3; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(idxb0 + 8 * i), "r"(128) : "memory");
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }
  if (PG && (tid >> 5) == 12) named_arrive(6, 416);   // the inits above (thread 384) -> the consumers' prologue gathers
  if (tid < 384) {   // the consumers load the prologue rows (the gatherer's copy groups hold only its own loads)
    const int u = tid;
    for (int k = u; k < NQ * 8; k += 384)
      cp_async16f(smem_u32(qstg + k * 16), p.qkv + (tok0 + (k >> 6)) * p.qkv_stride + hkv * 512 + (k & 63) * 8);
    if (u < NKV * 8) {   // new key / value rows rr = 2j + kind
      const int rr = u >> 3, c = u & 7, j = rr >> 1, kind = rr & 1;
      cp_async16f(smem_u32(kvstg + u * 16), p.qkv + (tok0 + j) * p.qkv_stride + p.Hq * 64 + kind * Hkvp * 64 + hkv * 64 + c * 8);
    } else if (u < NKV * 8 + L) {
      cp_async8(smem_u32(scl + (u - NKV * 8)), p.cache_loc + tok0 + (u - NKV * 8));
    } else if (u >= 160 && u < 168) {
      if (rope) cp_async16f(smem_u32(sinv + 4 * (u - 160)), p.inv_freq + 4 * (u - 160));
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
  if (Kp > 1 && tid == 32 && q == 0) {   // the head's accumulators and counters into L2
    l2_warm(p.gpart + (size_t)(b * Hkvp + hkv) * ROWS * PSTR, ROWS * PSTR * 4);
    l2_warm(p.counter + (b * Hkvp + hkv) * C, (uint32_t)(C * 4));
  }
  cluster_arrive();
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.pt_prefetch) {
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * 512 + tid; k < nl; k += nparts * 512)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  const int page_mask = (1 << psh) - 1;
  int p0, p1 = 0, ntiles;
  if (window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {   // cached keys [lo, s) in whole tiles per CTA; the last CTA also takes the block's new keys
    const int lo = max(0, s - window + 1);
    const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(lo + q * per, s);
    p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  const bool reord = window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.max_pages << psh;
  const uint32_t ring_u = smem_u32(ring);
  // gatherer: thread wtid owns 16-byte chunk fc = wtid & 3 of the head's 64-byte K and V half rows of tokens ftk,
  // ftk + 32 (ftk = wtid >> 2); its two page-table entries are adjacent (one 8-byte load)
  const int fc = wtid & 3, ftk = wtid >> 2;
  uint32_t so[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) { const int tk = ftk + 32 * k; so[k] = tk * 64 + ((fc ^ ((tk >> 1) & 3)) << 4); }
  const uint8_t* kb_t = p.k_cache + hkv * 64 + fc * 16;
  const uint8_t* vb_t = p.v_cache + hkv * 64 + fc * 16;
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && wtid < TILE) {
      const int tk = wtid, pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * GS3)) * TILE + 2 * (tk & 31) + (tk >> 5)), ptab + (ok ? (pos >> psh) : 0), ok ? 4 : 0);
    }
  };
  auto fast_tile = [&](int tl) {
    const int ptl = ptile(tl), base = p0 + ptl * TILE;
    return psh == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = ring_u + (tl % GS3) * G3SLOT, vst = kst + H_KT;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      uint32_t r[2];
      if constexpr (V1F) {
        r[0] = (uint32_t)idxr[esh + ptl * TILE + ftk];
        r[1] = (uint32_t)idxr[esh + ptl * TILE + ftk + 32];
      } else {
        const int2 r2 = *reinterpret_cast<const int2*>(idxr + (tl % (2 * GS3)) * TILE + 2 * ftk);
        r[0] = (uint32_t)r2.x; r[1] = (uint32_t)r2.y;
      }
      if (psh == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16fp(kst + so[k], kb_t + off);
          cp_async16fp(vst + so[k], vb_t + off);
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const int tk = ftk + 32 * k, pos = base + tk;
          const uint32_t kd = kst + so[k], vd = vst + so[k];
          if (pos < p1 && pos < s && pos < maxpos) {
            const uint64_t off = (uint64_t)((r[k] << psh) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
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

  // ---- 2. gatherer: first tiles' entries and gathers; consumers: gates, RoPE table, query/key/value rows
  // full attention: the chunk's positions need no length, so the gatherer requests its first page-table entries
  // before anything that waits on the length (or on k_scale): the clip and the scale follow in each role
  float cs = 0.f;
  bool has_new = false;
  auto clip = [&]() {
    if (window == 0) {
      p1 = min(p0 + chunk, s + L);
      ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
    }
    has_new = p1 > s;
  };
  if constexpr (!FULL) {
    cs = p.qk_scale * ks * 1.4426950408889634f;
    clip();
  }
  if (V1F && is_gather) {
    if (wtid < env - ekb) idxr[esh + ekb + wtid] = __ldg(p.page_table + (size_t)b * p.max_pages + q * chunk + ekb + wtid);
    asm volatile("bar.sync 4, 128;\n" ::: "memory");   // barrier inits, tail entries
    clip();
    mbar_wait(smem_u32(&ent_bar), 0);                    // the chunk's entries
    for (int tl = 0; tl < G3PD; tl++) {
      if (PG && tl >= 1 && tl <= 3 && tl < ntiles && fast_tile(tl)) { cp_commit(); continue; }   // consumer warpgroup tl - 1's
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % GS3));
    }
  } else if (is_gather) {
    asm volatile("bar.sync 4, 128;\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup
    for (int tl = 0; tl < G3PD; tl++) issue_idx(tl);
    cp_commit();
    for (int tl = G3PD; tl < GIX; tl++) issue_idx(tl);
    cp_commit();
    if constexpr (FULL) clip();
    cp_wait<1>();
    asm volatile("bar.sync 4, 128;\n" ::: "memory");   // the first tiles' entries landed in every producer thread
    for (int tl = 0; tl < G3PD; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GS3)));   // one phase per tile, also the prologue's
    for (int tl = 0; tl < G3PD; tl++) {
      if (PG && tl >= 1 && tl <= 3 && tl < ntiles && fast_tile(tl)) { cp_commit(); continue; }   // consumer warpgroup tl - 1's
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % GS3));
    }
    cp_wait<G3PD>();
    asm volatile("bar.sync 4, 128;\n" ::: "memory");
    for (int tl = G3PD; tl < GIX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GS3)));
  } else {
    if constexpr (FULL) {
      cs = p.qk_scale * ks * 1.4426950408889634f;
      clip();
    }
    bool pg_mine = false;
    if constexpr (PG) {   // warpgroup w gathers prologue tile w + 1 (whole tiles of cached keys only)
      const int wg = __shfl_sync(0xffffffffu, warp_id >> 2, 0), tl = wg + 1;
      pg_mine = tl < ntiles && fast_tile(tl);
      named_bar(6, 416);   // the barrier inits are visible
      if (pg_mine) {
        if constexpr (V1F) mbar_wait(smem_u32(&ent_bar), 0);
        else mbar_wait_cta(idxb0 + 8 * (tl % (2 * GS3)), 0);
        issue_gather(tl, false);
        cp_commit();
        cp_async_arrive(full0 + 8 * (tl % GS3));
      }
    }
    if (pg_mine) cp_wait<1>(); else cp_wait<0>();
    named_bar(5, 384);   // the consumers' prologue rows landed
    for (int k = tid; k < nmine * 32; k += 384) {   // gates -> sigmoid (f16), off the tail
      const float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);
      reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)),
                                                            rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));
    }
    if (rope) {
      for (int k = tid; k < L * 32; k += 384) {
        const int j = k >> 5, i = k & 31;
        float sn, cn;
        sincosf((float)(s + j) * sinv[i], &sn, &cn);
        sct[2 * k] = cn;
        sct[2 * k + 1] = sn;
      }
      named_bar(5, 384);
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
          if (rope) {
            #pragma unroll
            for (int e = 0; e < 8; e++) {
              const float cn = sct[(j * 32 + 8 * u + e) * 2], sn = sct[(j * 32 + 8 * u + e) * 2 + 1];
              const float a = x[2 * e], bb = x[2 * e + 1];
              x[2 * e] = a * cn - bb * sn;
              x[2 * e + 1] = a * sn + bb * cn;
            }
          }
        }
        const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
        uint4 w;
        w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
        w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
        w.z = e4m3x2(x[8] * sc, x[9] * sc) | (e4m3x2(x[10] * sc, x[11] * sc) << 16);
        w.w = e4m3x2(x[12] * sc, x[13] * sc) | (e4m3x2(x[14] * sc, x[15] * sc) << 16);
        if (isq) {   // Q8 row rr0, 16-byte chunk u of 4, 64B swizzle
          *reinterpret_cast<uint4*>(Q8 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4)) = w;
          if (PQ) *reinterpret_cast<uint4*>(Q8 + 64 * 64 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4))
                      = make_uint4(resid4_e4m3(x[0], x[1], x[2], x[3], w.x), resid4_e4m3(x[4], x[5], x[6], x[7], w.y),
                                   resid4_e4m3(x[8], x[9], x[10], x[11], w.z), resid4_e4m3(x[12], x[13], x[14], x[15], w.w));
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
  for (int k = tid; k < 3 * 32; k += 512)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * H_VT + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();

  const int safe_lo = window ? (s + L - window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (is_gather) {
    if (has_new) {   // the new rows of the tiles gathered before the prologue produced them
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, G3PD); tl++) {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const int tk = ftk + 32 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(ring + (tl % GS3) * G3SLOT + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128)[fc];
            *reinterpret_cast<uint4*>(ring + (tl % GS3) * G3SLOT + H_KT + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128 + 64)[fc];
          }
        }
      }
    }
    {   // the prologue's tiles with plain stores (new rows, zero padding, pages > 1): release once their copies landed
      bool need_sync = false;
      for (int tl = 0; tl < min(ntiles, G3PD); tl++) need_sync |= !fast_tile(tl);
      if (need_sync) {
        cp_wait<0>();
        for (int tl = 0; tl < min(ntiles, G3PD); tl++)
          if (!fast_tile(tl)) mbar_arrive(full0 + 8 * (tl % GS3));
      }
    }
    #pragma unroll 1
    for (int tl = G3PD; tl < ntiles; tl++) {
      if (tl >= GS3) mbar_wait_cta(empty0 + 8 * ((tl - GS3) % GS3), ((tl - GS3) / GS3) & 1);   // its slot is free
      constexpr int FLX = FULL ? G3FL_F : G3FL;   // full attention: deeper (no startup burst concern over 20+ tiles)
      if (tl >= FLX) mbar_wait_cta(full0 + 8 * ((tl - FLX) % GS3), ((tl - FLX) / GS3) & 1);  // tile tl - FLX landed
      if constexpr (!V1F) mbar_wait_cta(idxb0 + 8 * (tl % (2 * GS3)), (tl / (2 * GS3)) & 1);  // its page-table entries
      if (OV == 9 && tl >= GS3) { mbar_arrive(full0 + 8 * (tl % GS3)); continue; }   // probe: consumers re-read stale slots
      const bool fast = fast_tile(tl);
      issue_gather(tl, true);
      cp_commit();
      if (fast) cp_async_arrive(full0 + 8 * (tl % GS3));
      else { cp_wait<0>(); mbar_arrive(full0 + 8 * (tl % GS3)); }
      if (!V1F && tl + GIX - G3PD < ntiles) {
        issue_idx(tl + GIX - G3PD);
        cp_commit();
        cp_async_arrive(idxb0 + 8 * ((tl + GIX - G3PD) % (2 * GS3)));
      }
    }
    cp_wait<0>();
  } else {
    // ---- 3c. consumers: warpgroup w takes tiles w, w + 3, ... Rows 16*cwp + g (+8): token 2*cwp (+1), head g.
    const int w = __shfl_sync(0xffffffffu, warp_id >> 2, 0);
    const int cwp = warp_id & 3;
    const uint64_t dq = desc_sw64(smem_u32(Q8));
    const uint32_t vtw = smem_u32(vtp) + w * H_VT;
    const uint64_t dvt = desc_sw64(vtw);
    // transpose offsets of unit u = 2 cwp (u + 1: ldo + 1024, sto ^ 16), opaque (kept, not recomputed per tile)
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
    uint32_t sh[16];
    uint32_t pr[2][4];
    auto issue_qk = [&](int it, bool waited) {
      if (!waited) {
        if (it < ntiles) mbar_wait_cta(full0 + 8 * (it % GS3), (it / GS3) & 1);
        fence_async_smem();
      }
      const uint64_t dk = desc_sw64(ring_u + (it % GS3) * G3SLOT);
      fence_u16(sh);
      wg_fence();
      wgmma_ss_n64h(sh, dq, dk, 0);
      wgmma_ss_n64h(sh, dq + 2, dk + 2, 1);
      if (PQ) {   // low query plane (+ 64 * 64 bytes = 256 descriptor units)
        wgmma_ss_n64h(sh, dq + 256, dk, 1);
        wgmma_ss_n64h(sh, dq + 258, dk + 2, 1);
      }
    };
    if constexpr (OV == 1) {   // FA3 order: Q.K^T(it) and P.V(it - 3) in flight together, softmax(it) under P.V(it - 3).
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
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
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
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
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
    if constexpr (OV == 5 || OV == 6) { if (w > 0) __nanosleep((OV == 6 ? 150 : 300) * w); }
    issue_qk(w, false);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      // V tile (64 keys x 64 dims) -> V^T (64 dim rows x 64 keys, K-major), keys in the S accumulator order: loads
      // first, permutes and stores after the softmax (the load latency hides behind it)
      uint32_t tv[2][4];
      if constexpr (OV != 7 && OV != 8) {
        const uint32_t sV = ring_u + (it % GS3) * G3SLOT + H_KT;
        #pragma unroll
        for (int ui = 0; ui < 2; ui++)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 1024 * ui));
      }
      fence_u16(sh);
      const int pos0 = p0 + ptile(it) * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {   // masked keys -> f16 -inf
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int r = 0; r < 2; r++) {
            const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
            const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && (window == 0 || kp > s + j - window);
            const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && (window == 0 || kp + 1 > s + j - window);
            const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
            sh[2 * i + r] = (sh[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
          }
      }
      float alpha[2];
      softmax_h(sh, R, cs8, a8, pr, alpha);
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
      }
      if constexpr (OV != 7 && OV != 8) {
      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
        const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
      }
      if (F1 && it + 3 < ntiles) mbar_wait_cta(full0 + 8 * ((it + 3) % GS3), ((it + 3) / GS3) & 1);   // F1: tile it + 3 first,
      if constexpr (OV != 7) {
      fence_async_smem();          // this warpgroup's V^T stores (F1: and tile it + 3's gathered K) -> async proxy (P.V, Q.K^T)
      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
      }
      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GS3));
      fence_u4(pr[0]); fence_u4(pr[1]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      issue_qk(it + 3, F1);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
    }
    }
    float m[2] = {R[0] * 0.125f, R[1] * 0.125f};   // the rows' references in log2 units (finite; empty rows have l = 0)
    if constexpr (PM3) {   // ---- 4c'. all three partials -> the ring; warpgroup w merges and pushes units u = 2 hf + kc, u % 3 == w
      named_bar(7, 384);   // every tile consumed: the ring is free
      float* stg3 = reinterpret_cast<float*>(ring);   // [3][38][128]
      {
        float* my = stg3 + w * 38 * 128;
        #pragma unroll
        for (int i = 0; i < 36; i++) my[i * 128 + wtid] = o[i];
        my[36 * 128 + wtid] = m[0];
        my[37 * 128 + wtid] = m[1];
      }
      named_bar(7, 384);
      cluster_wait();
      const uint32_t rx_base = smem_u32(RX);
      const bool odd = t & 1;
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        if (u % 3 != w) continue;
        const int hf = u >> 1, kc = u & 1;
        float mk[3], wk[3];
        #pragma unroll
        for (int src = 0; src < 3; src++) mk[src] = stg3[(src * 38 + 36 + hf) * 128 + wtid];
        const float mm = fmaxf(fmaxf(mk[0], mk[1]), mk[2]);
        float lt = 0.f;
        #pragma unroll
        for (int src = 0; src < 3; src++) {
          wk[src] = (mk[src] == -INFINITY) ? 0.f : ex2(mk[src] - mm);
          lt = fmaf(stg3[(src * 38 + 32 + 2 * hf) * 128 + wtid], wk[src], lt);
        }
        const float inv = lt > 0.f ? rcp_approx(lt) : 0.f;
        float v[4][2];   // c = 4 i + 2 hf + e, i = 4 kc .. 4 kc + 3
        #pragma unroll
        for (int ii = 0; ii < 4; ii++)
          #pragma unroll
          for (int e = 0; e < 2; e++) {
            const int c = 4 * (4 * kc + ii) + 2 * hf + e;
            float acc = 0.f;
            #pragma unroll
            for (int src = 0; src < 3; src++) acc = fmaf(stg3[(src * 38 + c) * 128 + wtid], wk[src], acc);
            v[ii][e] = acc * inv;
          }
        // x[mm'] for mm' = 2 kc, 2 kc + 1: dims 8 mm' + 2 hf (+1) are i = 2 mm' (e), 8 mm' + 4 + 2 hf (+1) are i = 2 mm' + 1
        uint32_t x[2][2];
        #pragma unroll
        for (int q2 = 0; q2 < 2; q2++) {
          x[q2][0] = h2u(v[2 * q2][0], v[2 * q2 + 1][0]);
          x[q2][1] = h2u(v[2 * q2][1], v[2 * q2 + 1][1]);
        }
        const int row = (2 * cwp + hf) * 8 + g;
        const int d = row % C, ri = row / C;
        const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR_H1) * 4, d);
        const uint32_t bar = map_rank(rxbar, d);
        const uint32_t g0 = odd ? x[0][0] : x[1][0], g1 = odd ? x[0][1] : x[1][1];
        const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
        const uint32_t k0 = odd ? x[1][0] : x[0][0], k1 = odd ? x[1][1] : x[0][1];
        const uint4 vv = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
        st_async_v4u(dst + (16 * (2 * kc + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, vv, bar);
        if (kc == 0 && t == 0) st_async_v2(dst + 32 * 4, mm, lt, bar);
      }
    } else {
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
  }
  if (!(tid < (PM3 ? 384 : 128))) cluster_wait();   // the pushing consumers waited before their pushes

  if constexpr (E2G) {   // ---- 5'. ticket merge across the head's clusters (C <= 4: one pass, 8 lanes per row)
    int* ctrA = p.counter + (b * Hkvp + hkv) * C + rank;
    int* ctrB = ctrA + p.B * Hkvp * C;
    int ticket = 0;
    if (tid == 0) ticket = atomicAdd(ctrA, 1);
    mbar_wait(rxbar, 0);
    const int d8 = tid & 7, ri = tid >> 3;
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const float* rows = RX + (act ? ri : 0) * PSTR_H1;
    const size_t rstr = (size_t)nmine_max * PSTR_H1;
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
    const float M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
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
    const float sc = (M == -INFINITY) ? 0.f : ex2(M);
    if (tid == 0) s_flag[0] = ticket == Kp - 1;
    __syncthreads();
    float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
    if (s_flag[0] == 0) {
      if (act) {
        red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
        red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
        if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
      }
      __syncthreads();
      if (tid == 0) red_release_gpu(ctrB, 1);
      return;
    }
    if (tid == 0) {
      while (ld_acquire_gpu(ctrB) < Kp - 1) { }
      *ctrA = 0; *ctrB = 0;
    }
    __syncthreads();
    float o[8], lt = 0.f;
    if (act) {
      const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
      lt = __ldcg(ga + 64) + lsum * sc;
      o[0] = a0.x + acc[0] * sc; o[1] = a0.y + acc[1] * sc; o[2] = a0.z + acc[2] * sc; o[3] = a0.w + acc[3] * sc;
      o[4] = a1.x + acc[4] * sc; o[5] = a1.y + acc[5] * sc; o[6] = a1.z + acc[6] * sc; o[7] = a1.w + acc[7] * sc;
      reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d8 == 0) ga[64] = 0.f;
    } else {
      #pragma unroll
      for (int e = 0; e < 8; e++) o[e] = 0.f;
    }
    const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
    finalize_row8s(p, lt, o, vs, gv, tok0 + (row >> 3), hkv * 8 + (row & 7), d8, act);
    return;
  }
  mbar_wait(rxbar, 0);
  if (C > 4) {
  // ---- 5. merge this CTA's rows: one warp per row, 4 groups of 8 lanes (8 dims each); group gsub merges
  // contributions gsub, gsub + 4, ... (at most 4 for C <= 16) under its own max; groups combine through
  // shuffles. K > 1: the cluster result goes to global memory and the request's last cluster merges.
  const int d8 = lane & 7, gsub = lane >> 3;
  #pragma unroll 1
  for (int ri = tid >> 5; ri < nmine; ri += 512 / 32) {
    const int row = rank + C * ri;
    const float* rows = RX + ri * PSTR_H1;
    const size_t rstr = (size_t)nmine_max * PSTR_H1;
    float2 ml[4];
    uint4 hv[4];
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      const int k = gsub + 4 * u;
      if (k < C) {
        ml[u] = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
        hv[u] = reinterpret_cast<const uint4*>(rows + k * rstr)[d8];
      } else {
        ml[u] = make_float2(0.f, 0.f);
        hv[u] = make_uint4(0, 0, 0, 0);
      }
    }
    // fixed reference OFFSET (bounded logits, finite m): absent contributions weigh 0 (l = 0)
    float lsum = 0.f, acc[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) acc[e] = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      const float w = ml[u].y * ex2(ml[u].x - OFFSET);
      lsum += w;
      const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
        acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
        acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
      }
    }
    #pragma unroll
    for (int sh = 8; sh <= 16; sh <<= 1) {
      lsum += __shfl_xor_sync(0xffffffffu, lsum, sh);
      #pragma unroll
      for (int e = 0; e < 8; e++) acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], sh);
    }
    const float M = OFFSET;
    const int j = row >> 3, qh = hkv * 8 + (row & 7);
    if (Kp == 1) {
      // rms norm over the row's 64 dims (8 lanes x 8) x sigmoid(gate) -> bf16
      const float inv = vs * rcp_approx(lsum);
      float ss = 0.f;
      #pragma unroll
      for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      if (gsub == 0) {
        const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
        const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t ov[4];
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[e]));
          const float s0 = gf.x, s1 = gf.y;
          __nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * s0, acc[2 * e + 1] * rr * s1);
          ov[e] = *reinterpret_cast<uint32_t*>(&ob);
        }
        *reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
      }
    } else if (gsub == 0) {
      float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
      const float sc = (M == -INFINITY) ? 0.f : ex2(M);
      red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
      red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
      if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
    }
  }
  } else {
  // ---- 5. merge this CTA's rows: G groups of 8 lanes per row (G = 1, 2, 4 for C <= 4, 8, 16), 8 dims per
  // lane; group gsub merges contributions gsub, gsub + G, ... (at most 4) under its own max, then the groups
  // combine through shuffles. K > 1: the cluster result goes to global memory, the last cluster merges.
  {
    constexpr int G = 1, LPR = 8, RPR = 512 / LPR;
    const int lr = tid & 7, d8 = lr, gsub = 0;
    #pragma unroll 1
    for (int ri0 = 0; ri0 < nmine; ri0 += RPR) {
      const int ri = ri0 + (tid >> 3);
      const bool act = ri < nmine;
      const int row = rank + C * (act ? ri : 0);
      const float* rows = RX + (act ? ri : 0) * PSTR_H1;
      const size_t rstr = (size_t)nmine_max * PSTR_H1;
      float2 ml[4];
      uint4 hv[4];
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        const int k = gsub + G * u;
        if (k < C) {
          ml[u] = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
          hv[u] = reinterpret_cast<const uint4*>(rows + k * rstr)[d8];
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
      const int j = row >> 3, qh = hkv * 8 + (row & 7);
      if (Kp == 1) {
        // rms norm over the row's 64 dims (8 lanes x 8) x sigmoid(gate) -> bf16
        const float inv = vs * rcp_approx(lsum);
        float ss = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (act && gsub == 0) {
          const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
          const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
          uint32_t ov[4];
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[e]));
            const float s0 = gf.x, s1 = gf.y;
            __nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * s0, acc[2 * e + 1] * rr * s1);
            ov[e] = *reinterpret_cast<uint32_t*>(&ob);
          }
          *reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
        }
      } else if (act && gsub == 0) {   // add (sum w O, sum w l) 2^M to the request's accumulators
        float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
        const float sc = (M == -INFINITY) ? 0.f : ex2(M);
        red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
        red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
        if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
      }
    }
  }
  }
  if (Kp == 1) return;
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

