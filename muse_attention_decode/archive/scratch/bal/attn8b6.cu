// Balanced split-KV (q_len 8 full attention, one head group, no clusters): the batch's key tiles (ceil((s_b + 8) / 64)
// per request, concatenated) are split evenly over the grid's CTAs, so a CTA's range may end one request and start the
// next. At that boundary each consumer warpgroup adds its partial of the first request (fixed-reference weights 2^m,
// as the cross-cluster sums) to the request's accumulators and restarts with the second request's query; the last
// arriving CTA of a request finalizes it. Ranges that would cover > 2 requests (requests shorter than the share): a
// static split (NB / B CTAs per request) instead. Shared memory: the merge buffer (RX) reuses the tile ring.
template <int CREG>   // consumer registers after setmaxnreg (gatherers drop to 40)
__global__ void __maxnreg__(96) attn8b_kernel(Params p, int chunk) {
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;                                                  // [QS][QSLOT]
  uint8_t* vtp = ring + QS * QSLOT;                                      // [4][72][64] e4m3 V^T + ones rows, per consumer
  int* idxr = reinterpret_cast<int*>(vtp + 4 * VT_BYTES);                // [2*QS][TILE]: entry 4*base + k = token base + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * QS * TILE);        // [2][64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + QPL * 2 * 64 * 64);               // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][256]
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // full[QS], empty[QS], rx, idxb[2*QS]
  int* s_flag = reinterpret_cast<int*>(bars + 2 * QS + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * QS + 2);          // [8] cache rows of the new tokens
  float* sinv = reinterpret_cast<float*>(scl + 8);                       // [32] RoPE inverse frequencies
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128]
  constexpr int C = 1;
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = gs + nmine_max * 128;                                  // [NKV][128] bf16
  uint8_t* qstg = vtp;                                                   // [NQ][128] bf16 (prologue only)
  uint8_t* Q8B = kvstg + NKV * 128;                                       // [2][64][64] e4m3: the second request's query
  uint8_t* newkvB = Q8B + QPL * 2 * 64 * 64;                             // [8][256] its new rows
  int* sbal = reinterpret_cast<int*>(newkvB + L * 256);                  // [0] warpgroup flush count, [1] finalize request A, [4..] segments
  volatile int* vseg = sbal + 4;   // b, s, p0, p1, ntA, bB, sB, p1B, nfastA, fastBend, it_maskA, it_maskB, expA, expB
  float* RX = reinterpret_cast<float*>(ring);                            // [2][128][PSTR_H] (the ring is free by then)
  uint8_t* qstgB = ring + 7 * QSLOT;                                     // second request's staging (free prologue slots)
  uint8_t* kvstgB = ring + 8 * QSLOT;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool is_gather = warp_id >= 16;
  const int rank = 0, grp = 0;
  const int q = blockIdx.y, NB = gridDim.y;
  const int row_bytes = p.Hkv * 64;
  const int nmine = ROWS;
  // ---- 0. this CTA's segments: A = (b, keys [p0, p1), ntA tiles), optional B = (bB, keys [0, p1B), ntB tiles)
  int b, s, p0, p1, ntA, bB = -1, sB = 0, p1B = 0, ntB = 0, expA, expB = 1;
  bool firstA;   // this CTA starts request b (warms its accumulators)
  {
    const int Bn = p.B;
    const int sl_ = lane < Bn ? __ldg(p.seq_lens + lane) : 0;
    const int Tl = lane < Bn ? (sl_ + L + TILE - 1) / TILE : 0;
    int pre = Tl, mn = lane < Bn ? Tl : 0x7fffffff;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, pre, d);
      if (lane >= d) pre += o;
      mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, d));
    }
    // virtual tile space: request l spans [pv_l - T_l, pv_l), pv_l = (inclusive real prefix) + l X: a gap of X virtual
    // tiles at every request boundary, so the CTA that switches requests gets ~X fewer real tiles (its switch costs)
    const int X = p.bshift;
    const int pv = pre + lane * X;
    const int Tv = __shfl_sync(0xffffffffu, pv, 31) - (31 - (Bn - 1)) * X;
    const int W = (Tv + NB - 1) / NB;
    if (W <= mn) {
      const int lo = q * W, hi = min(lo + W, Tv);
      if (lo >= hi) return;
      b = __ffs(__ballot_sync(0xffffffffu, lane < Bn && pv > lo)) - 1;
      const int pvb = __shfl_sync(0xffffffffu, pv, b), Tb = __shfl_sync(0xffffffffu, Tl, b), Vb = pvb - Tb;
      if (hi <= Vb) return;   // the range lies in a gap
      s = __shfl_sync(0xffffffffu, sl_, b);
      const int la = max(0, lo - Vb);
      ntA = min(Tb, hi - Vb) - la;
      p0 = la * TILE;
      p1 = min((la + ntA) * TILE, s + L);
      expA = (pvb - 1) / W - Vb / W + 1;
      firstA = la == 0;
      const int bn = min(b + 1, 31);
      const int sBn = __shfl_sync(0xffffffffu, sl_, bn), pvB = __shfl_sync(0xffffffffu, pv, bn), TB = __shfl_sync(0xffffffffu, Tl, bn);
      const int VB = pvB - TB;
      if (b + 1 < Bn && hi > VB) {
        bB = b + 1;
        sB = sBn;
        ntB = min(TB, hi - VB);
        p1B = min(ntB * TILE, sB + L);
        expB = (pvB - 1) / W - VB / W + 1;
      }
    } else {   // static split: NB / B CTAs per request
      const int Ks = NB / Bn;
      b = q / Ks;
      if (b >= Bn) return;
      const int kq = q % Ks;
      s = __shfl_sync(0xffffffffu, sl_, b);
      const int chunk_s = ((p.max_pages << p.page_shift) + Ks - 1) / Ks;
      p0 = kq * chunk_s;
      p1 = min(p0 + chunk_s, s + L);
      ntA = p1 > p0 ? (p1 - p0 + TILE - 1) / TILE : 0;
      expA = Ks;
      firstA = kq == 0;
    }
  }
  // every warp computed the same values: broadcast from lane 0 so that ptxas knows they are warp-uniform
  b = __shfl_sync(0xffffffffu, b, 0); s = __shfl_sync(0xffffffffu, s, 0); p0 = __shfl_sync(0xffffffffu, p0, 0);
  p1 = __shfl_sync(0xffffffffu, p1, 0); ntA = __shfl_sync(0xffffffffu, ntA, 0); bB = __shfl_sync(0xffffffffu, bB, 0);
  sB = __shfl_sync(0xffffffffu, sB, 0); p1B = __shfl_sync(0xffffffffu, p1B, 0); ntB = __shfl_sync(0xffffffffu, ntB, 0);
  const int ntiles = ntA + ntB;
  const int bF = bB >= 0 ? bB : b, expF = bB >= 0 ? expB : expA;   // the request of the final segment
  const size_t tok0 = (size_t)b * L, tok0B = (size_t)(bB >= 0 ? bB : 0) * L, tok0F = (size_t)bF * L;
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + QS), rxbar = smem_u32(bars + 2 * QS);
  __shared__ __align__(8) uint64_t idx_bar[2 * QS];   // page-table entries of tile tl landed (slot tl % (2*QS))
  const uint32_t idxb0 = smem_u32(idx_bar);

  // ---- 1. barriers (the gatherer warpgroup's first thread, before any load: CTA-local barriers need no cluster
  // fence, only the transaction barrier the cluster pushes to), independent loads
  if (tid == 512) {
    for (int i = 0; i < QS; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full0 + 8 * i), "r"(128) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty0 + 8 * i), "r"(2) : "memory");
    }
    for (int i = 0; i < 2 * QS; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(idxb0 + 8 * i), "r"(128) : "memory");
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
    sbal[0] = 0; sbal[1] = 0;
    vseg[0] = b; vseg[1] = s; vseg[2] = p0; vseg[3] = p1; vseg[4] = ntA; vseg[5] = bB; vseg[6] = sB; vseg[7] = p1B;
    const int maxpos_ = p.max_pages << p.page_shift;
    const int nfa = (p.page_shift == 0) ? max(0, min(min(s, maxpos_), p1) - p0) / TILE : 0;
    const int nfb = (p.page_shift == 0 && bB >= 0) ? max(0, min(min(sB, maxpos_), p1B)) / TILE : 0;
    vseg[8] = nfa; vseg[9] = ntA + nfb;
    const int la = min(p1, s + 1) - p0;
    vseg[10] = la < 0 ? 0 : la / TILE; vseg[11] = ntA + min(p1B, sB + 1) / TILE;
    vseg[12] = expA; vseg[13] = expB;
  }
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  cluster_arrive();
  if (tid < 512)   // the consumers load the query/key/value rows (the gatherer's copy groups hold only its own loads)
  for (int k = tid; k < (NQ + NKV) * 8; k += 512) {
    const int r = k >> 3, c = k & 7;
    if (r < NQ) {
      const int j = r >> 4, qq = r & 15;
      cp_async16(smem_u32(qstg + r * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8, 16);
    } else {
      const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
      const int off = p.Hq * 64 + kind * p.Hkv * 64 + (grp * HG + hh) * 64;
      cp_async16(smem_u32(kvstg + rr * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + off + c * 8, 16);
    }
  }
  if (bB >= 0 && tid < 512)
  for (int k = tid; k < (NQ + NKV) * 8; k += 512) {
    const int r = k >> 3, c = k & 7;
    if (r < NQ) {
      const int j = r >> 4, qq = r & 15;
      cp_async16(smem_u32(qstgB + r * 128 + c * 16), p.qkv + (tok0B + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8, 16);
    } else {
      const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
      const int off = p.Hq * 64 + kind * p.Hkv * 64 + (grp * HG + hh) * 64;
      cp_async16(smem_u32(kvstgB + rr * 128 + c * 16), p.qkv + (tok0B + j) * p.qkv_stride + off + c * 8, 16);
    }
  }
  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
  if (tid < 512)
  for (int k = tid; k < nmine * 8; k += 512) {
    const int ri = k >> 3, c = k & 7, row = ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    cp_async16(smem_u32(gs + ri * 128 + c * 16), p.qkv + (tok0F + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8, 16);
  }
  cp_commit();
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  const int* ptabB = p.page_table + (size_t)(bB >= 0 ? bB : 0) * p.max_pages;
  if (tid == 32 && firstA) {   // the request's accumulators and counter into L2
    l2_warm(p.gpart + (size_t)b * ROWS * PSTR, ROWS * PSTR * 4);
    l2_warm(p.counter + b, 4u);
  }
  const int page_mask = (1 << p.page_shift) - 1;
  const int maxpos = p.max_pages << p.page_shift;
  // tile tl of this CTA: segment A (tl < ntA) or B; its first key position, length, key bound, page-table row, new rows
  auto tbase = [&](int tl) { const int na = vseg[4]; return tl < na ? vseg[2] + tl * TILE : (tl - na) * TILE; };
  auto tlen = [&](int tl) { return tl < vseg[4] ? vseg[1] : vseg[6]; };
  auto tend = [&](int tl) { return tl < vseg[4] ? vseg[3] : vseg[7]; };
  auto tptab = [&](int tl) { return p.page_table + (size_t)(tl < vseg[4] ? vseg[0] : vseg[5]) * p.max_pages; };
  auto tnew = [&](int tl) { return tl < vseg[4] ? newkv : newkvB; };
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);
  const uint8_t* vbase = p.v_cache + grp * (HG * 64);
  const uint32_t ring_u = smem_u32(ring);
  // gatherer helpers (warps 16-19, gtid 0..127): thread (gw, l) owns 16-byte chunk fc = l & 7 of the K and V rows
  // of tokens base + 16k, k = 0..3 (base = 4gw + (l >> 3)); lane 8 * (l >> 3) + k loads the page-table entry of
  // token base + 16k (4 consecutive ints per base: one broadcast 16-byte load fetches all four).
  const int gtid = tid - 512, gw = (gtid >> 5) & 3;
  const int fc = lane & 7, gbase = 4 * gw + (lane >> 3);
  auto so = [&](int k) {   // offset of this thread's chunk of token gbase + 16k in a K (V) half-slot: 128-byte rows (both
    // heads), 128B swizzle, so the 8 chunks of a cache row land in one contiguous smem row (one L2 request per row)
    const int tk = gbase + 16 * k;
    return (uint32_t)(tk * 128 + ((fc ^ (tk & 7)) << 4));
  };
  const uint8_t* kb_t = kbase + fc * 16;
  const uint8_t* vb_t = vbase + fc * 16;
  const uint64_t polf = pol_evict_first();
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && (lane & 7) < 4) {
      const int k = lane & 7, tk = gbase + 16 * k;
      const int pos = tbase(tl) + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * QS)) * TILE + 4 * gbase + k), tptab(tl) + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto fast_tile = [&](int tl) {
    const int base = tbase(tl);
    return p.page_shift == 0 && base + TILE <= min(tlen(tl), maxpos) && base + TILE <= tend(tl);
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = ring_u + (tl % QS) * QSLOT, vst = kst + 2 * KT_BYTES;
      const int base = tbase(tl), s = tlen(tl), p1 = tend(tl);
      const uint8_t* newkv = tnew(tl);
      const int4 ra = *reinterpret_cast<const int4*>(idxr + (tl % (2 * QS)) * TILE + 4 * gbase);
      const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
      if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && base + TILE <= p1) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so(k), kb_t + off);
          cp_async16f(vst + so(k), vb_t + off);
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = gbase + 16 * k, pos = base + tk;
          const uint32_t kd = kst + so(k), vd = vst + so(k);
          if (pos < p1 && pos < s && pos < maxpos) {
            const uint64_t off = (uint64_t)((r[k] << p.page_shift) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
            cp_async16f(kd, kb_t + off);
            cp_async16f(vd, vb_t + off);
          } else if (pos >= s && pos < s + L && pos < p1) {
            if (!with_new) continue;
            const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
          } else {   // past this CTA's keys: zeros
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
          }
        }
      }
    }
  };

  // ---- 2. page-table entries; RoPE table and the query/key/value rows
  // page-table entries run QIDX tiles ahead of the prologue's gathers and QIDX - QPD tiles ahead in the loop: an
  // asynchronous arrival counts every earlier copy of the thread, so the entries must trail the gathers by far
  constexpr int QIDX = 14;
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  const bool has_new = p1 > s, has_newB = bB >= 0 && p1B > sB;
  if (is_gather) {
    // shrink before the first copy: setmaxnreg waits for the warp's outstanding copies, and the consumers' grow
    // waits for this shrink (after the prologue's gathers it held the consumers back ~3 us)
    if (CREG == 112) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");   // 128 x 32 + 512 x 112 = the pool
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");   // 128 x 64 + 512 x 104 = the pool
    // group A: entries of the first QPD tiles; group B: the rest of the QIDX prologue tiles
    asm volatile("bar.sync 4, 128;\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup
    for (int tl = 0; tl < QPD; tl++) issue_idx(tl);
    cp_commit();
    for (int tl = QPD; tl < QIDX; tl++) issue_idx(tl);
    cp_commit();
    cp_wait<1>();
    __syncwarp();
    for (int tl = 0; tl < QPD; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QS)));   // one phase per tile, also the prologue's
    // a tile of only cached keys is released as soon as its own copies land (an asynchronous arrival waits for
    // every earlier copy of the thread, so arrive right after each tile's copies, not after all of them)
    for (int tl = 0; tl < QPD; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % QS));
    }
    cp_wait<QPD>();   // group B (issued before the gathers)
    __syncwarp();
    for (int tl = QPD; tl < QIDX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QS)));
  } else {
    cp_wait<0>();
    named_bar(5, 512);   // the consumers' prologue rows landed
  if (p.rope) {
    for (int k = tid; k < L * 32; k += 512) {
      const int j = k >> 5, i = k & 31;
      float sn, cn;
      sincosf((float)(s + j) * sinv[i], &sn, &cn);
      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
    named_bar(6, 512);
  }
  #pragma unroll 1
  for (int sg = 0; sg < (bB >= 0 ? 2 : 1); sg++) {
  const bool hn = sg ? has_newB : has_new;
  const uint8_t* qstg_ = sg ? qstgB : qstg;
  const uint8_t* kvstg_ = sg ? kvstgB : kvstg;
  uint8_t* Q8_ = sg ? Q8B : Q8;
  uint8_t* newkv_ = sg ? newkvB : newkv;
  const bool wcache = sg == 0 && p1 == s + L;
  #pragma unroll 1
  for (int r0 = 0; r0 < NQ + (hn ? NKV : 0); r0 += 512 / 8) {
    const int r = r0 + (tid >> 3), u = tid & 7;
    const bool isq = r < NQ, act = r < NQ + (hn ? NKV : 0);
    int j = 0, kind = 0, hh = 0, i = 0;
    if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
    else { const int rr = r - NQ; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
    const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qstg_ + r * 128 : kvstg_ + (r - NQ) * 128) + u * 16)
                         : make_uint4(0, 0, 0, 0);
    float x[8];
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
    #pragma unroll
    for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; e++) ss = fmaf(x[e], x[e], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (!act) continue;
    if (kind != 2) {
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int e = 0; e < 8; e++) x[e] *= rn;
      if (p.rope) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float cn = sct[(j * 32 + 4 * u + e) * 2], sn = sct[(j * 32 + 4 * u + e) * 2 + 1];
          const float a = x[2 * e], bb = x[2 * e + 1];
          x[2 * e] = a * cn - bb * sn;
          x[2 * e + 1] = a * sn + bb * cn;
        }
      }
    }
    const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
    uint2 w2;
    w2.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
    w2.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
    if (isq) {
      *reinterpret_cast<uint2*>(Q8_ + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w2;
      if (PQ) *reinterpret_cast<uint2*>(Q8_ + 2 * 64 * 64 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8)
                  = make_uint2(resid4_e4m3(x[0], x[1], x[2], x[3], w2.x), resid4_e4m3(x[4], x[5], x[6], x[7], w2.y));
    } else {
      *reinterpret_cast<uint2*>(newkv_ + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w2;
      if (wcache) {
        const long long crow = scl[j];
        *reinterpret_cast<uint2*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64 + u * 8) = w2;
      }
    }
  }
  }
  }
  named_bar(1, NTQ);    // the q staging (overlapping the V^T buffers) is consumed
  for (int k = tid; k < 4 * 32; k += NTQ)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();   // Q8 and the ones rows are read by wgmma
  __syncthreads();

  if (is_gather) {
    // ---- 3g. gatherers: tile it + QPD reuses the slot of tile it + QPD - QS (released by both heads' consumers)
    if (vseg[3] > vseg[1] || (vseg[5] >= 0 && vseg[7] > vseg[6])) {   // the new rows of the tiles gathered before the prologue produced them
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, QPD); tl++) {
        const int s_ = tlen(tl), p1_ = tend(tl);
        const uint8_t* nk_ = tnew(tl);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = gbase + 16 * k, pos = tbase(tl) + tk;
          if (pos >= s_ && pos < s_ + L && pos < p1_) {
            *reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + so(k)) = reinterpret_cast<const uint4*>(nk_ + (pos - s_) * 256)[fc];
            *reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + 2 * KT_BYTES + so(k)) = reinterpret_cast<const uint4*>(nk_ + (pos - s_) * 256)[8 + fc];
          }
        }
      }
    }
    // The prologue's tiles (0..QPD-1): their new rows are in place now; a tile whose slot got plain stores is
    // released synchronously (copies landed + release arrive), the others by asynchronous arrivals.
    {   // the others (new rows, zero padding, pages > 1) once every prologue copy landed and the new rows are in place
      bool need_sync = false;
      for (int tl = 0; tl < min(ntiles, QPD); tl++) need_sync |= !fast_tile(tl);
      if (need_sync) {
        cp_wait<0>();
        for (int tl = 0; tl < min(ntiles, QPD); tl++)
          if (!fast_tile(tl)) mbar_arrive(full0 + 8 * (tl % QS));
      }
    }
    {
      // lean loop (~145 -> fewer instructions per tile: the gatherer warp shares each scheduler with four consumer
      // warps): slots and phases advance incrementally (QS = 9: no divisions); the fast tiles (whole, cached, page 1)
      // are the leading nfast ones (full attention: ptile(tl) = tl); per-thread offsets hoisted

      uint32_t so4[4];
      #pragma unroll
      for (int k = 0; k < 4; k++) so4[k] = so(k);
      const int ik = lane & 7, idx_tk = gbase + 16 * ik;
      const uint32_t idx_u = smem_u32(idxr) + (uint32_t)((4 * gbase + ik) * 4);
      int sl = QPD % QS, ph = (QPD / QS) & 1;                 // tile tl's ring slot and pass parity
      int si = QPD % (2 * QS), pi = (QPD / (2 * QS)) & 1;     // its page-table slot and parity
      int tn = QIDX, sn = QIDX % (2 * QS);                    // the tile whose entries this round requests, its slot
      int flim = __shfl_sync(0xffffffffu, vseg[8], 0);        // tiles below flim are fast (raised on entering segment B)
      const int ntA_ = __shfl_sync(0xffffffffu, vseg[4], 0);
      int posn = __shfl_sync(0xffffffffu, tbase(QIDX), 0);     // first key of tile tn, its page-table row
      const int* pt = p.page_table + (size_t)__shfl_sync(0xffffffffu, QIDX < ntA_ ? vseg[0] : vseg[5], 0) * p.max_pages;
      #pragma unroll 1
      for (int tl = QPD; tl < ntiles; tl++) {
        if (tl >= QS) mbar_wait_cta(empty0 + 8 * sl, ph ^ 1);   // its slot is free (released one pass ago)
        mbar_wait_cta(idxb0 + 8 * si, pi);                      // its page-table entries
        bool fastl = tl < flim;
        if (!fastl && tl >= ntA_) { flim = max(flim, vseg[9]); fastl = tl < flim; }
        if (fastl) {
          const uint32_t kst = ring_u + sl * QSLOT, vst = kst + 2 * KT_BYTES;
          const int4 ra = *reinterpret_cast<const int4*>(idxr + si * TILE + 4 * gbase);
          const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
          #pragma unroll
          for (int k = 0; k < 4; k++) {
            const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
            cp_async16f(kst + so4[k], kb_t + off);
            cp_async16f(vst + so4[k], vb_t + off);
          }
          cp_commit();
          cp_async_arrive(full0 + 8 * sl);
        } else {
          const bool fast = fast_tile(tl);
          issue_gather(tl, true);
          cp_commit();
          if (fast) cp_async_arrive(full0 + 8 * sl);
          else { cp_wait<0>(); mbar_arrive(full0 + 8 * sl); }   // plain stores in the slot: release synchronously
        }
        if (tn < ntiles) {
          if (ik < 4) {
            const int pos = posn + idx_tk;
            const bool ok = pos < maxpos;
            cp_async4(idx_u + sn * (TILE * 4), pt + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
          }
          cp_commit();
          cp_async_arrive(idxb0 + 8 * sn);
        }
        if (++sl == QS) { sl = 0; ph ^= 1; }
        if (++si == 2 * QS) { si = 0; pi ^= 1; }
        ++tn;
        posn += TILE;
        if (tn == ntA_) { posn = 0; pt = p.page_table + (size_t)__shfl_sync(0xffffffffu, vseg[5], 0) * p.max_pages; }
        if (++sn == 2 * QS) sn = 0;
      }
    }
    cp_wait<0>();
    named_bar(14, NTQ);   // re-grow only after every consumer grew its registers (else a deadlock)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n" ::: "memory");
  } else {
    if (CREG == 112) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
    else asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
    named_arrive(14, NTQ);
    // ---- 3c. consumers: warpgroup w = (head h, parity par) takes head h of tiles par, par + 2, ... Rows 16*cwp + g
    // (+8): token 2*cwp (+1), query head g of the KV head's group. Per tile: transpose this head's V into the
    // private V^T buffer, softmax of S (P' = 2^(S*cs - m + OFFSET) in e4m3; lazy rescale), then P.V of this tile
    // and Q.K^T of the next own tile as one wgmma group (a Q.K^T past the last tile is a dummy). O^T rows 64..71
    // (V^T ones rows) give the row sums in o[32..35].
    const int w = __shfl_sync(0xffffffffu, warp_id >> 2, 0);
    const int h = w >> 1, par = w & 1, cwp = warp_id & 3;
    const uint64_t dq = desc_sw64(smem_u32(Q8 + h * KT_BYTES));
    const uint32_t vtw = smem_u32(vtp) + w * VT_BYTES;
    const uint64_t dvt = desc_sw64(vtw);
    // transpose offsets of unit u = 2 cwp (u + 1: ldo + 1024 (16 keys on, same swizzle), sto ^ 16 (next key chunk));
    // opaque so that ptxas keeps them instead of recomputing them from the thread index every iteration
    uint32_t ldo0, sto0;
    {
      const int u = 2 * cwp, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      ldo0 = sr * 128 + (((4 * h + sc) ^ (sr & 7)) << 4);   // head h's chunk sc of V row sr (128-byte rows, 128B swizzle)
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
    const uint64_t dk0 = desc_sw128(ring_u + 64 * h);   // head h = bytes 64h..64h+63 of the 128-byte rows; + slot * QSLOT / 16
    // this warp's Q fragments (head h, rows 16cwp + g, +8): k step ks covers dims 32ks..32ks+31, 16-byte chunks 2ks, 2ks+1
    uint32_t qf[2][4];
    auto load_qf = [&](const uint8_t* q8) {
      const uint8_t* qh = q8 + h * KT_BYTES;
      const int r0 = 16 * cwp + g, r1 = r0 + 8;
      #pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        const int c0 = 2 * ks, c1 = 2 * ks + 1;
        qf[ks][0] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c0 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][1] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c0 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][2] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c1 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][3] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c1 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
      }
    };
    // first own tile of segment B (same parity); none if past the CTA's tiles
    int fB;
    {
      const int na = vseg[4];
      fB = __shfl_sync(0xffffffffu, vseg[5] >= 0 ? na + (((na ^ par) & 1) ? 1 : 0) : 0x7fffffff, 0);
    }
    load_qf(par >= fB ? Q8B : Q8);
    // segment A's partial of this warpgroup -> request b's accumulators (absolute weights 2^m), then a fresh start;
    // the CTA's fourth flush arrives on the request's counter
    auto flushA = [&]() {
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float lt = o[32 + 2 * hf];
        if (lt > 0.f) {
          const float sc = ex2(R[hf] * 0.125f);
          const int row = (2 * cwp + hf) * 16 + h * 8 + g;
          float* ga = p.gpart + ((size_t)vseg[0] * ROWS + row) * PSTR;
          #pragma unroll
          for (int mm = 0; mm < 4; mm++)
            red_add_v4(ga + 16 * mm + 4 * t, o[8 * mm + 2 * hf] * sc, o[8 * mm + 4 + 2 * hf] * sc, o[8 * mm + 1 + 2 * hf] * sc, o[8 * mm + 5 + 2 * hf] * sc);
          if (t == 0) red_add_f32(ga + 64, lt * sc);
        }
      }
      #pragma unroll
      for (int i = 0; i < 36; i++) o[i] = 0.f;
      R[0] = R[1] = -320.f;
      named_bar(8 + w, 128);
      if ((tid & 127) == 0) {
        __threadfence();
        if (atomicAdd(&sbal[0], 1) == 3) {
          __threadfence();
          if (arrive_last(p.counter + vseg[0], vseg[12])) sbal[1] = 1;
        }
      }
    };
    // Q.K^T of a tile whose slot (sl) is acquired and fenced (the caller waited on its barrier, then fenced)
    auto issue_qk = [&](int sl) {
      const uint64_t dk = dk0 + (uint64_t)(sl * (QSLOT >> 4));
      fence_u16(sh);
      fence_u4(qf[0]); fence_u4(qf[1]);
      wg_fence();
      if (QRS && !PQ) {
        wgmma_rs_n64h(sh, qf[0], dk, 0);
        wgmma_rs_n64h(sh, qf[1], dk + 2, 1);
      } else {
        wgmma_ss_n64h(sh, dq, dk, 0);
        wgmma_ss_n64h(sh, dq + 2, dk + 2, 1);
        if (PQ) {   // low query plane (+ 2 * 64 * 64 bytes = 512 descriptor units)
          wgmma_ss_n64h(sh, dq + 512, dk, 1);
          wgmma_ss_n64h(sh, dq + 514, dk + 2, 1);
        }
      }
    };
    if (par < ntiles) mbar_wait_cta(full0 + 8 * par, 0);
    fence_async_smem();   // copies acquired through the barrier -> visible to the async proxy (wgmma reads K)
    issue_qk(par);
    wg_commit();
    wg_wait0();
    // masked tiles lie in [mlo, mhi): segment A's tail [it_maskA, ntA) (segment B is masked only when it reaches its
    // request's last keys: then [it_maskA, ntiles) with the exact per-segment test from shared memory)
    const int mlo = __shfl_sync(0xffffffffu, vseg[10], 0), mhi = __shfl_sync(0xffffffffu, vseg[11] < ntiles ? ntiles : vseg[4], 0);
    int sl = par;   // ring slot of tile it (it % QS), kept incrementally
    #pragma unroll 1
    for (int it = par; it < ntiles; it += 2) {
      if (it == fB) flushA();
      const int sl2 = sl + 2 >= QS ? sl + 2 - QS : sl + 2;   // slot of tile it + 2
      // V tile (64 keys x 64 dims) of head h -> V^T (64 dim rows x 64 keys, K-major), keys in the S accumulator order:
      // both loads issued first, their permutes and stores after the softmax (the load latency hides behind it)
      uint32_t tv[2][4];
      {
        const uint32_t sV = ring_u + sl * QSLOT + 2 * KT_BYTES;   // V half-slot: 128-byte rows of both heads
        #pragma unroll
        for (int ui = 0; ui < 2; ui++)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 2048 * ui));
      }
      fence_u16(sh);
      if (it >= mlo && it < mhi && (it < vseg[4] ? it >= vseg[10] : it >= vseg[11])) {   // masked keys -> f16 -inf
        const bool inB = it >= vseg[4];
        const int pos0 = tbase(it);
        const int pp0 = inB ? 0 : vseg[2], pp1 = inB ? vseg[7] : vseg[3], ss = inB ? vseg[6] : vseg[1];
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int r = 0; r < 2; r++) {
            const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
            const bool ok0 = kp >= pp0 && kp < pp1 && kp <= ss + j;
            const bool ok1 = kp + 1 >= pp0 && kp + 1 < pp1 && kp + 1 <= ss + j;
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
      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
        const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
      if (it + 2 < ntiles) mbar_wait_cta(full0 + 8 * sl2, ((it + 2) / QS) & 1);   // tile it + 2 landed
      fence_async_smem();          // this warpgroup's V^T stores and tile it + 2's copies -> async proxy (wgmma reads)
      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's V reads done
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * sl);
      fence_u4(pr[0]); fence_u4(pr[1]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      if (it + 2 == fB) load_qf(Q8B);
      issue_qk(sl2);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
      sl = sl2;
    }
    if (fB != 0x7fffffff && fB >= ntiles) flushA();   // no own tile of segment B: its partial is zero
    // ---- 4c. push partial rows: row (token 2*cwp + hf, head 8*h + g); 2 partials per row per CTA (one per parity).
    // Thread t holds dims 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g+8: +2).
    named_bar(2, 512);   // every consumer is done with the ring (RX)
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const float lt = o[32 + 2 * hf];
      const float inv = lt > 0.f ? 1.f / lt : 0.f;
      const int row = (2 * cwp + hf) * 16 + h * 8 + g;
      const int d = row % C, ri = row / C;
      const int slot = (rank * 2 + par) * nmine_max + ri;
      const uint32_t dst = map_rank(rx_base + slot * 128, d);                                // dims (128 B rows)
      const uint32_t dml = map_rank(rx_base + (2 * C * nmine_max * 32 + slot * 2) * 4, d);   // (m, l)
      const uint32_t bar = map_rank(rxbar, d);
      // dims 16mm + 4t..+3 are 8 bytes at 32mm + 8t: thread pairs (2p, 2p + 1) trade halves so that each stores 16 bytes
      // (the even thread chunk mm = 2k, the odd one mm = 2k + 1, at 32mm + 16p)
      uint32_t x[4][2];
      #pragma unroll
      for (int mm = 0; mm < 4; mm++) {
        const __half2 a01 = __floats2half2_rn(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
        const __half2 a23 = __floats2half2_rn(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
        x[mm][0] = *reinterpret_cast<const uint32_t*>(&a01);
        x[mm][1] = *reinterpret_cast<const uint32_t*>(&a23);
      }
      const bool odd = t & 1;
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const uint32_t g0 = odd ? x[2 * kk][0] : x[2 * kk + 1][0], g1 = odd ? x[2 * kk][1] : x[2 * kk + 1][1];
        const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
        const uint32_t k0 = odd ? x[2 * kk + 1][0] : x[2 * kk][0], k1 = odd ? x[2 * kk + 1][1] : x[2 * kk][1];
        const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
        st_async_v4u(dst + (16 * (2 * kk + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
      }
      if (t == 0) st_async_v2(dml, R[hf] * 0.125f, lt, bar);
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\n" ::: "memory");
  }
  if (is_gather) cluster_wait();

  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters
  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTQ / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const Part4 a = merge_rows_h2(RX + (act ? ri : 0) * 32, RX + 2 * C * nmine_max * 32 + (act ? ri : 0) * 2, nmine_max, 2 * C, d4);
    if (act) {   // add (sum w O, sum w l) 2^M to the request's accumulators
      float* ga = p.gpart + ((size_t)(vseg[5] >= 0 ? vseg[5] : vseg[0]) * ROWS + row) * PSTR;
      const float sc = (a.m == -INFINITY) ? 0.f : ex2(a.m);
      red_add_v4(ga + 4 * d4, a.o.x * sc, a.o.y * sc, a.o.z * sc, a.o.w * sc);
      if (d4 == 0) red_add_f32(ga + 64, a.l * sc);
    }
  }
  __syncthreads();
  if (tid == 0) s_flag[0] = vseg[5] >= 0 ? arrive_last(p.counter + vseg[5], vseg[13]) : arrive_last(p.counter + vseg[0], vseg[12]);
  __syncthreads();
  #pragma unroll 1
  for (int fi = 0; fi < 2; fi++) {
  if (fi == 0 ? s_flag[0] == 0 : sbal[1] == 0) continue;
  const int bx = fi == 0 ? (vseg[5] >= 0 ? vseg[5] : vseg[0]) : vseg[0];
  const size_t tokx = (size_t)bx * L;
  // the request's last CTA: its rows' accumulated (sum w O, sum w l), 4 lanes per row (one pass over the 128 rows);
  // re-zeroed for the next call
  {
    const int row = tid >> 2, d16 = tid & 3;
    const bool act = row < nmine;
    float* ga = p.gpart + ((size_t)bx * ROWS + (act ? row : 0)) * PSTR + 16 * d16;
    float4 a[4];
    float lt = 0.f;
    uint4 g0 = make_uint4(0, 0, 0, 0), g1 = make_uint4(0, 0, 0, 0);
    if (act) {
      #pragma unroll
      for (int k = 0; k < 4; k++) a[k] = __ldcg(reinterpret_cast<const float4*>(ga) + k);
      lt = __ldcg(ga - 16 * d16 + 64);
      if (fi == 0) {
        g0 = *reinterpret_cast<const uint4*>(gs + row * 128 + d16 * 32);
        g1 = *reinterpret_cast<const uint4*>(gs + row * 128 + d16 * 32 + 16);
      } else {
        const uint4* gp = reinterpret_cast<const uint4*>(p.qkv + (tokx + (row >> 4)) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (row & 15) * 64 + 16 * d16);
        g0 = __ldg(gp); g1 = __ldg(gp + 1);
      }
      #pragma unroll
      for (int k = 0; k < 4; k++) reinterpret_cast<float4*>(ga)[k] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d16 == 0) ga[64] = 0.f;
    } else {
      #pragma unroll
      for (int k = 0; k < 4; k++) a[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const float inv = act ? vs * rcp_approx(lt) : 0.f;
    float x[16], ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      x[4 * k] = a[k].x * inv; x[4 * k + 1] = a[k].y * inv; x[4 * k + 2] = a[k].z * inv; x[4 * k + 3] = a[k].w * inv;
    }
    #pragma unroll
    for (int i = 0; i < 16; i++) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    if (act) {
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const uint4 gg[2] = {g0, g1};
      uint32_t ov[8];
      #pragma unroll
      for (int k = 0; k < 2; k++) {
        const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gg[k]);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
          const float2 gf = __bfloat1622float2(gh[i]);
          const float s0 = rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)), s1 = rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y));
          __nv_bfloat162 v2 = __floats2bfloat162_rn(x[8 * k + 2 * i] * r * s0, x[8 * k + 2 * i + 1] * r * s1);
          ov[4 * k + i] = *reinterpret_cast<uint32_t*>(&v2);
        }
      }
      uint4* op = reinterpret_cast<uint4*>(p.out + (tokx + (row >> 4)) * p.Hq * 64 + (grp * 16 + (row & 15)) * 64 + 16 * d16);
      op[0] = make_uint4(ov[0], ov[1], ov[2], ov[3]);
      op[1] = make_uint4(ov[4], ov[5], ov[6], ov[7]);
    }
  }
  }
}

