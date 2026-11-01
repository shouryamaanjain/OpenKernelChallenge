// ---------------------------------------------------------------- BALQ: balanced verify16/32 full (attn8q pipeline)
// q_len 8, page 1, 2 KV heads, full attention, clusters of 2. Every warp computes the assignment from seq_lens: the
// requests' tiles (ceil((s + 8) / 64) each, laid end to end) are cut into gridDim.y equal cluster ranges; a range across
// a request boundary has a pre-segment (the tail of request rA) and a primary (the head of the next one); both CTAs of a
// cluster take halves of each segment (rank 0: ceil(nA / 2) tiles of A, floor(nP / 2) of P). Each consumer warpgroup
// red.adds its pre-segment partial into rA's accumulators (fixed reference 2^m); the CTA counts it on done[rA][both ranks]
// once, after its final arrival;
// the primary takes attn8q's cluster merge + red.add + last-arriver path, whose last arriver first waits until
// done[r][rank] = the request's flushing CTAs. When some request has fewer tiles than a range, the fixed split
// (p.K clusters per request, `chunk` keys per CTA) runs instead (same code, one segment per CTA).
constexpr int BQ_DONE = 8;   // done counters at counter + BQ_DONE * B
template <int CREG, bool E2B = false>   // E2B: attn8q's E2 epilogue (one-pass merge, ticket, the last cluster adds its rows locally)
__global__ void __maxnreg__(96) attn8bq_kernel(Params p, int chunk) {
  static_assert(!PQ, "BALQ: single query plane");
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32, C = 2, nmine_max = 64, nmine = 64;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;                                                  // [QS][QSLOT]
  uint8_t* vtp = ring + QS * QSLOT;                                      // [4][72][64] e4m3 V^T + ones rows, per consumer
  int* idxr = reinterpret_cast<int*>(vtp + 4 * VT_BYTES);                // [2*QS][TILE]: entry 4*base + k = token base + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * QS * TILE);        // [2][64][64] e4m3: the first segment's queries
  float* sct = reinterpret_cast<float*>(Q8 + QPL * 2 * 64 * 64);         // (unused: no RoPE)
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][256]
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // full[QS], empty[QS], rx
  int* s_flag = reinterpret_cast<int*>(bars + 2 * QS + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * QS + 2);          // [8] cache rows of the new tokens
  float* sinv = reinterpret_cast<float*>(scl + 8);
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [64][128]: the primary's e4m3 queries (two segments)
                                                                         // until every consumer took them, then the gates
  uint8_t* kvstg = gs + nmine_max * 128;                                 // [NKV][128] bf16
  uint8_t* qstg = vtp;                                                   // [NQ][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [2C][64][PSTR_H]
  uint8_t* qstg2 = reinterpret_cast<uint8_t*>(RX);                       // [NQ][128] bf16: the primary's rows (prologue only)

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool is_gather = warp_id >= 16;
  const int rank = cluster_rank();
  const int ci = blockIdx.y;
  constexpr int row_bytes = 128;
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + QS), rxbar = smem_u32(bars + 2 * QS);
  __shared__ __align__(8) uint64_t idx_bar[2 * QS];
  const uint32_t idxb0 = smem_u32(idx_bar);

  // ---- 0. assignment (every warp, from seq_lens): segment 0 (pre-segment, may be empty), segment 1 (primary):
  // request rq, keys [lo, hi), length s
  const int B = p.B;
  const int s_l = lane < B ? __ldg(p.seq_lens + lane) : 0;
  const int nt_l = lane < B ? (s_l + L + TILE - 1) / TILE : 0;
  int inc = nt_l;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const int o = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += o; }
  const int T = __shfl_sync(0xffffffffu, inc, 31);
  const int tpc = (T + (int)gridDim.y - 1) / (int)gridDim.y;
  const int mint = __reduce_min_sync(0xffffffffu, lane < B ? nt_l : 0x7fffffff);
  int rq0 = 0, lo0 = 0, hi0 = 0, s0 = 0, rq1 = 0, lo1 = 0, hi1 = 0, s1 = 0, KP = 1, nfl = 0;
  bool work = false;
  if (mint >= tpc) {
    const int c0 = ci * tpc, c1 = min(c0 + tpc, T);
    if (c0 < T) {
      work = true;
      const int ra = __ffs(__ballot_sync(0xffffffffu, lane < B && inc > c0)) - 1;
      const int inca = __shfl_sync(0xffffffffu, inc, ra), fa = inca - __shfl_sync(0xffffffffu, nt_l, ra);
      const bool span = c1 > inca;
      const int rb = span ? ra + 1 : ra;
      const int na = span ? inca - c0 : 0, np = span ? c1 - inca : c1 - c0;
      const int alo = c0 - fa, plo = span ? 0 : c0 - fa;
      const int na0 = (na + 1) >> 1, np0 = np >> 1;
      const int a0 = alo + (rank ? na0 : 0), a1 = alo + (rank ? na : na0);
      const int b0 = plo + (rank ? np0 : 0), b1 = plo + (rank ? np : np0);
      rq0 = ra; s0 = __shfl_sync(0xffffffffu, s_l, ra);
      rq1 = rb; s1 = __shfl_sync(0xffffffffu, s_l, rb);
      lo0 = a0 * TILE; hi0 = span ? max(lo0, min(a1 * TILE, s0 + L)) : lo0;
      lo1 = b0 * TILE; hi1 = max(lo1, min(b1 * TILE, s1 + L));
      // clusters whose primary is rb (range's last tile in [fb, eb - 1]); CTAs that flush rb as their pre-segment
      const int eb = __shfl_sync(0xffffffffu, inc, rb), fb = eb - __shfl_sync(0xffffffffu, nt_l, rb);
      const int clo = (fb + tpc) / tpc - 1, chi = eb == T ? (T + tpc - 1) / tpc - 1 : eb / tpc - 1;
      KP = chi - clo + 1;
      if (eb < T && eb % tpc != 0) nfl = (eb - (eb - 1) / tpc * tpc) >= 2 ? 2 : 1;
    }
  } else {
    const int kc = ci % p.K, b = ci / p.K;
    if (b < B) {
      work = true;
      rq0 = rq1 = b; s0 = s1 = __shfl_sync(0xffffffffu, s_l, b);
      lo1 = (kc * C + rank) * chunk; hi1 = max(lo1, min(lo1 + chunk, s1 + L));
      KP = p.K;
    }
  }
  if (!work) return;   // both CTAs of an idle cluster leave together (no cluster barrier pending)
  const bool g0 = hi0 > lo0, g1 = hi1 > lo1;           // non-empty segments
  const bool two = g0 && g1;
  // processing order: the primary first (its partial goes to the cluster owners by DSMEM right after its loop), then the
  // pre-segment (its partial red.adds into global at the very end: mid-kernel red.adds stall the gather pipeline ~7 us)
  const int rqa = g1 ? rq1 : rq0;                     // the first processed segment's request (Q8); gs: the pre-segment's
  // the segment holding the block's new keys (positions s..s+L-1 of its request): at most one
  const int nsg = (g0 && hi0 > s0) ? 0 : ((g1 && hi1 > s1) ? 1 : -1);
  const bool has_new = nsg >= 0;
  const int rqn = nsg == 0 ? rq0 : rq1, sn_ = nsg == 0 ? s0 : s1, hin = nsg == 0 ? hi0 : hi1;
  const int* ptab0 = p.page_table + (size_t)rq0 * p.max_pages;
  const int* ptab1 = p.page_table + (size_t)rq1 * p.max_pages;
  const int nt0 = (hi0 - lo0 + TILE - 1) / TILE, nt1 = (hi1 - lo1 + TILE - 1) / TILE, ntiles = nt0 + nt1;
  const int maxpos = p.max_pages;


  // ---- 1. barriers, independent loads
  if (tid == 512) {
    for (int i = 0; i < QS; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full0 + 8 * i), "r"(128) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty0 + 8 * i), "r"(2) : "memory");
    }
    for (int i = 0; i < 2 * QS; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(idxb0 + 8 * i), "r"(128) : "memory");
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
  }
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (tid == 32) {   // accumulators into L2 first: red.adds to cold lines wait on DRAM and hold the SM's request slots (the
    // pre-segment flush stalled the gathers ~7 us); the pre-segment's request by its flushers, the primary's by its first CTA
    if (g0) l2_warm(p.gpart + (size_t)rq0 * ROWS * PSTR, ROWS * PSTR * 4);
    if (g1 && lo1 == 0 && rank == 0) {
      l2_warm(p.gpart + (size_t)rq1 * ROWS * PSTR, ROWS * PSTR * 4);
      l2_warm(p.counter + rq1 * 2, 8);
      l2_warm(p.counter + BQ_DONE * B + rq1 * 2, 8);
    }
  }
  cluster_arrive();
  if (tid < 512) {   // the consumers load the query rows (first segment -> qstg, primary -> qstg2) and the new key/value rows
    for (int k = tid; k < NQ * 8; k += 512) {
      const int r = k >> 3, c = k & 7, j = r >> 4, qq = r & 15;
      cp_async16(smem_u32(qstg + r * 128 + c * 16), p.qkv + ((size_t)rqa * L + j) * p.qkv_stride + qq * 64 + c * 8, 16);
      if (two) cp_async16(smem_u32(qstg2 + r * 128 + c * 16), p.qkv + ((size_t)rq0 * L + j) * p.qkv_stride + qq * 64 + c * 8, 16);
    }
    if (has_new && tid < NKV * 8) {
      const int rr = tid >> 3, c = tid & 7, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
      const int off = p.Hq * 64 + kind * 2 * 64 + hh * 64;
      cp_async16(smem_u32(kvstg + rr * 128 + c * 16), p.qkv + ((size_t)rqn * L + j) * p.qkv_stride + off + c * 8, 16);
    }
    if (has_new && tid >= 256 && tid < 256 + L) cp_async8(smem_u32(scl + (tid - 256)), p.cache_loc + (size_t)rqn * L + (tid - 256));
    cp_commit();
  }
  const int ik_lane = lane & 7;
  // gatherer helpers (warps 16-19): as attn8q
  const int gtid = tid - 512, gw = (gtid >> 5) & 3;
  const int fc = lane & 7, gbase = 4 * gw + (lane >> 3);
  auto so = [&](int k) {
    const int tk = gbase + 16 * k;
    return (uint32_t)(tk * 128 + ((fc ^ (tk & 7)) << 4));
  };
  const uint8_t* kb_t = p.k_cache + fc * 16;
  const uint8_t* vb_t = p.v_cache + fc * 16;
  const uint32_t ring_u = smem_u32(ring);
  // global tile g: segment (g >= nt0), its first key and limits
  auto tbase = [&](int gt) { return gt < nt1 ? lo1 + gt * TILE : lo0 + (gt - nt1) * TILE; };   // primary tiles, then the pre-segment's
  auto issue_idx = [&](int gt) {
    if (gt < ntiles && ik_lane < 4) {
      const int tk = gbase + 16 * ik_lane, pos = tbase(gt) + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (gt % (2 * QS)) * TILE + 4 * gbase + ik_lane), (gt < nt1 ? ptab1 : ptab0) + (ok ? pos : 0), ok ? 4 : 0);
    }
  };
  const int nf0 = max(0, min(min(s0, maxpos), hi0) - lo0) / TILE, nf1 = max(0, min(min(s1, maxpos), hi1) - lo1) / TILE;
  auto fast_tile = [&](int gt) { return gt < nt1 ? gt < nf1 : gt - nt1 < nf0; };
  auto issue_gather = [&](int gt, bool with_new) {
    if (gt < ntiles) {
      const uint32_t kst = ring_u + (gt % QS) * QSLOT, vst = kst + 2 * KT_BYTES;
      const int4 ra = *reinterpret_cast<const int4*>(idxr + (gt % (2 * QS)) * TILE + 4 * gbase);
      const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
      if (fast_tile(gt)) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so(k), kb_t + off);
          cp_async16f(vst + so(k), vb_t + off);
        }
      } else {
        const bool sg1 = gt < nt1;
        const int base = tbase(gt), ss = sg1 ? s1 : s0, pe = sg1 ? hi1 : hi0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = gbase + 16 * k, pos = base + tk;
          const uint32_t kd = kst + so(k), vd = vst + so(k);
          if (pos < pe && pos < ss && pos < maxpos) {
            const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
            cp_async16f(kd, kb_t + off);
            cp_async16f(vd, vb_t + off);
          } else if (pos >= ss && pos < ss + L && pos < pe) {
            if (!with_new) continue;
            const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - ss) * 256)[fc];
            const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - ss) * 256)[8 + fc];
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
          } else {   // past this segment's keys: zeros
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
          }
        }
      }
    }
  };

  // ---- 2. page-table entries and first gathers; query/key/value rows
  constexpr int QIDX = 14;
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (is_gather) {
    if (CREG == 112) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");
    asm volatile("bar.sync 4, 128;\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup
    for (int tl = 0; tl < QPD; tl++) issue_idx(tl);
    cp_commit();
    for (int tl = QPD; tl < QIDX; tl++) issue_idx(tl);
    cp_commit();
    cp_wait<1>();
    __syncwarp();
    for (int tl = 0; tl < QPD; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QS)));
    for (int tl = 0; tl < QPD; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % QS));
    }
    cp_wait<QPD>();
    __syncwarp();
    for (int tl = QPD; tl < QIDX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QS)));
  } else {
    cp_wait<0>();
    named_bar(5, 512);   // the consumers' prologue rows landed
    const int nrows = NQ + (two ? NQ : 0) + (has_new ? NKV : 0);
    #pragma unroll 1
    for (int r0 = 0; r0 < nrows; r0 += 512 / 8) {
      const int rw = r0 + (tid >> 3), u = tid & 7;
      const bool act = rw < nrows;
      const bool isq = rw < NQ + (two ? NQ : 0), isq2 = isq && rw >= NQ;
      const int r = isq2 ? rw - NQ : rw;
      int j = 0, kind = 0, hh = 0, i = 0;
      if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
      else { const int rr = rw - NQ - (two ? NQ : 0); j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
      const uint8_t* src = isq ? (isq2 ? qstg2 : qstg) + r * 128 : kvstg + (rw - NQ - (two ? NQ : 0)) * 128;
      const uint4 uv = act ? *reinterpret_cast<const uint4*>(src + u * 16) : make_uint4(0, 0, 0, 0);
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
      }
      const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
      uint2 w2;
      w2.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
      w2.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
      if (isq) {
        *reinterpret_cast<uint2*>((isq2 ? gs : Q8) + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w2;
      } else {
        *reinterpret_cast<uint2*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w2;
        if (hin == sn_ + L) {
          const long long crow = scl[j];
          *reinterpret_cast<uint2*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + hh * 64 + u * 8) = w2;
        }
      }
    }
  }
  named_bar(1, NTQ);    // the q staging (overlapping the V^T buffers / RX) is consumed
  for (int k = tid; k < 4 * 32; k += NTQ)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();   // Q8 and the ones rows are read by wgmma
  __syncthreads();

  if (is_gather) {
    // ---- 3g. gatherers
    if (has_new) {   // the new rows of the tiles gathered before the prologue produced them
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, QPD); tl++) {
        const bool sg1 = tl < nt1;
        if ((sg1 ? 1 : 0) != nsg) continue;
        const int base = tbase(tl), pe = sg1 ? hi1 : hi0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = gbase + 16 * k, pos = base + tk;
          if (pos >= sn_ && pos < sn_ + L && pos < pe) {
            *reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + so(k)) = reinterpret_cast<const uint4*>(newkv + (pos - sn_) * 256)[fc];
            *reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + 2 * KT_BYTES + so(k)) = reinterpret_cast<const uint4*>(newkv + (pos - sn_) * 256)[8 + fc];
          }
        }
      }
    }
    {
      bool need_sync = false;
      for (int tl = 0; tl < min(ntiles, QPD); tl++) need_sync |= !fast_tile(tl);
      if (need_sync) {
        cp_wait<0>();
        for (int tl = 0; tl < min(ntiles, QPD); tl++)
          if (!fast_tile(tl)) mbar_arrive(full0 + 8 * (tl % QS));
      }
    }
    {
      uint32_t so4[4];
      #pragma unroll
      for (int k = 0; k < 4; k++) so4[k] = so(k);
      const int idx_tk = gbase + 16 * ik_lane;
      const uint32_t idx_u = smem_u32(idxr) + (uint32_t)((4 * gbase + ik_lane) * 4);
      int sl = QPD % QS, ph = (QPD / QS) & 1;
      int si = QPD % (2 * QS), pi = (QPD / (2 * QS)) & 1;
      int tn = QIDX, sn = QIDX % (2 * QS);
      #pragma unroll 1
      for (int tl = QPD; tl < ntiles; tl++) {
        if (tl >= QS) mbar_wait_cta(empty0 + 8 * sl, ph ^ 1);
        mbar_wait_cta(idxb0 + 8 * si, pi);
        if (fast_tile(tl)) {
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
          issue_gather(tl, true);
          cp_commit();
          cp_wait<0>(); mbar_arrive(full0 + 8 * sl);   // plain stores in the slot: release synchronously
        }
        if (tn < ntiles) {
          if (ik_lane < 4) {
            const int pos = tbase(tn) + idx_tk;
            const bool ok = pos < maxpos;
            cp_async4(idx_u + sn * (TILE * 4), (tn < nt1 ? ptab1 : ptab0) + (ok ? pos : 0), ok ? 4 : 0);
          }
          cp_commit();
          cp_async_arrive(idxb0 + 8 * sn);
        }
        if (++sl == QS) { sl = 0; ph ^= 1; }
        if (++si == 2 * QS) { si = 0; pi ^= 1; }
        ++tn;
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
    // ---- 3c. consumers: warpgroup w = (head h, parity par) takes head h of the tiles with parity par, segment by segment
    const int w = __shfl_sync(0xffffffffu, warp_id >> 2, 0);
    const int h = w >> 1, par = w & 1, cwp = warp_id & 3;
    const uint32_t vtw = smem_u32(vtp) + w * VT_BYTES;
    const uint64_t dvt = desc_sw64(vtw);
    uint32_t ldo0, sto0;
    {
      const int u = 2 * cwp, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      ldo0 = sr * 128 + (((4 * h + sc) ^ (sr & 7)) << 4);
      sto0 = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
      asm volatile("" : "+r"(ldo0), "+r"(sto0));
    }
    float o[36];
    float R[2];
    const float cs8 = 8.f * cs;
    const uint32_t a8 = f16x2(cs8, cs8);
    uint32_t sh[16];
    uint32_t pr[2][4];
    const uint64_t dk0 = desc_sw128(ring_u + 64 * h);
    uint32_t qf[2][4];
    auto issue_qk = [&](int sl) {
      const uint64_t dk = dk0 + (uint64_t)(sl * (QSLOT >> 4));
      fence_u16(sh);
      fence_u4(qf[0]); fence_u4(qf[1]);
      wg_fence();
      wgmma_rs_n64h(sh, qf[0], dk, 0);
      wgmma_rs_n64h(sh, qf[1], dk + 2, 1);
    };
    #pragma unroll 1
    for (int si = 0; si < 2; si++) {
      const int sg = si == 0 ? 1 : 0;   // the primary, then the pre-segment
      if (sg ? g1 : g0) {
        const int gb = sg ? 0 : nt1, ge = sg ? nt1 : ntiles;
        const int sp0 = sg ? lo1 : lo0, sp1 = sg ? hi1 : hi0, ssg = sg ? s1 : s0;
        #pragma unroll
        for (int i = 0; i < 36; i++) o[i] = 0.f;
        R[0] = -320.f; R[1] = -320.f;
        {   // this segment's query fragments (head h, rows 16cwp + g, +8)
          const uint8_t* qh = (sg == 0 && two ? gs : Q8) + h * KT_BYTES;
          const int r0 = 16 * cwp + g, r1 = r0 + 8;
          #pragma unroll
          for (int kq = 0; kq < 2; kq++) {
            const int c0 = 2 * kq, c1 = 2 * kq + 1;
            qf[kq][0] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c0 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
            qf[kq][1] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c0 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
            qf[kq][2] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c1 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
            qf[kq][3] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c1 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
          }
        }
        const int itf = gb + ((gb & 1) != par ? 1 : 0);   // this warpgroup's first tile of the segment
        int sl = itf % QS;
        if (itf < ge) mbar_wait_cta(full0 + 8 * sl, (itf / QS) & 1);
        fence_async_smem();
        issue_qk(sl);
        wg_commit();
        wg_wait0();
        const int safe = min(sp1, ssg + 1);
        #pragma unroll 1
        for (int it = itf; it < ge; it += 2) {
          const int sl2 = sl + 2 >= QS ? sl + 2 - QS : sl + 2;
          uint32_t tv[2][4];
          {
            const uint32_t sV = ring_u + sl * QSLOT + 2 * KT_BYTES;
            #pragma unroll
            for (int ui = 0; ui < 2; ui++)
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                           : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 2048 * ui));
          }
          fence_u16(sh);
          const int pos0 = sp0 + (it - gb) * TILE;
          if (pos0 + TILE > safe) {   // masked keys -> f16 -inf
            #pragma unroll
            for (int i = 0; i < 8; i++)
              #pragma unroll
              for (int r = 0; r < 2; r++) {
                const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
                const bool ok0 = kp >= sp0 && kp < sp1 && kp <= ssg + j;
                const bool ok1 = kp + 1 >= sp0 && kp + 1 < sp1 && kp + 1 <= ssg + j;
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
          if (it + 2 < ge) mbar_wait_cta(full0 + 8 * sl2, ((it + 2) / QS) & 1);   // tile it + 2 landed
          fence_async_smem();
          named_bar(8 + w, 128);
          if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * sl);
          fence_u4(pr[0]); fence_u4(pr[1]);
          fence_f(o);
          wg_fence();
          wgmma_n72(o, pr[0], dvt);
          wgmma_n72(o, pr[1], dvt + 2);
          issue_qk(sl2);
          wg_commit();
          wg_wait0();
          fence_f(o);
          fence_u16(sh);
          fence_u4(pr[0]); fence_u4(pr[1]);
          sl = sl2;
        }
      } else {   // empty (primary: an empty partial, l = 0, still goes to the cluster merge)
        #pragma unroll
        for (int i = 0; i < 36; i++) o[i] = 0.f;
        R[0] = -320.f; R[1] = -320.f;
      }
      if (sg == 1) {   // ---- 4c. the primary's partial rows -> their owners in the cluster (as attn8q), right away
      cluster_wait();
      const uint32_t rx_base = smem_u32(RX);
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float lt = o[32 + 2 * hf];
        const float inv = lt > 0.f ? 1.f / lt : 0.f;
        const int row = (2 * cwp + hf) * 16 + h * 8 + g;
        const int d = row % C, ri = row / C;
        const int slot = (rank * 2 + par) * nmine_max + ri;
        const uint32_t dst = map_rank(rx_base + slot * 128, d);
        const uint32_t dml = map_rank(rx_base + (2 * C * nmine_max * 32 + slot * 2) * 4, d);
        const uint32_t bar = map_rank(rxbar, d);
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
          const uint32_t g0x = odd ? x[2 * kk][0] : x[2 * kk + 1][0], g1x = odd ? x[2 * kk][1] : x[2 * kk + 1][1];
          const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0x, 1), y1 = __shfl_xor_sync(0xffffffffu, g1x, 1);
          const uint32_t k0 = odd ? x[2 * kk + 1][0] : x[2 * kk][0], k1 = odd ? x[2 * kk + 1][1] : x[2 * kk][1];
          const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
          st_async_v4u(dst + (16 * (2 * kk + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
        }
        if (t == 0) st_async_v2(dml, R[hf] * 0.125f, lt, bar);
      }
      } else if (g0) {   // the pre-segment's partial -> the request's accumulators (fixed reference: x 2^m)
        {
          #pragma unroll
          for (int hf = 0; hf < 2; hf++) {
            const int row = (2 * cwp + hf) * 16 + h * 8 + g;
            float* ga = p.gpart + ((size_t)rq0 * ROWS + row) * PSTR;
            const float sc = ex2(R[hf] * 0.125f);
            #pragma unroll
            for (int mm = 0; mm < 4; mm++)
              red_add_v4(ga + 16 * mm + 4 * t, o[8 * mm + 2 * hf] * sc, o[8 * mm + 4 + 2 * hf] * sc, o[8 * mm + 1 + 2 * hf] * sc, o[8 * mm + 5 + 2 * hf] * sc);
            if (t == 0) red_add_f32(ga + 64, o[32 + 2 * hf] * sc);
          }
        }
      }
    }
    named_bar(12, 512);
    if (tid == 0 && g0) {   // the pre-segment's flush counted (its red.adds, ordered by the barrier, before the release)
      red_release_gpu(p.counter + BQ_DONE * B + rq0 * 2 + 0, 1);
      red_release_gpu(p.counter + BQ_DONE * B + rq0 * 2 + 1, 1);
    }
    if (tid < 64 * 8 / 4) {   // the primary's gate rows for this CTA's owner rows -> gs (read by the last arriver)
      #pragma unroll
      for (int u4 = 0; u4 < 4; u4++) {
        const int k = tid * 4 + u4, ri = k >> 3, c = k & 7, row = rank + C * ri;
        const int j = row >> 4, qh = row & 15;
        cp_async16(smem_u32(gs + ri * 128 + c * 16), p.qkv + ((size_t)rq1 * L + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8, 16);
      }
      cp_commit();
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\n" ::: "memory");
  }
  if (is_gather) cluster_wait();

  if constexpr (E2B) {   // ---- 5'. one-pass merge; ticket; the non-last clusters red.add, the last one adds its rows locally
    int* ctrA = p.counter + rq1 * 2 + rank;
    int* ctrB = ctrA + 2 * B;
    int ticket = 0;
    if (tid == 0) ticket = atomicAdd(ctrA, 1);
    mbar_wait(rxbar, 0);
    const int d8 = tid & 7, ri0 = tid >> 3;   // NTQ / 8 = 80 rows per pass >= 64
    const bool act0 = ri0 < nmine;
    float M = -INFINITY, Lw = 0.f, om[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) om[e] = 0.f;
    if (act0) merge_rows_h8(RX + ri0 * 32, RX + 2 * C * nmine_max * 32 + ri0 * 2, nmine_max, 2 * C, d8, M, Lw, om);
    const float sc = (M == -INFINITY) ? 0.f : ex2(M);
    if (tid == 0) s_flag[0] = ticket == KP - 1;
    cp_wait<0>();   // the gate rows (their issuing consumers): no copy may outlive the CTA
    __syncthreads();
    const int row0 = rank + C * (act0 ? ri0 : 0);
    float* ga0 = p.gpart + ((size_t)rq1 * ROWS + row0) * PSTR;
    if (s_flag[0] == 0) {
      if (act0) {
        red_add_v4(ga0 + 8 * d8, om[0] * sc, om[1] * sc, om[2] * sc, om[3] * sc);
        red_add_v4(ga0 + 8 * d8 + 4, om[4] * sc, om[5] * sc, om[6] * sc, om[7] * sc);
        if (d8 == 0) red_add_f32(ga0 + 64, Lw * sc);
      }
      __syncthreads();
      if (tid == 0) red_release_gpu(ctrB, 1);
      return;
    }
    if (tid == 0) {
      while (ld_acquire_gpu(ctrB) < KP - 1) { }
      if (nfl > 0) {   // the request's pre-segment flushes
        int* dn = p.counter + BQ_DONE * B + rq1 * 2 + rank;
        while (ld_acquire_gpu(dn) < nfl) { }
        *dn = 0;
      }
      *ctrA = 0; *ctrB = 0;
    }
    __syncthreads();
    float ov[8], lt = 0.f;
    if (act0) {
      const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga0 + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga0 + 8 * d8 + 4));
      lt = __ldcg(ga0 + 64) + Lw * sc;
      ov[0] = a0.x + om[0] * sc; ov[1] = a0.y + om[1] * sc; ov[2] = a0.z + om[2] * sc; ov[3] = a0.w + om[3] * sc;
      ov[4] = a1.x + om[4] * sc; ov[5] = a1.y + om[5] * sc; ov[6] = a1.z + om[6] * sc; ov[7] = a1.w + om[7] * sc;
      reinterpret_cast<float4*>(ga0 + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(ga0 + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d8 == 0) ga0[64] = 0.f;
    } else {
      #pragma unroll
      for (int e = 0; e < 8; e++) ov[e] = 0.f;
    }
    const uint4 gv = act0 ? *reinterpret_cast<const uint4*>(gs + ri0 * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
    finalize_row8(p, lt, ov, vs, gv, (size_t)rq1 * L + (row0 >> 4), row0 & 15, d8, act0);
    return;
  }
  // ---- 5. merge this CTA's rows of the primary; add them to its accumulators; the last arriver finalizes
  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTQ / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const Part4 a = merge_rows_h2(RX + (act ? ri : 0) * 32, RX + 2 * C * nmine_max * 32 + (act ? ri : 0) * 2, nmine_max, 2 * C, d4);
    if (act) {
      float* ga = p.gpart + ((size_t)rq1 * ROWS + row) * PSTR;
      const float sc = (a.m == -INFINITY) ? 0.f : ex2(a.m);
      red_add_v4(ga + 4 * d4, a.o.x * sc, a.o.y * sc, a.o.z * sc, a.o.w * sc);
      if (d4 == 0) red_add_f32(ga + 64, a.l * sc);
    }
  }
  cp_wait<0>();   // the gate rows (their issuing consumers): no copy may outlive the CTA
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + rq1 * 2 + rank, KP);
  __syncthreads();
  if (s_flag[0] == 0) return;
  if (tid == 0 && nfl > 0) {   // the request's pre-segment flushes (one count per flushing CTA)
    int* dn = p.counter + BQ_DONE * B + rq1 * 2 + rank;
    while (ld_acquire_gpu(dn) < nfl) { }
    *dn = 0;
  }
  __syncthreads();
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTQ / 8) {
    const int ri = r0 + (tid >> 3), d8 = tid & 7;
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    float* ga = p.gpart + ((size_t)rq1 * ROWS + row) * PSTR;
    float ov[8], lt = 0.f;
    if (act) {
      const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
      lt = __ldcg(ga + 64);
      ov[0] = a0.x; ov[1] = a0.y; ov[2] = a0.z; ov[3] = a0.w; ov[4] = a1.x; ov[5] = a1.y; ov[6] = a1.z; ov[7] = a1.w;
      reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d8 == 0) ga[64] = 0.f;
    } else {
      #pragma unroll
      for (int e = 0; e < 8; e++) ov[e] = 0.f;
    }
    const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
    finalize_row8(p, lt, ov, vs, gv, (size_t)rq1 * L + (row >> 4), row & 15, d8, act);
  }
}
