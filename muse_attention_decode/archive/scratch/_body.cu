__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;                                                  // [QSQ][QSLOT]; slot QSQ - 1 overlays Q8 (+ 8 KB)
  uint8_t* Q8 = ring + (QSQ - 1) * QSLOT;                                // [2][64][64] e4m3, read by the consumers' fragment loads only
  uint8_t* vtp = ring + QSQ * QSLOT;                                      // [4][72][64] e4m3 V^T + ones rows, per consumer
  int* idxr = reinterpret_cast<int*>(vtp + 4 * VT_BYTES);                // [2*QSQ][TILE]: entry 4*base + k = token base + 16k
  float* sct = reinterpret_cast<float*>(idxr + 2 * QSQ * TILE);           // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][256]
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // full[QSQ], empty[QSQ], rx, qbar
  int* s_flag = reinterpret_cast<int*>(bars + 2 * QSQ + 2);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * QSQ + 3);          // [8] cache rows of the new tokens
  float* sinv = reinterpret_cast<float*>(scl + 8);                       // [32] RoPE inverse frequencies
  const int C = CC ? CC : cluster_size();
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = reinterpret_cast<uint8_t*>(sinv + 32);                // [NKV][128] bf16 (gates: read from global in the epilogue)
  uint8_t* qstg = vtp;                                                   // [NQ][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [2C][nmine_max][PSTR_H]

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool is_gather = warp_id >= 16;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
  const int row_bytes = p.Hkv * 64;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + QSQ), rxbar = smem_u32(bars + 2 * QSQ), qbar = smem_u32(bars + 2 * QSQ + 1);
  __shared__ __align__(8) uint64_t idx_bar[2 * QSQ];   // page-table entries of tile tl landed (slot tl % (2*QSQ))
  const uint32_t idxb0 = smem_u32(idx_bar);

  // ---- 1. barriers (the gatherer warpgroup's first thread, before any load: CTA-local barriers need no cluster
  // fence, only the transaction barrier the cluster pushes to), independent loads
  if (tid == 512) {
    for (int i = 0; i < QSQ; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full0 + 8 * i), "r"(128) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty0 + 8 * i), "r"(2) : "memory");
    }
    for (int i = 0; i < 2 * QSQ; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(idxb0 + 8 * i), "r"(128) : "memory");
    mbar_init(rxbar, 1);
    mbar_init(qbar, 16);   // the 16 consumer warps hold their query fragments (slot QSQ - 1 may be gathered into)
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
  }
  const int s = __ldg(p.seq_lens + b);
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
  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
  if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
  cp_commit();
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.K > 1 && tid == 32 && q == 0) {   // the group's accumulators and counters into L2
    l2_warm(p.gpart + (size_t)(b * p.ngrp + grp) * ROWS * PSTR, ROWS * PSTR * 4);
    l2_warm(p.counter + (b * p.ngrp + grp) * C, (uint32_t)(C * 4));
  }
  if (p.pt_prefetch) {
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * NTQ + tid; k < nl; k += nparts * NTQ)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  const int page_mask = (1 << p.page_shift) - 1;
  int p0, p1 = 0, ntiles;
  if (RC && p.window == 0) chunk = ((s + L + nparts - 1) / nparts + RC * TILE - 1) / (RC * TILE) * (RC * TILE);   // this request's own keys (RC 2: an even number of tiles, both parities' warpgroups equal)
  if (p.window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {
    const int lo = max(0, s - p.window + 1);
    const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(lo + q * per, s);
    p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.max_pages << p.page_shift;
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
      const int pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * QSQ)) * TILE + 4 * gbase + k), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto fast_tile = [&](int tl) {
    const int ptl = ptile(tl), base = p0 + ptl * TILE;
    return p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = ring_u + (tl % QSQ) * QSLOT, vst = kst + 2 * KT_BYTES;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      const int4 ra = *reinterpret_cast<const int4*>(idxr + (tl % (2 * QSQ)) * TILE + 4 * gbase);
      const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
      if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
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
  // page-table entries run QIDX tiles ahead of the prologue's gathers and QIDX - QPDT tiles ahead in the loop: an
  // asynchronous arrival counts every earlier copy of the thread, so the entries must trail the gathers by far
  constexpr int QIDX = 14;
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;
  if (is_gather) {
    // shrink before the first copy: setmaxnreg waits for the warp's outstanding copies, and the consumers' grow
    // waits for this shrink (after the prologue's gathers it held the consumers back ~3 us)
    if (CREG == 112) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");   // 128 x 32 + 512 x 112 = the pool
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");   // 128 x 64 + 512 x 104 = the pool
    // group A: entries of the first QPDT tiles; group B: the rest of the QIDX prologue tiles
    asm volatile("bar.sync 4, 128;\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup
    for (int tl = 0; tl < QPDT; tl++) issue_idx(tl);
    cp_commit();
    for (int tl = QPDT; tl < QIDX; tl++) issue_idx(tl);
    cp_commit();
    cp_wait<1>();
    __syncwarp();
    for (int tl = 0; tl < QPDT; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QSQ)));   // one phase per tile, also the prologue's
    // a tile of only cached keys is released as soon as its own copies land (an asynchronous arrival waits for
    // every earlier copy of the thread, so arrive right after each tile's copies, not after all of them)
    for (int tl = 0; tl < QPDT; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % QSQ));
    }
    cp_wait<QPDT>();   // group B (issued before the gathers)
    __syncwarp();
    for (int tl = QPDT; tl < QIDX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QSQ)));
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
  for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += 512 / 8) {
    const int r = r0 + (tid >> 3), u = tid & 7;
    const bool isq = r < NQ, act = r < NQ + (has_new ? NKV : 0);
    int j = 0, kind = 0, hh = 0, i = 0;
    if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
    else { const int rr = r - NQ; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
    const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qstg + r * 128 : kvstg + (r - NQ) * 128) + u * 16)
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
      *reinterpret_cast<uint2*>(Q8 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w2;
      if (PQ) *reinterpret_cast<uint2*>(Q8 + 2 * 64 * 64 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8)
                  = make_uint2(resid4_e4m3(x[0], x[1], x[2], x[3], w2.x), resid4_e4m3(x[4], x[5], x[6], x[7], w2.y));
    } else {
      *reinterpret_cast<uint2*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w2;
      if (p1 == s + L) {
        const long long crow = scl[j];
        *reinterpret_cast<uint2*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64 + u * 8) = w2;
      }
    }
  }
  }
  named_bar(1, NTQ);    // the q staging (overlapping the V^T buffers) is consumed
  for (int k = tid; k < 4 * 32; k += NTQ)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();   // Q8 and the ones rows are read by wgmma
  __syncthreads();

  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (is_gather) {
    // ---- 3g. gatherers: tile it + QPDT reuses the slot of tile it + QPDT - QSQ (released by both heads' consumers)
    if (has_new) {   // the new rows of the tiles gathered before the prologue produced them
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, QPDT); tl++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = gbase + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(ring + (tl % QSQ) * QSLOT + so(k)) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(ring + (tl % QSQ) * QSLOT + 2 * KT_BYTES + so(k)) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }
    // The prologue's tiles (0..QPDT-1): their new rows are in place now; a tile whose slot got plain stores is
    // released synchronously (copies landed + release arrive), the others by asynchronous arrivals.
    {   // the others (new rows, zero padding, pages > 1) once every prologue copy landed and the new rows are in place
      bool need_sync = false;
      for (int tl = 0; tl < min(ntiles, QPDT); tl++) need_sync |= !fast_tile(tl);
      if (need_sync) {
        cp_wait<0>();
        for (int tl = 0; tl < min(ntiles, QPDT); tl++)
          if (!fast_tile(tl)) mbar_arrive(full0 + 8 * (tl % QSQ));
      }
    }
    {
      // lean loop (~145 -> fewer instructions per tile: the gatherer warp shares each scheduler with four consumer
      // warps): slots and phases advance incrementally (QSQ = 9: no divisions); the fast tiles (whole, cached, page 1)
      // are the leading nfast ones (full attention: ptile(tl) = tl); per-thread offsets hoisted
      const int nfast = (p.page_shift == 0 && p.window == 0) ? max(0, min(min(s, maxpos), p1) - p0) / TILE : 0;
      uint32_t so4[4];
      #pragma unroll
      for (int k = 0; k < 4; k++) so4[k] = so(k);
      const int ik = lane & 7, idx_tk = gbase + 16 * ik;
      const uint32_t idx_u = smem_u32(idxr) + (uint32_t)((4 * gbase + ik) * 4);
      int sl = QPDT % QSQ, ph = (QPDT / QSQ) & 1;                 // tile tl's ring slot and pass parity
      int si = QPDT % (2 * QSQ), pi = (QPDT / (2 * QSQ)) & 1;     // its page-table slot and parity
      int tn = QIDX, sn = QIDX % (2 * QSQ);                    // the tile whose entries this round requests, its slot
      #pragma unroll 1
      for (int tl = QPDT; tl < ntiles; tl++) {
        if (tl >= QSQ) mbar_wait_cta(empty0 + 8 * sl, ph ^ 1);   // its slot is free (released one pass ago)
        else if (tl == QSQ - 1) mbar_wait_cta(qbar, 0);             // slot QSQ - 1 overlays Q8: wait for every consumer's fragments
        mbar_wait_cta(idxb0 + 8 * si, pi);                      // its page-table entries
        if (tl < nfast) {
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
            const int pos = p0 + ptile(tn) * TILE + idx_tk;
            const bool ok = pos < maxpos;
            cp_async4(idx_u + sn * (TILE * 4), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
          }
          cp_commit();
          cp_async_arrive(idxb0 + 8 * sn);
        }
        if (++sl == QSQ) { sl = 0; ph ^= 1; }
        if (++si == 2 * QSQ) { si = 0; pi ^= 1; }
        ++tn;
        if (++sn == 2 * QSQ) sn = 0;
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
    {
      const uint8_t* qh = Q8 + h * KT_BYTES;
      const int r0 = 16 * cwp + g, r1 = r0 + 8;
      #pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        const int c0 = 2 * ks, c1 = 2 * ks + 1;
        qf[ks][0] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c0 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][1] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c0 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][2] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c1 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][3] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c1 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
      }
      fence_u4(qf[0]); fence_u4(qf[1]);
      __syncwarp();
      if (lane == 0) mbar_arrive(qbar);   // Q8 (slot QSQ - 1) is dead for this warp
    }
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
    // masking starts at tile it_mask (full attention: keys past min(p1, s + 1) only appear from there on)
    const int lim = safe_hi - p0;
    const int it_mask = lim < 0 ? 0 : lim / TILE;
    int sl = par;   // ring slot of tile it (it % QSQ), kept incrementally
    #pragma unroll 1
    for (int it = par; it < ntiles; it += 2) {
      const int sl2 = sl + 2 >= QSQ ? sl + 2 - QSQ : sl + 2;   // slot of tile it + 2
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
      const int pos0 = p0 + ptile(it) * TILE;
      if (p.window ? ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) : it >= it_mask) {   // masked keys -> f16 -inf
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int r = 0; r < 2; r++) {
            const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
            const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && (p.window == 0 || kp + 1 > s + j - p.window);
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
      if (it + 2 < ntiles) mbar_wait_cta(full0 + 8 * sl2, ((it + 2) / QSQ) & 1);   // tile it + 2 landed
      fence_async_smem();          // this warpgroup's V^T stores and tile it + 2's copies -> async proxy (wgmma reads)
      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's V reads done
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
    // ---- 4c. push partial rows: row (token 2*cwp + hf, head 8*h + g); 2 partials per row per CTA (one per parity).
    // Thread t holds dims 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g+8: +2).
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

  if (E2 && p.K > 1) {   // ---- 5'. one-pass merge; ticket; the non-last clusters red.add, the last one adds its rows locally
    int* ctrA = p.counter + (b * p.ngrp + grp) * C + rank;
    int* ctrB = ctrA + p.B * p.ngrp * C;
    int ticket = 0;
    if (tid == 0) ticket = atomicAdd(ctrA, 1);
    mbar_wait(rxbar, 0);
    const int d8 = tid & 7;
    float M = -INFINITY, Lw = 0.f, om[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) om[e] = 0.f;
    const int ri0 = tid >> 3;   // NTQ / 8 = 80 rows per pass >= nmine for C >= 2
    const bool act0 = ri0 < nmine;
    if (act0) merge_rows_h8(RX + ri0 * 32, RX + 2 * C * nmine_max * 32 + ri0 * 2, nmine_max, 2 * C, d8, M, Lw, om);
    const float sc = (M == -INFINITY) ? 0.f : ex2(M);
    if (tid == 0) s_flag[0] = ticket == p.K - 1;
    __syncthreads();
    const int row0 = rank + C * (act0 ? ri0 : 0);
    float* ga0 = E2 == 2 ? p.gpart + ((size_t)(b * p.ngrp + grp) * p.K * ROWS + row0) * PSTR : p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row0) * PSTR;
    const int kcs = kc;
    if (s_flag[0] == 0) {
      if (act0 && E2 == 2) {   // plain stores into this cluster's slot
        float* gs0 = ga0 + (size_t)kcs * ROWS * PSTR;
        reinterpret_cast<float4*>(gs0 + 8 * d8)[0] = make_float4(om[0] * sc, om[1] * sc, om[2] * sc, om[3] * sc);
        reinterpret_cast<float4*>(gs0 + 8 * d8)[1] = make_float4(om[4] * sc, om[5] * sc, om[6] * sc, om[7] * sc);
        if (d8 == 0) gs0[64] = Lw * sc;
      } else if (act0) {
        red_add_v4(ga0 + 8 * d8, om[0] * sc, om[1] * sc, om[2] * sc, om[3] * sc);
        red_add_v4(ga0 + 8 * d8 + 4, om[4] * sc, om[5] * sc, om[6] * sc, om[7] * sc);
        if (d8 == 0) red_add_f32(ga0 + 64, Lw * sc);
      }
      __syncthreads();
      if (tid == 0) red_release_gpu(ctrB, 1);
      return;
    }
    if (tid == 0) {
      while (ld_acquire_gpu(ctrB) < p.K - 1) { }
      *ctrA = 0; *ctrB = 0;
    }
    __syncthreads();
    float o[8], lt = 0.f;
    if (act0 && E2 == 2) {   // the other clusters' slots, then this cluster's rows from registers
      lt = Lw * sc;
      #pragma unroll
      for (int e = 0; e < 8; e++) o[e] = om[e] * sc;
      #pragma unroll 1
      for (int k0 = 0; k0 < p.K; k0 += 4) {
        float4 a0[4], a1[4]; float al[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
          const int k = k0 + u;
          const bool use = k < p.K && k != kcs;
          const float* gk = ga0 + (size_t)(use ? k : 0) * ROWS * PSTR;
          a0[u] = use ? __ldcg(reinterpret_cast<const float4*>(gk + 8 * d8)) : make_float4(0.f, 0.f, 0.f, 0.f);
          a1[u] = use ? __ldcg(reinterpret_cast<const float4*>(gk + 8 * d8 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
          al[u] = use ? __ldcg(gk + 64) : 0.f;
        }
        #pragma unroll
        for (int u = 0; u < 4; u++) {
          o[0] += a0[u].x; o[1] += a0[u].y; o[2] += a0[u].z; o[3] += a0[u].w;
          o[4] += a1[u].x; o[5] += a1[u].y; o[6] += a1[u].z; o[7] += a1[u].w; lt += al[u];
        }
      }
    } else if (act0) {
      const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga0 + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga0 + 8 * d8 + 4));
      lt = __ldcg(ga0 + 64) + Lw * sc;
      o[0] = a0.x + om[0] * sc; o[1] = a0.y + om[1] * sc; o[2] = a0.z + om[2] * sc; o[3] = a0.w + om[3] * sc;
      o[4] = a1.x + om[4] * sc; o[5] = a1.y + om[5] * sc; o[6] = a1.z + om[6] * sc; o[7] = a1.w + om[7] * sc;
      reinterpret_cast<float4*>(ga0 + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(ga0 + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d8 == 0) ga0[64] = 0.f;
    } else {
      #pragma unroll
      for (int e = 0; e < 8; e++) o[e] = 0.f;
    }
    const uint4 gv = act0 ? *reinterpret_cast<const uint4*>(gs + ri0 * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
    finalize_row8(p, lt, o, vs, gv, tok0 + (row0 >> 4), grp * 16 + (row0 & 15), d8, act0);
    return;
  }
  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters
  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTQ / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const Part4 a = merge_rows_h2(RX + (act ? ri : 0) * 32, RX + 2 * C * nmine_max * 32 + (act ? ri : 0) * 2, nmine_max, 2 * C, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    if (p.K == 1) {
      const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
    } else if (act) {   // add (sum w O, sum w l) 2^M to the request's accumulators
      float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
      const float sc = (a.m == -INFINITY) ? 0.f : ex2(a.m);
      red_add_v4(ga + 4 * d4, a.o.x * sc, a.o.y * sc, a.o.z * sc, a.o.w * sc);
      if (d4 == 0) red_add_f32(ga + 64, a.l * sc);
    }
  }
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);
  __syncthreads();
  if (s_flag[0] == 0) return;
  // the request's last cluster: its rows' accumulated (sum w O, sum w l), 8 lanes per row; re-zeroed for the next call
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTQ / 8) {
    const int ri = r0 + (tid >> 3), d8 = tid & 7;
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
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
    finalize_row8(p, lt, o, vs, gv, tok0 + (row >> 4), grp * 16 + (row & 15), d8, act);
  }
}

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
