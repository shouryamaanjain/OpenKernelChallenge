constexpr int NTQ = 640;   // 16 consumer warps + a 4-warp gather warpgroup (setmaxnreg works on whole warpgroups)
constexpr int QS = 9;                          // ring slots (16 KB: K [2][64][64] | V [2][64][64], 64B-swizzled)
constexpr int QPD = 5;                         // gather prefetch distance (tiles)
constexpr int QSLOT = 4 * KT_BYTES;
constexpr int QPOOL = 8;    // balanced split: pool tiles per CTA (a request's last QPOOL * nparts tiles are claimed in chunks)
constexpr int QCHK = 4;     // pool chunk (tiles per claim)
template <int CREG>   // consumer registers after setmaxnreg (gatherers drop to 40)
__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;                                                  // [QS][QSLOT]
  uint8_t* vtp = ring + QS * QSLOT;                                      // [4][72][64] e4m3 V^T + ones rows, per consumer
  int* idxr = reinterpret_cast<int*>(vtp + 4 * VT_BYTES);                // [2*QS][TILE]: entry 4*base + k = token base + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * QS * TILE);        // [2][64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + 2 * 64 * 64);               // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][256]
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // full[QS], empty[QS], rx, idxb[2*QS]
  int* s_flag = reinterpret_cast<int*>(bars + 2 * QS + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * QS + 2);          // [8] cache rows of the new tokens
  float* sinv = reinterpret_cast<float*>(scl + 8);                       // [32] RoPE inverse frequencies
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128]
  const int C = cluster_size();
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = gs + nmine_max * 128;                                  // [NKV][128] bf16
  uint8_t* qstg = vtp;                                                   // [NQ][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [2C][nmine_max][PSTR_H]

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  __shared__ int s_rt[32];   // request tile of local tile tl (pool part, ring by tl & 31); -1 = no more tiles
  if (tid < 32) s_rt[tid] = -1;
  const bool is_gather = warp_id >= 16;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
  const int row_bytes = p.Hkv * 64;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + QS), rxbar = smem_u32(bars + 2 * QS);
  __shared__ __align__(8) uint64_t idx_bar[2 * QS];   // page-table entries of tile tl landed (slot tl % (2*QS))
  const uint32_t idxb0 = smem_u32(idx_bar);

  // ---- 1. independent loads, barriers
  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (tid == 0) {
    for (int i = 0; i < QS; i++) { mbar_init(full0 + 8 * i, 128); mbar_init(empty0 + 8 * i, 2); }
    for (int i = 0; i < 2 * QS; i++) mbar_init(idxb0 + 8 * i, 128);
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
  }
  cluster_arrive();
  for (int k = tid; k < (NQ + NKV) * 8; k += NTQ) {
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
  for (int k = tid; k < nmine * 8; k += NTQ) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    cp_async16(smem_u32(gs + ri * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8, 16);
  }
  cp_commit();
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.pt_prefetch) {
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * NTQ + tid; k < nl; k += nparts * NTQ)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  const int page_mask = (1 << p.page_shift) - 1;
  // Balanced split (full attention): the request's keys [0, s + L) in 64-key tiles; its first nh tiles are split
  // evenly over the request's nparts CTAs (home tiles), the last npool tiles are claimed in chunks of QCHK by
  // whichever CTA runs out of home tiles first, so the request's CTAs finish together. Local tile tl of a CTA is
  // request tile h0 + tl for tl < nhome, else s_rt[tl & 31] (written by gatherer thread 0; -1 = no more tiles).
  const int nt_req = (s + L + TILE - 1) / TILE;
  int npool = min(QPOOL * nparts, nt_req) / QCHK * QCHK;
  int hc = (nt_req - npool + nparts - 1) / nparts;
  if (hc < 24) { npool = 0; hc = (nt_req + nparts - 1) / nparts; }   // short request: plain even split
  const int nh = nt_req - npool;
  const int h0 = min(q * hc, nh), nhome = min(h0 + hc, nh) - h0;
  const int npc = npool / QCHK;
  int* poolc = p.counter + (size_t)p.B * p.Hkv * C + (b * p.ngrp + grp);
  auto rt_of = [&](int tl) { return tl < nhome ? h0 + tl : s_rt[tl & 31]; };
  const int maxpos = p.max_pages << p.page_shift;
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);
  const uint8_t* vbase = p.v_cache + grp * (HG * 64);
  const uint32_t ring_u = smem_u32(ring);
  // gatherer helpers (warps 16-19, gtid 0..127): thread (gw, l) owns 16-byte chunk fc = l & 7 of the K and V rows
  // of tokens base + 16k, k = 0..3 (base = 4gw + (l >> 3)); lane 8 * (l >> 3) + k loads the page-table entry of
  // token base + 16k (4 consecutive ints per base: one broadcast 16-byte load fetches all four).
  const int gtid = tid - 512, gw = (gtid >> 5) & 3;
  const int fc = lane & 7, gbase = 4 * gw + (lane >> 3);
  auto so = [&](int k) {   // swizzled offset of this thread's chunk of token gbase + 16k inside a K (or V) half-slot
    const int tk = gbase + 16 * k;
    return (uint32_t)((fc >> 2) * KT_BYTES + tk * 64 + (((fc & 3) ^ ((tk >> 1) & 3)) << 4));
  };
  const uint8_t* kb_t = kbase + fc * 16;
  const uint8_t* vb_t = vbase + fc * 16;
  auto issue_idx = [&](int tl) {
    const int rt = rt_of(tl);
    if (rt >= 0 && (lane & 7) < 4) {
      const int k = lane & 7, tk = gbase + 16 * k;
      const int pos = rt * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * QS)) * TILE + 4 * gbase + k), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto fast_tile = [&](int tl) {
    const int base = rt_of(tl) * TILE;
    return p.page_shift == 0 && base + TILE <= min(s, maxpos);
  };
  auto issue_gather = [&](int tl, bool with_new) {
    const int rt = rt_of(tl);
    if (rt >= 0) {
      const uint32_t kst = ring_u + (tl % QS) * QSLOT, vst = kst + 2 * KT_BYTES;
      const int base = rt * TILE;
      const int4 ra = *reinterpret_cast<const int4*>(idxr + (tl % (2 * QS)) * TILE + 4 * gbase);
      const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
      if (p.page_shift == 0 && base + TILE <= min(s, maxpos)) {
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
          if (pos < s && pos < maxpos) {
            const uint64_t off = (uint64_t)((r[k] << p.page_shift) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
            cp_async16f(kd, kb_t + off);
            cp_async16f(vd, vb_t + off);
          } else if (pos >= s && pos < s + L) {
            if (!with_new) continue;
            const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
          } else {   // past the request's keys: zeros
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
  if (is_gather) {
    for (int tl = 0; tl < min(QIDX, nhome); tl++) issue_idx(tl);
  }
  cp_commit();
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  const bool has_new = true;   // any CTA may get the request's last tile
  cp_wait<1>();
  __syncthreads();
  if (is_gather) {
    cp_wait<0>();
    __syncwarp();
    for (int tl = 0; tl < QIDX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QS)));   // one phase per tile, also the prologue's
    for (int tl = 0; tl < QPD; tl++) { issue_gather(tl, false); cp_commit(); }
  } else {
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
    } else {
      *reinterpret_cast<uint2*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w2;
      if (q == 0) {   // one CTA per request stores the block's new cache rows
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

  const int safe_lo = -2147483647;
  const int safe_hi = s + 1;
  if (is_gather) {
    // pool: 640 x 96 at launch; gatherers 96 -> 40 (or 24) free enough for the consumers' 96 -> 104 (or 112)
    if (CREG == 112) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    // ---- 3g. gatherers: tile it + QPD reuses the slot of tile it + QPD - QS (released by both heads' consumers)
    {   // the new rows of the tiles gathered before the prologue produced them
      #pragma unroll 1
      for (int tl = 0; tl < min(nhome, QPD); tl++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = gbase + 16 * k, pos = rt_of(tl) * TILE + tk;
          if (pos >= s && pos < s + L) {
            *reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + so(k)) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + 2 * KT_BYTES + so(k)) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }
    // The prologue's tiles (0..QPD-1): their new rows are in place now; a tile whose slot got plain stores is
    // released synchronously (copies landed + release arrive), the others by asynchronous arrivals.
    {
      bool need_sync = false;
      for (int tl = 0; tl < min(nhome, QPD); tl++) need_sync |= !fast_tile(tl);
      if (need_sync) cp_wait<0>();
      for (int tl = 0; tl < min(nhome, QPD); tl++) {
        if (need_sync) mbar_arrive(full0 + 8 * (tl % QS)); else cp_async_arrive(full0 + 8 * (tl % QS));
      }
    }
    int claim = 0;   // thread 0: the claim in flight (next pool chunk index)
    if (npool > 0 && gtid == 0) claim = atomicAdd(poolc, 1);   // first chunk: claimed early
    int pend = 0;    // pool chunks published so far
    // local tiles from QPD on: a sentinel (rt < 0) is published like a tile (all threads arrive) so that every
    // consumer wait has an arrival; the loop ends after the second one (one per consumer parity)
    #pragma unroll 1
    for (int tl = min(nhome, QPD); ; tl++) {
      // pool chunk publication: when the page-table horizon tl + QIDX - QPD reaches the next chunk's first local tile
      if (npool > 0 && pend >= 0 && tl + QIDX - QPD == nhome + pend * QCHK) {
        if (gtid == 0) {
          const int c = claim;
          if (c < npc) {
            #pragma unroll
            for (int j = 0; j < QCHK; j++) s_rt[(nhome + pend * QCHK + j) & 31] = nh + c * QCHK + j;
            claim = atomicAdd(poolc, 1);   // the next chunk's claim flies while this one is gathered
          } else {
            s_rt[(nhome + pend * QCHK) & 31] = -1;
            s_rt[(nhome + pend * QCHK + 1) & 31] = -1;
          }
        }
        named_bar(1, 128);
        pend = (s_rt[(nhome + pend * QCHK) & 31] < 0) ? -1 : pend + 1;
      }
      const int rt = rt_of(tl);
      if (tl >= QS) mbar_wait_cta(empty0 + 8 * ((tl - QS) % QS), ((tl - QS) / QS) & 1);   // its slot is free
      if (rt < 0) {   // sentinel: no data, just the arrival
        mbar_arrive(full0 + 8 * (tl % QS));
        if (rt_of(tl - 1) < 0) break;   // the second sentinel
        continue;
      }
      mbar_wait_cta(idxb0 + 8 * (tl % (2 * QS)), (tl / (2 * QS)) & 1);                // its page-table entries
      const bool fast = fast_tile(tl);
      issue_gather(tl, true);
      cp_commit();
      if (fast) {
        if (gtid == 0) {   // thread 0's arrival also releases its s_rt writes: count-neutral copy tracking + release arrive
          asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n" :: "r"(full0 + 8 * (tl % QS)) : "memory");
          mbar_arrive(full0 + 8 * (tl % QS));
        } else cp_async_arrive(full0 + 8 * (tl % QS));
      } else { cp_wait<0>(); mbar_arrive(full0 + 8 * (tl % QS)); }   // plain stores in the slot: release synchronously
      if (tl >= QPD) {   // tiles < QIDX had theirs in the prologue
        issue_idx(tl + QIDX - QPD);
        cp_commit();
        cp_async_arrive(idxb0 + 8 * ((tl + QIDX - QPD) % (2 * QS)));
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
    uint32_t ldo[2], sto[2];
    #pragma unroll
    for (int ui = 0; ui < 2; ui++) {
      const int u = 2 * cwp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      ldo[ui] = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      sto[ui] = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
    }
    float o[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) o[i] = 0.f;
    float m[2] = {-INFINITY, -INFINITY};   // [row half]
    float sa[32];
    uint32_t pr[2][4];
    auto issue_qk = [&](int it) {   // every local tile up to the second sentinel gets an arrival
      mbar_wait_cta(full0 + 8 * (it % QS), (it / QS) & 1);
      fence_async_smem();   // copies acquired through the barrier -> visible to the async proxy (wgmma reads K)
      const uint64_t dk = desc_sw64(ring_u + (it % QS) * QSLOT + h * KT_BYTES);
      fence_f(sa);
      wg_fence();
      wgmma_ss_n64(sa, dq, dk, 0);
      wgmma_ss_n64(sa, dq + 2, dk + 2, 1);
    };
    issue_qk(par);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = par; ; it += 2) {
      const int rt = rt_of(it);
      if (rt < 0) break;
      {   // V tile (64 keys x 64 dims) of head h -> V^T (64 dim rows x 64 keys, K-major), keys in the S accumulator order
        const uint32_t sV = ring_u + (it % QS) * QSLOT + 2 * KT_BYTES + h * KT_BYTES;
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + ldo[ui]));
          const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
          const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(vtw + sto[ui]), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
        }
      }
      fence_f(sa);
      const int pos0 = rt * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const int kp = pos0 + 8 * i + 2 * t + (e & 1);
            const int j = 2 * cwp + (e >> 1);
            const bool ok = kp < s + L && kp <= s + j;
            if (!ok) sa[4 * i + e] = -INFINITY;
          }
      }
      float mx[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float a0 = fmaxf(sa[2 * hf], sa[2 * hf + 1]), a1 = fmaxf(sa[4 + 2 * hf], sa[4 + 2 * hf + 1]);
        #pragma unroll
        for (int i = 2; i < 8; i += 2) {
          a0 = fmaxf(a0, fmaxf(sa[4 * i + 2 * hf], sa[4 * i + 2 * hf + 1]));
          a1 = fmaxf(a1, fmaxf(sa[4 * i + 4 + 2 * hf], sa[4 * i + 4 + 2 * hf + 1]));
        }
        mx[hf] = fmaxf(a0, a1);
      }
      #pragma unroll
      for (int k = 0; k < 2; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 1));
      #pragma unroll
      for (int k = 0; k < 2; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 2));
      float alpha[2], nm[2];
      #pragma unroll
      for (int k = 0; k < 2; k++) {
        const float mn = fmaxf(m[k], mx[k] * cs);
        alpha[k] = (mn == m[k]) ? 1.f : ex2(m[k] - mn);   // m = -inf, mn finite -> 0
        m[k] = mn;
        nm[k] = (mn == -INFINITY) ? 0.f : OFFSET - mn;
      }
      float ea[32];
      #pragma unroll
      for (int i = 0; i < 32; i++) ea[i] = ex2(fmaf(sa[i], cs, (i & 2) ? nm[1] : nm[0]));
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = ea + 16 * kk;
        pr[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]);      // row g
        pr[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);      // row g+8
        pr[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]);    // row g
        pr[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);  // row g+8
      }
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
      }
      fence_async_smem();          // this warpgroup's V^T stores -> async proxy (P.V reads them)
      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's V reads done
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * (it % QS));
      fence_u4(pr[0]); fence_u4(pr[1]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      issue_qk(it + 2);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_f(sa);
      fence_u4(pr[0]); fence_u4(pr[1]);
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
      const uint32_t dst = map_rank(rx_base + (((rank * 2 + par) * nmine_max + ri) * PSTR_H) * 4, d);
      const uint32_t bar = map_rank(rxbar, d);
      #pragma unroll
      for (int mm = 0; mm < 4; mm++) {
        const __half2 a01 = __floats2half2_rn(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
        const __half2 a23 = __floats2half2_rn(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
        st_async_v2(dst + (16 * mm + 4 * t) * 2, __uint_as_float(*reinterpret_cast<const uint32_t*>(&a01)), __uint_as_float(*reinterpret_cast<const uint32_t*>(&a23)), bar);
      }
      if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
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
    const Part4 a = merge_rows_h(RX + (act ? ri : 0) * PSTR_H, (size_t)nmine_max * PSTR_H, 2 * C, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    if (p.K == 1) {
      const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
    } else if (act) {
      float* gp = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K + kc) * ROWS + row) * PSTR;
      const uint64_t poll = pol_evict_last();
      st_l2last_v4(gp + 4 * d4, a.o, poll);
      if (d4 == 0) st_l2last_v2(gp + 64, a.m, a.l, poll);
    }
  }
  if (p.K == 1) {   // every CTA of the request pushed: all claims done
    if (rank == 0 && tid == 0 && npool > 0) *poolc = 0;
    return;
  }
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);
  __syncthreads();
  if (s_flag[0] == 0) return;
  if (rank == 0 && tid == 0 && npool > 0) *poolc = 0;   // all the request's CTAs are past their loops
  // one pass: 8 threads per row, all partial loads of a thread in flight together
  if (nmine * 8 <= NTQ && p.K <= 4) {
    const int ri = tid >> 3, d8 = tid & 7;
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const float* gp0 = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K) * ROWS + row) * PSTR;
    float M, Lsum, o[8];
    merge_global8<4>(gp0, (size_t)ROWS * PSTR, act ? p.K : 0, d8, M, Lsum, o);
    const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
    finalize_row8(p, Lsum, o, vs, gv, tok0 + (row >> 4), grp * 16 + (row & 15), d8, act);
  } else {
    #pragma unroll 1
    for (int r0 = 0; r0 < nmine; r0 += NTQ / 16) {
      const int ri = r0 + (tid >> 4);
      const bool act = ri < nmine;
      const int row = rank + C * (act ? ri : 0);
      const float* gp0 = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K) * ROWS + row) * PSTR;
      const Part4 a = merge_global(gp0, (size_t)ROWS * PSTR, p.K, d4);
      const int j = row >> 4, qh = grp * 16 + (row & 15);
      const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
    }
  }
}

