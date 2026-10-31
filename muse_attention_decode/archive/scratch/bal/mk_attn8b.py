# Build attn8b (balanced split-KV q_len-8 full attention) from attn8q's source; writes scratch/bal/attn8b.cu
import sys
src = open("scratch/bal/attn8q_orig.cu").read()
src = src.replace("  const int C = cluster_size();\n", "  constexpr int C = 1;\n", 1)


def rep(a, b, cnt=1):
    global src
    n = src.count(a)
    assert n == cnt, (n, a[:120])
    src = src.replace(a, b)


rep("""template <int CREG>   // consumer registers after setmaxnreg (gatherers drop to 40)
__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {""",
"""// Balanced split-KV (q_len 8 full attention, one head group, no clusters): the batch's key tiles (ceil((s_b + 8) / 64)
// per request, concatenated) are split evenly over the grid's CTAs, so a CTA's range may end one request and start the
// next. At that boundary each consumer warpgroup adds its partial of the first request (fixed-reference weights 2^m,
// as the cross-cluster sums) to the request's accumulators and restarts with the second request's query; the last
// arriving CTA of a request finalizes it. Ranges that would cover > 2 requests (requests shorter than the share): a
// static split (NB / B CTAs per request) instead. Shared memory: the merge buffer (RX) reuses the tile ring.
template <int CREG>   // consumer registers after setmaxnreg (gatherers drop to 40)
__global__ void __maxnreg__(96) attn8b_kernel(Params p, int chunk) {""")

rep("""  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [2C][nmine_max][PSTR_H]
""", """  uint8_t* Q8B = kvstg + NKV * 128;                                       // [2][64][64] e4m3: the second request's query
  uint8_t* newkvB = Q8B + QPL * 2 * 64 * 64;                             // [8][256] its new rows
  int* sbal = reinterpret_cast<int*>(newkvB + L * 256);                  // [0] warpgroup flush count, [1] finalize request A, [4..] segments
  volatile int* vseg = sbal + 4;   // b, s, p0, p1, ntA, bB, sB, p1B, nfastA, fastBend, it_maskA, it_maskB, expA, expB
  float* RX = reinterpret_cast<float*>(ring);                            // [2][128][PSTR_H] (the ring is free by then)
  uint8_t* qstgB = ring + 7 * QSLOT;                                     // second request's staging (free prologue slots)
  uint8_t* kvstgB = ring + 8 * QSLOT;
""")

rep("""  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
  const int row_bytes = p.Hkv * 64;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
""", """  const int rank = 0, grp = 0;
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
    const int T = __shfl_sync(0xffffffffu, pre, 31);
    const int W = (T + NB - 1) / NB;
    if (W <= mn) {
      const int lo = q * W, hi = min(lo + W, T);
      if (lo >= hi) return;
      b = __ffs(__ballot_sync(0xffffffffu, lane < Bn && pre > lo)) - 1;
      const int preb = __shfl_sync(0xffffffffu, pre, b), Tb = __shfl_sync(0xffffffffu, Tl, b), Eb = preb - Tb;
      s = __shfl_sync(0xffffffffu, sl_, b);
      const int la = lo - Eb;
      ntA = min(preb, hi) - lo;
      p0 = la * TILE;
      p1 = min((la + ntA) * TILE, s + L);
      expA = (preb - 1) / W - Eb / W + 1;
      firstA = la == 0;
      const int bn = min(b + 1, 31);
      const int sBn = __shfl_sync(0xffffffffu, sl_, bn), preB = __shfl_sync(0xffffffffu, pre, bn);
      if (hi > preb) {
        bB = b + 1;
        sB = sBn;
        ntB = hi - preb;
        p1B = min(ntB * TILE, sB + L);
        expB = (preB - 1) / W - preb / W + 1;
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
  const int ntiles = ntA + ntB;
  const int bF = bB >= 0 ? bB : b, expF = bB >= 0 ? expB : expA;   // the request of the final segment
  const size_t tok0 = (size_t)b * L, tok0B = (size_t)(bB >= 0 ? bB : 0) * L, tok0F = (size_t)bF * L;
""")

rep("""    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
  }
  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);""",
"""    mbar_init(rxbar, 1);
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
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);""")

# prologue loads: seg B's rows into free ring slots; gates of the final request
rep("""  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
  if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
  if (tid < 512)
  for (int k = tid; k < nmine * 8; k += 512) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    cp_async16(smem_u32(gs + ri * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8, 16);
  }
  cp_commit();""",
"""  if (bB >= 0 && tid < 512)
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
  cp_commit();""")

rep("""  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.K > 1 && tid == 32 && q == 0) {   // the group's accumulators and counters into L2
    l2_warm(p.gpart + (size_t)(b * p.ngrp + grp) * ROWS * PSTR, ROWS * PSTR * 4);
    l2_warm(p.counter + (b * p.ngrp + grp) * C, (uint32_t)(C * 4));
  }
  if (p.pt_prefetch) {
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * NTQ + tid; k < nl; k += nparts * NTQ)
      asm volatile("prefetch.global.L2 [%0];\\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  const int page_mask = (1 << p.page_shift) - 1;
  int p0, p1 = 0, ntiles;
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
  const int maxpos = p.max_pages << p.page_shift;""",
"""  const int* ptab = p.page_table + (size_t)b * p.max_pages;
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
  auto tnew = [&](int tl) { return tl < vseg[4] ? newkv : newkvB; };""")

rep("""  auto issue_idx = [&](int tl) {
    if (tl < ntiles && (lane & 7) < 4) {
      const int k = lane & 7, tk = gbase + 16 * k;
      const int pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * QS)) * TILE + 4 * gbase + k), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto fast_tile = [&](int tl) {
    const int ptl = ptile(tl), base = p0 + ptl * TILE;
    return p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
  };""",
"""  auto issue_idx = [&](int tl) {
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
  };""")

rep("""  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = ring_u + (tl % QS) * QSLOT, vst = kst + 2 * KT_BYTES;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      const int4 ra = *reinterpret_cast<const int4*>(idxr + (tl % (2 * QS)) * TILE + 4 * gbase);
      const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
      if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {""",
"""  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = ring_u + (tl % QS) * QSLOT, vst = kst + 2 * KT_BYTES;
      const int base = tbase(tl), s = tlen(tl), p1 = tend(tl);
      const uint8_t* newkv = tnew(tl);
      const int4 ra = *reinterpret_cast<const int4*>(idxr + (tl % (2 * QS)) * TILE + 4 * gbase);
      const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
      if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && base + TILE <= p1) {""")

rep("""  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;""",
"""  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  const bool has_new = p1 > s, has_newB = bB >= 0 && p1B > sB;""")

# consumers' query/new-row prep: once per segment
rep("""  #pragma unroll 1
  for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += 512 / 8) {
    const int r = r0 + (tid >> 3), u = tid & 7;
    const bool isq = r < NQ, act = r < NQ + (has_new ? NKV : 0);""",
"""  #pragma unroll 1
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
    const bool isq = r < NQ, act = r < NQ + (hn ? NKV : 0);""")

rep("""    const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qstg + r * 128 : kvstg + (r - NQ) * 128) + u * 16)
                         : make_uint4(0, 0, 0, 0);""",
"""    const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qstg_ + r * 128 : kvstg_ + (r - NQ) * 128) + u * 16)
                         : make_uint4(0, 0, 0, 0);""")

rep("""    if (isq) {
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
  }""",
"""    if (isq) {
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
  }""")

rep("""  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (is_gather) {
    // ---- 3g. gatherers: tile it + QPD reuses the slot of tile it + QPD - QS (released by both heads' consumers)
    if (has_new) {   // the new rows of the tiles gathered before the prologue produced them
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, QPD); tl++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = gbase + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + so(k)) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + 2 * KT_BYTES + so(k)) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }""",
"""  if (is_gather) {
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
    }""")

rep("""      const int nfast = (p.page_shift == 0 && p.window == 0) ? max(0, min(min(s, maxpos), p1) - p0) / TILE : 0;""",
"""""")

rep("""        if (tl < nfast) {""", """        bool fastl = tl < flim;
        if (!fastl && tl >= ntA_) { flim = max(flim, vseg[9]); fastl = tl < flim; }
        if (fastl) {""")

rep("""          if (ik < 4) {
            const int pos = p0 + ptile(tn) * TILE + idx_tk;
            const bool ok = pos < maxpos;
            cp_async4(idx_u + sn * (TILE * 4), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
          }""",
"""          if (ik < 4) {
            const int pos = posn + idx_tk;
            const bool ok = pos < maxpos;
            cp_async4(idx_u + sn * (TILE * 4), pt + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
          }""")

# consumers: Q fragments per segment, flush at the boundary
rep("""    uint32_t qf[2][4];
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
    }""",
"""    uint32_t qf[2][4];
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
      fB = vseg[5] >= 0 ? na + (((na ^ par) & 1) ? 1 : 0) : 0x7fffffff;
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
    };""")

rep("""    // masking starts at tile it_mask (full attention: keys past min(p1, s + 1) only appear from there on)
    const int lim = safe_hi - p0;
    const int it_mask = lim < 0 ? 0 : lim / TILE;""",
"""    // masked tiles lie in [mlo, mhi): segment A's tail [it_maskA, ntA) (segment B is masked only when it reaches its
    // request's last keys: then [it_maskA, ntiles) with the exact per-segment test from shared memory)
    const int mlo = vseg[10], mhi = vseg[11] < ntiles ? ntiles : vseg[4];""")

rep("""    for (int it = par; it < ntiles; it += 2) {
      const int sl2 = sl + 2 >= QS ? sl + 2 - QS : sl + 2;   // slot of tile it + 2""",
"""    for (int it = par; it < ntiles; it += 2) {
      if (it == fB) flushA();
      const int sl2 = sl + 2 >= QS ? sl + 2 - QS : sl + 2;   // slot of tile it + 2""")

rep("""      const int pos0 = p0 + ptile(it) * TILE;
      if (p.window ? ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) : it >= it_mask) {   // masked keys -> f16 -inf
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int r = 0; r < 2; r++) {
            const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
            const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && (p.window == 0 || kp + 1 > s + j - p.window);""",
"""      if (it >= mlo && it < mhi && (it < vseg[4] ? it >= vseg[10] : it >= vseg[11])) {   // masked keys -> f16 -inf
        const bool inB = it >= vseg[4];
        const int pos0 = tbase(it);
        const int pp0 = inB ? 0 : vseg[2], pp1 = inB ? vseg[7] : vseg[3], ss = inB ? vseg[6] : vseg[1];
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int r = 0; r < 2; r++) {
            const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
            const bool ok0 = kp >= pp0 && kp < pp1 && kp <= ss + j;
            const bool ok1 = kp + 1 >= pp0 && kp + 1 < pp1 && kp + 1 <= ss + j;""")

rep("""      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      issue_qk(sl2);""",
"""      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      if (it + 2 == fB) load_qf(Q8B);
      issue_qk(sl2);""")

rep("""    // ---- 4c. push partial rows: row (token 2*cwp + hf, head 8*h + g); 2 partials per row per CTA (one per parity).
    // Thread t holds dims 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g+8: +2).
    cluster_wait();""",
"""    if (fB != 0x7fffffff && fB >= ntiles) flushA();   // no own tile of segment B: its partial is zero
    // ---- 4c. push partial rows: row (token 2*cwp + hf, head 8*h + g); 2 partials per row per CTA (one per parity).
    // Thread t holds dims 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g+8: +2).
    named_bar(2, 512);   // every consumer is done with the ring (RX)
    cluster_wait();""")

# end merge: final segment's request, then the deferred finalize of A
rep("""    const int j = row >> 4, qh = grp * 16 + (row & 15);
    if (p.K == 1) {
      const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
    } else if (act) {   // add (sum w O, sum w l) 2^M to the request's accumulators
      float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;""",
"""    if (act) {   // add (sum w O, sum w l) 2^M to the request's accumulators
      float* ga = p.gpart + ((size_t)(vseg[5] >= 0 ? vseg[5] : vseg[0]) * ROWS + row) * PSTR;""")

rep("""  if (p.K == 1) return;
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
    float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;""",
"""  __syncthreads();
  if (tid == 0) s_flag[0] = vseg[5] >= 0 ? arrive_last(p.counter + vseg[5], vseg[13]) : arrive_last(p.counter + vseg[0], vseg[12]);
  __syncthreads();
  #pragma unroll 1
  for (int fi = 0; fi < 2; fi++) {
  if (fi == 0 ? s_flag[0] == 0 : sbal[1] == 0) continue;
  const int bx = fi == 0 ? (vseg[5] >= 0 ? vseg[5] : vseg[0]) : vseg[0];
  const size_t tokx = (size_t)bx * L;
  // the request's last CTA: its rows' accumulated (sum w O, sum w l), 8 lanes per row; re-zeroed for the next call
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTQ / 8) {
    const int ri = r0 + (tid >> 3), d8 = tid & 7;
    const bool act = ri < nmine;
    const int row = act ? ri : 0;
    float* ga = p.gpart + ((size_t)bx * ROWS + row) * PSTR;""")

rep("""    const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
    finalize_row8(p, lt, o, vs, gv, tok0 + (row >> 4), grp * 16 + (row & 15), d8, act);
  }
}""",
"""    uint4 gv = make_uint4(0, 0, 0, 0);
    if (act) gv = fi == 0 ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16)
                          : __ldg(reinterpret_cast<const uint4*>(p.qkv + (tokx + (row >> 4)) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (row & 15) * 64 + 8 * d8));
    finalize_row8(p, lt, o, vs, gv, tokx + (row >> 4), grp * 16 + (row & 15), d8, act);
  }
  }
}""")

rep("""      int tn = QIDX, sn = QIDX % (2 * QS);                    // the tile whose entries this round requests, its slot
""", """      int tn = QIDX, sn = QIDX % (2 * QS);                    // the tile whose entries this round requests, its slot
      int flim = vseg[8];                                     // tiles below flim are fast (raised on entering segment B)
      const int ntA_ = vseg[4];
      int posn = tbase(QIDX);                                 // first key of tile tn, its page-table row
      const int* pt = tptab(QIDX);
""")
rep("""        ++tn;
        if (++sn == 2 * QS) sn = 0;
      }
    }""", """        ++tn;
        posn += TILE;
        if (tn == ntA_) { posn = 0; pt = tptab(tn); }
        if (++sn == 2 * QS) sn = 0;
      }
    }""")

import os
if os.environ.get('TWO_LOOPS', '1') == '1':
    exec('# consumer loop: two loops (segment A, then B) over the original body; the flush and the query switch in between\n_a = src.index("    // masked tiles lie in [mlo, mhi)")\n_b = src.index("    if (fB != 0x7fffffff && fB >= ntiles) flushA();   // no own tile of segment B: its partial is zero\\n")\n_b += len("    if (fB != 0x7fffffff && fB >= ntiles) flushA();   // no own tile of segment B: its partial is zero\\n")\n_body = src[_a:_b]\n_l0 = _body.index("      const int sl2 = sl + 2")\n_l1 = _body.index("      sl = sl2;\\n    }\\n") + len("      sl = sl2;\\n")\n_inner = _body[_l0:_l1]\n_inner = _inner.replace("      if (it >= mlo && it < mhi && (it < vseg[4] ? it >= vseg[10] : it >= vseg[11])) {   // masked keys -> f16 -inf",\n                        "      if (it >= it_mask && (it < vseg[4] ? it >= vseg[10] : it >= vseg[11])) {   // masked keys -> f16 -inf")\nassert "it_mask &&" in _inner\n_inner = _inner.replace("      if (it + 2 == fB) load_qf(Q8B);\\n", "")\nassert "load_qf" not in _inner\n_new = ("    int sl = par;   // ring slot of tile it (it % QS), kept incrementally\\n"\n        "    // one own tile (the attn8q loop body); masked from it_mask on (exact per-segment test from shared memory)\\n"\n        "    auto tile = [&](const int it, const int it_mask) {\\n" + _inner +\n        "    };\\n"\n        "    const int endA = min(fB, ntiles), mA = vseg[10], mB = vseg[11];\\n"\n        "    int it = par;\\n"\n        "    #pragma unroll 1\\n"\n        "    for (; it < endA; it += 2) tile(it, mA);\\n"\n        "    if (fB != 0x7fffffff) {\\n"\n        "      flushA();\\n"\n        "      load_qf(Q8B);\\n"\n        "      if (fB < ntiles && fB > par) {   // tile fB\'s Q.K^T went out with segment A\'s query: again with B\'s\\n"\n        "        fence_async_smem();\\n"\n        "        issue_qk(sl);\\n"\n        "        wg_commit();\\n"\n        "        wg_wait0();\\n"\n        "      }\\n"\n        "      #pragma unroll 1\\n"\n        "      for (; it < ntiles; it += 2) tile(it, mB);\\n"\n        "    }\\n")\nsrc = src[:_a] + _new + src[_b:]\nassert "if (it == fB) flushA();" not in src\n')

assert all("ptile" not in l or "//" in l for l in src.split("\n"))
assert "safe_hi" not in src and "safe_lo" not in src
open("scratch/bal/attn8b.cu", "w").write(src)
print("ok", len(src))
