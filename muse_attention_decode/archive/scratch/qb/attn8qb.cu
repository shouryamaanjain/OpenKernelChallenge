// ---------------------------------------------------------------- q_len 8 full attention, balanced over the batch
// attn8qb: attn8q's pipeline (gather warpgroup + four one-head consumer warpgroups) over an equal share of the batch's
// key tiles: request b's tiles [0, n_b) lie at [P_b, P_b + n_b) of the batch's tile list and CTA i takes
// [floor(i T / G), floor((i + 1) T / G)), at most two requests' segments (when a request is shorter than a share,
// every CTA falls back to an equal split of each request over G / B CTAs). One continuous ring over the CTA's tiles;
// a consumer warpgroup that moves to the next segment adds its partial (O 2^m, l 2^m: logits of RMS-normalized q and
// k are bounded) to the request's zeroed accumulator and counts itself on the (request, head) counter; the last of
// the 2 x (CTAs covering the request) arrivals normalizes the head's 64 rows and re-zeroes them.
template <int CREG>
__global__ void __maxnreg__(96) attn8qb_kernel(Params p, int chunk) {
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;                                                  // [QS][QSLOT]
  uint8_t* vtp = ring + QS * QSLOT;                                      // [4][72][64] V^T + ones rows; q staging of segment 0
  int* idxr = reinterpret_cast<int*>(vtp + 4 * VT_BYTES);                // [2*QS][TILE]
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * QS * TILE);        // [2 seg][2 head][64][64] e4m3
  uint8_t* newkv = Q8 + 2 * QPL * 2 * 64 * 64;                           // [2 seg][8][256]
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + 2 * L * 256);     // full[QS], empty[QS]
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * QS);              // [2 seg][8] cache rows of the new tokens
  uint8_t* kvstg = reinterpret_cast<uint8_t*>(scl + 2 * L);              // [2 seg][NKV][128] bf16
  uint8_t* qstg1 = kvstg + 2 * NKV * 128;                                // [NQ][128] bf16: q staging of segment 1
  __shared__ __align__(8) uint64_t idx_bar[2 * QS];
  __shared__ int s_last[4];
  const uint32_t idxb0 = smem_u32(idx_bar);
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool is_gather = warp_id >= 16;
  const int gi = blockIdx.y, G = gridDim.y;
  const int row_bytes = p.Hkv * 64;
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + QS);

  // ---- 0. barriers (gatherer's first thread, before any load)
  if (tid == 512) {
    for (int i = 0; i < QS; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full0 + 8 * i), "r"(128) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty0 + 8 * i), "r"(2) : "memory");
    }
    for (int i = 0; i < 2 * QS; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(idxb0 + 8 * i), "r"(128) : "memory");
  }
  // ---- 1. segments (every warp, from the batch's lengths; lane = request, B <= 32)
  int nseg, sb[2], st0[2], st1[2], ss[2], snp[2];
  {
    const int bb = lane;
    const int sl = bb < p.B ? __ldg(p.seq_lens + bb) : 0;
    const int n = bb < p.B ? (sl + L + TILE - 1) / TILE : 0;
    int incl = n;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    const int P = incl - n, T = __shfl_sync(0xffffffffu, incl, 31);
    const int share = (T + G - 1) / G;
    const bool bal = __all_sync(0xffffffffu, bb >= p.B || n > share);
    int r0, r1, fb, lb;
    if (bal) {
      r0 = (int)((long long)gi * T / G); r1 = (int)((long long)(gi + 1) * T / G);
      fb = (int)(((long long)(P + 1) * G - 1) / T);
      lb = (int)(((long long)(P + n) * G - 1) / T);
    } else {   // equal split of each request over G / B CTAs (G % B == 0); a CTA with an empty share still arrives
      const int per = G / p.B, mb = gi / per, mk = gi % per;
      const int Pm = __shfl_sync(0xffffffffu, P, mb), nm = __shfl_sync(0xffffffffu, n, mb);
      const int cpt = (nm + per - 1) / per;
      r0 = Pm + min(nm, mk * cpt); r1 = Pm + min(nm, (mk + 1) * cpt);
      fb = bb * per; lb = bb * per + per - 1;
    }
    const bool ov = bal ? (bb < p.B && n > 0 && P < r1 && P + n > r0) : (bb == gi / (G / p.B));
    const unsigned msk = __ballot_sync(0xffffffffu, ov);
    nseg = min(2, __popc(msk));
    #pragma unroll
    for (int k = 0; k < 2; k++) {
      int src = 0; unsigned mm = msk;
      if (k == 1) mm &= mm - 1;
      src = mm ? __ffs(mm) - 1 : 0;
      sb[k] = src;
      const int Pk = __shfl_sync(0xffffffffu, P, src), nk = __shfl_sync(0xffffffffu, n, src);
      st0[k] = max(r0, Pk) - Pk; st1[k] = min(r1, Pk + nk) - Pk;
      ss[k] = __shfl_sync(0xffffffffu, sl, src);
      snp[k] = __shfl_sync(0xffffffffu, lb - fb + 1, src);
    }
    if (nseg < 2) { st0[1] = st1[1] = 0; }
    if (nseg < 1) { st0[0] = st1[0] = 0; }
  }
  const int sfirst1 = st1[0] - st0[0];
  const int ntiles = sfirst1 + (st1[1] - st0[1]);
  auto seg_of = [&](int tl) { return (nseg == 2 && tl >= sfirst1) ? 1 : 0; };
  auto pos_of = [&](int tl) { const int k = seg_of(tl); return (st0[k] + tl - (k ? sfirst1 : 0)) * TILE; };   // first key of tile tl
  auto pend_of = [&](int k) { return min(st1[k] * TILE, ss[k] + L); };                                    // segment's key end
  auto hasnew_of = [&](int k) { return k < nseg && pend_of(k) == ss[k] + L; };
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);

  // ---- 2. consumers: query rows (and new key/value rows of a segment that ends its request) of both segments
  if (tid < 512) {
    #pragma unroll 1
    for (int k = 0; k < nseg; k++) {
      const size_t tok0 = (size_t)sb[k] * L;
      uint8_t* qs = k ? qstg1 : vtp;
      const bool hn = hasnew_of(k);
      for (int e = tid; e < (NQ + (hn ? NKV : 0)) * 8; e += 512) {
        const int r = e >> 3, c = e & 7;
        if (r < NQ) {
          const int j = r >> 4, qq = r & 15;
          cp_async16(smem_u32(qs + r * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + qq * 64 + c * 8, 16);
        } else {
          const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
          const int off = p.Hq * 64 + kind * p.Hkv * 64 + hh * 64;
          cp_async16(smem_u32(kvstg + (k * NKV + rr) * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + off + c * 8, 16);
        }
      }
      if (hn && tid < L) cp_async8(smem_u32(scl + k * L + tid), p.cache_loc + tok0 + tid);
    }
    cp_commit();
  } else if (tid == 512) {   // the segments' accumulators, counters and gate rows into L2 (the finalizer reads them)
    for (int k = 0; k < nseg; k++) {
      l2_warm(p.gpart + (size_t)sb[k] * ROWS * PSTR, ROWS * PSTR * 4);
      l2_warm(p.counter + sb[k] * 2, 8);
      for (int j = 0; j < L; j++) l2_warm(p.qkv + ((size_t)sb[k] * L + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64), p.Hq * 64 * 2);
    }
  }
  const int page_mask = (1 << p.page_shift) - 1;
  const int maxpos = p.max_pages << p.page_shift;
  const uint32_t ring_u = smem_u32(ring);
  const int gtid = tid - 512, gw = (gtid >> 5) & 3;
  const int fc = lane & 7, gbase = 4 * gw + (lane >> 3);
  auto so = [&](int k) {
    const int tk = gbase + 16 * k;
    return (uint32_t)((fc >> 2) * KT_BYTES + tk * 64 + (((fc & 3) ^ ((tk >> 1) & 3)) << 4));
  };
  const uint8_t* kb_t = p.k_cache + fc * 16;
  const uint8_t* vb_t = p.v_cache + fc * 16;
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && (lane & 7) < 4) {
      const int k = lane & 7, tk = gbase + 16 * k;
      const int sg = seg_of(tl), pos = pos_of(tl) + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * QS)) * TILE + 4 * gbase + k), p.page_table + (size_t)sb[sg] * p.max_pages + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto fast_tile = [&](int tl) {
    const int sg = seg_of(tl), base = pos_of(tl);
    return p.page_shift == 0 && base + TILE <= min(ss[sg], maxpos) && base + TILE <= pend_of(sg);
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = ring_u + (tl % QS) * QSLOT, vst = kst + 2 * KT_BYTES;
      const int sg = seg_of(tl), base = pos_of(tl), s = ss[sg], p1 = pend_of(sg);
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
        const uint8_t* nkv = newkv + sg * L * 256;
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
            const uint4 nk = reinterpret_cast<const uint4*>(nkv + (pos - s) * 256)[fc];
            const uint4 nv = reinterpret_cast<const uint4*>(nkv + (pos - s) * 256)[8 + fc];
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

  constexpr int QIDX = 14;
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (is_gather) {
    asm volatile("bar.sync 4, 128;\n" ::: "memory");   // barrier inits seen by the warpgroup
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
    named_bar(5, 512);
    #pragma unroll 1
    for (int k = 0; k < nseg; k++) {
      const uint8_t* qs = k ? qstg1 : vtp;
      const bool hn = hasnew_of(k);
      #pragma unroll 1
      for (int r0 = 0; r0 < NQ + (hn ? NKV : 0); r0 += 512 / 8) {
        const int r = r0 + (tid >> 3), u = tid & 7;
        const bool isq = r < NQ, act = r < NQ + (hn ? NKV : 0);
        int j = 0, kind = 0, hh = 0, i = 0;
        if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
        else { const int rr = r - NQ; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
        const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qs + r * 128 : kvstg + (k * NKV + r - NQ) * 128) + u * 16)
                             : make_uint4(0, 0, 0, 0);
        float x[8];
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
        #pragma unroll
        for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
        float ssq = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; e++) ssq = fmaf(x[e], x[e], ssq);
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 4);
        if (!act) continue;
        if (kind != 2) {
          const float rn = rsqrtf(ssq * (1.f / 64.f) + 1e-5f);
          #pragma unroll
          for (int e = 0; e < 8; e++) x[e] *= rn;
        }
        const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
        uint2 w2;
        w2.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
        w2.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
        if (isq) {
          const int qoff = (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8;
          *reinterpret_cast<uint2*>(Q8 + k * QPL * 2 * 64 * 64 + qoff) = w2;
          if (PQ) *reinterpret_cast<uint2*>(Q8 + k * QPL * 2 * 64 * 64 + 2 * 64 * 64 + qoff)
                      = make_uint2(resid4_e4m3(x[0], x[1], x[2], x[3], w2.x), resid4_e4m3(x[4], x[5], x[6], x[7], w2.y));
        } else {
          *reinterpret_cast<uint2*>(newkv + k * L * 256 + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w2;
          const long long crow = scl[k * L + j];
          *reinterpret_cast<uint2*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + hh * 64 + u * 8) = w2;
        }
      }
    }
  }
  named_bar(1, NTQ);    // the segment-0 q staging (in the V^T buffers) is consumed
  for (int k = tid; k < 4 * 32; k += NTQ)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();

  if (is_gather) {
    if (CREG == 112) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    // the new rows of the prologue's tiles (gathered before the prologue produced them)
    #pragma unroll 1
    for (int tl = 0; tl < min(ntiles, QPD); tl++) {
      const int sg = seg_of(tl), s = ss[sg], p1 = pend_of(sg), base = pos_of(tl);
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        const int tk = gbase + 16 * k, pos = base + tk;
        if (pos >= s && pos < s + L && pos < p1) {
          *reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + so(k)) = reinterpret_cast<const uint4*>(newkv + sg * L * 256 + (pos - s) * 256)[fc];
          *reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + 2 * KT_BYTES + so(k)) = reinterpret_cast<const uint4*>(newkv + sg * L * 256 + (pos - s) * 256)[8 + fc];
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
    #pragma unroll 1
    for (int tl = QPD; tl < ntiles; tl++) {
      if (tl >= QS) mbar_wait_cta(empty0 + 8 * ((tl - QS) % QS), ((tl - QS) / QS) & 1);
      if (tl >= QD) mbar_wait_cta(full0 + 8 * ((tl - QD) % QS), ((tl - QD) / QS) & 1);
      mbar_wait_cta(idxb0 + 8 * (tl % (2 * QS)), (tl / (2 * QS)) & 1);
      const bool fast = fast_tile(tl);
      issue_gather(tl, true);
      cp_commit();
      if (fast) cp_async_arrive(full0 + 8 * (tl % QS));
      else { cp_wait<0>(); mbar_arrive(full0 + 8 * (tl % QS)); }
      if (tl + QIDX - QPD < ntiles) {
        issue_idx(tl + QIDX - QPD);
        cp_commit();
        cp_async_arrive(idxb0 + 8 * ((tl + QIDX - QPD) % (2 * QS)));
      }
    }
    cp_wait<0>();
    named_bar(14, NTQ);
    asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n" ::: "memory");
    return;
  }
  if (CREG == 112) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
  named_arrive(14, NTQ);
  // ---- 3c. consumers: warpgroup w = (head h, parity par) takes head h of the CTA's tiles par, par + 2, ...
  const int w = __shfl_sync(0xffffffffu, warp_id >> 2, 0);
  const int h = w >> 1, par = w & 1, cwp = warp_id & 3, wtid = tid & 127;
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
  float m[2] = {-INFINITY, -INFINITY};
  float sa[32];
  uint32_t pr[2][4];
  auto issue_qk = [&](int it) {
    if (it < ntiles) mbar_wait_cta(full0 + 8 * (it % QS), (it / QS) & 1);
    fence_async_smem();
    const uint64_t dq = desc_sw64(smem_u32(Q8 + (it < ntiles ? seg_of(it) : 0) * QPL * 2 * 64 * 64 + h * KT_BYTES));
    const uint64_t dk = desc_sw64(ring_u + (it % QS) * QSLOT + h * KT_BYTES);
    fence_f(sa);
    wg_fence();
    wgmma_ss_n64(sa, dq, dk, 0);
    wgmma_ss_n64(sa, dq + 2, dk + 2, 1);
    if (PQ) {
      wgmma_ss_n64(sa, dq + 512, dk, 1);
      wgmma_ss_n64(sa, dq + 514, dk + 2, 1);
    }
  };
  // this warpgroup's partial for segment k (if it took tiles there) into request sb[k]'s accumulator, then its arrival;
  // the (request, head)'s last arrival normalizes the head's 64 rows
  auto push_seg = [&](int k, bool had) {
    const int b = sb[k];
    if (had) {
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float sc = (m[hf] == -INFINITY) ? 0.f : ex2(m[hf]);
        const int row = (2 * cwp + hf) * 16 + h * 8 + g;
        float* ga = p.gpart + ((size_t)b * ROWS + row) * PSTR;
        #pragma unroll
        for (int mm = 0; mm < 4; mm++)
          red_add_v4(ga + 16 * mm + 4 * t, o[8 * mm + 2 * hf] * sc, o[8 * mm + 4 + 2 * hf] * sc, o[8 * mm + 1 + 2 * hf] * sc, o[8 * mm + 5 + 2 * hf] * sc);
        if (t == 0) red_add_f32(ga + 64, o[32 + 2 * hf] * sc);
      }
    }
    named_bar(8 + w, 128);
    if (wtid == 0) {
      int old;
      asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(p.counter + b * 2 + h) : "memory");
      const int last = old == 2 * snp[k] - 1;
      if (last) p.counter[b * 2 + h] = 0;
      s_last[w] = last;
    }
    named_bar(8 + w, 128);
    if (s_last[w]) {
      // 64 rows (token j, head 8h + i) of the head: 8 lanes per row, 4 rows per thread, every load in flight
      const int d8 = wtid & 7, rr = wtid >> 3;
      float acc[4][8], lt[4];
      #pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const int ri = rr + 16 * q4, row = (ri >> 3) * 16 + h * 8 + (ri & 7);
        float* ga = p.gpart + ((size_t)b * ROWS + row) * PSTR;
        const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
        lt[q4] = __ldcg(ga + 64);
        acc[q4][0] = a0.x; acc[q4][1] = a0.y; acc[q4][2] = a0.z; acc[q4][3] = a0.w;
        acc[q4][4] = a1.x; acc[q4][5] = a1.y; acc[q4][6] = a1.z; acc[q4][7] = a1.w;
      }
      #pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const int ri = rr + 16 * q4, j = ri >> 3, i = ri & 7, row = j * 16 + h * 8 + i;
        float* ga = p.gpart + ((size_t)b * ROWS + row) * PSTR;
        reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
        reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (d8 == 0) ga[64] = 0.f;
        const uint4 gv = *reinterpret_cast<const uint4*>(p.qkv + ((size_t)b * L + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (h * 8 + i) * 64 + 8 * d8);
        finalize_row8(p, lt[q4], acc[q4], vs, gv, (size_t)b * L + j, h * 8 + i, d8, true);
      }
    }
  };
  issue_qk(par);
  wg_commit();
  wg_wait0();
  int cur = seg_of(par);
  bool had = false;
  unsigned pushed = 0;
  #pragma unroll 1
  for (int it = par; it < ntiles; it += 2) {
    const int sg = seg_of(it);
    if (sg != cur) {   // the warpgroup moves to the next segment: push the previous one, restart the softmax state
      push_seg(cur, had);
      pushed |= 1u << cur;
      #pragma unroll
      for (int i = 0; i < 36; i++) o[i] = 0.f;
      m[0] = m[1] = -INFINITY;
      cur = sg;
    }
    had = true;
    {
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
    const int pos0 = pos_of(it), s = ss[sg], p1 = pend_of(sg);
    if (pos0 + TILE > min(p1, s + 1)) {
      #pragma unroll
      for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const int kp = pos0 + 8 * i + 2 * t + (e & 1);
          const int j = 2 * cwp + (e >> 1);
          if (!(kp < p1 && kp <= s + j)) sa[4 * i + e] = -INFINITY;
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
      alpha[k] = (mn == m[k]) ? 1.f : ex2(m[k] - mn);
      m[k] = mn;
      nm[k] = (mn == -INFINITY) ? 0.f : OFFSET - mn;
    }
    float ea[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) ea[i] = ex2(fmaf(sa[i], cs, (i & 2) ? nm[1] : nm[0]));
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const float* d = ea + 16 * kk;
      pr[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]);
      pr[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);
      pr[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]);
      pr[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);
    }
    if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
      #pragma unroll
      for (int i = 0; i < 9; i++) {
        o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
        o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
      }
    }
    fence_async_smem();
    named_bar(8 + w, 128);
    if (wtid == 0) mbar_arrive(empty0 + 8 * (it % QS));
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
  if (ntiles > par) { push_seg(cur, had); pushed |= 1u << cur; }
  #pragma unroll 1
  for (int k = 0; k < nseg; k++)   // segments where this warpgroup took no tile still count their arrival
    if (!((pushed >> k) & 1)) push_seg(k, false);
  asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\n" ::: "memory");
}
