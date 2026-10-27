// ---------------------------------------------------------------- q_len 8, both KV heads per CTA, self-gathering
// Long full-attention key ranges (verify16/32 full): 512 threads = four one-head consumer warpgroups, WG w takes head
// h = w >> 1 of the tiles with parity w & 1 (as attn8q), but there is no gather warpgroup: every warpgroup gathers its
// tiles: the two warpgroups of a parity (heads 0, 1 of the same tiles) gather the full 128-byte K and V rows of their
// tiles together (half rows per head would double the DRAM accesses), S8D tiles ahead into the pair's (S8D + 1)-slot
// ring, with page-table entries 2 S8D tiles ahead. Per tile one cp.async group, one wait, one proxy fence and one
// 256-thread barrier of the pair; nothing between the pairs (a single gather warpgroup could not issue copies fast
// enough next to four consumers per SMSP).
constexpr int NTS = 512;
constexpr int S8D = 3;                         // a warpgroup's tiles in flight
constexpr int S8S = S8D + 1;                   // ring slots per parity pair (16 KB: K [2][64][64] | V [2][64][64], 64B-swizzled)
constexpr int S8E = 2 * S8D;                   // page-table entry slots per parity pair (64 ints): the prologue holds 2 S8D tiles
constexpr int S8SLOT = 4 * KT_BYTES;
__global__ void __launch_bounds__(NTS, 1) attn8s_kernel(Params p, int chunk) {
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;                                                  // [2][S8S][S8SLOT]
  uint8_t* vtp = ring + 2 * S8S * S8SLOT;                                // [4][72][64] e4m3 V^T + ones rows, per consumer
  int* idxr = reinterpret_cast<int*>(vtp + 4 * VT_BYTES);                // [2][S8E][64]
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * S8E * TILE);       // [QPL][2][64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + QPL * 2 * 64 * 64);         // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][256]
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // rx
  int* s_flag = reinterpret_cast<int*>(bars + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2);                   // [8] cache rows of the new tokens
  float* sinv = reinterpret_cast<float*>(scl + 8);                       // [32] RoPE inverse frequencies
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128]
  const int C = cluster_size();
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = gs + nmine_max * 128;                                  // [NKV][128] bf16
  uint8_t* qstg = vtp;                                                   // [NQ][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [2C][nmine_max][PSTR_H]

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
  const int row_bytes = p.Hkv * 64;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t rxbar = smem_u32(bars);

  // ---- 1. barrier (before any load: the transaction barrier the cluster pushes to), independent loads
  if (tid == 0) {
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
  }
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  cluster_arrive();
  for (int k = tid; k < (NQ + NKV) * 8; k += NTS) {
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
  for (int k = tid; k < nmine * 8; k += NTS) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    cp_async16(smem_u32(gs + ri * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8, 16);
  }
  cp_commit();                                                           // group P
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.K > 1 && tid == 32 && q == 0) {   // the group's accumulators and counters into L2
    l2_warm(p.gpart + (size_t)(b * p.ngrp + grp) * ROWS * PSTR, ROWS * PSTR * 4);
    l2_warm(p.counter + (b * p.ngrp + grp) * C, (uint32_t)(C * 4));
  }
  const int page_mask = (1 << p.page_shift) - 1;
  // full attention only (the host routes nothing else here): fixed chunks of positions
  const int p0 = q * chunk;
  int ntiles = (chunk + TILE - 1) / TILE;
  const int maxpos = p.max_pages << p.page_shift;

  // this warpgroup: head h, tiles par, par + 2, ... (warpgroup-local index i: tile par + 2i)
  const int w = __shfl_sync(0xffffffffu, warp_id >> 2, 0);
  const int h = w >> 1, par = w & 1, cwp = warp_id & 3, wtid = tid & 127;
  // gather role (pair thread gt = 128 h + wtid): chunk gc (16 bytes; head gc >> 2) of the 128-byte K and V rows of
  // tokens 2 kp, 2 kp + 1 of a tile; lanes gc < 2 load the page-table entry of token 2 kp + gc
  const int gt = h * 128 + wtid, gc = gt & 7, kp = gt >> 3;
  const uint32_t wring_u = smem_u32(ring) + par * S8S * S8SLOT;
  int* went = idxr + par * S8E * TILE;
  const uint8_t* kb_t = p.k_cache + grp * (HG * 64) + gc * 16;
  const uint8_t* vb_t = p.v_cache + grp * (HG * 64) + gc * 16;
  const uint32_t sw0 = (uint32_t)((gc >> 2) * KT_BYTES + (2 * kp) * 64 + (((gc & 3) ^ ((2 * kp >> 1) & 3)) << 4));   // token 2kp+1: + 64
  auto issue_ent = [&](int i) {   // page-table entries of warpgroup tile i
    const int tl = par + 2 * i;
    if (tl < ntiles && gc < 2) {
      const int pos = p0 + tl * TILE + 2 * kp + gc;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(went + (i % S8E) * TILE + 2 * kp + gc), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  int p1 = 0, s = 0;   // set after the length arrives
  auto issue_tile = [&](int i) {   // K and V half rows of warpgroup tile i (entries landed and visible)
    const int tl = par + 2 * i;
    if (tl >= ntiles) return;
    const uint32_t kst = wring_u + (i % S8S) * S8SLOT, vst = kst + 2 * KT_BYTES;
    const int2 en = *reinterpret_cast<const int2*>(went + (i % S8E) * TILE + 2 * kp);
    const int base = p0 + tl * TILE;
    if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && base + TILE <= p1) {
      const uint64_t o0 = (uint64_t)(uint32_t)en.x * (uint32_t)row_bytes, o1 = (uint64_t)(uint32_t)en.y * (uint32_t)row_bytes;
      cp_async16f(kst + sw0, kb_t + o0);
      cp_async16f(vst + sw0, vb_t + o0);
      cp_async16f(kst + sw0 + 64, kb_t + o1);
      cp_async16f(vst + sw0 + 64, vb_t + o1);
    } else {
      #pragma unroll
      for (int k = 0; k < 2; k++) {
        const int pos = base + 2 * kp + k;
        const uint32_t kd = kst + sw0 + 64 * k, vd = vst + sw0 + 64 * k;
        const uint32_t e = (uint32_t)(k ? en.y : en.x);
        if (pos < p1 && pos < s && pos < maxpos) {
          const uint64_t off = (uint64_t)((e << p.page_shift) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
          cp_async16f(kd, kb_t + off);
          cp_async16f(vd, vb_t + off);
        } else if (pos >= s && pos < s + L && pos < p1) {   // the block's new rows (prepared in the prologue)
          const uint4 nk = *reinterpret_cast<const uint4*>(newkv + (pos - s) * 256 + gc * 16);
          const uint4 nv = *reinterpret_cast<const uint4*>(newkv + (pos - s) * 256 + 128 + gc * 16);
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
        } else {   // past this CTA's keys: zeros
          asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
        }
      }
    }
  };
  // entries of the first S8D tiles (group E0), then of the next S8D (group E1): they need no length
  for (int i = 0; i < S8D; i++) issue_ent(i);
  cp_commit();                                                           // group E0
  for (int i = S8D; i < 2 * S8D; i++) issue_ent(i);
  cp_commit();                                                           // group E1

  // ---- 2. length, RoPE table, query/key/value rows
  s = __ldg(p.seq_lens + b);
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  p1 = min(p0 + chunk, s + L);
  ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  const bool has_new = p1 > s;
  cp_wait<2>();          // group P
  __syncthreads();
  if (p.rope) {
    for (int k = tid; k < L * 32; k += NTS) {
      const int j = k >> 5, i = k & 31;
      float sn, cn;
      sincosf((float)(s + j) * sinv[i], &sn, &cn);
      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
    __syncthreads();
  }
  #pragma unroll 1
  for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += NTS / 8) {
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
  __syncthreads();      // the q staging (overlapping the V^T buffers) is consumed; Q8, newkv ready
  for (int k = tid; k < 4 * 32; k += NTS)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  cp_wait<1>();         // group E0 (this thread's entries of the first tiles)
  fence_async_smem();   // Q8 and the ones rows are read by wgmma
  __syncthreads();      // everyone's entries of the first tiles visible

  // ---- 3. per warpgroup: the first S8D tiles (one group each), then the loop. Group order per thread: P, E0, E1,
  // T0 .. T(S8D-1), then per iteration i one group {tile i + S8D, entries of tile i + 2 S8D}: after committing
  // iteration i's group, wait_group S8D - 1 leaves tile i + 1 (and the entries of tile i + 1 + S8D) landed.
  const int ntw = (ntiles - par + 1) / 2;   // this warpgroup's tiles
  for (int i = 0; i < S8D; i++) { issue_tile(i); cp_commit(); }
  cp_wait<S8D - 1>();   // E1 and tile 0
  const int safe_hi = min(p1, s + 1);
  const uint64_t dq = desc_sw64(smem_u32(Q8 + h * KT_BYTES));
  const uint32_t vtw = smem_u32(vtp) + w * VT_BYTES;
  const uint64_t dvt = desc_sw64(vtw);
  uint32_t ldo0, sto0;   // transpose offsets of unit u = 2 cwp (u + 1: ldo + 1024, sto ^ 16), opaque
  {
    const int u = 2 * cwp, kb = 16 * (u & 3), cd = 2 * (u >> 2);
    const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
    const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
    ldo0 = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
    sto0 = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
    asm volatile("" : "+r"(ldo0), "+r"(sto0));
  }
  uint32_t qf[2][4];   // this warp's Q fragments (head h, rows 16cwp + g, +8)
  {
    const uint8_t* qh = Q8 + h * KT_BYTES;
    const int r0 = 16 * cwp + g, r1 = r0 + 8;
    #pragma unroll
    for (int kst = 0; kst < 2; kst++) {
      const int c0 = 2 * kst, c1 = 2 * kst + 1;
      qf[kst][0] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c0 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
      qf[kst][1] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c0 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
      qf[kst][2] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c1 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
      qf[kst][3] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c1 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
    }
  }
  float o[36];
  #pragma unroll
  for (int i = 0; i < 36; i++) o[i] = 0.f;
  float R[2] = {-320.f, -320.f};   // [row half] reference, eighths of a log2 unit (P' = 2^(S cs - R / 8 + OFFSET))
  const float cs8 = 8.f * cs;
  const uint32_t a8 = f16x2(cs8, cs8);
  uint32_t sh[16];
  uint32_t pr[2][4];
  const uint64_t dk0 = desc_sw64(wring_u + h * KT_BYTES);   // + slot * S8SLOT / 16
  auto issue_qk = [&](int sl) {   // Q.K^T of a landed, fenced slot
    const uint64_t dk = dk0 + (uint64_t)(sl * (S8SLOT >> 4));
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
  fence_async_smem();     // tile 0's copies (this thread's) -> async proxy
  named_bar(8 + par, 256);  // the pair's tile-0 copies and E1 entries landed and visible
  issue_qk(0);
  wg_commit();
  wg_wait0();
  const int lim = safe_hi - p0;
  const int it_mask = lim < 0 ? 0 : lim / TILE;   // masking from tile it_mask on (keys past min(p1, s + 1))
  #pragma unroll 1
  for (int i = 0; i < ntw; i++) {
    const int it = par + 2 * i, sl = i % S8S;
    issue_tile(i + S8D);          // its slot held tile i - 1 (both heads: Q.K^T waited, V read before the last barrier)
    issue_ent(i + 2 * S8D);       // its slot held tile i's entries (read three iterations ago)
    cp_commit();
    // V tile (64 keys x 64 dims) -> V^T (64 dim rows x 64 keys, K-major), keys in the S accumulator order: loads
    // first, permutes and stores after the softmax (the load latency hides behind it)
    uint32_t tv[2][4];
    {
      const uint32_t sV = wring_u + sl * S8SLOT + 2 * KT_BYTES + h * KT_BYTES;
      #pragma unroll
      for (int ui = 0; ui < 2; ui++)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 1024 * ui));
    }
    fence_u16(sh);
    const int pos0 = p0 + it * TILE;
    if (it >= it_mask) {   // masked keys -> f16 -inf
      #pragma unroll
      for (int ii = 0; ii < 8; ii++)
        #pragma unroll
        for (int r = 0; r < 2; r++) {
          const int kpos = pos0 + 8 * ii + 2 * t, j = 2 * cwp + r;
          const bool ok0 = kpos >= p0 && kpos < p1 && kpos <= s + j;
          const bool ok1 = kpos + 1 >= p0 && kpos + 1 < p1 && kpos + 1 <= s + j;
          const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
          sh[2 * ii + r] = (sh[2 * ii + r] & keep) | (0xfc00fc00u & ~keep);
        }
    }
    float alpha[2];
    softmax_h(sh, R, cs8, a8, pr, alpha);
    if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
      #pragma unroll
      for (int ii = 0; ii < 9; ii++) {
        o[4 * ii] *= alpha[0]; o[4 * ii + 1] *= alpha[0];
        o[4 * ii + 2] *= alpha[1]; o[4 * ii + 3] *= alpha[1];
      }
    }
    #pragma unroll
    for (int ui = 0; ui < 2; ui++) {
      const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
      const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
    }
    cp_wait<S8D - 1>();          // this thread's copies of tile i + 1 (and entries of tile i + 1 + S8D) landed
    fence_async_smem();          // V^T stores and tile i + 1's copies -> async proxy
    named_bar(8 + par, 256);     // the pair's V^T complete; tile i + 1 landed everywhere; slot i's V reads done
    fence_u4(pr[0]); fence_u4(pr[1]);
    fence_f(o);
    wg_fence();
    wgmma_n72(o, pr[0], dvt);
    wgmma_n72(o, pr[1], dvt + 2);
    issue_qk((i + 1) % S8S);     // a Q.K^T past the last tile is a dummy on a stale slot
    wg_commit();
    wg_wait0();
    fence_f(o);
    fence_u16(sh);
    fence_u4(pr[0]); fence_u4(pr[1]);
  }
  cp_wait<0>();
  // ---- 4. push partial rows: row (token 2*cwp + hf, head 8*h + g); 2 partials per row per CTA (one per parity).
  // Thread t holds dims 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g+8: +2).
  cluster_wait();
  {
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
      if (t == 0) st_async_v2(dst + 32 * 4, R[hf] * 0.125f, lt, bar);
    }
  }

  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters
  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTS / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const Part4 a = merge_rows_h(RX + (act ? ri : 0) * PSTR_H, (size_t)nmine_max * PSTR_H, 2 * C, d4);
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
  for (int r0 = 0; r0 < nmine; r0 += NTS / 8) {
    const int ri = r0 + (tid >> 3), d8 = tid & 7;
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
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
    finalize_row8(p, lt, ov, vs, gv, tok0 + (row >> 4), grp * 16 + (row & 15), d8, act);
  }
}

