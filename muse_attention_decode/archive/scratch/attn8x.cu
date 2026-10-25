// q_len 8, long full-attention ranges, both heads per CTA, XQA-style roles: warpgroup 0 gathers full K/V rows,
// warpgroup 1 writes V^T and runs P.V for both heads (A = P from shared memory), warpgroups 2 and 3 run Q.K^T and
// the softmax of one KV head each and store P (e4m3) to shared memory: the softmax warps never wait on P.V.
constexpr int XN = 4 * 128, X_ST = 8, X_NVL = 6, X_NVT = 2, X_NX = 3, X_PD = 5;
DEVI void wgmma_ss_n72(float (&d)[36], uint64_t da, uint64_t db) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
    "%36, %37, 1, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
    : "l"(da), "l"(db));
}
__global__ void __launch_bounds__(XN, 1) attn8x_kernel(Params p, int chunk) {
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* kring = smem;                                                 // [X_ST][2][64][64] e4m3, 64B-swizzled
  uint8_t* vland = kring + X_ST * KSTAGE;                                // [X_NVL][2][64][64] e4m3, 64B-swizzled
  uint8_t* vt = vland + X_NVL * KSTAGE;                                  // [X_NVT][2][72][64] e4m3 V^T + ones rows
  uint8_t* xp = vt + X_NVT * VTS;                                        // [X_NX][2][64][64] e4m3 P tiles, 64B-swizzled
  int* idxr = reinterpret_cast<int*>(xp + X_NX * KSTAGE);                // [2*X_ST][TILE]: entry 4*ftk + k = token ftk + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * X_ST * TILE);      // [2][64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + 2 * 64 * 64);               // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][256]
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // kfull, kempty [X_ST], vlfree [X_NVL], xfull, xempty [X_NX], rx
  constexpr int NBAR = 2 * X_ST + X_NVL + 2 * X_NX + 1;
  int* s_flag = reinterpret_cast<int*>(bars + NBAR);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + NBAR + 1);           // [8] cache rows of the new tokens
  float* sinv = reinterpret_cast<float*>(scl + 8);                       // [32] RoPE inverse frequencies
  float* xal = sinv + 32;                                                // [X_NX][2][64] rescale factors of a P tile's rows
  int* xfl = reinterpret_cast<int*>(xal + X_NX * 2 * 64);                // [X_NX][2][4] per-warp rescale flags
  float* mfin = reinterpret_cast<float*>(xfl + X_NX * 2 * 4);            // [2][64] final reference max per row
  uint8_t* gs = reinterpret_cast<uint8_t*>(mfin + 128);                  // [nmine][128]
  const int C = cluster_size();
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = gs + nmine_max * 128;                                  // [NKV][128] bf16
  uint8_t* qstg = vt;                                                    // [NQ][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [C][nmine_max][PSTR_H1]

  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;
  const int warp = wtid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
  const int row_bytes = p.Hkv * 64;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t kfull0 = smem_u32(bars), kempty0 = kfull0 + 8 * X_ST, vlfree0 = kempty0 + 8 * X_ST;
  const uint32_t xfull0 = vlfree0 + 8 * X_NVL, xempty0 = xfull0 + 8 * X_NX, rxbar = xempty0 + 8 * X_NX;

  // ---- 1. independent loads, barriers
  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (tid == 0) {
    for (int i = 0; i < X_ST; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(kempty0 + 8 * i, 8); }
    for (int i = 0; i < X_NVL; i++) mbar_init(vlfree0 + 8 * i, 4);
    for (int i = 0; i < X_NX; i++) { mbar_init(xfull0 + 8 * i, 8); mbar_init(xempty0 + 8 * i, 4); }
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }
  cluster_arrive();
  for (int k = tid; k < (NQ + NKV) * 8; k += XN) {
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
  for (int k = tid; k < nmine * 8; k += XN) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    cp_async16(smem_u32(gs + ri * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8, 16);
  }
  cp_commit();
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.pt_prefetch) {
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * XN + tid; k < nl; k += nparts * XN)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  const int page_mask = (1 << p.page_shift) - 1;
  int p0, p1 = 0, ntiles;
  if (p.window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {
    // cached keys [lo, s) in whole tiles per CTA; the last CTA also takes the block's new keys
    const int lo = max(0, s - p.window + 1);
    const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(lo + q * per, s);
    p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  // Sliding window: a last tile holding only the block's new keys (K/V made by the prologue, no gather)
  // goes first, while the gathered tiles are still in flight.
  const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.max_pages << p.page_shift;
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);
  const uint8_t* vbase = p.v_cache + grp * (HG * 64);
  const uint32_t kring_u = smem_u32(kring), vland_u = smem_u32(vland), vt_u = smem_u32(vt);
  // producer-side helpers (warpgroup 0 only, wtid in 0..127). Thread (warp w, lane l) owns 16-byte
  // chunk fc = l & 7 of the K and V rows of tokens ftk + 16k, k = 0..3 (ftk = 4w + (l >> 3)): it gathers
  // them and converts its own V chunks; lane 8 * (l >> 3) + k of the same warp loads their page-table
  // entries (4 consecutive ints per ftk, so one broadcast 16-byte load fetches all four).
  const int fc = lane & 7, ftk = 4 * warp + (lane >> 3);
  uint32_t so[4];   // swizzled offset of this thread's chunk of token ftk + 16k inside a K (or landed V) stage
  #pragma unroll
  for (int k = 0; k < 4; k++) {
    const int tk = ftk + 16 * k;
    so[k] = (fc >> 2) * KT_BYTES + tk * 64 + (((fc & 3) ^ ((tk >> 1) & 3)) << 4);
  }
  const uint8_t* kb_t = kbase + fc * 16;
  const uint8_t* vb_t = vbase + fc * 16;
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && (lane & 7) < 4) {
      const int k = lane & 7, tk = ftk + 16 * k;
      const int pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * X_ST)) * TILE + 4 * ftk + k), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = kring_u + (tl % X_ST) * KSTAGE, vst = vland_u + (tl % X_NVL) * KSTAGE;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      const int4 r4 = *reinterpret_cast<const int4*>(idxr + (tl % (2 * X_ST)) * TILE + 4 * ftk);
      const uint32_t r[4] = {(uint32_t)r4.x, (uint32_t)r4.y, (uint32_t)r4.z, (uint32_t)r4.w};
      if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so[k], kb_t + off);
          cp_async16f(vst + so[k], vb_t + off);
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = base + tk;
          const uint32_t kd = kst + so[k], vd = vst + so[k];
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
          } else {   // past this CTA's keys: zeros (plain stores: a zero-byte cp.async still waits on memory)
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
          }
        }
      }
    }
  };

  // ---- 2. page-table entries; RoPE table and the query/key/value rows
  if (wg == 0) {
    for (int tl = 0; tl < 2 * X_PD; tl++) issue_idx(tl);
  }
  cp_commit();
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  ntiles += ntiles & 1;   // the consumers step two tiles per loop trip (a padding tile is zero-filled and masked)
  const bool has_new = p1 > s;
  cp_wait<1>();
  __syncthreads();
  if (wg == 0) {
    cp_wait<0>();
    __syncwarp();
    for (int tl = 0; tl < X_PD; tl++) { issue_gather(tl, false); cp_commit(); }
  } else {
    if (p.rope) {
      for (int k = tid - 128; k < L * 32; k += XN - 128) {
        const int j = k >> 5, i = k & 31;
        float sn, cn;
        sincosf((float)(s + j) * sinv[i], &sn, &cn);
        sct[2 * k] = cn;
        sct[2 * k + 1] = sn;
      }
      named_bar(2, XN - 128);
    }
    #pragma unroll 1
    for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += (XN - 128) / 8) {
      const int r = r0 + ((tid - 128) >> 3), u = tid & 7;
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
      uint2 w;
      w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
      w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
      if (isq) {
        *reinterpret_cast<uint2*>(Q8 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w;
      } else {
        *reinterpret_cast<uint2*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w;
        if (p1 == s + L) {
          const long long crow = scl[j];
          *reinterpret_cast<uint2*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64 + u * 8) = w;
        }
      }
    }
  }
  named_bar(1, XN);    // the q staging (overlapping the V^T ring) is consumed
  for (int k = tid; k < X_NVT * 2 * 32; k += XN)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();

  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    // ---- 3g. gatherer: K and V rows of both heads X_PD tiles ahead. A K slot is regathered once both
    // softmax warpgroups' Q.K^T of its tile finished, a V landing slot once warpgroup 1 transposed it.
    if (has_new) {
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, X_PD); tl++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(kring + (tl % X_ST) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(vland + (tl % X_NVL) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<X_PD - 1>();
      fence_async_smem();
      named_bar(1, 128);
      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % X_ST));
      const int nx = it + X_PD;
      if (nx < ntiles) {
        if (nx >= X_ST) mbar_wait_cta(kempty0 + 8 * (nx % X_ST), ((nx - X_ST) / X_ST) & 1);
        if (nx >= X_NVL) mbar_wait_cta(vlfree0 + 8 * (nx % X_NVL), ((nx - X_NVL) / X_NVL) & 1);
      }
      issue_gather(nx, true);
      issue_idx(it + 2 * X_PD);
      cp_commit();
    }
    cp_wait<0>();
    asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\n" ::: "memory");
  } else if (wg == 1) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
    // ---- 3v. V^T + P.V warpgroup: V tile it of both heads -> V^T (ldmatrix.trans + prmt + stmatrix, keys in the S
    // accumulator's order inside each 16-key group), then O += P(it) V(it) for both heads with A = P from shared
    // memory (stored by the softmax warpgroups). A tile whose reference max moved first rescales its rows of O.
    // Rows 16*warp + g (+8): token 2*warp (+1), head g of the KV head's group (same rows as the softmax warps).
    uint32_t ldo[2], sto[2];
    #pragma unroll
    for (int ui = 0; ui < 2; ui++) {
      const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      ldo[ui] = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      sto[ui] = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
    }
    const uint32_t xp_u = smem_u32(xp);
    float oa[36], ob[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) { oa[i] = 0.f; ob[i] = 0.f; }
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      mbar_wait_cta(kfull0 + 8 * (it % X_ST), (it / X_ST) & 1);   // V landing of tile it complete
      const uint32_t sV = vland_u + (it % X_NVL) * KSTAGE, sVt = vt_u + (it % X_NVT) * VTS;
      #pragma unroll
      for (int hh = 0; hh < 2; hh++)
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + hh * KT_BYTES + ldo[ui]));
          const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
          const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(sVt + hh * VT_BYTES + sto[ui]), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
        }
      fence_async_smem();   // V^T is read by wgmma (async proxy)
      __syncwarp();
      if (lane == 0) mbar_arrive(vlfree0 + 8 * (it % X_NVL));
      named_bar(3, 128);    // the whole V^T tile written
      const int slot = it % X_NX;
      mbar_wait_cta(xfull0 + 8 * slot, (it / X_NX) & 1);   // both heads' P (and rescale factors) stored
      const int fa = xfl[(slot * 2) * 4 + warp], fb = xfl[(slot * 2 + 1) * 4 + warp];
      if (fa | fb) {
        if (fa) {
          const float a0 = xal[(slot * 2) * 64 + 16 * warp + g], a1 = xal[(slot * 2) * 64 + 16 * warp + g + 8];
          #pragma unroll
          for (int i = 0; i < 9; i++) { oa[4 * i] *= a0; oa[4 * i + 1] *= a0; oa[4 * i + 2] *= a1; oa[4 * i + 3] *= a1; }
        }
        if (fb) {
          const float b0 = xal[(slot * 2 + 1) * 64 + 16 * warp + g], b1 = xal[(slot * 2 + 1) * 64 + 16 * warp + g + 8];
          #pragma unroll
          for (int i = 0; i < 9; i++) { ob[4 * i] *= b0; ob[4 * i + 1] *= b0; ob[4 * i + 2] *= b1; ob[4 * i + 3] *= b1; }
        }
      }
      const uint64_t dxa = desc_sw64(xp_u + slot * KSTAGE), dxb = desc_sw64(xp_u + slot * KSTAGE + KT_BYTES);
      const uint64_t dva = desc_sw64(sVt), dvb = desc_sw64(sVt + VT_BYTES);
      fence_f(oa);
      fence_f(ob);
      wg_fence();
      wgmma_ss_n72(oa, dxa, dva);
      wgmma_ss_n72(oa, dxa + 2, dva + 2);
      wgmma_ss_n72(ob, dxb, dvb);
      wgmma_ss_n72(ob, dxb + 2, dvb + 2);
      wg_commit();
      wg_wait0();
      fence_f(oa);
      fence_f(ob);
      if (lane == 0) mbar_arrive(xempty0 + 8 * slot);   // P slot and V^T slot free
    }
    // ---- 4v. push rows (token 2*warp + hf, head 8*hh + g) -> CTA row % C (pairs of threads trade halves: 16-byte
    // stores), with the softmax warpgroups' final reference max of each row
    named_bar(4, 384);
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);
    #pragma unroll
    for (int hh = 0; hh < 2; hh++)
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float* o = hh ? ob : oa;
        const float mrow = mfin[hh * 64 + 16 * warp + 8 * hf + g];
        const float lt = o[32 + 2 * hf];
        const float inv = lt > 0.f ? rcp_approx(lt) : 0.f;
        uint32_t x[4][2];
        #pragma unroll
        for (int mm = 0; mm < 4; mm++) {
          x[mm][0] = h2u(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
          x[mm][1] = h2u(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
        }
        const bool odd = t & 1;
        const int row = (2 * warp + hf) * 16 + hh * 8 + g;
        const int d = row % C, ri = row / C;
        const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR_H1) * 4, d);
        const uint32_t bar = map_rank(rxbar, d);
        #pragma unroll
        for (int kq = 0; kq < 2; kq++) {
          const uint32_t g0 = odd ? x[2 * kq][0] : x[2 * kq + 1][0], g1 = odd ? x[2 * kq][1] : x[2 * kq + 1][1];
          const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
          const uint32_t k0 = odd ? x[2 * kq + 1][0] : x[2 * kq][0], k1 = odd ? x[2 * kq + 1][1] : x[2 * kq][1];
          const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
          st_async_v4u(dst + (16 * (2 * kq + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
        }
        if (t == 0) st_async_v2(dst + 32 * 4, mrow, lt, bar);
      }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 128;\n" ::: "memory");
  } else {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 120;\n" ::: "memory");
    // ---- 3s. softmax warpgroups: warpgroup 2 + hh takes KV head hh. Q.K^T of tile it + 1 runs during the softmax of
    // tile it (S double-buffered, two-tile loop trips, ntiles even). P' = 2^(S*cs - m + OFFSET) with a reference
    // max m per row: the exps start right away; the tile max, computed alongside, only checks m (a score above
    // m + TAU raises m and recomputes the tile; warpgroup 1 rescales O with the stored factors).
    const int hh = __shfl_sync(0xffffffffu, wg - 2, 0);
    const uint64_t dq = desc_sw64(smem_u32(Q8 + hh * KT_BYTES));
    const uint32_t xp_u = smem_u32(xp) + hh * KT_BYTES;
    uint32_t stp[2];   // stmatrix row address of this lane: rows 16*warp + (lane&7) (+8), 16-byte chunk 2*kk + (lane>>4)
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const int rr = 16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1), cc = 2 * kk + (lane >> 4);
      stp[kk] = rr * 64 + ((cc ^ ((rr >> 1) & 3)) << 4);
    }
    constexpr float TAU = 0.75f;
    float m[2] = {-INFINITY, -INFINITY};
    float sA[32], sB[32];
    uint32_t pa[2][4];
    auto issue_qk = [&](float (&sd)[32], int it) {
      const uint64_t dk = desc_sw64(kring_u + (it % X_ST) * KSTAGE + hh * KT_BYTES);
      fence_f(sd);
      wg_fence();
      wgmma_ss_n64(sd, dq, dk, 0);
      wgmma_ss_n64(sd, dq + 2, dk + 2, 1);
    };
    auto exp_pack = [&](const float (&sc)[32]) {
      const float nm0 = (m[0] == -INFINITY) ? 0.f : OFFSET - m[0], nm1 = (m[1] == -INFINITY) ? 0.f : OFFSET - m[1];
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        float e[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) e[i] = ex2(fmaf(sc[16 * kk + i], cs, (i & 2) ? nm1 : nm0));
        pa[kk][0] = pack4_e4m3(e[0], e[1], e[4], e[5]);
        pa[kk][1] = pack4_e4m3(e[2], e[3], e[6], e[7]);
        pa[kk][2] = pack4_e4m3(e[8], e[9], e[12], e[13]);
        pa[kk][3] = pack4_e4m3(e[10], e[11], e[14], e[15]);
      }
    };
    auto step = [&](float (&sc)[32], float (&sn)[32], int it) {
      if (it + 1 < ntiles) mbar_wait_cta(kfull0 + 8 * ((it + 1) % X_ST), ((it + 1) / X_ST) & 1);
      issue_qk(sn, it + 1);
      wg_commit();
      fence_f(sc);
      const int pos0 = p0 + ptile(it) * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const int kp = pos0 + 8 * i + 2 * t + (e & 1);
            const int j = 2 * warp + (e >> 1);
            const bool ok = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            if (!ok) sc[4 * i + e] = -INFINITY;
          }
      }
      exp_pack(sc);
      float mx[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) v[i] = fmaxf(sc[4 * i + 2 * hf], sc[4 * i + 2 * hf + 1]);
        #pragma unroll
        for (int w = 4; w >= 1; w >>= 1)
          #pragma unroll
          for (int i = 0; i < w; i++) v[i] = fmaxf(v[i], v[i + w]);
        float x = fmaxf(v[0], __shfl_xor_sync(0xffffffffu, v[0], 1));
        mx[hf] = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2)) * cs;
      }
      const bool resc = __any_sync(0xffffffffu, mx[0] > m[0] + TAU || mx[1] > m[1] + TAU);
      float alpha[2] = {1.f, 1.f};
      if (resc) {
        #pragma unroll
        for (int hf = 0; hf < 2; hf++) {
          const float mn = fmaxf(m[hf], mx[hf]);
          alpha[hf] = (mn == m[hf]) ? 1.f : ex2(m[hf] - mn);   // m = -inf, mn finite -> 0
          m[hf] = mn;
        }
        exp_pack(sc);
      }
      const int slot = it % X_NX;
      if (it >= X_NX) mbar_wait_cta(xempty0 + 8 * slot, ((it - X_NX) / X_NX) & 1);   // warpgroup 1 done with the slot
      const uint32_t xs = xp_u + slot * KSTAGE;
      #pragma unroll
      for (int kk = 0; kk < 2; kk++)
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(xs + stp[kk]), "r"(pa[kk][0]), "r"(pa[kk][1]), "r"(pa[kk][2]), "r"(pa[kk][3]) : "memory");
      if (resc && t == 0) {
        xal[(slot * 2 + hh) * 64 + 16 * warp + g] = alpha[0];
        xal[(slot * 2 + hh) * 64 + 16 * warp + g + 8] = alpha[1];
      }
      if (lane == 0) xfl[(slot * 2 + hh) * 4 + warp] = resc ? 1 : 0;
      fence_async_smem();   // P is read by wgmma (async proxy)
      __syncwarp();
      if (lane == 0) mbar_arrive(xfull0 + 8 * slot);
      wg_wait0();           // Q.K^T(it + 1) done (it had the whole softmax to run)
      fence_f(sn);
      if (it + 1 < ntiles && lane == 0) mbar_arrive(kempty0 + 8 * ((it + 1) % X_ST));
    };
    if (ntiles > 0) mbar_wait_cta(kfull0, 0);
    issue_qk(sA, 0);
    wg_commit();
    wg_wait0();
    fence_f(sA);
    if (ntiles > 0 && lane == 0) mbar_arrive(kempty0);
    #pragma unroll 1
    for (int it = 0; it < ntiles; it += 2) {
      step(sA, sB, it);
      step(sB, sA, it + 1);
    }
    if (t == 0) {
      mfin[hh * 64 + 16 * warp + g] = m[0];
      mfin[hh * 64 + 16 * warp + g + 8] = m[1];
    }
    named_bar(4, 384);
    asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\n" ::: "memory");
  }
  if (wg != 1) cluster_wait();

  // ---- 5. merge this CTA's rows (C partials each): C > 4: one warp per row; C <= 4: 8 lanes per row
  mbar_wait(rxbar, 0);
  if (C > 4) {
    const int d8 = lane & 7, gsub = lane >> 3;
    #pragma unroll 1
    for (int ri = tid >> 5; ri < nmine; ri += XN / 32) {
      const int row = rank + C * ri;
      const float* rows = RX + ri * PSTR_H1;
      const size_t rstr = (size_t)nmine_max * PSTR_H1;
      float2 ml[4];
      uint4 hv[4];
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        const int kk = gsub + 4 * u;
        if (kk < C) {
          ml[u] = *reinterpret_cast<const float2*>(rows + kk * rstr + 32);
          hv[u] = reinterpret_cast<const uint4*>(rows + kk * rstr)[d8];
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
      #pragma unroll
      for (int sh = 8; sh <= 16; sh <<= 1) {
        const float M2 = __shfl_xor_sync(0xffffffffu, M, sh), l2 = __shfl_xor_sync(0xffffffffu, lsum, sh);
        const float mm = fmaxf(M, M2);
        const float wa = (M == -INFINITY) ? 0.f : ex2(M - mm), wb = (M2 == -INFINITY) ? 0.f : ex2(M2 - mm);
        lsum = lsum * wa + l2 * wb;
        #pragma unroll
        for (int e = 0; e < 8; e++) acc[e] = acc[e] * wa + __shfl_xor_sync(0xffffffffu, acc[e], sh) * wb;
        M = mm;
      }
      out_row8(p, M, lsum, acc, vs, gs + ri * 128, tok0 + (row >> 4), grp * 16 + (row & 15), d8, gsub == 0,
               p.gpart + ((size_t)((b * p.ngrp + grp) * p.K + kc) * ROWS + row) * PSTR);
    }
  } else {
    const int d8 = tid & 7;
    #pragma unroll 1
    for (int ri0 = 0; ri0 < nmine; ri0 += XN / 8) {
      const int ri = ri0 + (tid >> 3);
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
      out_row8(p, M, lsum, acc, vs, gs + (act ? ri : 0) * 128, tok0 + (row >> 4), grp * 16 + (row & 15), d8, act,
               p.gpart + ((size_t)((b * p.ngrp + grp) * p.K + kc) * ROWS + row) * PSTR);
    }
  }
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);
  __syncthreads();
  if (s_flag[0] == 0) return;
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += XN / 16) {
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

