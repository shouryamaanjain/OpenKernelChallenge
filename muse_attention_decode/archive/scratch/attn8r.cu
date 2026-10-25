// One merged output row, 8 dims per lane (d8: the lane's 8-dim block; the 8 lanes of a row are consecutive).
// K == 1: normalize, rms norm over the 64 dims x sigmoid(gate) -> bf16; K > 1: the cluster's partial
// (unnormalized sums, max, row sum) -> global memory for the request's last cluster. All 8 lanes call it.
DEVI void out_row8(const Params& p, float M, float lsum, float* acc, float vs, const uint8_t* grow, size_t tok,
                   int qh, int d8, bool act, float* gp) {
  if (p.K == 1) {
    const float inv = vs * rcp_approx(lsum);
    float ss = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (act) {
      const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const uint4 gv = *reinterpret_cast<const uint4*>(grow + d8 * 16);
      const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
      uint32_t ov[4];
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[e]));
        const float s0 = rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)), s1 = rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y));
        __nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * s0, acc[2 * e + 1] * rr * s1);
        ov[e] = *reinterpret_cast<uint32_t*>(&ob);
      }
      *reinterpret_cast<uint4*>(p.out + tok * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
    }
  } else if (act) {
    reinterpret_cast<float4*>(gp)[2 * d8] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    reinterpret_cast<float4*>(gp)[2 * d8 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (d8 == 0) { gp[64] = M; gp[65] = lsum; }
  }
}

// q_len 8, long full-attention ranges, both heads per CTA: warpgroup 0 gathers full K/V rows, warpgroup 1
// writes V^T tiles, warpgroups 2..5 take one KV head each (2 + hh, 4 + hh), the two pairs alternate tiles: two
// consumer warps per SMSP exp at any time while the other pair waits on its wgmmas.
constexpr int RN = 6 * 128, R_ST = 8, R_NVL = 8, R_NVT = 4, R_PD = 6;
__global__ void __launch_bounds__(RN, 1) attn8r_kernel(Params p, int chunk) {
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* kring = smem;                                                 // [R_ST][2][64][64] e4m3, 64B-swizzled
  uint8_t* vland = kring + R_ST * KSTAGE;                                // [R_NVL][2][64][64] e4m3, 64B-swizzled
  uint8_t* vt = vland + R_NVL * KSTAGE;                                  // [R_NVT][2][72][64] e4m3 V^T + ones rows
  int* idxr = reinterpret_cast<int*>(vt + R_NVT * VTS);                  // [2*R_ST][TILE]: entry 4*ftk + k = token ftk + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * R_ST * TILE);      // [2][64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + 2 * 64 * 64);               // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][256]
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // kfull, kempty [R_ST], vlfree [R_NVL], vtfull, vtempty [R_NVT], rx
  constexpr int NBAR = 2 * R_ST + R_NVL + 2 * R_NVT + 1;
  int* s_flag = reinterpret_cast<int*>(bars + NBAR);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + NBAR + 1);           // [8] cache rows of the new tokens
  float* sinv = reinterpret_cast<float*>(scl + 8);                       // [32] RoPE inverse frequencies
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128]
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
  const uint32_t kfull0 = smem_u32(bars), kempty0 = kfull0 + 8 * R_ST, vlfree0 = kempty0 + 8 * R_ST;
  const uint32_t vtfull0 = vlfree0 + 8 * R_NVL, vtempty0 = vtfull0 + 8 * R_NVT, rxbar = vtempty0 + 8 * R_NVT;

  // ---- 1. independent loads, barriers
  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (tid == 0) {
    for (int i = 0; i < R_ST; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(kempty0 + 8 * i, 8); }
    for (int i = 0; i < R_NVL; i++) mbar_init(vlfree0 + 8 * i, 4);
    for (int i = 0; i < R_NVT; i++) { mbar_init(vtfull0 + 8 * i, 4); mbar_init(vtempty0 + 8 * i, 8); }
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }
  cluster_arrive();
  for (int k = tid; k < (NQ + NKV) * 8; k += RN) {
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
  for (int k = tid; k < nmine * 8; k += RN) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    cp_async16(smem_u32(gs + ri * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8, 16);
  }
  cp_commit();
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.pt_prefetch) {
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * RN + tid; k < nl; k += nparts * RN)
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
      cp_async4(smem_u32(idxr + (tl % (2 * R_ST)) * TILE + 4 * ftk + k), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = kring_u + (tl % R_ST) * KSTAGE, vst = vland_u + (tl % R_NVL) * KSTAGE;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      const int4 r4 = *reinterpret_cast<const int4*>(idxr + (tl % (2 * R_ST)) * TILE + 4 * ftk);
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
    for (int tl = 0; tl < 2 * R_PD; tl++) issue_idx(tl);
  }
  cp_commit();
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;
  cp_wait<1>();
  __syncthreads();
  if (wg == 0) {
    cp_wait<0>();
    __syncwarp();
    for (int tl = 0; tl < R_PD; tl++) { issue_gather(tl, false); cp_commit(); }
  } else {
    if (p.rope) {
      for (int k = tid - 128; k < L * 32; k += RN - 128) {
        const int j = k >> 5, i = k & 31;
        float sn, cn;
        sincosf((float)(s + j) * sinv[i], &sn, &cn);
        sct[2 * k] = cn;
        sct[2 * k + 1] = sn;
      }
      named_bar(2, RN - 128);
    }
    #pragma unroll 1
    for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += (RN - 128) / 8) {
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
  named_bar(1, RN);    // the q staging (overlapping the V^T ring) is consumed
  for (int k = tid; k < R_NVT * 2 * 32; k += RN)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();

  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    // ---- 3g. gatherer: K and V rows of both heads R_PD tiles ahead. A K slot is regathered once both
    // consumers (the pair on that tile) finished its Q.K^T, a V landing slot once the transposer is done with it.
    if (has_new) {
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, R_PD); tl++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(kring + (tl % R_ST) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(vland + (tl % R_NVL) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<R_PD - 1>();
      fence_async_smem();
      named_bar(1, 128);
      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % R_ST));
      const int nx = it + R_PD;
      if (nx < ntiles) {
        if (nx >= R_ST) mbar_wait_cta(kempty0 + 8 * (nx % R_ST), ((nx - R_ST) / R_ST) & 1);
        if (nx >= R_NVL) mbar_wait_cta(vlfree0 + 8 * (nx % R_NVL), ((nx - R_NVL) / R_NVL) & 1);
      }
      issue_gather(nx, true);
      issue_idx(it + 2 * R_PD);
      cp_commit();
    }
    cp_wait<0>();
    asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\n" ::: "memory");
  } else if (wg == 1) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    // ---- 3t. transposer: landed V tiles of both heads -> V^T (64 dim rows x 64 keys, K-major, 64B swizzle)
    // with ldmatrix.trans + prmt + stmatrix; keys inside each 16-key group in the S accumulator's order
    // ([0,1,8,9,2,3,10,11,...]) so P needs no shuffles. Warp w: units 2w, 2w+1 of each head.
    uint32_t ldo[2], sto[2];
    #pragma unroll
    for (int ui = 0; ui < 2; ui++) {
      const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      ldo[ui] = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      sto[ui] = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
    }
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      mbar_wait_cta(kfull0 + 8 * (it % R_ST), (it / R_ST) & 1);
      if (it >= R_NVT) mbar_wait_cta(vtempty0 + 8 * (it % R_NVT), ((it - R_NVT) / R_NVT) & 1);
      const uint32_t sV = vland_u + (it % R_NVL) * KSTAGE, sVt = vt_u + (it % R_NVT) * VTS;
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
      if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % R_NVT)); mbar_arrive(vlfree0 + 8 * (it % R_NVL)); }
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\n" ::: "memory");
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
    // ---- 3c. consumers: warpgroup 2 + k takes KV head hh = k & 1 of tiles pr, pr + 2, ... (pr = k >> 1); rows
    // 16*warp + g (+8): token 2*warp (+1), head g of the KV head's group. Per tile: softmax of S (P' =
    // 2^(S*cs - m + OFFSET) in e4m3, lazy rescale), then P.V of this tile and Q.K^T of the pair's next one as
    // one wgmma group (a Q.K^T past the last tile is a dummy whose result is ignored).
    const int k = __shfl_sync(0xffffffffu, wg - 2, 0), hh = k & 1, pr = k >> 1;
    const uint64_t dq = desc_sw64(smem_u32(Q8 + hh * KT_BYTES));
    float o[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) o[i] = 0.f;
    float m[2] = {-INFINITY, -INFINITY};
    float sa[32];
    uint32_t pa[2][4];
    auto issue_qk = [&](int it) {
      if (it < ntiles) mbar_wait_cta(kfull0 + 8 * (it % R_ST), (it / R_ST) & 1);
      const uint64_t dk = desc_sw64(kring_u + (it % R_ST) * KSTAGE + hh * KT_BYTES);
      fence_f(sa);
      wg_fence();
      wgmma_ss_n64(sa, dq, dk, 0);
      wgmma_ss_n64(sa, dq + 2, dk + 2, 1);
    };
    issue_qk(pr);
    wg_commit();
    wg_wait0();
    if (pr < ntiles && lane == 0) mbar_arrive(kempty0 + 8 * (pr % R_ST));
    #pragma unroll 1
    for (int it = pr; it < ntiles; it += 2) {
      fence_f(sa);
      const int pos0 = p0 + ptile(it) * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const int kp = pos0 + 8 * i + 2 * t + (e & 1);
            const int j = 2 * warp + (e >> 1);
            const bool ok = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            if (!ok) sa[4 * i + e] = -INFINITY;
          }
      }
      float alpha[2], nm[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mx0 = fmaxf(sa[2 * hf], sa[2 * hf + 1]), mx1 = fmaxf(sa[4 + 2 * hf], sa[4 + 2 * hf + 1]);
        #pragma unroll
        for (int i = 2; i < 8; i += 2) {
          mx0 = fmaxf(mx0, fmaxf(sa[4 * i + 2 * hf], sa[4 * i + 2 * hf + 1]));
          mx1 = fmaxf(mx1, fmaxf(sa[4 * i + 4 + 2 * hf], sa[4 * i + 4 + 2 * hf + 1]));
        }
        float mx = fmaxf(mx0, mx1);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mn = fmaxf(m[hf], mx * cs);
        alpha[hf] = (mn == m[hf]) ? 1.f : ex2(m[hf] - mn);
        m[hf] = mn;
        nm[hf] = (mn == -INFINITY) ? 0.f : OFFSET - mn;
      }
      #pragma unroll
      for (int i = 0; i < 32; i++) sa[i] = ex2(fmaf(sa[i], cs, (i & 2) ? nm[1] : nm[0]));
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = sa + 16 * kk;
        pa[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]);
        pa[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);
        pa[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]);
        pa[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);
      }
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
      }
      mbar_wait_cta(vtfull0 + 8 * (it % R_NVT), (it / R_NVT) & 1);
      const uint64_t dv = desc_sw64(vt_u + (it % R_NVT) * VTS + hh * VT_BYTES);
      fence_u4(pa[0]); fence_u4(pa[1]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pa[0], dv);
      wgmma_n72(o, pa[1], dv + 2);
      issue_qk(it + 2);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_f(sa);
      fence_u4(pa[0]); fence_u4(pa[1]);
      if (lane == 0) {
        mbar_arrive(vtempty0 + 8 * (it % R_NVT));
        if (it + 2 < ntiles) mbar_arrive(kempty0 + 8 * ((it + 2) % R_ST));
      }
    }
    // ---- 4c. pair 1 hands its partial to pair 0 (same head) through the (now idle) K ring
    named_bar(10, RN - 256);
    float* stg = reinterpret_cast<float*>(kring) + hh * 38 * 128;   // [2 heads][38][128]
    if (pr == 1) {
      #pragma unroll
      for (int i = 0; i < 36; i++) stg[i * 128 + wtid] = o[i];
      stg[36 * 128 + wtid] = m[0];
      stg[37 * 128 + wtid] = m[1];
    }
    named_bar(10, RN - 256);
    if (pr == 0) {
      float w0[2], w1[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float m1 = stg[(36 + hf) * 128 + wtid];
        const float mm = fmaxf(m[hf], m1);
        w0[hf] = (m[hf] == -INFINITY) ? 0.f : ex2(m[hf] - mm);
        w1[hf] = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
        m[hf] = mm;
      }
      #pragma unroll
      for (int i = 0; i < 36; i++) o[i] = o[i] * w0[(i >> 1) & 1] + stg[i * 128 + wtid] * w1[(i >> 1) & 1];
      // push rows (token 2*warp + hf, head 8*hh + g) -> CTA row % C (pairs of threads trade halves: 16-byte stores)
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
        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 80;\n" ::: "memory");
  }
  if (wg <= 1 || wg >= 4) cluster_wait();

  // ---- 5. merge this CTA's rows (C partials each): C > 4: one warp per row; C <= 4: 8 lanes per row
  mbar_wait(rxbar, 0);
  if (C > 4) {
    const int d8 = lane & 7, gsub = lane >> 3;
    #pragma unroll 1
    for (int ri = tid >> 5; ri < nmine; ri += RN / 32) {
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
    for (int ri0 = 0; ri0 < nmine; ri0 += RN / 8) {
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
  for (int r0 = 0; r0 < nmine; r0 += RN / 16) {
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

