"""p342: lean verify1-sliding kernel (lean8s): no gatherer/consumer split, gathers straight into registers -> f16 tiles,
rows split across warps (no 3-way merge), 4 clusters (KV head x token half) of 16 CTAs, owner-row DSMEM merge.
usage: python p342.py SRC DST"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()

DEV = r'''
// ================================================================ lean verify1 sliding (q_len 8, window 2048, page 1, RoPE, 8 query
// heads per KV head). grid (16, 4 B), clusters of 16, 128 threads. blockIdx.y = (b * Hkv + kh) * 2 + th: request b, KV head kh, token
// half th (tokens 4th..4th+3: 32 query rows). CTA r takes the past positions [P - 2048 + 128 r, +128) (P = seq_lens[b]; P - 2048 is
// outside every token's window) and r = 15 also the block's 8 new keys (positions P..P+7, causal). Each thread gathers one key's K and V
// half rows straight into registers and stores them as f16 tiles; warp w = (row group rg = w & 1: tokens 4th + 2rg (rows g) and
// 4th + 2rg + 1 (rows g + 8), head g; key half kh2 = w >> 1). The key halves merge in shared memory; the 16 CTAs' normalized f16 partials
// go by DSMEM pushes to the rows' owners (row R = 8 token + head of the cluster's 32: owner R / 2), which finalize.
constexpr int LV_KS = 144;                  // key slots: 128 past + 8 new + 8 padding
constexpr int LV_SMEM = 2 * LV_KS * 128 + 32 * 128 + 16 * 2 * 128 + 32 * 8 + 2 * 32 * 36 * 4 + 256 * 8 + 8 * 2 * 128 + 2 * 32 * 4 + 8 * 8 + 16;
DEVI uint32_t lv_swz(int row, int chunk) { return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
DEVI void lv_ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI void lv_ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI uint32_t lv_h2ex2(uint32_t x) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r; }
DEVI uint4 lv_ldg128(const void* a) {   // read-only 16-byte load; the L2 fills the whole 128-byte line (the other head's half)
  uint4 v;
  asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
  return v;
}
DEVI void lv_f16chunks(const uint4 x, uint4& c0, uint4& c1) {   // 16 e4m3 -> two 8-dim f16 chunks
  fp8x4_to_f16(x.x, c0.x, c0.y); fp8x4_to_f16(x.y, c0.z, c0.w);
  fp8x4_to_f16(x.z, c1.x, c1.y); fp8x4_to_f16(x.w, c1.z, c1.w);
}

__global__ void __launch_bounds__(128, 1) lean8s_kernel(Params p) {
  asm volatile("" :: "l"(p.qkv), "l"(p.seq_lens), "l"(p.page_table), "l"(p.cache_loc), "l"(p.k_cache), "l"(p.v_cache),
               "l"(p.k_scale), "l"(p.v_scale), "l"(p.inv_freq), "l"(p.out));
  asm volatile("" :: "r"(p.Hq), "r"(p.Hkv), "r"(p.qkv_stride), "r"(p.max_pages), "f"(p.qk_scale));
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* K16 = smem;                                             // [LV_KS][128] f16 keys, swizzled 16-byte chunks
  uint8_t* V16 = K16 + LV_KS * 128;                                // [LV_KS][128] f16 values
  uint8_t* Q16 = V16 + LV_KS * 128;                                // [32][128] f16 scaled queries
  uint8_t* RXd = Q16 + 32 * 128;                                   // [16 src][2 rows][4 t][16 f16]
  float2* RXml = reinterpret_cast<float2*>(RXd + 16 * 2 * 128);    // [16 src][2 rows] (m, l)
  float* MRG = reinterpret_cast<float*>(RXml + 32);                // [2 rg][32 lanes][36]: key-half merge
  float2* sct = reinterpret_cast<float2*>(MRG + 2 * 32 * 36);      // [8 positions][32 frequencies] (cos, sin)
  uint8_t* nkv = reinterpret_cast<uint8_t*>(sct + 256);            // [8 tokens][k, v][128 B] bf16 (last CTA)
  __half2* gsg = reinterpret_cast<__half2*>(nkv + 8 * 2 * 128);    // [2 rows][32] sigmoid(gate)
  int64_t* scl = reinterpret_cast<int64_t*>(gsg + 64);             // [8] cache rows of the new tokens
  uint64_t* rxbar = reinterpret_cast<uint64_t*>(scl + 8);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int yb = blockIdx.y, th = yb & 1, kh = (yb >> 1) % p.Hkv, b = (yb >> 1) / p.Hkv;
  const bool last = rank == 15;
  const size_t tok0 = (size_t)b * 8;
  const __nv_bfloat16* qrow0 = p.qkv + tok0 * p.qkv_stride;

  // ---- 1. independent loads: length, scales, query rows, new key/value rows, cache rows, gates, frequencies
  const int P = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const int qr = tid >> 2, qd = (tid & 3) * 16;                    // query row qr (token 4th + qr / 8, head qr % 8), dims qd..qd+15
  const int qtok = 4 * th + (qr >> 3);
  const __nv_bfloat16* qsrc = qrow0 + (size_t)qtok * p.qkv_stride + (kh * 8 + (qr & 7)) * 64 + qd;
  const uint4 qv0 = __ldg(reinterpret_cast<const uint4*>(qsrc)), qv1 = __ldg(reinterpret_cast<const uint4*>(qsrc + 8));
  const float fr = __ldg(p.inv_freq + (tid & 31));
  uint4 nv = make_uint4(0, 0, 0, 0);
  int64_t cl = 0;
  if (last) {   // thread -> (token tid >> 4, k/v (tid >> 3) & 1, 8-dim chunk tid & 7)
    nv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(tid >> 4) * p.qkv_stride + p.Hq * 64 + ((tid >> 3) & 1) * p.Hkv * 64 + kh * 64 + (tid & 7) * 8));
    if (tid < 8) cl = __ldg(p.cache_loc + tok0 + tid);
  }
  uint4 gv = make_uint4(0, 0, 0, 0);
  if (tid < 16) {   // gates of the two owned rows R = 2 rank + lr (token 4th + R / 8, head R % 8)
    const int R = 2 * rank + (tid >> 3);
    gv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(4 * th + (R >> 3)) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (kh * 8 + (R & 7)) * 64 + (tid & 7) * 8));
  }

  // ---- 2. this thread's key: page-table entry, then its K and V half rows into registers
  const int pos = P - 2048 + 128 * rank + tid;
  const int e = pos >= 0 ? __ldg(p.page_table + (size_t)b * p.max_pages + pos) : -1;
  #pragma unroll
  for (int k = 0; k < 2; k++) {   // RoPE table for positions P..P+7 (fills the entry's latency)
    const int en = tid + 128 * k;
    float sn, cn;
    sincosf((float)(P + (en >> 5)) * fr, &sn, &cn);
    sct[en] = make_float2(cn, sn);
  }
  uint4 kr[4], vr[4];
  if (e >= 0) {
    const uint8_t* kp = p.k_cache + ((size_t)e * p.Hkv + kh) * 64;
    const uint8_t* vp = p.v_cache + ((size_t)e * p.Hkv + kh) * 64;
    #pragma unroll
    for (int c = 0; c < 4; c++) { kr[c] = lv_ldg128(kp + 16 * c); vr[c] = lv_ldg128(vp + 16 * c); }
  } else {
    #pragma unroll
    for (int c = 0; c < 4; c++) { kr[c] = make_uint4(0, 0, 0, 0); vr[c] = make_uint4(0, 0, 0, 0); }
  }
  if (last) {
    *reinterpret_cast<uint4*>(nkv + tid * 16) = nv;
    if (tid < 8) scl[tid] = cl;
  }
  if (tid < 16) {   // sigmoid(gate) -> f16
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gv);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f = __bfloat1622float2(gh[i]);
      gsg[(tid >> 3) * 32 + (tid & 7) * 4 + i] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * f.x)),
                                                                   rcp_approx(1.f + ex2(-1.4426950408889634f * f.y)));
    }
  }
  if (tid == 0) {   // the merge's transaction barrier: 16 sources x 2 rows x (128 + 8) B
    mbar_init(smem_u32(rxbar), 1);
    mbar_arrive_expect_tx(smem_u32(rxbar), 16u * 2u * 136u);
  }
  __syncthreads();   // RoPE table, new rows, gates
  cluster_arrive();

  // ---- 3. queries: RMS norm, RoPE, x (sm_scale * qk_scale_factor * log2 e * k_scale) -> f16 (scores come out in log2 units)
  {
    float x[16];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&qv1);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 a = __bfloat1622float2(h0[i]), c = __bfloat1622float2(h1[i]);
      x[2 * i] = a.x; x[2 * i + 1] = a.y; x[8 + 2 * i] = c.x; x[8 + 2 * i + 1] = c.y;
    }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; i++) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qk_scale * 1.4426950408889634f * ks;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      const float2 cs = sct[qtok * 32 + (qd >> 1) + i];
      const float a = x[2 * i], c = x[2 * i + 1];
      x[2 * i] = (a * cs.x - c * cs.y) * sc;
      x[2 * i + 1] = (a * cs.y + c * cs.x) * sc;
    }
    *reinterpret_cast<uint4*>(Q16 + lv_swz(qr, qd >> 3)) = make_uint4(f16x2(x[0], x[1]), f16x2(x[2], x[3]), f16x2(x[4], x[5]), f16x2(x[6], x[7]));
    *reinterpret_cast<uint4*>(Q16 + lv_swz(qr, (qd >> 3) + 1)) = make_uint4(f16x2(x[8], x[9]), f16x2(x[10], x[11]), f16x2(x[12], x[13]), f16x2(x[14], x[15]));
  }
  if (last) {   // ---- the block's new keys (RMS norm, RoPE) and values -> e4m3 -> cache rows and key slots 128..135
    const int tk = tid >> 4, kind = (tid >> 3) & 1, ch = tid & 7;
    float x[8];
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(nkv + tid * 16);
    #pragma unroll
    for (int i = 0; i < 4; i++) { const float2 f = __bfloat1622float2(hv[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (kind == 0) {
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 cs = sct[tk * 32 + ch * 4 + i];
        const float a = x[2 * i] * rn, c = x[2 * i + 1] * rn;
        x[2 * i] = a * cs.x - c * cs.y;
        x[2 * i + 1] = a * cs.y + c * cs.x;
      }
    }
    const float isc = 1.f / (kind == 0 ? ks : vs);
    uint2 w;
    w.x = e4m3x2(x[0] * isc, x[1] * isc) | (e4m3x2(x[2] * isc, x[3] * isc) << 16);
    w.y = e4m3x2(x[4] * isc, x[5] * isc) | (e4m3x2(x[6] * isc, x[7] * isc) << 16);
    if (th == 0) *reinterpret_cast<uint2*>((kind == 0 ? p.k_cache : p.v_cache) + (scl[tk] * p.Hkv + kh) * 64 + ch * 8) = w;
    uint4 hc;
    fp8x4_to_f16(w.x, hc.x, hc.y);
    fp8x4_to_f16(w.y, hc.z, hc.w);
    *reinterpret_cast<uint4*>((kind == 0 ? K16 : V16) + lv_swz(128 + tk, ch)) = hc;
    *reinterpret_cast<uint4*>((tid < 64 ? K16 : V16) + lv_swz(136 + ((tid >> 3) & 7), tid & 7)) = make_uint4(0, 0, 0, 0);   // padding slots
  }
  // ---- 4. the key's rows as f16 tiles
  {
    uint4 c0, c1;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      lv_f16chunks(kr[c], c0, c1);
      *reinterpret_cast<uint4*>(K16 + lv_swz(tid, 2 * c)) = c0;
      *reinterpret_cast<uint4*>(K16 + lv_swz(tid, 2 * c + 1)) = c1;
      lv_f16chunks(vr[c], c0, c1);
      *reinterpret_cast<uint4*>(V16 + lv_swz(tid, 2 * c)) = c0;
      *reinterpret_cast<uint4*>(V16 + lv_swz(tid, 2 * c + 1)) = c1;
    }
  }
  __syncthreads();

  // ---- 5. warp (rg, kh2): S = Q.K^T over its keys, softmax (own max), O = P.V
  const int rg = warp & 1, kh2 = warp >> 1;
  const int kb = 64 * kh2;
  const int nt = (last && kh2 == 1) ? 10 : 8;   // n-tiles of 8 keys (the last CTA's second half adds the new keys + padding)
  const uint32_t K16u = smem_u32(K16), V16u = smem_u32(V16), Q16u = smem_u32(Q16);
  uint32_t qa[4][4];
  #pragma unroll
  for (int c = 0; c < 4; c++)
    lv_ldsm4(Q16u + lv_swz(16 * rg + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * c + (lane >> 4)), qa[c][0], qa[c][1], qa[c][2], qa[c][3]);
  float sc[10][4];
  #pragma unroll
  for (int n = 0; n < 10; n++) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
  #pragma unroll
  for (int n2 = 0; n2 < 5; n2++) {
    if (2 * n2 >= nt) break;
    const int kr0 = (n2 < 4 ? kb + 16 * n2 : 128) + (lane & 7) + ((lane >> 4) << 3);
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      uint32_t b0, b1, b2, b3;
      lv_ldsm4(K16u + lv_swz(kr0, 2 * c + ((lane >> 3) & 1)), b0, b1, b2, b3);
      hmma(sc[2 * n2], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
      hmma(sc[2 * n2 + 1], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b2, b3);
    }
  }
  const int jA = 4 * th + 2 * rg, jB = jA + 1;
  {   // masks: past key kk valid iff kk >= max(j + 1, 2048 - P) - 128 rank; new key 128 + j' iff j' <= j
    const int base = 2048 - P - 128 * rank;
    const int loA = max(jA + 1 - 128 * rank, base), loB = max(jB + 1 - 128 * rank, base);
    if (loB > kb || nt > 8) {
      #pragma unroll
      for (int n = 0; n < 10; n++) {
        if (n >= nt) break;
        #pragma unroll
        for (int e2 = 0; e2 < 4; e2++) {
          const int kk = (n < 8 ? kb + 8 * n : 128 + 8 * (n - 8)) + 2 * t + (e2 & 1);
          const int j = e2 < 2 ? jA : jB;
          const bool ok = kk < 128 ? kk >= (e2 < 2 ? loA : loB) : (kk - 128 <= j);
          if (!ok) sc[n][e2] = -INFINITY;
        }
      }
    }
  }
  float mA = -INFINITY, mB = -INFINITY;
  #pragma unroll
  for (int n = 0; n < 10; n++) {
    if (n >= nt) break;
    mA = fmaxf(mA, fmaxf(sc[n][0], sc[n][1]));
    mB = fmaxf(mB, fmaxf(sc[n][2], sc[n][3]));
  }
  mA = fmaxf(mA, __shfl_xor_sync(0xffffffffu, mA, 1)); mA = fmaxf(mA, __shfl_xor_sync(0xffffffffu, mA, 2));
  mB = fmaxf(mB, __shfl_xor_sync(0xffffffffu, mB, 1)); mB = fmaxf(mB, __shfl_xor_sync(0xffffffffu, mB, 2));
  const float zA = mA == -INFINITY ? 0.f : mA, zB = mB == -INFINITY ? 0.f : mB;
  float o[8][4];
  #pragma unroll
  for (int n = 0; n < 8; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  __half2 lA2 = __floats2half2_rn(0.f, 0.f), lB2 = lA2;
  #pragma unroll
  for (int c2 = 0; c2 < 5; c2++) {
    if (2 * c2 >= nt) break;
    uint32_t pa[4];
    pa[0] = lv_h2ex2(f16x2(sc[2 * c2][0] - zA, sc[2 * c2][1] - zA));
    pa[1] = lv_h2ex2(f16x2(sc[2 * c2][2] - zB, sc[2 * c2][3] - zB));
    pa[2] = lv_h2ex2(f16x2(sc[2 * c2 + 1][0] - zA, sc[2 * c2 + 1][1] - zA));
    pa[3] = lv_h2ex2(f16x2(sc[2 * c2 + 1][2] - zB, sc[2 * c2 + 1][3] - zB));
    lA2 = __hadd2(lA2, __hadd2(*reinterpret_cast<__half2*>(&pa[0]), *reinterpret_cast<__half2*>(&pa[2])));
    lB2 = __hadd2(lB2, __hadd2(*reinterpret_cast<__half2*>(&pa[1]), *reinterpret_cast<__half2*>(&pa[3])));
    const int vr0 = (c2 < 4 ? kb + 16 * c2 : 128) + (lane & 7) + (((lane >> 3) & 1) << 3);
    #pragma unroll
    for (int np = 0; np < 4; np++) {
      uint32_t b0, b1, b2, b3;
      lv_ldsm4t(V16u + lv_swz(vr0, 2 * np + (lane >> 4)), b0, b1, b2, b3);
      hmma(o[2 * np], pa[0], pa[1], pa[2], pa[3], b0, b1);
      hmma(o[2 * np + 1], pa[0], pa[1], pa[2], pa[3], b2, b3);
    }
  }
  float lA = __low2float(lA2) + __high2float(lA2), lB = __low2float(lB2) + __high2float(lB2);
  lA += __shfl_xor_sync(0xffffffffu, lA, 1); lA += __shfl_xor_sync(0xffffffffu, lA, 2);
  lB += __shfl_xor_sync(0xffffffffu, lB, 1); lB += __shfl_xor_sync(0xffffffffu, lB, 2);

  // ---- 6. key halves: warp (rg, 1) -> shared memory -> warp (rg, 0)
  float* mr = MRG + (rg * 32 + lane) * 36;
  if (kh2 == 1) {
    #pragma unroll
    for (int n = 0; n < 8; n++) *reinterpret_cast<float4*>(mr + 4 * n) = make_float4(o[n][0], o[n][1], o[n][2], o[n][3]);
    *reinterpret_cast<float4*>(mr + 32) = make_float4(mA, mB, lA, lB);
    named_arrive(1 + rg, 64);
  } else {
    named_bar(1 + rg, 64);
    const float4 ml = *reinterpret_cast<const float4*>(mr + 32);
    const float MA = fmaxf(mA, ml.x), MB = fmaxf(mB, ml.y);
    const float wA0 = mA == -INFINITY ? 0.f : ex2(mA - MA), wA1 = ml.x == -INFINITY ? 0.f : ex2(ml.x - MA);
    const float wB0 = mB == -INFINITY ? 0.f : ex2(mB - MB), wB1 = ml.y == -INFINITY ? 0.f : ex2(ml.y - MB);
    lA = lA * wA0 + ml.z * wA1;
    lB = lB * wB0 + ml.w * wB1;
    const float iA = lA > 0.f ? rcp_approx(lA) : 0.f, iB = lB > 0.f ? rcp_approx(lB) : 0.f;
    const float fA0 = wA0 * iA, fA1 = wA1 * iA, fB0 = wB0 * iB, fB1 = wB1 * iB;
    uint32_t hA[8], hB[8];
    #pragma unroll
    for (int n = 0; n < 8; n++) {
      const float4 v = *reinterpret_cast<const float4*>(mr + 4 * n);
      hA[n] = f16x2(o[n][0] * fA0 + v.x * fA1, o[n][1] * fA0 + v.y * fA1);
      hB[n] = f16x2(o[n][2] * fB0 + v.z * fB1, o[n][3] * fB0 + v.w * fB1);
    }
    // ---- 7. push the normalized rows to their owners: row A (R = 16 rg + g) -> CTA 8 rg + g / 2, row B (R + 8) -> CTA 8 rg + 4 + g / 2
    cluster_wait();
    const uint32_t rxu = smem_u32(RXd), mlu = smem_u32(RXml), baru = smem_u32(rxbar);
    const int lr = g & 1;
    #pragma unroll
    for (int ab = 0; ab < 2; ab++) {
      const int own = 8 * rg + 4 * ab + (g >> 1);
      const uint32_t dst = map_rank(rxu + (rank * 2 + lr) * 128 + t * 32, own), bar = map_rank(baru, own);
      const uint32_t* h = ab ? hB : hA;
      st_async_v4u(dst, make_uint4(h[0], h[1], h[2], h[3]), bar);
      st_async_v4u(dst + 16, make_uint4(h[4], h[5], h[6], h[7]), bar);
      if (t == 0) st_async_v2(map_rank(mlu + (rank * 2 + lr) * 8, own), ab ? MB : MA, ab ? lB : lA, bar);
    }
  }
  if (kh2 == 0) return;
  // ---- 8. owners (warps 2, 3: row lr = warp - 2, dims 2 lane, 2 lane + 1): sum the 16 partials with weights l 2^(m - M), RMS norm,
  // sigmoid(gate), store
  {
    cluster_wait();   // every warp waits on the cluster barrier once
    const int lr = warp - 2, np_ = lane >> 2, tt = lane & 3;
    mbar_wait(smem_u32(rxbar), 0);
    float M = -INFINITY;
    #pragma unroll
    for (int sidx = 0; sidx < 16; sidx++) M = fmaxf(M, RXml[sidx * 2 + lr].x);
    float a0 = 0.f, a1 = 0.f, ls = 0.f;
    #pragma unroll
    for (int sidx = 0; sidx < 16; sidx++) {
      const float2 ml = RXml[sidx * 2 + lr];
      const float w = ml.x == -INFINITY ? 0.f : ml.y * ex2(ml.x - M);
      const float2 hv = __half22float2(*reinterpret_cast<const __half2*>(RXd + (sidx * 2 + lr) * 128 + tt * 32 + np_ * 4));
      a0 = fmaf(w, hv.x, a0); a1 = fmaf(w, hv.y, a1); ls += w;
    }
    const float inv = ls > 0.f ? vs * rcp_approx(ls) : 0.f;
    a0 *= inv; a1 *= inv;
    float ss = a0 * a0 + a1 * a1;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float2 gg = __half22float2(gsg[lr * 32 + lane]);
    const int R = 2 * rank + lr;
    const __nv_bfloat162 ov = __floats2bfloat162_rn(a0 * r * gg.x, a1 * r * gg.y);
    *reinterpret_cast<__nv_bfloat162*>(p.out + ((tok0 + 4 * th + (R >> 3)) * p.Hq + kh * 8 + (R & 7)) * 64 + 2 * lane) = ov;
  }
}
'''

HOST = r'''
void run_lean8s(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, double qk_scale) {
  Params p = {};
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.qkv_stride = qkv.size(-1); p.max_pages = page_table.size(1);
  p.qk_scale = (float)qk_scale;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16, 2 * Hkv * B, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.dynamicSmemBytes = LV_SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 16; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaFuncSetAttribute(lean8s_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LV_SMEM);
  cudaFuncSetAttribute(lean8s_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchKernelEx(&cfg, lean8s_kernel, p);
}
'''

DECL = '''
void run_lean8s(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, double qk_scale);
'''

assert s.count("}  // namespace") == 1
s = s.replace("}  // namespace", DEV + "\n}  // namespace", 1)
i = s.index('\n"""\n\nCPP_SRC = """')
s = s[:i] + HOST + s[i:]
i = s.index('CPP_SRC = """') + len('CPP_SRC = """')
j = s.index('"""', i)
s = s[:j] + DECL + s[j:]
s = s.replace('functions=["run"]', 'functions=["run", "run_lean8s"]', 1)
s = s.replace('load_inline("muse_attn_v315"', 'load_inline("muse_attn_v342"', 1)
DISPATCH = '''
    if (LEAN_V1S and length == 8 and cfg["window"] == 2048 and batch == 1 and page == 1 and hkv == 2 and hq == 16
            and cfg["rope_theta"]):
        lkey = ("lean8s", cfg["rope_theta"], dev)
        if lkey not in _bufs:
            theta = cfg["rope_theta"]
            _bufs[lkey] = (1.0 / (theta ** (torch.arange(0, d, 2, device=dev).float() / d))).contiguous()
        out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
        _module().run_lean8s(qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
                             data["k_scale"], data["v_scale"], _bufs[lkey], out, batch, hq, hkv,
                             cfg["sm_scale"] * cfg["qk_scale_factor"])
        return out
'''
anchor = '    max_pages = data["page_table"].shape[1]\n'
assert s.count(anchor) == 1
s = s.replace(anchor, anchor + DISPATCH, 1)
s = s.replace("\ndef kernel_fn(", "\nLEAN_V1S = True         # verify1 sliding on the lean kernel (lean8s)\n\n\ndef kernel_fn(", 1)
open(dst, "w").write(s)
print("wrote", dst)
