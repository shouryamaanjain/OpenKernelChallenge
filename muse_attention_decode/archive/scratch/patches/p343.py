"""p343 (on sub_v342.py): lean8s with 256 threads: coalesced gathers (4 lanes per 64-byte half row), page-table row L2 prefetch while the
length is in flight, queries prepared 8 dims per thread, warps = 2 row groups x 4 key quarters (2 warps per SMSP), the new keys as one
extra n-tile (ldmatrix.x2), a 4-way key merge in shared memory.
usage: python p343.py SRC DST"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index("constexpr int LV_KS = 144;")
b = s.index("\n}\n", s.index("__global__ void __launch_bounds__(128, 1) lean8s_kernel(Params p) {")) + 3

KERN = r'''constexpr int LV_KS = 144;                  // key slots: 128 past + 8 new + 8 padding
constexpr int LV_NT = 256;
constexpr int LV_SMEM = 2 * LV_KS * 128 + 32 * 128 + 16 * 2 * 128 + 32 * 8 + 2 * 3 * 32 * 36 * 4 + 256 * 8 + 8 * 2 * 128 + 2 * 32 * 4 + 8 * 8 + 16;
DEVI uint32_t lv_swz(int row, int chunk) { return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
DEVI void lv_ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI void lv_ldsm2(uint32_t a, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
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

__global__ void __launch_bounds__(LV_NT, 1) lean8s_kernel(Params p) {
  asm volatile("" :: "l"(p.qkv), "l"(p.seq_lens), "l"(p.page_table), "l"(p.cache_loc), "l"(p.k_cache), "l"(p.v_cache),
               "l"(p.k_scale), "l"(p.v_scale), "l"(p.inv_freq), "l"(p.out));
  asm volatile("" :: "r"(p.Hq), "r"(p.Hkv), "r"(p.qkv_stride), "r"(p.max_pages), "f"(p.qk_scale));
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* K16 = smem;                                             // [LV_KS][128] f16 keys, swizzled 16-byte chunks
  uint8_t* V16 = K16 + LV_KS * 128;                                // [LV_KS][128] f16 values
  uint8_t* Q16 = V16 + LV_KS * 128;                                // [32][128] f16 scaled queries
  uint8_t* RXd = Q16 + 32 * 128;                                   // [16 src][2 rows][4 t][16 f16]
  float2* RXml = reinterpret_cast<float2*>(RXd + 16 * 2 * 128);    // [16 src][2 rows] (m, l)
  float* MRG = reinterpret_cast<float*>(RXml + 32);                // [2 rg][3 kq][32 lanes][36]: key-quarter merge
  float2* sct = reinterpret_cast<float2*>(MRG + 2 * 3 * 32 * 36);  // [8 positions][32 frequencies] (cos, sin)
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
  const int* ptab = p.page_table + (size_t)b * p.max_pages;

  // ---- 1. independent loads: length, scales, the page-table row (into L2), query rows, new key/value rows, cache rows, gates
  const int P = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  {
    const int nl = (p.max_pages * 4 + 127) >> 7, nq = 2 * p.Hkv * 16 * LV_NT;
    for (int k = ((yb % (2 * p.Hkv)) * 16 + rank) * LV_NT + tid; k < nl; k += nq)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + (size_t)k * 128));
  }
  const int qr = tid >> 3, qd = (tid & 7) * 8;                     // query row qr (token 4th + qr / 8, head qr % 8), dims qd..qd+7
  const int qtok = 4 * th + (qr >> 3);
  const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)qtok * p.qkv_stride + (kh * 8 + (qr & 7)) * 64 + qd));
  const float fr = __ldg(p.inv_freq + (tid & 31));
  uint4 nv = make_uint4(0, 0, 0, 0);
  int64_t cl = 0;
  if (last && tid < 128) {   // thread -> (token tid >> 4, k/v (tid >> 3) & 1, 8-dim chunk tid & 7)
    nv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(tid >> 4) * p.qkv_stride + p.Hq * 64 + ((tid >> 3) & 1) * p.Hkv * 64 + kh * 64 + (tid & 7) * 8));
    if (tid < 8) cl = __ldg(p.cache_loc + tok0 + tid);
  }
  uint4 gv = make_uint4(0, 0, 0, 0);
  if (tid < 16) {   // gates of the two owned rows R = 2 rank + lr (token 4th + R / 8, head R % 8)
    const int R = 2 * rank + (tid >> 3);
    gv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(4 * th + (R >> 3)) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (kh * 8 + (R & 7)) * 64 + (tid & 7) * 8));
  }

  // ---- 2. keys: warp w gathers key slots 16w..16w+15, lane -> (slot 16w + 8i + (lane >> 2), 16-byte chunk lane & 3), i = 0, 1
  const int kbase = P - 2048 + 128 * rank;                        // position of key slot 0 (P - 2048 is in no token's window)
  const int gk0 = 16 * warp + (lane >> 2), gc = lane & 3;
  int ent[2];
  #pragma unroll
  for (int i = 0; i < 2; i++) { const int pos = kbase + gk0 + 8 * i; ent[i] = pos >= 0 ? __ldg(ptab + pos) : -1; }
  {   // RoPE table for positions P..P+7 (fills the entries' latency)
    float sn, cn;
    sincosf((float)(P + (tid >> 5)) * fr, &sn, &cn);
    sct[tid] = make_float2(cn, sn);
  }
  uint4 kr[2], vr[2];
  #pragma unroll
  for (int i = 0; i < 2; i++) {
    if (ent[i] >= 0) {
      kr[i] = lv_ldg128(p.k_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
      vr[i] = lv_ldg128(p.v_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
    } else {
      kr[i] = make_uint4(0, 0, 0, 0); vr[i] = make_uint4(0, 0, 0, 0);
    }
  }
  if (last && tid < 128) {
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
    float x[8];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    #pragma unroll
    for (int i = 0; i < 4; i++) { const float2 f = __bfloat1622float2(h0[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qk_scale * 1.4426950408889634f * ks;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 cs = sct[qtok * 32 + (qd >> 1) + i];
      const float a = x[2 * i], c = x[2 * i + 1];
      x[2 * i] = (a * cs.x - c * cs.y) * sc;
      x[2 * i + 1] = (a * cs.y + c * cs.x) * sc;
    }
    *reinterpret_cast<uint4*>(Q16 + lv_swz(qr, qd >> 3)) = make_uint4(f16x2(x[0], x[1]), f16x2(x[2], x[3]), f16x2(x[4], x[5]), f16x2(x[6], x[7]));
  }
  if (last && tid < 128) {   // ---- the block's new keys (RMS norm, RoPE) and values -> e4m3 -> cache rows and key slots 128..135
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
    *reinterpret_cast<uint4*>((tid < 64 ? K16 : V16) + lv_swz(136 + ((tid >> 3) & 7), tid & 7)) = make_uint4(0, 0, 0, 0);   // padding
  }
  // ---- 4. the gathered rows as f16 tiles
  #pragma unroll
  for (int i = 0; i < 2; i++) {
    uint4 c0, c1;
    lv_f16chunks(kr[i], c0, c1);
    *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
    *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
    lv_f16chunks(vr[i], c0, c1);
    *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
    *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
  }
  __syncthreads();

  // ---- 5. warp (rg, kq): S = Q.K^T over key slots 32kq..32kq+31 (kq = 3 of the last CTA: + the new keys' n-tile), softmax with its
  // own max, O = P.V
  const int rg = warp & 1, kq = warp >> 1, kb = 32 * kq;
  const bool xn = last && kq == 3;
  const uint32_t K16u = smem_u32(K16), V16u = smem_u32(V16), Q16u = smem_u32(Q16);
  uint32_t qa[4][4];
  #pragma unroll
  for (int c = 0; c < 4; c++)
    lv_ldsm4(Q16u + lv_swz(16 * rg + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * c + (lane >> 4)), qa[c][0], qa[c][1], qa[c][2], qa[c][3]);
  float sc[5][4];
  #pragma unroll
  for (int n = 0; n < 5; n++) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
  #pragma unroll
  for (int n2 = 0; n2 < 2; n2++) {
    const int kr0 = kb + 16 * n2 + (lane & 7) + ((lane >> 4) << 3);
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      uint32_t b0, b1, b2, b3;
      lv_ldsm4(K16u + lv_swz(kr0, 2 * c + ((lane >> 3) & 1)), b0, b1, b2, b3);
      hmma(sc[2 * n2], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
      hmma(sc[2 * n2 + 1], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b2, b3);
    }
  }
  if (xn) {
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      uint32_t b0, b1;
      lv_ldsm2(K16u + lv_swz(128 + (lane & 7), 2 * c + ((lane >> 3) & 1)), b0, b1);
      hmma(sc[4], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
    }
  }
  const int jA = 4 * th + 2 * rg, jB = jA + 1;
  {   // masks: past key slot kk valid iff kk >= max(j + 1, 2048 - P) - 128 rank; new key 128 + j' iff j' <= j
    const int base = 2048 - P - 128 * rank;
    const int loA = max(jA + 1 - 128 * rank, base), loB = max(jB + 1 - 128 * rank, base);
    if (loB > kb) {
      #pragma unroll
      for (int n = 0; n < 4; n++)
        #pragma unroll
        for (int e2 = 0; e2 < 4; e2++) {
          const int kk = kb + 8 * n + 2 * t + (e2 & 1);
          if (kk < (e2 < 2 ? loA : loB)) sc[n][e2] = -INFINITY;
        }
    }
    if (xn) {
      #pragma unroll
      for (int e2 = 0; e2 < 4; e2++)
        if (2 * t + (e2 & 1) > (e2 < 2 ? jA : jB)) sc[4][e2] = -INFINITY;
    }
  }
  float mA = fmaxf(fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1])), fmaxf(fmaxf(sc[2][0], sc[2][1]), fmaxf(sc[3][0], sc[3][1])));
  float mB = fmaxf(fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3])), fmaxf(fmaxf(sc[2][2], sc[2][3]), fmaxf(sc[3][2], sc[3][3])));
  if (xn) { mA = fmaxf(mA, fmaxf(sc[4][0], sc[4][1])); mB = fmaxf(mB, fmaxf(sc[4][2], sc[4][3])); }
  mA = fmaxf(mA, __shfl_xor_sync(0xffffffffu, mA, 1)); mA = fmaxf(mA, __shfl_xor_sync(0xffffffffu, mA, 2));
  mB = fmaxf(mB, __shfl_xor_sync(0xffffffffu, mB, 1)); mB = fmaxf(mB, __shfl_xor_sync(0xffffffffu, mB, 2));
  const float zA = mA == -INFINITY ? 0.f : mA, zB = mB == -INFINITY ? 0.f : mB;
  float o[8][4];
  #pragma unroll
  for (int n = 0; n < 8; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  __half2 lA2 = __floats2half2_rn(0.f, 0.f), lB2 = lA2;
  #pragma unroll
  for (int c2 = 0; c2 < 3; c2++) {
    if (c2 == 2 && !xn) break;
    uint32_t pa[4];
    pa[0] = lv_h2ex2(f16x2(sc[2 * c2][0] - zA, sc[2 * c2][1] - zA));
    pa[1] = lv_h2ex2(f16x2(sc[2 * c2][2] - zB, sc[2 * c2][3] - zB));
    if (c2 < 2) {
      pa[2] = lv_h2ex2(f16x2(sc[2 * c2 + 1][0] - zA, sc[2 * c2 + 1][1] - zA));
      pa[3] = lv_h2ex2(f16x2(sc[2 * c2 + 1][2] - zB, sc[2 * c2 + 1][3] - zB));
    } else {
      pa[2] = 0u; pa[3] = 0u;
    }
    lA2 = __hadd2(lA2, __hadd2(*reinterpret_cast<__half2*>(&pa[0]), *reinterpret_cast<__half2*>(&pa[2])));
    lB2 = __hadd2(lB2, __hadd2(*reinterpret_cast<__half2*>(&pa[1]), *reinterpret_cast<__half2*>(&pa[3])));
    const int vr0 = (c2 < 2 ? kb + 16 * c2 : 128) + (lane & 7) + (((lane >> 3) & 1) << 3);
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

  // ---- 6. key quarters: warps (rg, 1..3) -> shared memory -> warp (rg, 0)
  if (kq > 0) {
    float* mr = MRG + ((rg * 3 + kq - 1) * 32 + lane) * 36;
    #pragma unroll
    for (int n = 0; n < 8; n++) *reinterpret_cast<float4*>(mr + 4 * n) = make_float4(o[n][0], o[n][1], o[n][2], o[n][3]);
    *reinterpret_cast<float4*>(mr + 32) = make_float4(mA, mB, lA, lB);
    named_arrive(1 + rg, 128);
    if (kq > 1) return;
  } else {
    named_bar(1 + rg, 128);
    const float* mr = MRG + (rg * 3 * 32 + lane) * 36;
    float4 ml[3];
    #pragma unroll
    for (int k = 0; k < 3; k++) ml[k] = *reinterpret_cast<const float4*>(mr + k * 32 * 36 + 32);
    const float MA = fmaxf(fmaxf(mA, ml[0].x), fmaxf(ml[1].x, ml[2].x)), MB = fmaxf(fmaxf(mB, ml[0].y), fmaxf(ml[1].y, ml[2].y));
    float wA[4], wB[4];
    wA[0] = mA == -INFINITY ? 0.f : ex2(mA - MA);
    wB[0] = mB == -INFINITY ? 0.f : ex2(mB - MB);
    #pragma unroll
    for (int k = 0; k < 3; k++) {
      wA[k + 1] = ml[k].x == -INFINITY ? 0.f : ex2(ml[k].x - MA);
      wB[k + 1] = ml[k].y == -INFINITY ? 0.f : ex2(ml[k].y - MB);
    }
    lA = lA * wA[0] + ml[0].z * wA[1] + ml[1].z * wA[2] + ml[2].z * wA[3];
    lB = lB * wB[0] + ml[0].w * wB[1] + ml[1].w * wB[2] + ml[2].w * wB[3];
    const float iA = lA > 0.f ? rcp_approx(lA) : 0.f, iB = lB > 0.f ? rcp_approx(lB) : 0.f;
    #pragma unroll
    for (int k = 0; k < 4; k++) { wA[k] *= iA; wB[k] *= iB; }
    uint32_t hA[8], hB[8];
    #pragma unroll
    for (int n = 0; n < 8; n++) {
      float a0 = o[n][0] * wA[0], a1 = o[n][1] * wA[0], b0 = o[n][2] * wB[0], b1 = o[n][3] * wB[0];
      #pragma unroll
      for (int k = 0; k < 3; k++) {
        const float4 v = *reinterpret_cast<const float4*>(mr + k * 32 * 36 + 4 * n);
        a0 = fmaf(v.x, wA[k + 1], a0); a1 = fmaf(v.y, wA[k + 1], a1); b0 = fmaf(v.z, wB[k + 1], b0); b1 = fmaf(v.w, wB[k + 1], b1);
      }
      hA[n] = f16x2(a0, a1);
      hB[n] = f16x2(b0, b1);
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
    return;
  }
  // ---- 8. owners (warps 2, 3: row lr = warp - 2, dims 2 lane, 2 lane + 1): sum the 16 partials with weights l 2^(m - M), RMS norm,
  // sigmoid(gate), store
  {
    const int lr = warp - 2, np_ = lane >> 2, tt = lane & 3;
    mbar_wait(smem_u32(rxbar), 0);
    float2 mls[16];
    float M = -INFINITY;
    #pragma unroll
    for (int sidx = 0; sidx < 16; sidx++) { mls[sidx] = RXml[sidx * 2 + lr]; M = fmaxf(M, mls[sidx].x); }
    float a0 = 0.f, a1 = 0.f, ls = 0.f;
    #pragma unroll
    for (int sidx = 0; sidx < 16; sidx++) {
      const float w = mls[sidx].x == -INFINITY ? 0.f : mls[sidx].y * ex2(mls[sidx].x - M);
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
s = s[:a] + KERN + s[b:]
s = s.replace("  cfg.blockDim = dim3(128, 1, 1);\n  cfg.dynamicSmemBytes = LV_SMEM;", "  cfg.blockDim = dim3(LV_NT, 1, 1);\n  cfg.dynamicSmemBytes = LV_SMEM;", 1)
s = s.replace('load_inline("muse_attn_v342"', 'load_inline("muse_attn_v343"', 1)
open(dst, "w").write(s)
print("wrote", dst)
