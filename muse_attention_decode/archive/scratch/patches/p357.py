"""p357 (on sub_v353.py): lean8t -- lean8s generalized to batched verify sliding with streaming. Units (request, KV head, token half)
(32 rows); C CTAs per unit (B = 16: C = 2 -> 128 CTAs in clusters of 2; B = 32: C = 1 -> 128 CTAs, no cluster). Each CTA walks its
2048 / C window positions in 128-key chunks: the next chunk's K/V half rows are gathered into registers (and the chunk after next's
page-table entries loaded) before the current chunk's compute, then converted into the other f16 tile buffer; warps = 2 row groups x
4 key quarters with an online softmax across chunks; the key quarters merge in shared memory (lean8s v345 style); C = 2: owner rows
by DSMEM pushes (row group rg -> CTA rg); C = 1: the merging warps finalize directly.
usage: python p357.py SRC DST"""
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()

DEV = r'''
// ================================================================ lean8t: lean verify sliding for batches (q_len 8, window 2048, page 1,
// RoPE, 2 KV heads, 8 query heads per KV head). grid (C, 4 B), clusters of C (C = 1: none), 256 threads, 1 CTA/SM.
// blockIdx.y = (b * Hkv + kh) * 2 + th. CTA r of a unit takes the past positions [P - 2048 + KPC r, +KPC) (KPC = 2048 / C) in chunks of
// 128 keys; the last CTA also the 8 new keys after its last chunk.
template <int C>
struct LT { static constexpr int KPC = 2048 / C, NCH = KPC / 128, RPO = 32 / C;
            static constexpr int SMEM = 2 * 2 * 128 * 128 + 2 * 16 * 128 + 32 * 128 + C * RPO * 136 + 2 * 4 * 32 * 36 * 4 + 256 * 8
                                        + 8 * 2 * 128 + RPO * 32 * 4 + 8 * 8 + 16; };
template <int C>
__global__ void __launch_bounds__(256, 1) lean8t_kernel(Params p) {
  constexpr int KPC = LT<C>::KPC, NCH = LT<C>::NCH, RPO = LT<C>::RPO;
  asm volatile("" :: "l"(p.qkv), "l"(p.seq_lens), "l"(p.page_table), "l"(p.cache_loc), "l"(p.k_cache), "l"(p.v_cache),
               "l"(p.k_scale), "l"(p.v_scale), "l"(p.inv_freq), "l"(p.out));
  asm volatile("" :: "r"(p.Hq), "r"(p.Hkv), "r"(p.qkv_stride), "r"(p.max_pages), "f"(p.qk_scale));
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* TB = smem;                                              // [2 buffers][K 128 x 128 B | V 128 x 128 B] f16, swizzled
  uint8_t* NK16 = TB + 2 * 2 * 128 * 128;                          // new keys: [K 16 x 128 B | V 16 x 128 B] (rows 8..15 zero)
  uint8_t* Q16 = NK16 + 2 * 16 * 128;                              // [32][128] f16 scaled queries
  uint8_t* RXd = Q16 + 32 * 128;                                   // C = 2: [C src][RPO rows][128 B]
  float2* RXml = reinterpret_cast<float2*>(RXd + C * RPO * 128);   // [C src][RPO rows] (m, l)
  float* MRG = reinterpret_cast<float*>(RXml + C * RPO);           // [2 rg][4 kq][32 lanes][36]
  float2* sct = reinterpret_cast<float2*>(MRG + 2 * 4 * 32 * 36);  // [8 positions][32 frequencies]
  uint8_t* nkv = reinterpret_cast<uint8_t*>(sct + 256);            // [8 tokens][k, v][128 B] bf16 (last CTA)
  __half2* gsg = reinterpret_cast<__half2*>(nkv + 8 * 2 * 128);    // [RPO rows][32] sigmoid(gate)
  int64_t* scl = reinterpret_cast<int64_t*>(gsg + RPO * 32);       // [8]
  uint64_t* rxbar = reinterpret_cast<uint64_t*>(scl + 8);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = C > 1 ? cluster_rank() : 0;
  const int yb = blockIdx.y, th = yb & 1, kh = (yb >> 1) % p.Hkv, b = (yb >> 1) / p.Hkv;
  const bool last = rank == C - 1;
  const size_t tok0 = (size_t)b * 8;
  const __nv_bfloat16* qrow0 = p.qkv + tok0 * p.qkv_stride;
  const int* ptab = p.page_table + (size_t)b * p.max_pages;

  // ---- 1. independent loads
  const int P = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const int qr = tid >> 3, qd = (tid & 7) * 8;                     // query row qr (token 4th + qr / 8, head qr % 8), dims qd..qd+7
  const int qtok = 4 * th + (qr >> 3);
  const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)qtok * p.qkv_stride + (kh * 8 + (qr & 7)) * 64 + qd));
  const float fr = __ldg(p.inv_freq + (tid & 31));
  uint4 nv = make_uint4(0, 0, 0, 0);
  int64_t cl = 0;
  if (last && tid < 128) {
    nv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(tid >> 4) * p.qkv_stride + p.Hq * 64 + ((tid >> 3) & 1) * p.Hkv * 64 + kh * 64 + (tid & 7) * 8));
    if (tid < 8) cl = __ldg(p.cache_loc + tok0 + tid);
  }
  uint4 gv = make_uint4(0, 0, 0, 0);
  if (tid < 8 * RPO) {   // gates of the owned rows R = RPO rank + lr (token 4th + R / 8, head R % 8)
    const int R = RPO * rank + (tid >> 3);
    gv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(4 * th + (R >> 3)) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (kh * 8 + (R & 7)) * 64 + (tid & 7) * 8));
  }
  // ---- 2. chunk ci: warp w gathers chunk keys 16w..16w+15, lane -> (key 16w + 8i + (lane >> 2), 16-byte chunk lane & 3)
  const int kbase = P - 2048 + KPC * rank;
  const int gk0 = 16 * warp + (lane >> 2), gc = lane & 3;
  auto entries = [&](int ci, int (&e)[2]) {
    #pragma unroll
    for (int i = 0; i < 2; i++) { const int pos = kbase + 128 * ci + gk0 + 8 * i; e[i] = pos >= 0 ? __ldg(ptab + pos) : -1; }
  };
  auto gather = [&](const int (&e)[2], uint4 (&kr)[2], uint4 (&vr)[2]) {
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      if (e[i] >= 0) {
        kr[i] = lv_ldg128(p.k_cache + ((size_t)e[i] * p.Hkv + kh) * 64 + 16 * gc);
        vr[i] = lv_ldg128(p.v_cache + ((size_t)e[i] * p.Hkv + kh) * 64 + 16 * gc);
      } else {
        kr[i] = make_uint4(0, 0, 0, 0); vr[i] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto store = [&](int buf, const uint4 (&kr)[2], const uint4 (&vr)[2]) {
    uint8_t* K16 = TB + buf * 2 * 128 * 128;
    uint8_t* V16 = K16 + 128 * 128;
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
  };
  int eA[2], eB[2];
  uint4 krA[2], vrA[2], krB[2], vrB[2];
  entries(0, eA);
  if (NCH > 1) entries(1, eB);
  {   // RoPE table for positions P..P+7
    float sn, cn;
    sincosf((float)(P + (tid >> 5)) * fr, &sn, &cn);
    sct[tid] = make_float2(cn, sn);
  }
  gather(eA, krA, vrA);
  if (last && tid < 128) {
    *reinterpret_cast<uint4*>(nkv + tid * 16) = nv;
    if (tid < 8) scl[tid] = cl;
  }
  if (tid < 8 * RPO) {
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gv);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f = __bfloat1622float2(gh[i]);
      gsg[(tid >> 3) * 32 + (tid & 7) * 4 + i] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * f.x)),
                                                                   rcp_approx(1.f + ex2(-1.4426950408889634f * f.y)));
    }
  }
  if (C > 1 && tid == 0) {   // the merge's transaction barrier: RPO rows x C sources x (128 + 8) B
    mbar_init(smem_u32(rxbar), 1);
    mbar_arrive_expect_tx(smem_u32(rxbar), (uint32_t)(RPO * C * 136));
  }
  __syncthreads();
  if (C > 1) cluster_arrive();
  // ---- 3. queries; new keys (last CTA)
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
  if (last && tid < 128) {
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
    *reinterpret_cast<uint4*>(NK16 + kind * 16 * 128 + lv_swz(tk, ch)) = hc;
    *reinterpret_cast<uint4*>(NK16 + (tid < 64 ? 0 : 16 * 128) + lv_swz(8 + ((tid >> 3) & 7), tid & 7)) = make_uint4(0, 0, 0, 0);
  }
  store(0, krA, vrA);
  __syncthreads();

  // ---- 4. warp (rg, kq): rows of tokens 4th + 2rg (g) / + 1 (g + 8); chunk keys 32kq..32kq+31; online softmax over the chunks
  const int rg = warp & 1, kq = warp >> 1, kb = 32 * kq;
  const bool xn = last && kq == 3;
  const uint32_t Q16u = smem_u32(Q16);
  uint32_t qa[4][4];
  #pragma unroll
  for (int c = 0; c < 4; c++)
    lv_ldsm4(Q16u + lv_swz(16 * rg + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * c + (lane >> 4)), qa[c][0], qa[c][1], qa[c][2], qa[c][3]);
  const int jA = 4 * th + 2 * rg, jB = jA + 1;
  const int base0 = max(jA + 1, 2048 - P) - KPC * rank, base1 = max(jB + 1, 2048 - P) - KPC * rank;   // chunk-0-relative bounds
  float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;
  float o[8][4];
  #pragma unroll
  for (int n = 0; n < 8; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  // one 32-key step: n-tiles of keys from rows k0.. of the tile at Ku/Vu (nt = 4: 32 keys; nt = 1: 8 keys (new keys, causal))
  auto step = [&](uint32_t Ku, uint32_t Vu, int k0, int nt, int loA, int loB, bool causal) {
    float sc[4][4];
    #pragma unroll
    for (int n = 0; n < 4; n++) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
    if (nt == 4) {
      #pragma unroll
      for (int n2 = 0; n2 < 2; n2++) {
        const int kr0 = k0 + 16 * n2 + (lane & 7) + ((lane >> 4) << 3);
        #pragma unroll
        for (int c = 0; c < 4; c++) {
          uint32_t b0, b1, b2, b3;
          lv_ldsm4(Ku + lv_swz(kr0, 2 * c + ((lane >> 3) & 1)), b0, b1, b2, b3);
          hmma(sc[2 * n2], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
          hmma(sc[2 * n2 + 1], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b2, b3);
        }
      }
      if (loB > k0) {
        #pragma unroll
        for (int n = 0; n < 4; n++)
          #pragma unroll
          for (int e2 = 0; e2 < 4; e2++)
            if (k0 + 8 * n + 2 * t + (e2 & 1) < (e2 < 2 ? loA : loB)) sc[n][e2] = -INFINITY;
      }
    } else {
      #pragma unroll
      for (int c = 0; c < 4; c++) {
        uint32_t b0, b1;
        lv_ldsm2(Ku + lv_swz(k0 + (lane & 7), 2 * c + ((lane >> 3) & 1)), b0, b1);
        hmma(sc[0], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
      }
      #pragma unroll
      for (int e2 = 0; e2 < 4; e2++)
        if (causal && 2 * t + (e2 & 1) > (e2 < 2 ? jA : jB)) sc[0][e2] = -INFINITY;
      #pragma unroll
      for (int n = 1; n < 4; n++) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = -INFINITY;
    }
    float xA = fmaxf(fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1])), fmaxf(fmaxf(sc[2][0], sc[2][1]), fmaxf(sc[3][0], sc[3][1])));
    float xB = fmaxf(fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3])), fmaxf(fmaxf(sc[2][2], sc[2][3]), fmaxf(sc[3][2], sc[3][3])));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1)); xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1)); xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
    const float nA = fmaxf(mA, xA), nB = fmaxf(mB, xB);
    if (__any_sync(0xffffffffu, nA > mA || nB > mB)) {
      const float aA = nA == -INFINITY ? 1.f : ex2(mA - nA), aB = nB == -INFINITY ? 1.f : ex2(mB - nB);
      lA *= aA; lB *= aB;
      #pragma unroll
      for (int n = 0; n < 8; n++) { o[n][0] *= aA; o[n][1] *= aA; o[n][2] *= aB; o[n][3] *= aB; }
      mA = nA; mB = nB;
    }
    const float zA = mA == -INFINITY ? 0.f : mA, zB = mB == -INFINITY ? 0.f : mB;
    __half2 lA2 = __floats2half2_rn(0.f, 0.f), lB2 = lA2;
    #pragma unroll
    for (int c2 = 0; c2 < 2; c2++) {
      if (2 * c2 >= nt) break;
      uint32_t pa[4];
      pa[0] = lv_h2ex2(f16x2(sc[2 * c2][0] - zA, sc[2 * c2][1] - zA));
      pa[1] = lv_h2ex2(f16x2(sc[2 * c2][2] - zB, sc[2 * c2][3] - zB));
      pa[2] = lv_h2ex2(f16x2(sc[2 * c2 + 1][0] - zA, sc[2 * c2 + 1][1] - zA));
      pa[3] = lv_h2ex2(f16x2(sc[2 * c2 + 1][2] - zB, sc[2 * c2 + 1][3] - zB));
      lA2 = __hadd2(lA2, __hadd2(*reinterpret_cast<__half2*>(&pa[0]), *reinterpret_cast<__half2*>(&pa[2])));
      lB2 = __hadd2(lB2, __hadd2(*reinterpret_cast<__half2*>(&pa[1]), *reinterpret_cast<__half2*>(&pa[3])));
      const int vr0 = k0 + 16 * c2 + (lane & 7) + (((lane >> 3) & 1) << 3);
      #pragma unroll
      for (int np = 0; np < 4; np++) {
        uint32_t b0, b1, b2, b3;
        lv_ldsm4t(Vu + lv_swz(vr0, 2 * np + (lane >> 4)), b0, b1, b2, b3);
        hmma(o[2 * np], pa[0], pa[1], pa[2], pa[3], b0, b1);
        hmma(o[2 * np + 1], pa[0], pa[1], pa[2], pa[3], b2, b3);
      }
    }
    lA += __low2float(lA2) + __high2float(lA2);
    lB += __low2float(lB2) + __high2float(lB2);
  };
  #pragma unroll 1
  for (int ci = 0; ci < NCH; ci++) {
    if (ci + 1 < NCH) gather(eB, krB, vrB);          // the next chunk's rows fly during this chunk
    if (ci + 2 < NCH) entries(ci + 2, eA);           // the chunk after next: its entries
    const uint32_t Ku = smem_u32(TB + (ci & 1) * 2 * 128 * 128);
    step(Ku, Ku + 128 * 128, kb, 4, base0 - 128 * ci, base1 - 128 * ci, false);
    if (ci + 1 < NCH) store((ci + 1) & 1, krB, vrB);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; i++) eB[i] = eA[i];
  }
  if (xn) step(smem_u32(NK16), smem_u32(NK16) + 16 * 128, 0, 1, 0, 0, true);
  lA += __shfl_xor_sync(0xffffffffu, lA, 1); lA += __shfl_xor_sync(0xffffffffu, lA, 2);
  lB += __shfl_xor_sync(0xffffffffu, lB, 1); lB += __shfl_xor_sync(0xffffffffu, lB, 2);

  // ---- 5. key quarters -> shared memory; C = 2: warps (rg, 0/1) combine n-tiles 0..3 / 4..7 and push them to CTA rg;
  // C = 1: warp (rg, 0) combines all n-tiles and finalizes its rows
  float* mr = MRG + ((rg * 4 + kq) * 32 + lane) * 36;
  #pragma unroll
  for (int n = 0; n < 8; n++) *reinterpret_cast<float4*>(mr + 4 * n) = make_float4(o[n][0], o[n][1], o[n][2], o[n][3]);
  *reinterpret_cast<float4*>(mr + 32) = make_float4(mA, mB, lA, lB);
  const int nmw = C > 1 ? 2 : 1;   // merging warps per row group
  if (kq >= nmw) { named_arrive(1 + rg, 128); }
  else {
    named_bar(1 + rg, 128);
    const float* m0 = MRG + (rg * 4 * 32 + lane) * 36;
    float4 ml[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) ml[k] = *reinterpret_cast<const float4*>(m0 + k * 32 * 36 + 32);
    const float MA = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x)), MB = fmaxf(fmaxf(ml[0].y, ml[1].y), fmaxf(ml[2].y, ml[3].y));
    float wA[4], wB[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      wA[k] = ml[k].x == -INFINITY ? 0.f : ex2(ml[k].x - MA);
      wB[k] = ml[k].y == -INFINITY ? 0.f : ex2(ml[k].y - MB);
    }
    const float LA = ml[0].z * wA[0] + ml[1].z * wA[1] + ml[2].z * wA[2] + ml[3].z * wA[3];
    const float LB = ml[0].w * wB[0] + ml[1].w * wB[1] + ml[2].w * wB[2] + ml[3].w * wB[3];
    const float iA = LA > 0.f ? rcp_approx(LA) : 0.f, iB = LB > 0.f ? rcp_approx(LB) : 0.f;
    if constexpr (C > 1) {
      uint32_t hA[4], hB[4];
      #pragma unroll
      for (int nn = 0; nn < 4; nn++) {
        float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const float4 v = *reinterpret_cast<const float4*>(m0 + k * 32 * 36 + 4 * (4 * kq + nn));
          a0 = fmaf(v.x, wA[k], a0); a1 = fmaf(v.y, wA[k], a1); b0 = fmaf(v.z, wB[k], b0); b1 = fmaf(v.w, wB[k], b1);
        }
        hA[nn] = f16x2(a0 * iA, a1 * iA);
        hB[nn] = f16x2(b0 * iB, b1 * iB);
      }
      cluster_wait();
      const uint32_t rxu = smem_u32(RXd), mlu = smem_u32(RXml), baru = smem_u32(rxbar);
      #pragma unroll
      for (int ab = 0; ab < 2; ab++) {
        const int lr = 8 * ab + g;   // row R = 16 rg + lr, owned by CTA rg
        const uint32_t dst = map_rank(rxu + (rank * RPO + lr) * 128 + t * 32 + 16 * kq, rg), bar = map_rank(baru, rg);
        const uint32_t* h = ab ? hB : hA;
        st_async_v4u(dst, make_uint4(h[0], h[1], h[2], h[3]), bar);
        if (kq == 0 && t == 0) st_async_v2(map_rank(mlu + (rank * RPO + lr) * 8, rg), ab ? MB : MA, ab ? LB : LA, bar);
      }
    } else {   // C = 1: the full rows (dims 8n + 2t, +1), normalized, RMS norm over the 4 lanes t, gate, store
      float a[8][2], bb[8][2];
      float ssA = 0.f, ssB = 0.f;
      #pragma unroll
      for (int n = 0; n < 8; n++) {
        float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const float4 v = *reinterpret_cast<const float4*>(m0 + k * 32 * 36 + 4 * n);
          a0 = fmaf(v.x, wA[k], a0); a1 = fmaf(v.y, wA[k], a1); b0 = fmaf(v.z, wB[k], b0); b1 = fmaf(v.w, wB[k], b1);
        }
        a[n][0] = a0 * iA * vs; a[n][1] = a1 * iA * vs; bb[n][0] = b0 * iB * vs; bb[n][1] = b1 * iB * vs;
        ssA += a[n][0] * a[n][0] + a[n][1] * a[n][1];
        ssB += bb[n][0] * bb[n][0] + bb[n][1] * bb[n][1];
      }
      ssA += __shfl_xor_sync(0xffffffffu, ssA, 1); ssA += __shfl_xor_sync(0xffffffffu, ssA, 2);
      ssB += __shfl_xor_sync(0xffffffffu, ssB, 1); ssB += __shfl_xor_sync(0xffffffffu, ssB, 2);
      const float rA = rsqrtf(ssA * (1.f / 64.f) + 1e-5f), rB = rsqrtf(ssB * (1.f / 64.f) + 1e-5f);
      // rows: R = 16 rg + g (token 4th + 2rg) and + 8 (token 4th + 2rg + 1); owned-row gates: RPO = 32 rows -> gsg[R]
      #pragma unroll
      for (int ab = 0; ab < 2; ab++) {
        const int R = 16 * rg + 8 * ab + g;
        __nv_bfloat16* op = p.out + ((tok0 + 4 * th + (R >> 3)) * p.Hq + kh * 8 + (R & 7)) * 64;
        #pragma unroll
        for (int n = 0; n < 8; n++) {
          const int d = 8 * n + 2 * t;
          const float2 gg = __half22float2(gsg[R * 32 + (d >> 1)]);
          const float r = ab ? rB : rA;
          const float v0 = ab ? bb[n][0] : a[n][0], v1 = ab ? bb[n][1] : a[n][1];
          *reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(v0 * r * gg.x, v1 * r * gg.y);
        }
      }
    }
  }
  if constexpr (C > 1) {
    // ---- 6. owner rows (warp w: local rows w, w + 8 -> token 4th + 2 rank + (lr >> 3), head lr & 7): C partials, RMS norm, gate, store
    #pragma unroll 1
    for (int lr = warp; lr < RPO; lr += 8) {
      mbar_wait(smem_u32(rxbar), 0);
      const int np_ = lane >> 2, tt = lane & 3;
      float M = -INFINITY;
      float2 mls[C];
      #pragma unroll
      for (int k = 0; k < C; k++) { mls[k] = RXml[k * RPO + lr]; M = fmaxf(M, mls[k].x); }
      float a0 = 0.f, a1 = 0.f, ls = 0.f;
      #pragma unroll
      for (int k = 0; k < C; k++) {
        const float w = mls[k].x == -INFINITY ? 0.f : mls[k].y * ex2(mls[k].x - M);
        const float2 hv = __half22float2(*reinterpret_cast<const __half2*>(RXd + (k * RPO + lr) * 128 + tt * 32 + np_ * 4));
        a0 = fmaf(w, hv.x, a0); a1 = fmaf(w, hv.y, a1); ls += w;
      }
      const float inv = ls > 0.f ? vs * rcp_approx(ls) : 0.f;
      a0 *= inv; a1 *= inv;
      float ss = a0 * a0 + a1 * a1;
      #pragma unroll
      for (int d = 1; d < 32; d <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const float2 gg = __half22float2(gsg[lr * 32 + lane]);
      const int R = RPO * rank + lr;
      *reinterpret_cast<__nv_bfloat162*>(p.out + ((tok0 + 4 * th + (R >> 3)) * p.Hq + kh * 8 + (R & 7)) * 64 + 2 * lane) =
          __floats2bfloat162_rn(a0 * r * gg.x, a1 * r * gg.y);
    }
  }
}
'''

HOST = r'''
void run_lean8t(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, int64_t C, double qk_scale) {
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
  cfg.gridDim = dim3(C, 2 * Hkv * B, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = C > 1 ? 1 : 0;
  if (C == 2) {
    cfg.dynamicSmemBytes = LT<2>::SMEM;
    cudaFuncSetAttribute(lean8t_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LT<2>::SMEM);
    cudaLaunchKernelEx(&cfg, lean8t_kernel<2>, p);
  } else {
    cfg.dynamicSmemBytes = LT<1>::SMEM;
    cudaFuncSetAttribute(lean8t_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LT<1>::SMEM);
    cudaLaunchKernelEx(&cfg, lean8t_kernel<1>, p);
  }
}
'''
DECL = '''
void run_lean8t(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, int64_t C, double qk_scale);
'''
assert s.count("}  // namespace") == 1
s = s.replace("}  // namespace", DEV + "\n}  // namespace", 1)
i = s.index('\n"""\n\nCPP_SRC = """')
s = s[:i] + HOST + s[i:]
i = s.index('CPP_SRC = """') + len('CPP_SRC = """')
j = s.index('"""', i)
s = s[:j] + DECL + s[j:]
s = s.replace('functions=["run", "run_lean8s"]', 'functions=["run", "run_lean8s", "run_lean8t"]', 1)
s = re.sub(r'load_inline\("muse_attn_v3\d\d[a-z0-9]*"', 'load_inline("muse_attn_v357"', s, count=1)
DISPATCH = '''
    if (LEAN_V8T and length == 8 and cfg["window"] == 2048 and batch in LEAN_V8T_C and page == 1 and hkv == 2 and hq == 16
            and cfg["rope_theta"]):
        lkey = ("lean8t", cfg["rope_theta"], dev)
        if lkey not in _bufs:
            theta = cfg["rope_theta"]
            _bufs[lkey] = (1.0 / (theta ** (torch.arange(0, d, 2, device=dev).float() / d))).contiguous()
        out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
        _module().run_lean8t(qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
                             data["k_scale"], data["v_scale"], _bufs[lkey], out, batch, hq, hkv, LEAN_V8T_C[batch],
                             cfg["sm_scale"] * cfg["qk_scale_factor"])
        return out
'''
anchor = '    max_pages = data["page_table"].shape[1]\n'
assert s.count(anchor) == 1
s = s.replace(anchor, anchor + DISPATCH, 1)
s = s.replace("\nLEAN_V1S = True", "\nLEAN_V8T = True         # batched verify sliding on the streaming lean kernel (lean8t)\nLEAN_V8T_C = {16: 2, 32: 1}   # CTAs per (request, KV head, token half)\nLEAN_V1S = True", 1)
open(dst, "w").write(s)
print("wrote", dst)
