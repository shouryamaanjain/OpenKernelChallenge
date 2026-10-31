# p413: lean decode1 sliding kernel (lean1s) for B = 1, q_len 1, window 2048, page 1, RoPE, Hkv 2, Hq 16.
# grid (16, 2), clusters of 16 (one per KV head), 256 threads; every warp gathers and scores its own 16 key slots and builds its
# query fragments itself (no CTA barrier before the compute); 8-warp merge in shared memory; DSMEM push to the row owners.
import sys
src = open(sys.argv[1]).read()
out = sys.argv[2]
mod = sys.argv[3]


def rep(a, b, cnt=1):
    global src
    n = src.count(a)
    assert n == cnt, (n, a[:100])
    src = src.replace(a, b)


import re as _re
src = _re.sub(r'load_inline\("muse_attn_v\d+"', f'load_inline("{mod}"', src, count=1)

KERNEL = r'''

// ================================================================ lean decode1 sliding (q_len 1, window 2048, page 1, RoPE, 2 KV heads,
// 16 query heads). grid (16, 2 B), clusters of 16, 256 threads; blockIdx.y = 2 b + kh. CTA r takes the past positions
// [P - 2048 + 128 r, +128) (P = seq_lens[b]; P - 2048 is outside the window) and r = 15 also the new key (position P, key slot 128).
// Warp w gathers key slots 16w..16w+15 straight into registers, stores them as f16 tiles that only it reads, builds its own query
// fragments (head g of the KV head in row g; rows 8..15 are zero), and computes S = Q.K^T, a softmax with its own max and O = P.V
// (warp 7 of r = 15: + the new key). No CTA barrier before the compute. The 8 warps merge in shared memory; the 16 CTAs' normalized
// f16 rows go by DSMEM pushes to the rows' owners (head h -> CTA h), which finalize.
constexpr int L1_KS = 144;   // key slots: 128 past + the new key + 15 zero slots (the new key's n-tile and k-step)
constexpr int L1_NT = 256;
constexpr int L1_MS = 72;    // merge row stride (floats): conflict-free float2 stores
constexpr int L1_SMEM = 2 * L1_KS * 128 + 16 * 128 + 16 * 8 + 8 * 8 * L1_MS * 4 + 64 * 8 + 32 * 4 + 16;

__global__ void __launch_bounds__(L1_NT, 1) lean1s_kernel(Params p) {
  asm volatile("" :: "l"(p.qkv), "l"(p.seq_lens), "l"(p.page_table), "l"(p.cache_loc), "l"(p.k_cache), "l"(p.v_cache),
               "l"(p.k_scale), "l"(p.v_scale), "l"(p.inv_freq), "l"(p.out));
  asm volatile("" :: "r"(p.qkv_stride), "r"(p.max_pages), "f"(p.qk_scale));
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* K16 = smem;                                              // [L1_KS][128] f16 keys, swizzled 16-byte chunks
  uint8_t* V16 = K16 + L1_KS * 128;                                 // [L1_KS][128] f16 values
  uint8_t* RXd = V16 + L1_KS * 128;                                 // [16 src][128 B] f16 row (owners)
  float2* RXml = reinterpret_cast<float2*>(RXd + 16 * 128);         // [16 src] (m, l)
  float* MRG = reinterpret_cast<float*>(RXml + 16);                 // [8 warps][8 rows][L1_MS] warp partials
  float2* MML = reinterpret_cast<float2*>(MRG + 8 * 8 * L1_MS);     // [8 warps][8 rows] (m, l)
  __half2* gsg = reinterpret_cast<__half2*>(MML + 64);              // [32] sigmoid(gate) of the owned row
  uint64_t* rxbar = reinterpret_cast<uint64_t*>(gsg + 32);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int kh = blockIdx.y & 1, b = blockIdx.y >> 1;
  const bool last = rank == 15, owner = rank < 8, xn = last && warp == 7;
  const __nv_bfloat16* qrow = p.qkv + (size_t)b * p.qkv_stride;
  const int* ptab = p.page_table + (size_t)b * p.max_pages;

  // ---- 1. independent loads: length, scales, the page-table row (into L2), the query fragments, RoPE frequency, gate, new rows
  const int P = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  {
    const int nl = (p.max_pages * 4 + 127) >> 7;
    for (int k = (kh * 16 + rank) * L1_NT + tid; k < nl; k += 2 * 16 * L1_NT)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + (size_t)k * 128));
  }
  // thread (g, t): head kh * 8 + g, dims 16c + 2t, +1 (a0) and 16c + 2t + 8, +9 (a2), c = 0..3
  uint32_t qw[4][2];
  {
    const uint32_t* qh = reinterpret_cast<const uint32_t*>(qrow + (kh * 8 + g) * 64);
    #pragma unroll
    for (int c = 0; c < 4; c++) { qw[c][0] = __ldg(qh + 8 * c + t); qw[c][1] = __ldg(qh + 8 * c + t + 4); }
  }
  const float fr = __ldg(p.inv_freq + lane);
  uint4 gv = make_uint4(0, 0, 0, 0);
  if (owner && warp == 1 && lane < 8)   // gate of the owned row (head kh * 8 + rank)
    gv = __ldg(reinterpret_cast<const uint4*>(qrow + (p.qkv_stride - 16 * 64) + (kh * 8 + rank) * 64 + lane * 8));
  uint4 nv = make_uint4(0, 0, 0, 0);
  int64_t cl = 0;
  if (xn) {   // lane -> (k/v (lane >> 3) & 1, 8-dim chunk lane & 7); lanes 16..31 repeat 0..15
    const int l16 = lane & 15;
    nv = __ldg(reinterpret_cast<const uint4*>(qrow + 16 * 64 + (l16 >> 3) * 2 * 64 + kh * 64 + (l16 & 7) * 8));
    cl = __ldg(p.cache_loc + b);
  }

  // ---- 2. keys: lane -> (slot 16w + 8i + (lane >> 2), 16-byte chunk lane & 3 of the KV head's 64-byte half row), i = 0, 1
  const int kbase = P - 2048 + 128 * rank;
  const int gk0 = 16 * warp + (lane >> 2), gc = lane & 3;
  int ent[2];
  #pragma unroll
  for (int i = 0; i < 2; i++) { const int pos = kbase + gk0 + 8 * i; ent[i] = pos >= 0 ? __ldg(ptab + pos) : -1; }
  float sn, cn;   // RoPE at position P, frequency lane (fills the entries' latency)
  sincosf((float)P * fr, &sn, &cn);
  uint4 kr[2], vr[2];
  #pragma unroll
  for (int i = 0; i < 2; i++) {
    if (ent[i] >= 0) {
      kr[i] = lv_ldg128(p.k_cache + ((size_t)ent[i] * 2 + kh) * 64 + 16 * gc);
      vr[i] = lv_ldg128(p.v_cache + ((size_t)ent[i] * 2 + kh) * 64 + 16 * gc);
    } else {
      kr[i] = make_uint4(0, 0, 0, 0); vr[i] = make_uint4(0, 0, 0, 0);
    }
  }
  if (tid == 0 && owner) {   // the merge's transaction barrier: 16 sources x (128 + 8) B
    mbar_init(smem_u32(rxbar), 1);
    mbar_arrive_expect_tx(smem_u32(rxbar), 16u * 136u);
  }
  if (owner && warp == 1 && lane < 8) {   // sigmoid(gate) -> f16
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gv);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f = __bfloat1622float2(gh[i]);
      gsg[lane * 4 + i] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * f.x)),
                                            rcp_approx(1.f + ex2(-1.4426950408889634f * f.y)));
    }
  }
  cluster_arrive();

  // ---- 3. query fragments: RMS norm (the quad holds the head's 64 dims), RoPE (frequencies 8c + t, + 4 from their lanes),
  // x (sm_scale * qk_scale_factor * log2 e * k_scale) -> f16 (scores in log2 units)
  uint32_t qa[4][2];
  {
    float x[4][4];
    float ss = 0.f;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      #pragma unroll
      for (int h = 0; h < 2; h++) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw[c][h]));
        x[c][2 * h] = f.x; x[c][2 * h + 1] = f.y;
        ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
      }
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qk_scale * 1.4426950408889634f * ks;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      #pragma unroll
      for (int h = 0; h < 2; h++) {
        const int f = 8 * c + t + 4 * h;
        const float cs = __shfl_sync(0xffffffffu, cn, f), sv = __shfl_sync(0xffffffffu, sn, f);
        const float a = x[c][2 * h], d = x[c][2 * h + 1];
        qa[c][h] = f16x2((a * cs - d * sv) * sc, (a * sv + d * cs) * sc);
      }
    }
  }
  if (xn) {   // ---- the new key (RMS norm, RoPE) and value -> e4m3 -> cache row and key slot 128; zero slots 129..143
    const int l16 = lane & 15, kind = l16 >> 3, ch = l16 & 7;
    float x[8];
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&nv);
    #pragma unroll
    for (int i = 0; i < 4; i++) { const float2 f = __bfloat1622float2(hv[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const float cs = __shfl_sync(0xffffffffu, cn, ch * 4 + i), sv = __shfl_sync(0xffffffffu, sn, ch * 4 + i);
      if (kind == 0) {
        const float a = x[2 * i] * rn, d = x[2 * i + 1] * rn;
        x[2 * i] = a * cs - d * sv;
        x[2 * i + 1] = a * sv + d * cs;
      }
    }
    const float isc = 1.f / (kind == 0 ? ks : vs);
    uint2 w;
    w.x = e4m3x2(x[0] * isc, x[1] * isc) | (e4m3x2(x[2] * isc, x[3] * isc) << 16);
    w.y = e4m3x2(x[4] * isc, x[5] * isc) | (e4m3x2(x[6] * isc, x[7] * isc) << 16);
    if (lane < 16) {
      *reinterpret_cast<uint2*>((kind == 0 ? p.k_cache : p.v_cache) + (cl * 2 + kh) * 64 + ch * 8) = w;
      uint4 hc;
      fp8x4_to_f16(w.x, hc.x, hc.y);
      fp8x4_to_f16(w.y, hc.z, hc.w);
      *reinterpret_cast<uint4*>((kind == 0 ? K16 : V16) + lv_swz(128, ch)) = hc;
    }
    #pragma unroll
    for (int k = lane; k < 240; k += 32)   // slots 129..143 of K16 and V16
      *reinterpret_cast<uint4*>((k < 120 ? K16 : V16) + 129 * 128 + (k < 120 ? k : k - 120) * 16) = make_uint4(0, 0, 0, 0);
  }

  // ---- 4. the warp's gathered rows as f16 tiles (read only by this warp)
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
  __syncwarp();

  // ---- 5. S = Q.K^T over key slots 16w..16w+15 (+ the new key's n-tile), softmax with the warp's own max, O = P.V (row g)
  const uint32_t K16u = smem_u32(K16), V16u = smem_u32(V16);
  float sc[3][4];
  #pragma unroll
  for (int n = 0; n < 3; n++) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
  {
    const int kr0 = 16 * warp + (lane & 7) + ((lane >> 4) << 3);
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      uint32_t b0, b1, b2, b3;
      lv_ldsm4(K16u + lv_swz(kr0, 2 * c + ((lane >> 3) & 1)), b0, b1, b2, b3);
      hmma(sc[0], qa[c][0], 0u, qa[c][1], 0u, b0, b1);
      hmma(sc[1], qa[c][0], 0u, qa[c][1], 0u, b2, b3);
    }
  }
  if (xn) {
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      uint32_t b0, b1;
      lv_ldsm2(K16u + lv_swz(128 + (lane & 7), 2 * c + ((lane >> 3) & 1)), b0, b1);
      hmma(sc[2], qa[c][0], 0u, qa[c][1], 0u, b0, b1);
    }
  }
  {   // past key slot kk valid iff kk >= max(1, 2048 - P) - 128 rank; of the new key's n-tile only slot 128
    const int lo = max(1, 2048 - P) - 128 * rank;
    if (lo > 16 * warp) {
      #pragma unroll
      for (int n = 0; n < 2; n++)
        #pragma unroll
        for (int e = 0; e < 2; e++)
          if (16 * warp + 8 * n + 2 * t + e < lo) sc[n][e] = -INFINITY;
    }
    if (xn) { if (t > 0) sc[2][0] = -INFINITY; sc[2][1] = -INFINITY; }
  }
  float m = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
  if (xn) m = fmaxf(m, sc[2][0]);
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  const float z = m == -INFINITY ? 0.f : m;
  const uint32_t p0 = lv_h2ex2(f16x2(sc[0][0] - z, sc[0][1] - z)), p1 = lv_h2ex2(f16x2(sc[1][0] - z, sc[1][1] - z));
  __half2 l2 = __hadd2(*reinterpret_cast<const __half2*>(&p0), *reinterpret_cast<const __half2*>(&p1));
  float o[8][4];
  #pragma unroll
  for (int n = 0; n < 8; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  {
    const int vr0 = 16 * warp + (lane & 7) + (((lane >> 3) & 1) << 3);
    #pragma unroll
    for (int np = 0; np < 4; np++) {
      uint32_t b0, b1, b2, b3;
      lv_ldsm4t(V16u + lv_swz(vr0, 2 * np + (lane >> 4)), b0, b1, b2, b3);
      hmma(o[2 * np], p0, 0u, p1, 0u, b0, b1);
      hmma(o[2 * np + 1], p0, 0u, p1, 0u, b2, b3);
    }
  }
  if (xn) {   // second k-step: keys 128..143 (only 128 is live; 129..143 are zero rows with P = 0)
    const uint32_t px = lv_h2ex2(f16x2(sc[2][0] - z, sc[2][1] - z));
    l2 = __hadd2(l2, *reinterpret_cast<const __half2*>(&px));
    const int vr0 = 128 + (lane & 7) + (((lane >> 3) & 1) << 3);
    #pragma unroll
    for (int np = 0; np < 4; np++) {
      uint32_t b0, b1, b2, b3;
      lv_ldsm4t(V16u + lv_swz(vr0, 2 * np + (lane >> 4)), b0, b1, b2, b3);
      hmma(o[2 * np], px, 0u, 0u, 0u, b0, b1);
      hmma(o[2 * np + 1], px, 0u, 0u, 0u, b2, b3);
    }
  }
  float l = __low2float(l2) + __high2float(l2);
  l += __shfl_xor_sync(0xffffffffu, l, 1);
  l += __shfl_xor_sync(0xffffffffu, l, 2);

  // ---- 6. the 8 warps' partials (row g: dims 8n + 2t, +1) -> shared memory; warp r combines row r (dims 2 lane, +1) and pushes it,
  // normalized, to its owner (CTA r)
  {
    float* mr = MRG + (warp * 8 + g) * L1_MS + 2 * t;
    #pragma unroll
    for (int n = 0; n < 8; n++) *reinterpret_cast<float2*>(mr + 8 * n) = make_float2(o[n][0], o[n][1]);
    if (t == 0) MML[warp * 8 + g] = make_float2(m, l);
  }
  __syncthreads();
  {
    const int r = warp;
    float2 ml[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) ml[k] = MML[k * 8 + r];
    float M = ml[0].x;
    #pragma unroll
    for (int k = 1; k < 8; k++) M = fmaxf(M, ml[k].x);
    float a0 = 0.f, a1 = 0.f, L = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      const float w = ml[k].x == -INFINITY ? 0.f : ex2(ml[k].x - M);
      const float2 v = *reinterpret_cast<const float2*>(MRG + (k * 8 + r) * L1_MS + 2 * lane);
      a0 = fmaf(w, v.x, a0); a1 = fmaf(w, v.y, a1); L = fmaf(w, ml[k].y, L);
    }
    const float inv = L > 0.f ? rcp_approx(L) : 0.f;
    const uint32_t h0 = f16x2(a0 * inv, a1 * inv);
    const uint32_t h1 = __shfl_down_sync(0xffffffffu, h0, 1), h2 = __shfl_down_sync(0xffffffffu, h0, 2),
                   h3 = __shfl_down_sync(0xffffffffu, h0, 3);
    cluster_wait();
    const uint32_t bar = map_rank(smem_u32(rxbar), r);
    if ((lane & 3) == 0) st_async_v4u(map_rank(smem_u32(RXd) + rank * 128 + 4 * lane, r), make_uint4(h0, h1, h2, h3), bar);
    if (lane == 0) st_async_v2(map_rank(smem_u32(RXml) + rank * 8, r), M, L, bar);
  }
  if (!owner || warp != 0) return;
  // ---- 7. owner (warp 0, dims 2 lane, +1): sum the 16 partials with weights l 2^(m - OFFSET), RMS norm, sigmoid(gate), store
  mbar_wait(smem_u32(rxbar), 0);
  float a0 = 0.f, a1 = 0.f, ls = 0.f;
  #pragma unroll
  for (int s2 = 0; s2 < 16; s2++) {   // fixed reference: bounded logits; empty partials have l = 0
    const float2 ml = RXml[s2];
    const float w = ml.y * ex2(ml.x - OFFSET);
    const float2 hv = __half22float2(*reinterpret_cast<const __half2*>(RXd + s2 * 128 + 4 * lane));
    a0 = fmaf(w, hv.x, a0); a1 = fmaf(w, hv.y, a1); ls += w;
  }
  const float inv = ls > 0.f ? vs * rcp_approx(ls) : 0.f;
  a0 *= inv; a1 *= inv;
  float ss = a0 * a0 + a1 * a1;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float2 gg = __half22float2(gsg[lane]);
  *reinterpret_cast<__nv_bfloat162*>(p.out + ((size_t)b * 16 + kh * 8 + rank) * 64 + 2 * lane) =
      __floats2bfloat162_rn(a0 * rr * gg.x, a1 * rr * gg.y);
}
'''

rep("\n}  // namespace\n", KERNEL + "\n}  // namespace\n")

HOST = r'''
void run_lean1s(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, int64_t B, double qk_scale) {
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
  p.B = B; p.Hq = 16; p.Hkv = 2; p.qkv_stride = qkv.size(-1); p.max_pages = page_table.size(1);
  p.qk_scale = (float)qk_scale;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16, 2 * B, 1);
  cfg.blockDim = dim3(L1_NT, 1, 1);
  cfg.dynamicSmemBytes = L1_SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 16; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaFuncSetAttribute(lean1s_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L1_SMEM);
  cudaFuncSetAttribute(lean1s_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchKernelEx(&cfg, lean1s_kernel, p);
}

// ---------------------------------------------------------------- co-resident clusters (occupancy API, per GPU)'''
rep("\n// ---------------------------------------------------------------- co-resident clusters (occupancy API, per GPU)", HOST)
rep("std::vector<int64_t> cluster_caps();\n",
    "void run_lean1s(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,\n"
    "                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,\n"
    "                torch::Tensor inv_freq, torch::Tensor out, int64_t B, double qk_scale);\n"
    "std::vector<int64_t> cluster_caps();\n")
rep('functions=["run", "run_lean8s", "cluster_caps"]', 'functions=["run", "run_lean8s", "run_lean1s", "cluster_caps"]')
rep("LEAN_V1S = True ", "LEAN_D1S = True         # decode1 sliding on the lean kernel (lean1s)\nLEAN_V1S = True ")
rep('''    if (LEAN_V1S and length == 8 and cfg["window"] == 2048''',
'''    if (LEAN_D1S and length == 1 and cfg["window"] == 2048 and batch == 1 and page == 1 and hkv == 2 and hq == 16
            and cfg["rope_theta"] and caps1.get(16, 0) >= 2):
        lkey = ("lean8s", cfg["rope_theta"], dev)
        if lkey not in _bufs:
            theta = cfg["rope_theta"]
            _bufs[lkey] = (1.0 / (theta ** (torch.arange(0, d, 2, device=dev).float() / d))).contiguous()
        out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
        _module().run_lean1s(qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
                             data["k_scale"], data["v_scale"], _bufs[lkey], out, batch, cfg["sm_scale"] * cfg["qk_scale_factor"])
        return out
    if (LEAN_V1S and length == 8 and cfg["window"] == 2048''')
open(out, "w").write(src)
print("wrote", out, len(src))
