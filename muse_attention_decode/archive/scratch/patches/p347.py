"""p347 (on sub_v345.py): lean batched decode sliding kernel (lean1b) for q_len 1, window 2048, page 1, 2 KV heads, B >= 2:
one cluster of C CTAs per (request, KV head), NW warps per CTA, 64 keys per warp gathered by the warp itself straight into registers
-> warp-private e4m3 rows in shared memory -> S^T = K.Q^T (tile_l1 style, scores in log2 units) -> each warp pushes its normalized
partial to the rows' owners (head hd -> CTA hd % C), which sum C * NW contributions and finalize.
usage: python p347.py SRC DST"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()

DEV = r'''
// ================================================================ lean batched decode sliding (q_len 1, window 2048, page 1, RoPE, 2 KV
// heads, 8 query heads per KV head). grid (C, 2 B), clusters of C = 2048 / (64 NW), NW warps. CTA r of (request b, KV head kh) takes the
// window positions [P - 2047 + 64 NW r, +64 NW) (P = seq_lens[b]; the last slot of the last CTA is the new key). Warp w gathers its 64
// keys (lane -> key 8i + (lane >> 2), 16-byte chunk lane & 3 of the 64-byte K and V half rows) into registers, stores them as e4m3 rows
// (key k: K chunks c at (c ^ (k & 7)) << 4, V chunks at ((4 + c) ^ (k & 7)) << 4 of its 128-byte row) and computes two 32-key tiles.
DEVI const uint8_t* lb_k(const uint8_t* t, int k, int c) { return t + k * 128 + ((c ^ (k & 7)) << 4); }
DEVI const uint8_t* lb_v(const uint8_t* t, int k, int c) { return t + k * 128 + (((4 + c) ^ (k & 7)) << 4); }
DEVI uint4 lb_ldg128(const void* a) {
  uint4 v;
  asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
  return v;
}
// one warp, 32 keys [key_off, +32) of its rows: S^T = K.Q^T (scores in log2 units), online softmax (p = 2^(s - m)), O^T += V^T.P^T
DEVI void lb_tile(const uint8_t* tile, int key_off, bool need_mask, int kp0, int lo, int hi, const uint32_t (&qb)[4][2], Acc1& A, int g, int t) {
  float s[2][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    const int k0 = key_off + 16 * mi + g, k1 = k0 + 8;
    const uint4 x0 = *reinterpret_cast<const uint4*>(lb_k(tile, k0, t));
    const uint4 x1 = *reinterpret_cast<const uint4*>(lb_k(tile, k1, t));
    const uint32_t xa[4] = {x0.x, x0.y, x0.z, x0.w}, xb[4] = {x1.x, x1.y, x1.z, x1.w};
    s[mi][0] = s[mi][1] = s[mi][2] = s[mi][3] = 0.f;
    #pragma unroll
    for (int r = 0; r < 4; r++) {
      uint32_t a0, a1, a2, a3;
      fp8x4_to_f16(xa[r], a0, a2);
      fp8x4_to_f16(xb[r], a1, a3);
      hmma(s[mi], a0, a1, a2, a3, qb[r][0], qb[r][1]);
    }
  }
  if (need_mask) {
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const int kp = kp0 + key_off + 16 * mi + g + ((e >> 1) << 3);
        if (kp < lo || kp > hi) s[mi][e] = -INFINITY;
      }
  }
  float mn[2];
  bool grow = false;
  #pragma unroll
  for (int c = 0; c < 2; c++) {
    float mx = fmaxf(fmaxf(s[0][c], s[0][c + 2]), fmaxf(s[1][c], s[1][c + 2]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    mn[c] = fmaxf(A.m[c], mx);
    grow |= mn[c] > A.m[c];
  }
  if (__any_sync(0xffffffffu, grow)) {
    #pragma unroll
    for (int c = 0; c < 2; c++) {
      const float alpha = (mn[c] == -INFINITY) ? 1.f : ex2(A.m[c] - mn[c]);
      A.l[c] *= alpha;
      #pragma unroll
      for (int dm = 0; dm < 4; dm++) { A.o[dm][c] *= alpha; A.o[dm][c + 2] *= alpha; }
      A.m[c] = mn[c];
    }
  }
  const float z0 = (A.m[0] == -INFINITY) ? 0.f : A.m[0], z1 = (A.m[1] == -INFINITY) ? 0.f : A.m[1];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    const float p0 = ex2(s[mi][0] - z0), p1 = ex2(s[mi][1] - z1);
    const float p2 = ex2(s[mi][2] - z0), p3 = ex2(s[mi][3] - z1);
    A.l[0] += p0 + p2;
    A.l[1] += p1 + p3;
    const uint32_t b0 = movtrans(f16x2(p0, p1)), b1 = movtrans(f16x2(p2, p3));
    const int kb = key_off + 16 * mi + 2 * t;
    const int ch = g >> 1, sub = (g & 1) << 3;
    const uint2 v0_ = *reinterpret_cast<const uint2*>(lb_v(tile, kb, ch) + sub);
    const uint2 v1_ = *reinterpret_cast<const uint2*>(lb_v(tile, kb + 1, ch) + sub);
    const uint2 v2_ = *reinterpret_cast<const uint2*>(lb_v(tile, kb + 8, ch) + sub);
    const uint2 v3_ = *reinterpret_cast<const uint2*>(lb_v(tile, kb + 9, ch) + sub);
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const uint32_t x0 = hf ? v0_.y : v0_.x, x1 = hf ? v1_.y : v1_.x;
      const uint32_t x2 = hf ? v2_.y : v2_.x, x3 = hf ? v3_.y : v3_.x;
      uint32_t r0, r1, r2, r3;
      fp8x4_to_f16(__byte_perm(x0, x1, 0x5140), r0, r1);
      fp8x4_to_f16(__byte_perm(x2, x3, 0x5140), r2, r3);
      hmma(A.o[2 * hf], r0, r1, r2, r3, b0, b1);
      fp8x4_to_f16(__byte_perm(x0, x1, 0x7362), r0, r1);
      fp8x4_to_f16(__byte_perm(x2, x3, 0x7362), r2, r3);
      hmma(A.o[2 * hf + 1], r0, r1, r2, r3, b0, b1);
    }
  }
}

template <int NW>
__global__ void __launch_bounds__(NW * 32, 1) lean1b_kernel(Params p) {
  constexpr int C = 2048 / (64 * NW), KPC = 64 * NW, RPO = 8 / C, NCON = C * NW;   // RPO rows per owner, NCON contributions per row
  asm volatile("" :: "l"(p.qkv), "l"(p.seq_lens), "l"(p.page_table), "l"(p.cache_loc), "l"(p.k_cache), "l"(p.v_cache),
               "l"(p.k_scale), "l"(p.v_scale), "l"(p.inv_freq), "l"(p.out));
  asm volatile("" :: "r"(p.Hq), "r"(p.Hkv), "r"(p.qkv_stride), "r"(p.max_pages), "f"(p.qk_scale));
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* KV = smem;                                              // [KPC][128] e4m3 K | V half rows (warp w: rows 64w..64w+63)
  uint8_t* RXd = KV + KPC * 128;                                   // [NCON][RPO][128 B] f16 rows
  float2* RXml = reinterpret_cast<float2*>(RXd + NCON * RPO * 128);   // [NCON][RPO] (m, l)
  uint8_t* Qs = reinterpret_cast<uint8_t*>(RXml + NCON * RPO);     // [8][64] f16 scaled queries
  float2* sct = reinterpret_cast<float2*>(Qs + 8 * 128);           // [32] (cos, sin) at position P
  __half2* gsg = reinterpret_cast<__half2*>(sct + 32);             // [RPO][32] sigmoid(gate)
  int64_t* scl = reinterpret_cast<int64_t*>(gsg + RPO * 32);       // [1] cache row of the new token
  uint64_t* rxbar = reinterpret_cast<uint64_t*>(scl + 2);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int kh = blockIdx.y % p.Hkv, b = blockIdx.y / p.Hkv;
  const bool lastc = rank == C - 1;
  const __nv_bfloat16* qrow = p.qkv + (size_t)b * p.qkv_stride;
  const int* ptab = p.page_table + (size_t)b * p.max_pages;

  // ---- 1. length, scales; this warp's 64 keys: page-table entries, then the K and V half rows into registers
  const int P = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const int kp0 = P - 2047 + KPC * rank;                           // position of the CTA's key 0
  const int wk0 = 64 * warp + (lane >> 2), gc = lane & 3;          // this lane's keys wk0 + 8i
  int ent[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    const int pos = kp0 + wk0 + 8 * i;
    ent[i] = (pos >= 0 && pos < P) ? __ldg(ptab + pos) : -1;       // position P (the new key) comes from the projection
  }
  // independent: query rows, gate rows of the owned heads, new key/value rows, RoPE frequencies, cache row
  uint4 qv = make_uint4(0, 0, 0, 0), gv = make_uint4(0, 0, 0, 0), nv = make_uint4(0, 0, 0, 0);
  float fr = 0.f;
  int64_t cl = 0;
  if (tid < 64) qv = __ldg(reinterpret_cast<const uint4*>(qrow + (kh * 8 + (tid >> 3)) * 64 + (tid & 7) * 8));   // head tid >> 3, dims 8 (tid & 7)
  else if (tid < 64 + 8 * RPO) {   // owned heads hd = rank + C lr, lr = (tid - 64) >> 3
    const int lr = (tid - 64) >> 3;
    gv = __ldg(reinterpret_cast<const uint4*>(qrow + (p.qkv_stride - p.Hq * 64) + (kh * 8 + rank + C * lr) * 64 + ((tid - 64) & 7) * 8));
  } else if (tid >= 96 && tid < 128) fr = __ldg(p.inv_freq + (tid - 96));
  if (lastc && tid >= 128 && tid < 144) nv = __ldg(reinterpret_cast<const uint4*>(qrow + p.Hq * 64 + ((tid - 128) >> 3) * p.Hkv * 64 + kh * 64 + ((tid - 128) & 7) * 8));
  if (lastc && tid == 144) cl = __ldg(p.cache_loc + b);
  uint4 kr[8], vr[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    if (ent[i] >= 0) {
      kr[i] = lb_ldg128(p.k_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
      vr[i] = lb_ldg128(p.v_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
    } else {
      kr[i] = make_uint4(0, 0, 0, 0); vr[i] = make_uint4(0, 0, 0, 0);
    }
  }
  if (tid >= 96 && tid < 128) {   // RoPE at position P
    float sn, cn;
    sincosf((float)P * fr, &sn, &cn);
    sct[tid - 96] = make_float2(cn, sn);
  }
  if (lastc && tid == 144) scl[0] = cl;
  if (tid >= 64 && tid < 64 + 8 * RPO) {   // sigmoid(gate) -> f16
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const int lr = (tid - 64) >> 3, c8 = (tid - 64) & 7;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f = __bfloat1622float2(gh[i]);
      gsg[lr * 32 + c8 * 4 + i] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * f.x)), rcp_approx(1.f + ex2(-1.4426950408889634f * f.y)));
    }
  }
  if (tid == 32) {   // the merge's transaction barrier: RPO rows x NCON contributions x (128 + 8) B
    mbar_init(smem_u32(rxbar), 1);
    mbar_arrive_expect_tx(smem_u32(rxbar), (uint32_t)(RPO * NCON * 136));
  }
  __syncthreads();   // RoPE table
  cluster_arrive();
  // ---- 2. queries (head tid >> 3, dims 8 (tid & 7)): RMS norm, RoPE, x (sm_scale * qk_scale_factor * log2 e * k_scale) -> f16;
  // the new key (last CTA): RMS norm, RoPE -> e4m3 -> cache row and key slot KPC - 1; the new value likewise
  if (tid < 64) {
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
      const float2 cs = sct[(tid & 7) * 4 + i];
      const float a = x[2 * i], c = x[2 * i + 1];
      x[2 * i] = (a * cs.x - c * cs.y) * sc;
      x[2 * i + 1] = (a * cs.y + c * cs.x) * sc;
    }
    *reinterpret_cast<uint4*>(Qs + (tid >> 3) * 128 + (tid & 7) * 16) = make_uint4(f16x2(x[0], x[1]), f16x2(x[2], x[3]), f16x2(x[4], x[5]), f16x2(x[6], x[7]));
  }
  if (lastc && tid >= 128 && tid < 144) {
    const int kind = (tid - 128) >> 3, ch = (tid - 128) & 7;
    float x[8];
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&nv);
    #pragma unroll
    for (int i = 0; i < 4; i++) { const float2 f = __bfloat1622float2(hv[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
    if (kind == 0) {
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 cs = sct[ch * 4 + i];
        const float a = x[2 * i] * rn, c = x[2 * i + 1] * rn;
        x[2 * i] = a * cs.x - c * cs.y;
        x[2 * i + 1] = a * cs.y + c * cs.x;
      }
    }
    const float isc = 1.f / (kind == 0 ? ks : vs);
    uint2 w;
    w.x = e4m3x2(x[0] * isc, x[1] * isc) | (e4m3x2(x[2] * isc, x[3] * isc) << 16);
    w.y = e4m3x2(x[4] * isc, x[5] * isc) | (e4m3x2(x[6] * isc, x[7] * isc) << 16);
    *reinterpret_cast<uint2*>((kind == 0 ? p.k_cache : p.v_cache) + (scl[0] * p.Hkv + kh) * 64 + ch * 8) = w;
    // key slot KPC - 1: 8-dim piece ch of the 16-byte chunk ch >> 1
    *reinterpret_cast<uint2*>(const_cast<uint8_t*>(kind == 0 ? lb_k(KV, KPC - 1, ch >> 1) : lb_v(KV, KPC - 1, ch >> 1)) + (ch & 1) * 8) = w;
  }
  __syncthreads();   // queries, the new key's slot
  // ---- 3. this warp's rows: e4m3 into its 64 slots (the new key's slot is already there), then two 32-key tiles
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    const int k = wk0 + 8 * i;
    if (!(lastc && k == KPC - 1)) {
      *reinterpret_cast<uint4*>(const_cast<uint8_t*>(lb_k(KV, k, gc))) = kr[i];
      *reinterpret_cast<uint4*>(const_cast<uint8_t*>(lb_v(KV, k, gc))) = vr[i];
    }
  }
  __syncwarp();
  uint32_t qb[4][2];
  {   // B = Q^T: head g, dims [16t, 16t+16): k-step r -> words 2r, 2r+1
    const uint4 w0 = *reinterpret_cast<const uint4*>(Qs + g * 128 + t * 32);
    const uint4 w1 = *reinterpret_cast<const uint4*>(Qs + g * 128 + t * 32 + 16);
    qb[0][0] = w0.x; qb[0][1] = w0.y; qb[1][0] = w0.z; qb[1][1] = w0.w;
    qb[2][0] = w1.x; qb[2][1] = w1.y; qb[3][0] = w1.z; qb[3][1] = w1.w;
  }
  Acc1 A;
  A.m[0] = A.m[1] = -INFINITY; A.l[0] = A.l[1] = 0.f;
  #pragma unroll
  for (int dm = 0; dm < 4; dm++) A.o[dm][0] = A.o[dm][1] = A.o[dm][2] = A.o[dm][3] = 0.f;
  const bool need_mask = kp0 + 64 * warp < 0 || P < 2047;
  const int lo = max(0, P - 2047);
  lb_tile(KV, 64 * warp, need_mask, kp0, lo, P, qb, A, g, t);
  lb_tile(KV, 64 * warp + 32, need_mask, kp0, lo, P, qb, A, g, t);
  // ---- 4. push the normalized partial rows (heads 2t, 2t+1; dims 8g..8g+7) to their owners: head hd -> CTA hd % C, row hd / C
  cluster_wait();
  const uint32_t rxu = smem_u32(RXd), mlu = smem_u32(RXml), baru = smem_u32(rxbar);
  const int con = rank * NW + warp;
  #pragma unroll
  for (int c = 0; c < 2; c++) {
    float l = A.l[c];
    l += __shfl_xor_sync(0xffffffffu, l, 4);
    l += __shfl_xor_sync(0xffffffffu, l, 8);
    l += __shfl_xor_sync(0xffffffffu, l, 16);
    const float inv = l > 0.f ? rcp_approx(l) : 0.f;
    const int hd = 2 * t + c, own = hd % C, lr = hd / C;
    const uint32_t dst = map_rank(rxu + (con * RPO + lr) * 128 + g * 16, own), bar = map_rank(baru, own);
    st_async_v4u(dst, make_uint4(f16x2(A.o[0][c] * inv, A.o[0][c + 2] * inv), f16x2(A.o[1][c] * inv, A.o[1][c + 2] * inv),
                                 f16x2(A.o[2][c] * inv, A.o[2][c + 2] * inv), f16x2(A.o[3][c] * inv, A.o[3][c + 2] * inv)), bar);
    if (g == 0) st_async_v2(map_rank(mlu + (con * RPO + lr) * 8, own), A.m[c], l, bar);
  }
  if (warp >= RPO) return;
  // ---- 5. owner rows (warp lr: head rank + C lr, dims 2 lane, 2 lane + 1): weights l 2^(m - M), RMS norm, sigmoid(gate), store
  {
    const int lr = warp;
    mbar_wait(smem_u32(rxbar), 0);
    float M = -INFINITY;
    #pragma unroll 8
    for (int k = 0; k < NCON; k++) M = fmaxf(M, RXml[k * RPO + lr].x);
    float a0 = 0.f, a1 = 0.f, ls = 0.f;
    #pragma unroll 8
    for (int k = 0; k < NCON; k++) {
      const float2 ml = RXml[k * RPO + lr];
      const float w = ml.x == -INFINITY ? 0.f : ml.y * ex2(ml.x - M);
      const float2 hv = __half22float2(*reinterpret_cast<const __half2*>(RXd + (k * RPO + lr) * 128 + lane * 4));
      a0 = fmaf(w, hv.x, a0); a1 = fmaf(w, hv.y, a1); ls += w;
    }
    const float inv = ls > 0.f ? vs * rcp_approx(ls) : 0.f;
    a0 *= inv; a1 *= inv;
    float ss = a0 * a0 + a1 * a1;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float2 gg = __half22float2(gsg[lr * 32 + lane]);
    const __nv_bfloat162 ov = __floats2bfloat162_rn(a0 * r * gg.x, a1 * r * gg.y);
    *reinterpret_cast<__nv_bfloat162*>(p.out + ((size_t)b * p.Hq + kh * 8 + rank + C * lr) * 64 + 2 * lane) = ov;
  }
}
'''

HOST = r'''
void run_lean1b(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, int64_t NW, double qk_scale) {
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
  const int C = 2048 / (64 * (int)NW), KPC = 64 * (int)NW, RPO = 8 / C, NCON = C * (int)NW;
  const size_t smem = (size_t)KPC * 128 + (size_t)NCON * RPO * 136 + 8 * 128 + 32 * 8 + RPO * 32 * 4 + 16 + 16;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C, Hkv * B, 1);
  cfg.blockDim = dim3(32 * NW, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  auto kern = NW == 16 ? lean1b_kernel<16> : lean1b_kernel<8>;   // NW >= 5: threads 128..144 prepare the new key
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchKernelEx(&cfg, kern, p);
}
'''

DECL = '''
void run_lean1b(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, int64_t NW, double qk_scale);
'''

assert s.count("}  // namespace") == 1
s = s.replace("}  // namespace", DEV + "\n}  // namespace", 1)
i = s.index('\n"""\n\nCPP_SRC = """')
s = s[:i] + HOST + s[i:]
i = s.index('CPP_SRC = """') + len('CPP_SRC = """')
j = s.index('"""', i)
s = s[:j] + DECL + s[j:]
s = s.replace('functions=["run", "run_lean8s"]', 'functions=["run", "run_lean8s", "run_lean1b"]', 1)
import re
s = re.sub(r'load_inline\("muse_attn_v3\d\d"', 'load_inline("muse_attn_v347"', s, count=1)
DISPATCH = '''
    if (LEAN_D1B and length == 1 and cfg["window"] == 2048 and batch in LEAN_D1B_NW and page == 1 and hkv == 2 and hq == 16
            and cfg["rope_theta"]):
        lkey = ("lean", cfg["rope_theta"], dev)
        if lkey not in _bufs:
            theta = cfg["rope_theta"]
            _bufs[lkey] = (1.0 / (theta ** (torch.arange(0, d, 2, device=dev).float() / d))).contiguous()
        out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
        _module().run_lean1b(qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
                             data["k_scale"], data["v_scale"], _bufs[lkey], out, batch, hq, hkv, LEAN_D1B_NW[batch],
                             cfg["sm_scale"] * cfg["qk_scale_factor"])
        return out
'''
anchor = '    max_pages = data["page_table"].shape[1]\n'
assert s.count(anchor) == 1
s = s.replace(anchor, anchor + DISPATCH, 1)
s = s.replace("\nLEAN_V1S = True", "\nLEAN_D1B = True         # batched decode sliding on the lean kernel (lean1b)\nLEAN_D1B_NW = {16: 8, 32: 16}   # warps per CTA (C = 2048 / (64 NW) CTAs per (request, KV head))\nLEAN_V1S = True", 1)
open(dst, "w").write(s)
print("wrote", dst)
