"""moe8 with the T = 1 layer tail fused in (M8 "unpooler tail", p.ut != nullptr): dev/moe8_src_pre_pf.py (= v184's moe8)
-> dev/moe8_src_ut.py.

After its expert loop every CTA multiplies its share of the unpooler's first 1024 rows (BF16 wgemm tile images,
8 row blocks x 64 k-chunks = 512 tiles of 16 KB, two per ring stage, streamed by the producer right after its last
expert stage) by the eight route columns bf16(z[s] * gs2[e_s] * (1 + w_post)) (the z-mode B of build_v179's unpooler),
adds the partial products into uY [8][1024] and the routes' sums of squares into uss [8] (row block 0's tiles only),
after one grid barrier (every CTA's W2 reductions into z complete). The last CTA to finish then does bnd4z's work for
token 0 (route combine c_s = topw_s * rsqrt(uss_s / 4096 + 1e-8), the residual boundary over 8192 features, the next
attention input), re-zeroes uY / uss / the local routes' z rows; every CTA zeroes its share of the layer's at-rest
buffer (uzb). This replaces the unpooler (wgemmz) and the last boundary (bnd4z) kernels at T = 1.
python make_m8ut.py"""
import re

D = "/home/ubuntu/okc-work/muse_decode_layer/dev/"
s = open(D + "moe8_src_pre_pf.py").read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


# ---- Params
rep("""  int dynpct;
  int* pool;
""", """  int dynpct;
  int* pool;
  // fused layer tail (T = 1, ut != nullptr): unpooler rows 0..1023 x the route columns, then bnd4z's combine + boundary
  const uint8_t* ut;        // unpooler wgemm tile images [8 row blocks][64 k-chunks][16 KB] (the first 512 tiles)
  float* uY;                // [8][1024] route partial products, zero at rest
  float* uss;               // [8] route sums of squares, zero at rest
  const float* ugb;         // [8192] g_postffn (boundary b gain)
  const float* us;          // [8192] residual stream in (s1)
  const float* ua;          // [8192] alpha
  const float* ub;          // [8192] beta
  const float* ugn;         // [8192] next attention-norm gain
  float* us_out;            // [8192] residual stream out
  __nv_bfloat16* uh;        // [8192] next attention input
  float4* uzb;              // the layer's at-rest buffer (zeroed here)
  int uzn4;
  unsigned* ubar;           // [0] arrivals, [1] generation, [2] finished CTAs (zero at rest except [1])
""")

# ---- helpers: ldmatrix
rep("__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }",
    """__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}
__device__ __forceinline__ void cpa16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpa_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ uint32_t bf2u(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h);
}""")

# ---- producer: the unpooler tiles after the last expert stage (two 16 KB tiles per ring stage)
rep("""        claim_finish();
        if (ui == UL_END) break;
      }
    }""", """        claim_finish();
        if (ui == UL_END) break;
      }
      if (p.ut != nullptr) {   // fused tail: this CTA's unpooler tiles [uu0, uu1) of 512, continuing the slot sequence
        const int uu0 = (int)(512L * blockIdx.x / gridDim.x), uu1 = (int)(512L * (blockIdx.x + 1) / gridDim.x);
        for (int u = uu0; u < uu1; u += 2) {
          const int slot = n % NSLOT, nt = min(2, uu1 - u);
          mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
          mbar_expect_tx(bars_s + slot * 8, (uint32_t)(nt * 16384));
          for (int j = 0; j < nt; j++)
            tma_load_ef(ring_s + slot * STAGE + j * 16384, p.ut + (size_t)(u + j) * 16384, 16384, bars_s + slot * 8, pol_first);
          n++;
        }
      }
    }""")

# ---- consumers: remember the stage counter for the tail (n is the consumer's ring position)
# the consumer block declares `int n = 0;` after `const int g = lane >> 2, c = lane & 3;`
rep("""  } else if (warp < NCW) {
    const int g = lane >> 2, c = lane & 3;
    int n = 0;""", """  } else if (warp < NCW) {
    const int g = lane >> 2, c = lane & 3;
    int n = 0;
    int& n_tail = n_tail_sh;""")
rep("""    M8T(59);
  } else {""", """    M8T(59);
    n_tail = n;
  } else {""")
# a shared slot for one consumer's final ring position (all consumers end at the same n)
rep("""  if (warp == W_PROD) {
    // dynamic tail: the producer writes into the partner's shared memory, so it waits for the cluster first""",
    """  __shared__ int n_tail_arr[NCW];
  int n_tail_sh = 0;
  if (warp == W_PROD) {
    // dynamic tail: the producer writes into the partner's shared memory, so it waits for the cluster first""")

# ---- the tail, after cluster_sync
rep("""  __syncwarp();
  cluster_sync();   // neither CTA leaves while its partner may still access its shared memory
  M8T(60);""", """  __syncwarp();
  if (warp < NCW && lane == 0) n_tail_arr[warp] = n_tail_sh;
  cluster_sync();   // neither CTA leaves while its partner may still access its shared memory
  M8T(60);
  if (p.ut != nullptr) {
    // (a) grid barrier: every CTA's W2 reductions into z are complete (CTA barrier, then one fenced arrival per CTA)
    __shared__ int is_last;
    __syncthreads();
    if (tid == 0) {
      unsigned* ub0 = p.ubar;
      const unsigned gen = *reinterpret_cast<volatile unsigned*>(ub0 + 1);
      __threadfence();
      if (atomicAdd(ub0, 1u) == gridDim.x - 1) {
        *reinterpret_cast<volatile unsigned*>(ub0) = 0u;
        __threadfence();
        atomicAdd(ub0 + 1, 1u);
      } else {
        while (*reinterpret_cast<volatile unsigned*>(ub0 + 1) == gen) __nanosleep(32);
      }
      __threadfence();
    }
    __syncthreads();
    M8T(56);
    // the layer's at-rest buffer: every CTA its share (any time after the earlier kernels used it)
    for (int i = blockIdx.x * NTHREADS + tid; i < p.uzn4; i += gridDim.x * NTHREADS) p.uzb[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int ls = *p.ls_ptr;
    if (warp < NCW) {
      // (b) the unpooler tiles of this CTA (ring stages after the expert ones); warp w: tile (w >> 3) of the stage,
      // 16-row slab (w & 7); lane (g, t): rows g, g + 8 of the slab x routes 2t, 2t + 1 (C fragment), B column g
      const int g = lane >> 2, t = lane & 3;
      const int idg = p.ids[g], eg = idg - ls;
      const bool locg = eg >= 0 && eg < NEXP;
      const float gsg = locg ? p.gs2[eg] : 0.f;
      const int i0 = p.ids[2 * t] - ls, i1 = p.ids[2 * t + 1] - ls;
      const bool l0 = i0 >= 0 && i0 < NEXP, l1 = i1 >= 0 && i1 < NEXP;   // C columns 2t, 2t + 1 local
      int n = n_tail_arr[0];
      const int uu0 = (int)(512L * blockIdx.x / gridDim.x), uu1 = (int)(512L * (blockIdx.x + 1) / gridDim.x);
      // one round trip: every tile's z slices [tile][route][64] and post-norm gains [tile][64] into shared memory
      float* zst = reinterpret_cast<float*>(smem + PART_OFF);
      float* wst = zst + 4 * 8 * 64;
      {
        const int ntl = uu1 - uu0, nch = ntl * (8 * 16 + 16);
        for (int c = tid; c < nch; c += NCW * 32) {
          const int ti = c / 144, r = c - ti * 144, kc = (uu0 + ti) & 63;
          if (r < 128) cpa16(smem_u32(zst + (ti * 8 + (r >> 4)) * 64 + (r & 15) * 4), p.z + (size_t)(r >> 4) * HD + kc * 64 + (r & 15) * 4);
          else cpa16(smem_u32(wst + ti * 64 + (r - 128) * 4), p.postw + kc * 64 + (r - 128) * 4);
        }
        cpa_wait_all();
        asm volatile("bar.sync 7, %0;" ::"n"(NCW * 32) : "memory");
      }
      for (int u = uu0; u < uu1; u += 2, n++) {
        const int slot = n % NSLOT, nt = min(2, uu1 - u);
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        const int j = warp >> 3, sl = warp & 7;
        if (j < nt) {
          const int tu = u + j, rb = tu >> 6, kc = tu & 63;
          const unsigned char* tile = ring + slot * STAGE + j * 16384;
          float acc[4] = {0.f, 0.f, 0.f, 0.f};
          float ssq = 0.f;
#pragma unroll
          for (int s = 0; s < 4; s++) {
            const int row = 16 * sl + (lane & 15), ch = 2 * s + (lane >> 4);
            uint32_t a0, a1, a2, a3;
            ldsm_x4(smem_u32(tile + row * 128 + ((ch ^ (row & 7)) << 4)), a0, a1, a2, a3);
            const int kl = 16 * s + 2 * t, ti = tu - uu0;   // k within the tile's chunk; the tile's staging index
            const float* zs = zst + (ti * 8 + g) * 64;
            float2 z01 = make_float2(0.f, 0.f), z23 = make_float2(0.f, 0.f);
            if (locg) { z01 = *reinterpret_cast<const float2*>(zs + kl); z23 = *reinterpret_cast<const float2*>(zs + kl + 8); }
            const float2 w01 = *reinterpret_cast<const float2*>(wst + ti * 64 + kl), w23 = *reinterpret_cast<const float2*>(wst + ti * 64 + kl + 8);
            const float v0 = z01.x * gsg * w01.x, v1 = z01.y * gsg * w01.y, v2 = z23.x * gsg * w23.x, v3 = z23.y * gsg * w23.y;
            ssq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            mma16816(acc, a0, a1, a2, a3, bf2u(v0, v1), bf2u(v2, v3));
          }
          if (rb == 0 && sl == 0) {   // each (route, k) once: row block 0's tiles, one slab
            ssq += __shfl_xor_sync(FULL, ssq, 1);
            ssq += __shfl_xor_sync(FULL, ssq, 2);
            if (t == 0 && locg) atomicAdd(p.uss + g, ssq);
          }
          const int r0 = rb * 128 + 16 * sl + g;
#ifdef M8_UT_NORED   // timing experiment only: no partial products into uY
          if (acc[0] == 12345.f) p.uY[0] = acc[1] + acc[2] + acc[3];
          if (false)
#endif
          if (l0) { red_add_if(p.uY + (size_t)(2 * t) * 1024 + r0, acc[0], true); red_add_if(p.uY + (size_t)(2 * t) * 1024 + r0 + 8, acc[2], true); }
          if (l1) { red_add_if(p.uY + (size_t)(2 * t + 1) * 1024 + r0, acc[1], true); red_add_if(p.uY + (size_t)(2 * t + 1) * 1024 + r0 + 8, acc[3], true); }
        }
        __syncwarp();
      }
    }
    // (c) the last CTA out does the boundary (no second grid barrier)
    M8T(57);
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      const unsigned v = atomicAdd(p.ubar + 2, 1u);
      is_last = v == gridDim.x - 1;
      if (is_last) { p.ubar[2] = 0u; __threadfence(); }
    }
    __syncthreads();
    if (is_last) M8T(50);
#ifdef M8_TRACE
#define M8B(i) do { if (threadIdx.x == 0) g_m8tr[263 * 64 + (i)] = gtime(); } while (0)
#else
#define M8B(i) do {} while (0)
#endif
    if (is_last && warp < NCW) {
      // bnd4z for token 0: b = gb * sum_s c_s Y[s] (features < 1024; zero beyond), the four moments, s_out, h
      __shared__ float wr[NCW][4];
      __shared__ float cfs[8];
      if (tid < 8) {
        const int e = p.ids[tid] - ls;
        cfs[tid] = (e >= 0 && e < NEXP) ? p.topw[tid] * rsqrtf(__ldcg(p.uss + tid) * (1.f / 4096.f) + 1e-8f) : 0.f;
      }
      M8B(0);
      asm volatile("bar.sync 7, %0;" ::"n"(NCW * 32) : "memory");
      M8B(1);
      // one round trip: s, alpha, beta, g_next (8192 each), uY (8 x 1024), g_postffn (1024) into shared memory
      // (everything below the inter buffers is free now)
      float* xs_ = reinterpret_cast<float*>(smem);
      float* sS = xs_, *aS = xs_ + 8192, *bS = xs_ + 2 * 8192, *nS = xs_ + 3 * 8192, *yS = xs_ + 4 * 8192, *gS = yS + 8192, *vS = gS + 1024;
      for (int c = tid; c < 4 * 2048 + 2048 + 256; c += NCW * 32) {
        if (c < 4 * 2048) {
          const int a = c >> 11, o = (c & 2047) * 4;
          const float* src = a == 0 ? p.us : a == 1 ? p.ua : a == 2 ? p.ub : p.ugn;
          cpa16(smem_u32(xs_ + a * 8192 + o), src + o);
        } else if (c < 4 * 2048 + 2048) {
          const int o = (c - 4 * 2048) * 4;
          cpa16(smem_u32(yS + o), p.uY + o);
        } else {
          const int o = (c - 4 * 2048 - 2048) * 4;
          cpa16(smem_u32(gS + o), p.ugb + o);
        }
      }
      cpa_wait_all();
      asm volatile("bar.sync 7, %0;" ::"n"(NCW * 32) : "memory");
      M8B(2);
      // b = g_postffn * sum_r c_r Y[r] for features < 1024 (zero beyond); the four moments over 8192 features
      float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
      if (tid < 256) {
        const int f = tid * 4;
        float4 bv = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int r = 0; r < 8; r++) {
          const float cf = cfs[r];
          const float4 y = *reinterpret_cast<const float4*>(yS + r * 1024 + f);
          bv.x += cf * y.x; bv.y += cf * y.y; bv.z += cf * y.z; bv.w += cf * y.w;
        }
        const float4 gg = *reinterpret_cast<const float4*>(gS + f);
        bv.x *= gg.x; bv.y *= gg.y; bv.z *= gg.z; bv.w *= gg.w;
        *reinterpret_cast<float4*>(vS + f) = bv;
        m0 = bv.x * bv.x + bv.y * bv.y + bv.z * bv.z + bv.w * bv.w;
      }
      asm volatile("bar.sync 7, %0;" ::"n"(NCW * 32) : "memory");
#pragma unroll 4
      for (int f = tid * 4; f < 8192; f += NCW * 32 * 4) {
        const float4 sv = *reinterpret_cast<const float4*>(sS + f), al = *reinterpret_cast<const float4*>(aS + f);
        const float4 be = *reinterpret_cast<const float4*>(bS + f);
        const float4 bv = f < 1024 ? *reinterpret_cast<const float4*>(vS + f) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float a0 = al.x * sv.x, a1 = al.y * sv.y, a2 = al.z * sv.z, a3 = al.w * sv.w;
        const float b0 = be.x * bv.x, b1 = be.y * bv.y, b2 = be.z * bv.z, b3 = be.w * bv.w;
        m1 += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        m2 += a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
        m3 += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        m0 += __shfl_xor_sync(FULL, m0, o); m1 += __shfl_xor_sync(FULL, m1, o);
        m2 += __shfl_xor_sync(FULL, m2, o); m3 += __shfl_xor_sync(FULL, m3, o);
      }
      if (lane == 0) { wr[warp][0] = m0; wr[warp][1] = m1; wr[warp][2] = m2; wr[warp][3] = m3; }
      asm volatile("bar.sync 7, %0;" ::"n"(NCW * 32) : "memory");
      M8B(3);
      float M[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < NCW; w++) { M[0] += wr[w][0]; M[1] += wr[w][1]; M[2] += wr[w][2]; M[3] += wr[w][3]; }
      const float rb_ = rsqrtf(M[0] * (1.f / 8192.f) + 1e-8f);
      const float rs_ = rsqrtf((M[1] + 2.f * rb_ * M[2] + rb_ * rb_ * M[3]) * (1.f / 8192.f) + 1e-5f);
#pragma unroll 4
      for (int f = tid * 4; f < 8192; f += NCW * 32 * 4) {
        const float4 sv = *reinterpret_cast<const float4*>(sS + f), al = *reinterpret_cast<const float4*>(aS + f);
        const float4 be = *reinterpret_cast<const float4*>(bS + f), gg = *reinterpret_cast<const float4*>(nS + f);
        const float4 bv = f < 1024 ? *reinterpret_cast<const float4*>(vS + f) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 o;
        o.x = al.x * sv.x + be.x * bv.x * rb_; o.y = al.y * sv.y + be.y * bv.y * rb_;
        o.z = al.z * sv.z + be.z * bv.z * rb_; o.w = al.w * sv.w + be.w * bv.w * rb_;
        *reinterpret_cast<float4*>(p.us_out + f) = o;
        __align__(8) __nv_bfloat162 hv[2];
        hv[0] = __floats2bfloat162_rn(o.x * rs_ * gg.x, o.y * rs_ * gg.y);
        hv[1] = __floats2bfloat162_rn(o.z * rs_ * gg.z, o.w * rs_ * gg.w);
        *reinterpret_cast<uint2*>(p.uh + f) = *reinterpret_cast<uint2*>(&hv[0]);
      }
      M8B(4);
      // re-zero for the next call: uY / uss (all 8 routes), the local routes' z rows
      asm volatile("bar.sync 7, %0;" ::"n"(NCW * 32) : "memory");   // every uY / uss read above is done
      for (int i = tid; i < 8 * 1024 / 4; i += NCW * 32) reinterpret_cast<float4*>(p.uY)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (tid < 8) p.uss[tid] = 0.f;
      M8T(58);
      for (int r = 0; r < 8; r++) {
        const int e = p.ids[r] - ls;
        if (e < 0 || e >= NEXP) continue;
        for (int i = tid; i < HD / 4; i += NCW * 32) reinterpret_cast<float4*>(p.z + (size_t)r * HD)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
  }""")

# ---- host: the tail's tensors (empty tensors: off)
rep("""void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask) {
  m8::Params p = {};""", """void moe8_run_t(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask, std::vector<torch::Tensor> ut, torch::Tensor postw);
void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask) {
  moe8_run_t(x, ids, ls, w1, w2q, gs1, gs2, z, grid, pp, lg, rbias, gain, wts, amask, {}, {});
}
void moe8_run_t(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask, std::vector<torch::Tensor> ut, torch::Tensor postw) {
  m8::Params p = {};
  if (ut.size() == 13) {   // fused tail: ut, uY, uss, ugb, us, ua, ub, ugn, us_out, uh, uzb, ubar, topw
    TORCH_CHECK(x.size(0) == 1, "moe8 fused tail: T = 1");
    p.ut = reinterpret_cast<const uint8_t*>(ut[0].data_ptr()); p.uY = ut[1].data_ptr<float>(); p.uss = ut[2].data_ptr<float>();
    p.ugb = ut[3].data_ptr<float>(); p.us = ut[4].data_ptr<float>(); p.ua = ut[5].data_ptr<float>(); p.ub = ut[6].data_ptr<float>();
    p.ugn = ut[7].data_ptr<float>(); p.us_out = ut[8].data_ptr<float>(); p.uh = reinterpret_cast<__nv_bfloat16*>(ut[9].data_ptr());
    p.uzb = ut[10].numel() >= 4 ? reinterpret_cast<float4*>(ut[10].data_ptr<float>()) : nullptr;
    p.uzn4 = p.uzb ? (int)(ut[10].numel() / 4) : 0;
    p.ubar = reinterpret_cast<unsigned*>(ut[11].data_ptr<int>());
    p.topw = ut[12].data_ptr<float>();
    p.postw = postw.data_ptr<float>();
  }""")
rep("""void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask);
""", """void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask);
void moe8_run_t(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask, std::vector<torch::Tensor> ut, torch::Tensor postw);
""")
# ---- producer warp, once its stages are issued: warm the tail's small inputs into L2 (every CTA a slice, so the last
# CTA's boundary and every CTA's B columns read them from L2): s, alpha, beta, g_next, g_postffn (8192 each), 1 + w_post
rep("""    __syncwarp();
    if (Dn == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else if (warp < NCW) {""", """    __syncwarp();
    if (p.ut != nullptr) {
      const float* arr[6] = {p.us, p.ua, p.ub, p.ugn, p.ugb, p.postw};
      const int nsec = 5 * 8192 / 8 + 4096 / 8;   // 32-byte sectors
      for (int i = blockIdx.x * 32 + lane; i < nsec; i += gridDim.x * 32) {
        const int a = i < 5 * 1024 ? i >> 10 : 5, o = (i < 5 * 1024 ? (i & 1023) : i - 5 * 1024) * 8;
        float v;
        asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(arr[a] + o) : "memory");
      }
    }
    if (Dn == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else if (warp < NCW) {""")
open(D + "moe8_src_ut.py", "w").write(s)
print("wrote", D + "moe8_src_ut.py", len(s))
