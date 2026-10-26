// =============================================================================================
// Fused pooler (phase P, p.fz): the pooler + router GEMV of h [M, 8192] (12-bit wgemmc tiles: rows 0-4095 pooler,
// 4096-4351 router hi, 4352-4607 router lo) inside the moe kernel, before the expert phases. Router row blocks first
// in every CTA's range (pass R), then the pooler row blocks (pass P). Roles: consumer warps 0-7 (two warpgroups,
// wgmma RS m64nTNk16), the producer warp's lane 0 (weight tiles by bulk copy, token tiles by 2-D TMA), the reducer warp
// (escape corrections, then the staged split-K flushes by red.add). Stages, barriers and the flush staging alias the
// moe ring (unused until the expert phases).
// =============================================================================================
constexpr int CT_DATA = 12288, CT_BYTES = CT_DATA + 128, CT_SLOT = 13312, CT_GSTRIDE = 13312;
constexpr int PFSTR = 132;
constexpr int PSP = 4;                                   // phase-P stages
constexpr int P_RB = 36, P_RBP = 32, P_KC = 128;         // row blocks (all, pooler), k chunks
constexpr int C_P = 8, C_R = 9;                          // ctrl: CTAs done with phase P; tokens routed + normalized
template <int TN> __host__ __device__ constexpr int p_stg() { return CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024; }
template <int TN> __host__ __device__ constexpr int p_flbytes() { return 32 + TN * PFSTR * 4; }
static_assert(1024 + PSP * (CT_SLOT + 4096) + 2 * PSP * 8 + 32 + 32 * PFSTR * 4 <= NSLOT * STAGE, "phase P fits the ring");

__device__ __forceinline__ void p_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void p_tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void p_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void p_red(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__device__ __forceinline__ void p_red4(float* p, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
// K-major, 128B swizzle, SBO 1024 B, LBO 16 B
__device__ __forceinline__ uint64_t p_desc_k(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ void p_wgmma_n8(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void p_wgmma_n24(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <int TN> __device__ __forceinline__ void p_wgmma_rs(float* d, const uint32_t (&a)[4], uint64_t desc) {
  if constexpr (TN == 8) p_wgmma_n8(d, a[0], a[1], a[2], a[3], desc);
  else if constexpr (TN == 16) wgmma_n16(d, a[0], a[1], a[2], a[3], desc);
  else if constexpr (TN == 24) p_wgmma_n24(d, a[0], a[1], a[2], a[3], desc);
  else wgmma_n32(d, a[0], a[1], a[2], a[3], desc);
}
__device__ __forceinline__ uint32_t p_prmt32(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ void p_ct_decode(const unsigned char* tile, int w, int lane, uint32_t (&A)[4][4]) {
  const uint4 c0 = *(const uint4*)(tile + (w * 3 + 0) * 512 + lane * 16);
  const uint4 c1 = *(const uint4*)(tile + (w * 3 + 1) * 512 + lane * 16);
  const uint4 cw = *(const uint4*)(tile + (w * 3 + 2) * 512 + lane * 16);
  const uint32_t b4 = *(const uint32_t*)(tile + CT_DATA) * 0x01010101u;
  const uint32_t lw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
  const uint32_t cs[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint32_t C = cs[s];
    const uint32_t h0 = ((C & 0x07070707u) + b4) | ((C << 4) & 0x80808080u);
    const uint32_t h1 = (((C >> 4) & 0x07070707u) + b4) | (C & 0x80808080u);
    A[s][0] = p_prmt32(lw[2 * s], h0, 0x5140); A[s][1] = p_prmt32(lw[2 * s], h0, 0x7362);
    A[s][2] = p_prmt32(lw[2 * s + 1], h1, 0x5140); A[s][3] = p_prmt32(lw[2 * s + 1], h1, 0x7362);
  }
}
// phase-P shared layout inside the ring: 1024-aligned stages [PSP][stg], full[PSP], empty[PSP], flush (2 mbarriers, row
// block, staged partials [TN][PFSTR] floats)
struct PCtx {
  unsigned char* base;
  uint32_t full0, empty0;
  unsigned char* fl;
};
template <int TN> __device__ __forceinline__ PCtx p_ctx(unsigned char* smem) {
  PCtx c;
  c.base = (unsigned char*)(((uintptr_t)(smem + RING_OFF) + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(c.base + PSP * p_stg<TN>());
  c.full0 = smem_u32(full);
  c.empty0 = smem_u32(full + PSP);
  c.fl = (unsigned char*)(full + 2 * PSP);
  return c;
}
// this CTA's pass-R / pass-P unit ranges; unit -> global tile (row block * 128 + k chunk)
__device__ __forceinline__ void p_ranges(int& r0, int& nr, int& q0, int& nq) {
  const int G = gridDim.x, b = blockIdx.x;
  constexpr int UR = (P_RB - P_RBP) * P_KC, UP = P_RBP * P_KC;
  r0 = (int)((long)UR * b / G); nr = (int)((long)UR * (b + 1) / G) - r0;
  q0 = (int)((long)UP * b / G); nq = (int)((long)UP * (b + 1) / G) - q0;
}
__device__ __forceinline__ int p_tile(int i, int r0, int nr, int q0) {
  return i < nr ? P_RBP * P_KC + r0 + i : q0 + (i - nr);
}
// flush segments of a unit sequence (row-block changes, and the pass change)
__device__ __forceinline__ int p_nseg(int r0, int nr, int q0, int nq) {
  int n = 0;
  if (nr > 0) n += (r0 + nr - 1) / P_KC - r0 / P_KC + 1;
  if (nq > 0) n += (q0 + nq - 1) / P_KC - q0 / P_KC + 1;
  return n;
}
template <int TN> __device__ void p_producer(const Params& p, const CUtensorMap* tmh, const PCtx& c) {
  int r0, nr, q0, nq;
  p_ranges(r0, nr, q0, nq);
  const int n = nr + nq;
  constexpr int STG = p_stg<TN>();
  const uint32_t base = smem_u32(c.base);
  const uint64_t pol = l2_evict_first();
  const int npre = n < PSP ? n : PSP;
  for (int i = 0; i < npre; i++) {
    const int tl = p_tile(i, r0, nr, q0);
    mbar_expect_tx(c.full0 + 8 * i, CT_BYTES + TN * 128);
    p_bulk(base + i * STG, p.pwpk + (size_t)tl * CT_GSTRIDE, CT_BYTES, c.full0 + 8 * i, pol);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");  // h comes from the previous kernel
  for (int i = 0; i < npre; i++) {
    const int tl = p_tile(i, r0, nr, q0);
    p_tma2d(base + i * STG + CT_SLOT, tmh, (tl % P_KC) * 64, 0, c.full0 + 8 * i);
  }
  for (int i = npre; i < n; i++) {
    const int slot = i % PSP;
    mbar_wait(c.empty0 + 8 * slot, ((i / PSP) - 1) & 1);
    const int tl = p_tile(i, r0, nr, q0);
    mbar_expect_tx(c.full0 + 8 * slot, CT_BYTES + TN * 128);
    p_bulk(base + slot * STG, p.pwpk + (size_t)tl * CT_GSTRIDE, CT_BYTES, c.full0 + 8 * slot, pol);
    p_tma2d(base + slot * STG + CT_SLOT, tmh, (tl % P_KC) * 64, 0, c.full0 + 8 * slot);
  }
}
template <int TN> __device__ void p_fl_stage(float* d, unsigned char* fl, int rb, int nf, int tid, int wg, int wi, int lane) {
  uint64_t* flf = (uint64_t*)fl; uint64_t* fle = flf + 1;
  int* frb = (int*)(fl + 16);
  float* fb = (float*)(fl + 32);
  mbar_wait(smem_u32(fle), (nf & 1) ^ 1);
  const int rowb = wg * 64 + wi * 16 + (lane >> 2);
#pragma unroll
  for (int j = 0; j < TN / 8; j++) {
    const int col = j * 8 + (lane & 3) * 2;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      fb[col * PFSTR + rowb + h * 8] = d[j * 4 + h * 2];
      fb[(col + 1) * PFSTR + rowb + h * 8] = d[j * 4 + h * 2 + 1];
    }
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (tid == 0) { *frb = rb; p_arrive(smem_u32(flf)); }
#pragma unroll
  for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
}
template <int TN> __device__ void p_consumer(const PCtx& c, int tid, int warp, int lane) {
  int r0, nr, q0, nq;
  p_ranges(r0, nr, q0, nq);
  const int n = nr + nq;
  constexpr int STG = p_stg<TN>();
  const int wg = warp >> 2, wi = warp & 3;
  float d[TN / 2];
#pragma unroll
  for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
  int nf = 0;
  uint32_t A0[4][4], A1[4][4];
  auto step = [&](uint32_t (&A)[4][4], int ii, int i0) {
    const int slot = ii % PSP;
    mbar_wait(c.full0 + 8 * slot, (ii / PSP) & 1);
    const unsigned char* tp = c.base + slot * STG;
    p_ct_decode(tp, warp, lane, A);
    const uint32_t b0 = smem_u32(tp + CT_SLOT);
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; k++) p_wgmma_rs<TN>(d, A[k], p_desc_k(b0 + k * 32));
    wg_commit();
    wg_wait<1>();
    if (ii > i0 && (tid & 127) == 0) p_arrive(c.empty0 + 8 * ((ii - 1) % PSP));
  };
  // one loop over the CTA's sequence (pass R units, then pass P units), flushing at every row-block change
  for (int i = 0; i < n;) {
    const int tl = p_tile(i, r0, nr, q0), rb = tl / P_KC;
    const int seg_end = i < nr ? min(nr, (rb + 1) * P_KC - (P_RBP * P_KC + r0))
                               : nr + min(nq, (rb + 1) * P_KC - q0);
    const int i0 = i;
    for (; i + 1 < seg_end; i += 2) { step(A0, i, i0); step(A1, i + 1, i0); }
    if (i < seg_end) { step(A0, i, i0); ++i; }
    wg_wait<0>();
    if ((tid & 127) == 0) p_arrive(c.empty0 + 8 * ((i - 1) % PSP));
    p_fl_stage<TN>(d, c.fl, rb, nf++, tid, wg, wi, lane);
  }
}
// reducer warp in phase P: escape corrections (split evenly over the grid: plain atomic adds), then the staged flushes;
// rows < 4096 -> pacc [M][4096], router rows -> plog [M][256] at (row - 4096) % 256 (hi + lo summed). Then announces the
// CTA's partial sums (C_P).
template <int TN> __device__ void p_side(const Params& p, const PCtx& c, int lane) {
  int r0, nr, q0, nq;
  p_ranges(r0, nr, q0, nq);
  const int nseg = p_nseg(r0, nr, q0, nq);
  const int M = p.M;
  // this CTA's escape records (static) before the PDL wait: once phase P's stream is up, a DRAM miss queues ~5 us
  const int etot = __ldg(p.pesc_off + P_RB * P_KC);
  const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);
  int4 er[2];
#pragma unroll
  for (int q = 0; q < 2; q++) er[q] = e0 + q * 32 + lane < e1 ? __ldg(p.pesc + e0 + q * 32 + lane) : make_int4(0, 0, 0, 0);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (lane == 0) TRACE(100);
  auto esc = [&](const int4 r) {
    const int row = r.x, k = r.y;
    const float dv = __int_as_float(r.z) - __int_as_float(r.w);
    float* o; int ld;
    if (row < 4096) { o = p.pacc + row; ld = 4096; } else { o = p.plog + (row - 4096) % 256; ld = 256; }
#pragma unroll 4
    for (int t = 0; t < M; t++) p_red(o + (size_t)t * ld, dv * __bfloat162float(p.ph[(size_t)t * 8192 + k]));
  };
#pragma unroll
  for (int q = 0; q < 2; q++)
    if (e0 + q * 32 + lane < e1) esc(er[q]);
  for (int e = e0 + 64 + lane; e < e1; e += 32) esc(p.pesc[e]);
  if (lane == 0) TRACE(101);
  uint64_t* flf = (uint64_t*)c.fl; uint64_t* fle = flf + 1;
  volatile int* frb = (volatile int*)(c.fl + 16);
  const float* fb = (const float*)(c.fl + 32);
  const int nsegR = nr > 0 ? (r0 + nr - 1) / P_KC - r0 / P_KC + 1 : 0;
  for (int f = 0; f < nseg; f++) {
    if (f == nsegR && lane == 0) {  // every router row of this CTA is flushed (pass R comes first): routing may start
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + 10) : "memory");
      TRACE(102);
    }
    mbar_wait(smem_u32(flf), f & 1);
    if (lane == 0 && f == 0) TRACE(103);
    const int rb = *frb;
    float* o; int ld, rr0;
    if (rb * 128 < 4096) { o = p.pacc; ld = 4096; rr0 = rb * 128; } else { o = p.plog; ld = 256; rr0 = (rb * 128 - 4096) % 256; }
    for (int idx = lane * 4; idx < M * 128; idx += 128) {
      const int col = idx >> 7, row = idx & 127;
      p_red4(o + (size_t)col * ld + rr0 + row, *(const float4*)&fb[col * PFSTR + row]);
    }
    __syncwarp();
    if (lane == 0) p_arrive(smem_u32(fle));
  }
  __syncwarp();
  if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + C_P) : "memory");
}
// The phase-P mbarriers live inside the ring that the expert phases then fill by TMA. Their memory may be reused only
// after mbarrier.inval: without it the H100 dropped the bytes a later bulk copy wrote over them (rows 14-15 of one
// granule in the first weight tile of ring slot 3, a ~2% error in the expert outputs).
__device__ __forceinline__ void p_inval(const PCtx& c) {
  for (int i = 0; i < 2 * PSP; i++) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(c.full0 + 8 * i) : "memory");
  for (int i = 0; i < 2; i++) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(smem_u32(c.fl) + 8 * i) : "memory");
}
template <int TN> __device__ void phase_p(const Params& p, const CUtensorMap* tmh, unsigned char* smem, int tid, int warp, int lane) {
  const PCtx c = p_ctx<TN>(smem);
  if (tid == 0) {
    for (int i = 0; i < PSP; i++) { mbar_init(c.full0 + 8 * i, 1); mbar_init(c.empty0 + 8 * i, 2); }
    mbar_init(smem_u32(c.fl), 1); mbar_init(smem_u32(c.fl + 8), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp < NCW) p_consumer<TN>(c, tid, warp, lane);
  else if (warp == W_PROD) { if (lane == 0) p_producer<TN>(p, tmh, c); __syncwarp(); }
  else if (warp == W_RED) p_side<TN>(p, c, lane);
  __syncthreads();
  if (tid == 0) p_inval(c);
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the ring's generic reads before the expert phases' copies
}
// after phase P (all CTAs): token t = blockIdx.x < M is routed (warp 0) and its pooled row normalized into p.pnw (all
// threads); then every CTA waits until all M tokens are done (C_R).
__device__ void phase_r(const Params& p, int tid, int warp, int lane) {
  __shared__ float red_s[NTHREADS / 32];
  __shared__ float rsq_s;
  if (tid == 0) { while (ld_acquire(p.ctrl + C_P) < (int)gridDim.x) __nanosleep(64); }
  __syncthreads();
  const int t = blockIdx.x;
  if (t < p.M) {
    if (warp == 0) {
      int e; float w;
      warp_route8(p.plog + (size_t)t * 256, p.rbias, lane, e, w);
      if (lane < TOPK) { p.ids_out[t * TOPK + lane] = e; p.wts_out[t * TOPK + lane] = w; }
    }
    const float* pr = p.pacc + (size_t)t * 4096;
    float ss = 0.f;
    for (int i = tid * 4; i < 4096; i += NTHREADS * 4) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(pr + i));
      ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
    if (lane == 0) red_s[warp] = ss;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.f;
      for (int w = 0; w < NTHREADS / 32; w++) tot += red_s[w];
      rsq_s = rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
    }
    __syncthreads();
    const float r = rsq_s;
    for (int i = tid * 4; i < 4096; i += NTHREADS * 4) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(pr + i));
      const float4 g = __ldg(reinterpret_cast<const float4*>(p.pgain + i));
      __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x * r * g.x, v.y * r * g.y), h1 = __floats2bfloat162_rn(v.z * r * g.z, v.w * r * g.w);
      uint2 u; u.x = *reinterpret_cast<uint32_t*>(&h0); u.y = *reinterpret_cast<uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(p.pnw + (size_t)t * 4096 + i) = u;
    }
    __syncthreads();
    if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + C_R) : "memory");
  }
  if (tid == 0) { while (ld_acquire(p.ctrl + C_R) < p.M) __nanosleep(64); }
  __syncthreads();
}
