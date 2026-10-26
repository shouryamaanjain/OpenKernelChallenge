// =============================================================================================
// Overlapped fused kernel (p.fz == 2): roles split at kernel start. Phase P (pooler + router GEMV, router row blocks
// first) runs on the consumer warpgroups, the producer warp and the reducer warp; meanwhile the helper warp routes
// token blockIdx.x as soon as every CTA's router rows are flushed (C_RT), publishes it (C_ROUTE), and once all tokens
// are routed builds the expert schedule, so the producer starts the expert weight stream right after its phase-P tiles.
// The consumers normalize token blockIdx.x once every CTA's pooler rows are in (C_P) and start the experts when all
// tokens are normalized (C_PN).
// =============================================================================================
constexpr int C_RT = 10, C_ROUTE = 11, C_PN = 12;
#ifndef FZ_RED_M
#define FZ_RED_M 8   // up to this many tokens every CTA routes them all itself
#endif
__device__ void fz_schedule(const Params& p, Sched& S, int lane) {
  const int t = blockIdx.x;
  // the router bias and the local expert range now: once phase P's weight stream is up, every DRAM miss queues ~5 us
  float bv[8];
#pragma unroll
  for (int k = 0; k < 8; k++) bv[k] = __ldg(p.rbias + k * 32 + lane);
  const int lstart = __ldg(p.ls_ptr);
#ifndef FZ_NODRY
  {  // dry run while DRAM is idle: the routing code's instruction fetches would cost ~1 us each under phase P's stream
    int e;
    float w;
    warp_route8_b(p.rbias, bv, lane, e, w);
    if (e == -12345) S.early = (int)w;   // keeps the call (never true)
    if (lane == 0) TRACE(118);
  }
#endif
  if (lane == 0) { while (ld_acquire(p.ctrl + C_RT) < (int)gridDim.x) __nanosleep(64); TRACE(116); }
  __syncwarp();
  const int npairs = p.M * TOPK;
  if (p.M <= FZ_RED_M) {
    // few tokens: every CTA routes all of them (no grid round trips: publishing the routes and reading them back cost
    // ~2.5-5 us each under phase P's stream); CTA t writes token t's outputs, the combine weights stay in shared memory
    for (int u = 0; u < p.M; u++) {
      int e;
      float w;
      warp_route8_b(p.plog + (size_t)u * 256, bv, lane, e, w);
      if (lane < TOPK) {
        const int le = e - lstart;
        S.eid[u * TOPK + lane] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
        if (u % (int)gridDim.x == t) {
          p.ids_out[u * TOPK + lane] = e;
          p.wts_out[u * TOPK + lane] = w;
          S.ctopw[(u / (int)gridDim.x) * TOPK + lane] = w;
        }
      }
    }
    if (lane == 0) TRACE(117);
  } else {
    if (t < p.M) {
      int e;
      float w;
      warp_route8_b(p.plog + (size_t)t * 256, bv, lane, e, w);
      if (lane < TOPK) { p.ids_out[t * TOPK + lane] = e; p.wts_out[t * TOPK + lane] = w; }
      __syncwarp();
      if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + C_ROUTE) : "memory");
    }
    if (lane == 0) { while (ld_acquire(p.ctrl + C_ROUTE) < p.M) __nanosleep(64); TRACE(117); }
    __syncwarp();
    for (int i = lane; i < npairs; i += 32) {
      const int le = __ldcg(p.ids_out + i) - lstart;
      S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
    }
  }
  __syncwarp();
  for (int b = 0; b < npairs; b += 32) {
    const int i = b + lane;
    const int e = i < npairs ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncwarp();
  build_order(S, lane);
  __syncwarp();
  if (S.nW[0] > 0) cta_range_fast(S, 0, lane);
  __syncwarp();
  if (lane == 0) { S.early = 0; st_release_cta(&S.fzs, 1); TRACE(119); }
  __syncwarp();
}
// consumer warpgroups (256 threads): pn of token blockIdx.x once every CTA's pooler partial sums are in, then wait for
// every token's pn
__device__ void fz_pn(const Params& p, unsigned char* smem, int tid, int warp, int lane) {
  float* red_s = reinterpret_cast<float*>(smem + PART_OFF);
  if (tid == 0) { while (ld_acquire(p.ctrl + C_P) < (int)gridDim.x) __nanosleep(64); TRACE(114); }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  const int t = blockIdx.x;
  if (t < p.M) {
    const float* pr = p.pacc + (size_t)t * 4096;
    float ss = 0.f;
#pragma unroll
    for (int i = tid * 4; i < 4096; i += NCW * 32 * 4) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(pr + i));
      ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
    if (lane == 0) red_s[warp] = ss;
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < NCW; w++) tot += red_s[w];
    const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
#pragma unroll
    for (int i = tid * 4; i < 4096; i += NCW * 32 * 4) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(pr + i));
      const float4 g = __ldg(reinterpret_cast<const float4*>(p.pgain + i));
      __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x * r * g.x, v.y * r * g.y), h1 = __floats2bfloat162_rn(v.z * r * g.z, v.w * r * g.w);
      uint2 u; u.x = *reinterpret_cast<uint32_t*>(&h0); u.y = *reinterpret_cast<uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(p.pnw + (size_t)t * 4096 + i) = u;
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + C_PN) : "memory");
  }
  if (tid == 0) { while (ld_acquire(p.ctrl + C_PN) < p.M) __nanosleep(64); TRACE(115); }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
}
// Loader warp at kernel start (idle until the schedule): L2 prefetch, ahead of phase P's stream, of the pooler / router
// accumulators (zeroed two kernels back and likely evicted since: the split-K red.adds and escape corrections land on
// them, and a miss under the stream costs ~5 us) and of the norm gain. This CTA's share of each.
__device__ void fz_prefetch(const Params& p, int lane) {
  const size_t G = gridDim.x, b = blockIdx.x;
  auto pf = [&](const void* base, size_t bytes) {
    const size_t lines = (bytes + 127) / 128, l0 = lines * b / G, l1 = lines * (b + 1) / G;
    for (size_t l = l0 + lane; l < l1; l += 32) asm volatile("prefetch.global.L2 [%0];" ::"l"((const char*)base + l * 128));
  };
  pf(p.pacc, (size_t)p.M * 4096 * 4);
  pf(p.plog, (size_t)p.M * 256 * 4);
  pf(p.pgain, 4096 * 4);
}
#ifndef FZ_PF_BYTES
#define FZ_PF_BYTES (6 * STAGE)
#endif
// Producer, between its last phase-P load and the ring's release: L2 prefetch of the first FZ_PF_BYTES of this CTA's
// static W13 units, queued right behind phase P's tail, so DRAM stays busy through the hand-over to the expert stream.
__device__ void fz_l2_prefetch(const Params& p, const Sched& S) {
  int budget = FZ_PF_BYTES;
  const int ni = n_items(S, 0);
  for (int k = S.early; k < ni && budget > 0; k++) {
    Desc d;
    get_item(S, 0, k, d);
    const uint8_t* base = p.w1 + ((size_t)d.e * NMT1 + d.mt) * STAGE;
    if (d.kind < 3) {
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base), "r"(STAGE) : "memory");
      budget -= STAGE;
    } else {  // W unit: 16 m-tile rows, the first granules of each (its first stages)
      const int ng = min(32, max(1, budget / (WMT * GRAN)));
      for (int r = 0; r < WMT; r++)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base + (size_t)r * STAGE), "r"(ng * GRAN) : "memory");
      budget -= ng * WMT * GRAN;
    }
  }
}
__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel_fz(const Params p, const __grid_constant__ CUtensorMap tm1,
                                                             const __grid_constant__ CUtensorMap tm2,
                                                             const __grid_constant__ CUtensorMap tmh) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* ring = smem + RING_OFF;
  float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
  Desc* descs = reinterpret_cast<Desc*>(smem + DESC_OFF);
  Sched& S = *reinterpret_cast<Sched*>(smem + SCHED_OFF);
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const PCtx c = p_ctx<32>(smem);
  if (tid == 0) {
    TRACE(0);
    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bars_s + s * 8, 2);
      mbar_init(bars_s + (NSLOT + s) * 8, NCW);
      mbar_init(bars_s + (2 * NSLOT + s) * 8, 1);
    }
    for (int b = 0; b < NPART; b++) {
      mbar_init(bars_s + (4 * NSLOT + b) * 8, NCW);
      mbar_init(bars_s + (4 * NSLOT + NPART + b) * 8, 1);
    }
    for (int i = 0; i < PSP; i++) { mbar_init(c.full0 + 8 * i, 1); mbar_init(c.empty0 + 8 * i, 2); }
    mbar_init(smem_u32(c.fl), 1); mbar_init(smem_u32(c.fl + 8), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    S.rr = p.rr; S.wf = p.wf; S.ach = p.ach; S.ke = p.ke; S.wtr = 0; S.fzs = 0; S.fzr = 0; S.early = 0;
  }
  if (tid < NEXP) S.cnt[tid] = 0;
  if (warp < NCW) {   // epilogue / combine constants (waited for before the expert loop)
    for (int i = tid; i < HD / 4; i += NCW * 32) cp_async16(smem_u32(S.postw + 4 * i), p.postw + 4 * i);
    if (tid < NEXP) {
      cp_async4(smem_u32(S.gs1 + tid), p.gs1 + tid);
      cp_async4(smem_u32(S.gs2 + tid), p.gs2 + tid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  __syncthreads();
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
    if (warp == W_PROD) {
      if (lane == 0) {
        p_producer<32>(p, &tmh, c);
        while (!ld_acquire_cta_c(&S.fzs)) __nanosleep(32);
        fz_l2_prefetch(p, S);
        // the expert ring overlaps the phase-P stages and flush staging: every phase-P stage consumed, the staging
        // drained (reducer), and the schedule built (helper)
        int r0, nr, q0, nq;
        p_ranges(r0, nr, q0, nq);
        const int n = nr + nq;
        for (int i = n > PSP ? n - PSP : 0; i < n; i++) mbar_wait(c.empty0 + 8 * (i % PSP), (i / PSP) & 1);
        while (!ld_acquire_cta_c(&S.fzr)) __nanosleep(32);
        while (!ld_acquire_cta_c(&S.fzs)) __nanosleep(32);
        p_inval(c);   // every phase-P barrier is past its last use (stages consumed, staging drained)
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (tid == W_PROD * 32) TRACE(1);
        producer(p, S, descs, ring_s, bars_s, &tm1, &tm2);
      }
      __syncwarp();
    } else if (warp == W_HELP) {
      fz_schedule(p, S, lane);
      helper(p, S, lane);
    } else if (warp == W_RED) {
      p_side<32>(p, c, lane);
      if (lane == 0) TRACE(113);
      if (lane == 0) st_release_cta(&S.fzr, 1);
      while (!ld_acquire_cta_c(&S.fzs)) __nanosleep(32);
      reducer(p, S, part, bars_s, lane);
    } else {
      fz_prefetch(p, lane);
      while (!ld_acquire_cta_c(&S.fzs)) __nanosleep(32);
      loader(p, S, descs, ring_s, bars_s, lane);
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(REG_CONSUMER));
    if (tid == 0) TRACE(111);
    p_consumer<32>(c, tid, warp, lane);
    if (tid == 0) TRACE(112);
    fz_pn(p, smem, tid, warp, lane);
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    while (!ld_acquire_cta_c(&S.fzs)) __nanosleep(32);
    build_pairs(S, p, warp, lane);
    for (int i = threadIdx.x; i < 8 * TOPK; i += NCW * 32) {  // preload: the combine runs from a cold L2
      const int t = blockIdx.x + (i / TOPK) * gridDim.x;
      if (t < p.M && p.M > FZ_RED_M) S.ctopw[i] = __ldcg(p.topw + t * TOPK + i % TOPK);  // else set by the helper
    }
    if (S.nwe > 0) {
      prepack_x(p, S, warp, lane);
      asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);
    if (warp == 0 && lane == 0) TRACE(5);
    combine(p, S, ring, warp, lane);
    if (warp == 0 && lane == 0) TRACE(6);
  }
  __syncthreads();
  if (tid == 0) {
    TRACE(7);
    __threadfence();
    if (atomicAdd(p.ctrl + C_EXIT, 1) == (int)gridDim.x - 1) {
      for (int e = 0; e < NEXP; e++) { p.ctrl[C_CNT1 + e] = 0; p.ctrl[C_CNT2 + e] = 0; }
      p.ctrl[C_XPREP] = 0;
      p.ctrl[C_DQ] = 0;
      p.ctrl[C_DQ + 1] = 0;
      p.ctrl[C_P] = 0; p.ctrl[C_R] = 0; p.ctrl[C_RT] = 0; p.ctrl[C_ROUTE] = 0; p.ctrl[C_PN] = 0;
      p.ctrl[C_EXIT] = 0;
    }
  }
}
