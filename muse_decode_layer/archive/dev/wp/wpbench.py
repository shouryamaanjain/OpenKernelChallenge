"""W-path streaming microkernel: 256-row x 4096-K NVFP4 units (576 KB, the sibling's granule format) streamed from DRAM
through a TMA ring, dequantized in the consumer warpgroups and fed to RS wgmma m64nNk16 against a per-stage token tile.
Two consumer schedules:
  lockstep : both warpgroups consume every stage (2 m64 tiles each), like the sibling kernel and moeh
  pingpong : each warpgroup owns a whole unit stream (4 m64 tiles), two units in flight per CTA, separate rings
Modes: 0 compute (full), 1 stream (consumers only wait / release: the pure stream), 2 nomem (no TMA: stale data decode).
usage (in the container): python dev/wp/wpbench.py [--g 92,132] [--n 16,32,48,64] [--sched lockstep,pingpong] [--ns 2]
Reports us per unit per CTA and the effective DRAM rate vs the pure stream. H100 with --g 92 ~ the H200's per-SM share.
wp_main(log, name, ...) is also embedded in H200 probe submissions (dev/make_wpprobe.py): 'WP' lines.
"""
import os, sys, statistics

NS_LIST = (16, 32, 48, 64)


def wgmma_fn(n):
    nreg = n // 2
    outs = ",".join(f"%{i}" for i in range(nreg))
    a = ",".join(f"%{nreg + i}" for i in range(4))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return (f"__device__ __forceinline__ void wgmma_n{n}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{\n"
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{{a}}}, %{nreg + 4}, 1, 1, 1, 0;\\n"\n'
            f"               : {cons}\n"
            f'               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n}}\n')


WG = "".join(wgmma_fn(n) for n in NS_LIST)
DISPATCH = "\n".join(f"  {'if' if i == 0 else 'else if'} constexpr (N == {n}) wgmma_n{n}(d, a0, a1, a2, a3, desc);" for i, n in enumerate(NS_LIST))

WP_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
namespace wp {
constexpr int GRAN = 1152, MT = 16, WB = MT * GRAN;   // 18432 weight bytes per stage (16 m-tiles x 128 K)
constexpr int NGR = 32;                               // granules (stages) per unit
#ifdef WP_T288
constexpr int NTHREADS = 288;                         // 8 consumer warps + producer warp: 224 registers each, no setmaxnreg
#else
constexpr int NTHREADS = 384;                         // 8 consumer warps + producer warp + 3 idle (setmaxnreg)
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0; }
__device__ __forceinline__ uint64_t l2_evict_first() { uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol; }
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
__WGMMA__
template <int N>
__device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
__DISPATCH__
}
// token tile of one k-step: [N/8 groups][2 K halves][8 tokens x 16 B]: LBO 128 (K halves), SBO 256 (groups)
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32); }
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

struct Params {
  const uint8_t* w;      // [units][32 granules][16 m-tiles][1152 B]
  const uint8_t* b;      // [32 granules][64 tokens x 256 B]
  float* out;            // [G] checksum sink
  unsigned long long* tim;   // [G][4]: t0, wg0 end, wg1 end, producer end
  int upl;               // units per lane per CTA
};
__device__ __forceinline__ void mbar_arrive_pred(uint32_t bar, int lane, bool pred) {
  asm volatile("{\n.reg .pred p, q;\nsetp.eq.s32 p, %1, 0;\nsetp.ne.s32 q, %2, 0;\nand.pred p, p, q;\n"
               "@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(lane), "r"((int)pred) : "memory");
}
// MODE 0 compute, 1 stream only (release at once), 3 dequant only (no wgmma), 4 wgmma only (raw words as A)
template <int N, int TM, int NS, int GS, int MODE>
__device__ __forceinline__ void run_unit(const uint8_t* ring, uint32_t ring_s, uint32_t full, uint32_t empty, int& c, int wi, int lane,
                                         int tile0, float* csum) {
  constexpr int STAGE = WB + N * 256;
  float acc[TM][N / 2];
  uint32_t xacc = 0u;
#pragma unroll
  for (int t = 0; t < TM; t++)
#pragma unroll
    for (int i = 0; i < N / 2; i++) acc[t][i] = 0.f;
#pragma unroll 1
  for (int g = 0; g < NGR; g++, c++) {
    const int s = c % NS;
    mbar_wait(full + s * 8, (c / NS) & 1);
    const uint8_t* stg = ring + s * STAGE;
    uint4 q0[TM], q1[TM];
    uint32_t sw[TM];
#pragma unroll
    for (int t = 0; t < TM; t++) {
      const uint8_t* mt = stg + (4 * (tile0 + t) + wi) * GRAN;
      q0[t] = *reinterpret_cast<const uint4*>(mt + lane * 16);
      q1[t] = *reinterpret_cast<const uint4*>(mt + 512 + lane * 16);
      sw[t] = *reinterpret_cast<const uint32_t*>(mt + 1024 + lane * 4);
    }
    if constexpr (MODE == 1) {
      xacc ^= q0[0].x ^ sw[0];
      __syncwarp();
      mbar_arrive_pred(empty + s * 8, lane, true);
      continue;
    }
    const uint64_t d0 = bdesc(ring_s + s * STAGE + WB);
    if constexpr (GS == 8) {
      // deep pipeline: k-step i -> fragments A[i], own commit group; wait<4> after groups 3 and 7 (4 groups in flight);
      // the previous stage's slot is released after the first wait (all its groups are complete by then)
      uint32_t A[8][TM][4];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int jj = i >> 2;
        uint32_t Sg[TM], Sh[TM];
#pragma unroll
        for (int t = 0; t < TM; t++) { Sg[t] = scale2(sw[t], 2 * jj); Sh[t] = scale2(sw[t], 2 * jj + 1); }
#pragma unroll
        for (int t = 0; t < TM; t++) {
          const uint32_t q = sel4(jj == 0 ? q0[t] : q1[t], i & 3);
          if constexpr (MODE == 4) { const uint32_t m = q & 0x3FFF3FFFu; A[i][t][0] = m; A[i][t][1] = m ^ 1u; A[i][t][2] = m ^ 2u; A[i][t][3] = m ^ 3u; }
          else dequant(q, Sg[t], Sh[t], A[i][t][0], A[i][t][1], A[i][t][2], A[i][t][3]);
        }
        if constexpr (MODE == 3) {
#pragma unroll
          for (int t = 0; t < TM; t++) xacc ^= A[i][t][0] ^ (A[i][t][1] << 1) ^ (A[i][t][2] << 2) ^ (A[i][t][3] << 3);
        } else {
          wg_fence();
          const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)((i * (N / 8) * 256) >> 4));
#pragma unroll
          for (int t = 0; t < TM; t++) wgmma<N>(acc[t], A[i][t][0], A[i][t][1], A[i][t][2], A[i][t][3], desc);
          wg_commit();
          if (i == 3) { wg_wait<4>(); mbar_arrive_pred(empty + ((c + NS - 1) % NS) * 8, lane, g > 0); }
          if (i == 7) wg_wait<4>();
        }
      }
      if constexpr (MODE == 3) { __syncwarp(); mbar_arrive_pred(empty + s * 8, lane, true); }
      continue;
    }
    // shallow pipeline: groups of GS k-steps, commit, wait<1>
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      uint32_t Sg[TM], Sh[TM];
#pragma unroll
      for (int t = 0; t < TM; t++) { Sg[t] = scale2(sw[t], 2 * jj); Sh[t] = scale2(sw[t], 2 * jj + 1); }
#pragma unroll
      for (int s0 = 0; s0 < 4; s0 += GS) {
        uint32_t A[GS][TM][4];
#pragma unroll
        for (int u = 0; u < GS; u++)
#pragma unroll
          for (int t = 0; t < TM; t++) {
            const uint32_t q = sel4(jj == 0 ? q0[t] : q1[t], s0 + u);
            if constexpr (MODE == 4) { const uint32_t m = q & 0x3FFF3FFFu; A[u][t][0] = m; A[u][t][1] = m ^ 1u; A[u][t][2] = m ^ 2u; A[u][t][3] = m ^ 3u; }
            else dequant(q, Sg[t], Sh[t], A[u][t][0], A[u][t][1], A[u][t][2], A[u][t][3]);
          }
        if constexpr (MODE == 3) {
#pragma unroll
          for (int u = 0; u < GS; u++)
#pragma unroll
            for (int t = 0; t < TM; t++) xacc ^= A[u][t][0] ^ (A[u][t][1] << 1) ^ (A[u][t][2] << 2) ^ (A[u][t][3] << 3);
        } else {
          wg_fence();
#pragma unroll
          for (int u = 0; u < GS; u++) {
            const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (N / 8) * 256) >> 4));
#pragma unroll
            for (int t = 0; t < TM; t++) wgmma<N>(acc[t], A[u][t][0], A[u][t][1], A[u][t][2], A[u][t][3], desc);
          }
          wg_commit();
          wg_wait<1>();
        }
      }
    }
    if constexpr (MODE == 3) { __syncwarp(); mbar_arrive_pred(empty + s * 8, lane, true); }
    else { __syncwarp(); mbar_arrive_pred(empty + ((c + NS - 1) % NS) * 8, lane, g > 0); }
  }
  if constexpr (MODE != 1 && MODE != 3) {
    wg_wait<0>();
    __syncwarp();
    mbar_arrive_pred(empty + ((c + NS - 1) % NS) * 8, lane, true);
  }
  float t = __uint_as_float(xacc & 0x007FFFFFu);
#pragma unroll
  for (int tt = 0; tt < TM; tt++)
#pragma unroll
    for (int i = 0; i < N / 2; i++) t += acc[tt][i];
  csum[0] += t;
}

template <int N, bool PP, int NS, int GS, int MODE>
__global__ void __launch_bounds__(NTHREADS, 1) wp_kernel(const Params p) {
  extern __shared__ __align__(1024) unsigned char smem[];
  constexpr int STAGE = WB + N * 256;
  constexpr int LANES = PP ? 2 : 1;
  constexpr int TM = PP ? 4 : 2;
  __shared__ __align__(8) unsigned long long full[LANES][NS], empty[LANES][NS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x;
  if (tid == 0) {
    for (int l = 0; l < LANES; l++)
      for (int i = 0; i < NS; i++) { mbar_init(smem_u32(&full[l][i]), 1); mbar_init(smem_u32(&empty[l][i]), PP ? 4 : 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    p.tim[blockIdx.x * 4] = gtime();
  }
  __syncthreads();
  const uint32_t ring_s = smem_u32(smem);
  if (warp >= 8) {
#if !defined(WP_NOREG) && !defined(WP_T288)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
#endif
    if (warp == 8 && lane == 0) {
      const uint64_t pol = l2_evict_first();
      int pos[LANES];
      bool done[LANES];
      for (int l = 0; l < LANES; l++) { pos[l] = 0; done[l] = false; }
      const int total = p.upl * NGR;
      int ndone = 0, l = 0;
      while (ndone < LANES) {
        if (!done[l]) {
          const int s = pos[l] % NS;
          const bool free_ = pos[l] < NS || mbar_try(smem_u32(&empty[l][s]), ((pos[l] / NS) - 1) & 1);
          if (free_) {
            const int k = pos[l] / NGR, g = pos[l] % NGR;
            const int unit = blockIdx.x * LANES + l + k * G * LANES;
            const uint32_t dst = ring_s + (l * NS + s) * STAGE;
            const uint32_t bar = smem_u32(&full[l][s]);
            if (MODE >= 2 && MODE != 1) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
            else {
              mbar_expect_tx(bar, STAGE);
              tma_load_ef(dst, p.w + ((size_t)unit * NGR + g) * WB, WB, bar, pol);
              tma_load(dst + WB, p.b + (size_t)g * (64 * 256), N * 256, bar);
            }
            pos[l]++;
            if (pos[l] == total) { done[l] = true; ndone++; }
          }
        }
        l = (l + 1) % LANES;
      }
      p.tim[blockIdx.x * 4 + 3] = gtime();
    }
  } else {
#if !defined(WP_NOREG) && !defined(WP_T288)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
#endif
    const int wg = warp >> 2, wi = warp & 3;
    const int l = PP ? wg : 0;
    const int tile0 = PP ? 0 : 2 * wg;
    const uint8_t* ring = smem + l * NS * STAGE;
    const uint32_t rs = ring_s + l * NS * STAGE;
    float csum = 0.f;
    int c = 0;
    for (int k = 0; k < p.upl; k++)
      run_unit<N, TM, NS, GS, MODE>(ring, rs, smem_u32(&full[l][0]), smem_u32(&empty[l][0]), c, wi, lane, tile0, &csum);
    if (lane == 0 && wi == 0) p.tim[blockIdx.x * 4 + 1 + wg] = gtime();
    if (csum == 12345.f) p.out[blockIdx.x] = csum;   // keep the work alive
  }
}

template <int N, bool PP, int NS, int GS, int MODE>
void launch(const Params& p, int G) {
  constexpr int STAGE = WB + N * 256;
  const int smem = (PP ? 2 : 1) * NS * STAGE;
  cudaFuncSetAttribute(wp_kernel<N, PP, NS, GS, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  wp_kernel<N, PP, NS, GS, MODE><<<G, NTHREADS, smem, at::cuda::getCurrentCUDAStream()>>>(p);
}
}  // namespace wp

void wp_run(torch::Tensor w, torch::Tensor b, torch::Tensor out, torch::Tensor tim, int64_t G, int64_t upl, int64_t n, int64_t pp, int64_t ns, int64_t gs, int64_t mode) {
  using namespace wp;
  Params p;
  p.w = (const uint8_t*)w.data_ptr(); p.b = (const uint8_t*)b.data_ptr(); p.out = out.data_ptr<float>();
  p.tim = (unsigned long long*)tim.data_ptr<int64_t>(); p.upl = (int)upl;
#define L(NN, PPV, NSV, GSV, MV) if (n == NN && pp == PPV && ns == NSV && gs == GSV && mode == MV) { launch<NN, PPV, NSV, GSV, MV>(p, (int)G); return; }
__INST__
#undef L
  TORCH_CHECK(false, "no instantiation for n/pp/ns/gs/mode");
}
"""

WP_CPP = "void wp_run(torch::Tensor w, torch::Tensor b, torch::Tensor out, torch::Tensor tim, int64_t G, int64_t upl, int64_t n, int64_t pp, int64_t ns, int64_t gs, int64_t mode);"

# (n, pp, ns, gs, mode) instantiations; the probe build takes a subset
CFGS = [(16, 0, 4, 4), (16, 0, 4, 8), (32, 0, 4, 4), (32, 0, 4, 8), (48, 0, 4, 2), (48, 0, 4, 8), (64, 0, 4, 2), (64, 0, 4, 8)]


def inst_list(cfgs, modes):
    out = []
    seen_stream = set()
    for (n, pp, ns, gs) in cfgs:
        for m in modes:
            if m == 1:
                if (n, pp) in seen_stream: continue
                seen_stream.add((n, pp))
            out.append((n, pp, ns, gs, m))
    return out


INST_ALL = inst_list(CFGS, (1, 0, 3, 4))


def wp_source(inst):
    lines = "\n".join(f"  L({n}, {'true' if pp else 'false'}, {ns}, {gs}, {m})" for n, pp, ns, gs, m in inst)
    return WP_SRC.replace("__WGMMA__", WG).replace("__DISPATCH__", DISPATCH).replace("__INST__", lines)


def wp_main(log=print, name="wp_bench", gs=(92, 132), upl=6, reps=3, inst=None, lock=True):
    import torch, fcntl
    from torch.utils.cpp_extension import load_inline
    inst = inst or INST_ALL
    m = load_inline(name, cpp_sources=WP_CPP, cuda_sources=wp_source(inst), functions=["wp_run"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"] + os.environ.get("WP_FLAGS", "").split(),
                    verbose=bool(os.environ.get("WP_VERBOSE")))
    dev = "cuda"
    maxG = max(gs)
    nunits = maxG * 2 * upl
    w = torch.randint(0, 256, (nunits * 32 * 18432,), dtype=torch.uint8, device=dev)
    w.view(nunits * 32 * 16, 1152)[:, 1024:] &= 0x7F
    b = torch.randint(0, 64, (32 * 64 * 256,), dtype=torch.uint8, device=dev)
    out = torch.zeros(maxG, dtype=torch.float32, device=dev)
    tim = torch.zeros(maxG * 4, dtype=torch.int64, device=dev)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    lk = open("/work/.gpu.lock", "w") if (lock and os.path.exists("/work/.gpu.lock")) else None
    log(f"WP units {nunits} x 576 KB = {nunits * 576 / 1024:.0f} MB; upl {upl}; inst {len(inst)}")
    order = sorted(inst, key=lambda t: ({1: 0, 0: 1, 3: 2, 4: 3}.get(t[4], 9), t[0], t[1], t[3]))
    for G in gs:
        share = {}
        for (n, pp, nsl, g_, mode) in order:
            sched = "pingpong" if pp else "lockstep"
            upl_ = upl if pp else 2 * upl
            spans = []
            if lk: fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                ok = True
                for r in range(reps):
                    flush.sum(); torch.cuda.synchronize()
                    try:
                        m.wp_run(w, b, out, tim, G, upl_, n, pp, nsl, g_, mode)
                        torch.cuda.synchronize()
                    except RuntimeError as e:
                        log(f"WP  n{n} {sched} gs{g_} mode{mode}: {str(e).splitlines()[0][:80]}"); ok = False; break
                    t = tim[: G * 4].view(G, 4).cpu()
                    t0 = t[:, 0].min().item()
                    end = t[:, 1:3].max(dim=1).values
                    spans.append(((end - t[:, 0]).double().median().item() / 1e3, (end.max().item() - t0) / 1e3))
            finally:
                if lk: fcntl.flock(lk, fcntl.LOCK_UN)
            if not ok:
                continue
            med = sorted(spans)[len(spans) // 2]
            bytes_cta = 2 * upl * 32 * 18432
            per_unit = med[0] / (2 * upl)
            tbs = G * bytes_cta / (med[1] * 1e-6) / 1e12
            tag = {0: "compute ", 1: "stream  ", 2: "nomem   ", 3: "dq-only ", 4: "mma-only"}[mode]
            line = f"WP G{G:3d} {tag} N{n:2d} {sched:8s} gs{g_}: {per_unit:6.2f} us/unit (CTA median), span {med[1]:7.1f} us = {tbs:.2f} TB/s"
            if mode == 1: share[n] = per_unit
            if mode != 1 and n in share: line += f"  -> {per_unit / share[n]:.2f}x the stream"
            log(line)
    del w, b, flush

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--g", default="92,132")
    ap.add_argument("--n", default="16,32,48,64")
    ap.add_argument("--gs", default="")
    ap.add_argument("--upl", type=int, default=6)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--modes", default="1,0")
    args = ap.parse_args()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ns_ = {int(x) for x in args.n.split(",")}
    gs_ = {int(x) for x in args.gs.split(",")} if args.gs else None
    cfgs = [c for c in CFGS if c[0] in ns_ and (gs_ is None or c[3] in gs_)]
    inst = inst_list(cfgs, tuple(int(x) for x in args.modes.split(",")))
    wp_main(gs=tuple(int(x) for x in args.g.split(",")), upl=args.upl, reps=args.reps, inst=inst)
