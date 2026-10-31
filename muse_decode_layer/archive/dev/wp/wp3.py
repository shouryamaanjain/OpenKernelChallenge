"""W-path microkernel with NWG consumer warpgroups (2 / 3 / 4) per CTA: the sibling-format NVFP4 granules (1152 B per
m-tile x 128 K) streamed through a TMA ring, dequantized in registers and fed to RS wgmma m64nNk16. Each warpgroup takes
TM m64 tiles of every stage (stage = 4 * TM * NWG m-tiles + the N-token B tile), so more warpgroups = more warps per
SMSP to hide the per-stage latency chains (the sibling's W path is ~515 ns of skeleton + tensor time per 18 KB stage on
the H200, no overlap). Modes: 0 compute, 1 stream (consumers only wait / release), 3 dequant only, 4 wgmma only.
usage (container, GPU lock taken inside): python dev/wp/wp3.py [--g 92] [--n 16,32,48,64] [--nwg 2,3,4] [--modes 1,0,3,4]
Reports, per config: us per MB per CTA (CTA median) and the ratio to the pure stream of the same stage size.
"""
import os, sys

NS_LIST = (8, 16, 24, 32, 48, 64)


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

SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
namespace wp3 {
constexpr int GRAN = 1152;
constexpr int NGR = 32;   // granules (stages) per unit: K 4096
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ void mbar_arrive_pred(uint32_t bar, int lane, bool pred) {
  asm volatile("{\n.reg .pred p, q;\nsetp.eq.s32 p, %1, 0;\nsetp.ne.s32 q, %2, 0;\nand.pred p, p, q;\n"
               "@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(lane), "r"((int)pred) : "memory");
}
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
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32); }
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t m) {   // (a | b) & m in one LOP3
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xA8;" : "=r"(d) : "r"(a), "r"(b), "r"(m));
  return d;
}
__device__ __forceinline__ uint32_t rotl_fma(uint32_t q, uint32_t k) {   // rotate as (q * 2^k) | umulhi(q, 2^k): FMA-pipe IMADs
  uint32_t lo, hi;
  asm("mul.lo.u32 %0, %1, %2;" : "=r"(lo) : "r"(q), "r"(1u << k));
  asm("mul.hi.u32 %0, %1, %2;" : "=r"(hi) : "r"(q), "r"(1u << k));
  return lo | hi;   // folded with the mask into one LOP3 below
}
#ifndef DQV
#define DQV 0
#endif
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                        uint32_t m10, uint32_t m13) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
#if DQV == 0
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
#elif DQV == 1
  {   // one rotation on the FMA pipe (IMAD + IMAD.HI), the other on the ALU (SHF)
    uint32_t lo, hi;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(lo) : "r"(q), "r"(m10));
    asm("mul.hi.u32 %0, %1, %2;" : "=r"(hi) : "r"(q), "r"(m10));
    a1 = hmul2(lop3_or_and(lo, hi, 0x81C081C0u), Sh);
  }
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
#else
  {   // both rotations on the FMA pipe
    uint32_t lo, hi, lo2, hi2;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(lo) : "r"(q), "r"(m10));
    asm("mul.hi.u32 %0, %1, %2;" : "=r"(hi) : "r"(q), "r"(m10));
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(lo2) : "r"(q), "r"(m13));
    asm("mul.hi.u32 %0, %1, %2;" : "=r"(hi2) : "r"(q), "r"(m13));
    a1 = hmul2(lop3_or_and(lo, hi, 0x81C081C0u), Sh);
    a2 = hmul2(lop3_or_and(lo2, hi2, 0x81C081C0u), Sg);
  }
#endif
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

struct Params {
  const uint8_t* w;          // [units][32 granules][MTS m-tiles][1152 B]
  const uint8_t* b;          // [32 granules][64 tokens x 256 B]
  float* out;
  unsigned long long* tim;   // [G][4]: t0, consumer end (max over WGs), producer end, -
  int upl;                   // units per CTA
  uint32_t m10, m13;         // 1024, 8192 at run time (dequant variants: rotations as IMAD + IMAD.HI)
};

// one unit (32 stages) for one warp: TM m64 tiles (m-tile rows 4 * (tile0 + t) + wi of each stage)
template <int N, int TM, int MTS, int NS, int GS, int MODE>
__device__ __forceinline__ void run_unit(const uint8_t* ring, uint32_t ring_s, uint32_t full, uint32_t empty, int& c, int wi, int lane,
                                         int tile0, float* csum, uint32_t m10, uint32_t m13) {
  constexpr int WB = MTS * GRAN;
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
            else dequant(q, Sg[t], Sh[t], A[u][t][0], A[u][t][1], A[u][t][2], A[u][t][3], m10, m13);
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
#ifdef WP3_DRAIN
    if constexpr (MODE != 3) wg_wait<0>();   // the sibling's per-stage drain, then release this stage's slot
    __syncwarp(); mbar_arrive_pred(empty + s * 8, lane, true);
  }
#else
    if constexpr (MODE == 3) { __syncwarp(); mbar_arrive_pred(empty + s * 8, lane, true); }
    else { __syncwarp(); mbar_arrive_pred(empty + ((c + NS - 1) % NS) * 8, lane, g > 0); }
  }
  if constexpr (MODE != 1 && MODE != 3) {
    wg_wait<0>();
    __syncwarp();
    mbar_arrive_pred(empty + ((c + NS - 1) % NS) * 8, lane, true);
  }
#endif
  float t = __uint_as_float(xacc & 0x007FFFFFu);
#pragma unroll
  for (int tt = 0; tt < TM; tt++)
#pragma unroll
    for (int i = 0; i < N / 2; i++) t += acc[tt][i];
  csum[0] += t;
}

template <int NWG> struct Regs;
template <> struct Regs<2> { static constexpr int C = 232; };
template <> struct Regs<3> { static constexpr int C = 152; };
template <> struct Regs<4> { static constexpr int C = 104; };   // launch 96 + (support 96->40: 7168 freed) / 512 = 110 -> 104 (112 deadlocks)

template <int N, int TM, int NWG, int NS, int GS, int MODE>
__global__ void __launch_bounds__((NWG + 1) * 128, 1) wp3_kernel(const Params p) {
  extern __shared__ __align__(1024) unsigned char smem[];
  constexpr int MTS = 4 * TM * NWG;
  constexpr int WB = MTS * GRAN;
  constexpr int STAGE = WB + N * 256;
  __shared__ __align__(8) unsigned long long full[NS], empty[NS], spinbar;
  __shared__ int done_cnt;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    for (int i = 0; i < NS; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 4 * NWG); }
    mbar_init(smem_u32(&spinbar), 1);
    done_cnt = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    p.tim[blockIdx.x * 4] = gtime();
  }
  __syncthreads();
  const uint32_t ring_s = smem_u32(smem);
  if (warp >= 4 * NWG) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == 4 * NWG && lane == 0) {
      const uint64_t pol = l2_evict_first();
      const int total = p.upl * NGR;
      for (int c = 0; c < total; c++) {
        const int s = c % NS;
        if (c >= NS) mbar_wait(smem_u32(&empty[s]), ((c / NS) - 1) & 1);
        const int k = c / NGR, g = c % NGR;
        const int unit = blockIdx.x + k * gridDim.x;
        const uint32_t dst = ring_s + s * STAGE;
        const uint32_t bar = smem_u32(&full[s]);
        if (MODE == 3 || MODE == 4) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
        else {
          mbar_expect_tx(bar, STAGE);
          tma_load_ef(dst, p.w + ((size_t)unit * NGR + g) * WB, WB, bar, pol);
          tma_load(dst + WB, p.b + (size_t)g * (64 * 256), N * 256, bar);
        }
      }
      p.tim[blockIdx.x * 4 + 2] = gtime();
    }
#ifdef WP3_SPIN
    // the sibling's idle roles: waiting warps spinning on an mbarrier phase (try_wait loop) until the consumers finish
    else if (warp > 4 * NWG) {
      const uint32_t sb = smem_u32(&spinbar);
      for (;;) {
        uint32_t ok;
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(sb), "r"(0) : "memory");
        if (ok) break;
#if WP3_SPIN == 2
        __nanosleep(256);
#endif
      }
    }
#endif
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Regs<NWG>::C));
    const int wg = warp >> 2, wi = warp & 3;
    float csum = 0.f;
    int c = 0;
    for (int k = 0; k < p.upl; k++)
      run_unit<N, TM, MTS, NS, GS, MODE>(smem, ring_s, smem_u32(&full[0]), smem_u32(&empty[0]), c, wi, lane, TM * wg, &csum, p.m10, p.m13);
    if (lane == 0 && wi == 0) atomicMax(reinterpret_cast<unsigned long long*>(p.tim + blockIdx.x * 4 + 1), gtime());
#ifdef WP3_SPIN
    if (lane == 0 && wi == 0 && atomicAdd(&done_cnt, 1) == NWG - 1)
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&spinbar)) : "memory");
#endif
    if (csum == 12345.f) p.out[blockIdx.x] = csum;
  }
}

template <int N, int TM, int NWG, int NS, int GS, int MODE>
void launch(const Params& p, int G) {
  constexpr int MTS = 4 * TM * NWG;
  constexpr int STAGE = MTS * GRAN + N * 256;
  const int smem = NS * STAGE;
  auto k = wp3_kernel<N, TM, NWG, NS, GS, MODE>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k<<<G, (NWG + 1) * 128, smem, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace wp3

void wp3_run(torch::Tensor w, torch::Tensor b, torch::Tensor out, torch::Tensor tim, int64_t G, int64_t upl, int64_t n, int64_t tm,
             int64_t nwg, int64_t ns, int64_t gs, int64_t mode) {
  using namespace wp3;
  Params p;
  p.w = (const uint8_t*)w.data_ptr(); p.b = (const uint8_t*)b.data_ptr(); p.out = out.data_ptr<float>();
  p.tim = (unsigned long long*)tim.data_ptr<int64_t>(); p.upl = (int)upl; p.m10 = 1024u; p.m13 = 8192u;
#define L(NN, TMV, NWGV, NSV, GSV, MV) if (n == NN && tm == TMV && nwg == NWGV && ns == NSV && gs == GSV && mode == MV) { launch<NN, TMV, NWGV, NSV, GSV, MV>(p, (int)G); return; }
__INST__
#undef L
  TORCH_CHECK(false, "no instantiation for n/tm/nwg/ns/gs/mode");
}
"""

CPP = "void wp3_run(torch::Tensor w, torch::Tensor b, torch::Tensor out, torch::Tensor tim, int64_t G, int64_t upl, int64_t n, int64_t tm, int64_t nwg, int64_t ns, int64_t gs, int64_t mode);"


def ns_for(n, tm, nwg):
    """ring depth: ~150-220 KB of stages (227 KB max dynamic smem)"""
    stage = 4 * tm * nwg * 1152 + n * 256
    return max(2, min(8, (220 * 1024) // stage))


def gs_for(n, tm, nwg):
    regs = {2: 232, 3: 152, 4: 104}[nwg]
    # A fragments: GS x TM x 4 regs (x2 in flight) + accumulators TM x N/2 + ~48 others
    for g in (4, 2, 1):
        if 2 * g * tm * 4 + tm * n // 2 + 56 <= regs:
            return g
    return 1


def main():
    import argparse, torch, fcntl, hashlib
    from torch.utils.cpp_extension import load_inline
    ap = argparse.ArgumentParser()
    ap.add_argument("--g", default="92")
    ap.add_argument("--n", default="16,32,48,64")
    ap.add_argument("--nwg", default="2,3,4")
    ap.add_argument("--tm", default="2")
    ap.add_argument("--modes", default="1,0")
    ap.add_argument("--mb", type=float, default=4.0, help="MB of weights per CTA")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ns", type=int, default=0, help="ring stages (0: ~220 KB)")
    ap.add_argument("--flags", default="")
    args = ap.parse_args()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    cfgs = []
    for nwg in [int(x) for x in args.nwg.split(",")]:
        for tm in [int(x) for x in args.tm.split(",")]:
            for n in [int(x) for x in args.n.split(",")]:
                for mode in [int(x) for x in args.modes.split(",")]:
                    cfgs.append((n, tm, nwg, args.ns or ns_for(n, tm, nwg), gs_for(n, tm, nwg), mode))
    inst = "\n".join(f"  L({n}, {tm}, {nwg}, {ns}, {gs}, {m})" for n, tm, nwg, ns, gs, m in cfgs)
    src = SRC.replace("__WGMMA__", WG).replace("__DISPATCH__", DISPATCH).replace("__INST__", inst)
    flags = [f for f in args.flags.split() if f]
    tag = hashlib.md5((src + " ".join(flags)).encode()).hexdigest()[:8]
    bd = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".build_wp3_" + tag)
    os.makedirs(bd, exist_ok=True)
    m = load_inline("wp3_" + tag, cpp_sources=CPP, cuda_sources=src, functions=["wp3_run"], build_directory=bd,
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"] + flags, verbose=False)
    dev = "cuda"
    gs_list = [int(x) for x in args.g.split(",")]
    maxG = max(gs_list)
    # one weight pool large enough for every config (bytes per CTA ~ args.mb)
    per_cta = int(args.mb * (1 << 20))
    pool = torch.randint(0, 256, (maxG * per_cta + (1 << 22),), dtype=torch.uint8, device=dev)
    # keep the scale bytes sane (bf16 exponent bits of the folded scale must not overflow): clear bit 7 of every byte
    pool &= 0x7F
    b = torch.randint(0, 64, (32 * 64 * 256,), dtype=torch.uint8, device=dev)
    out = torch.zeros(maxG, dtype=torch.float32, device=dev)
    tim = torch.zeros(maxG * 4, dtype=torch.int64, device=dev)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    lk = open("/work/.gpu.lock", "w") if os.path.exists("/work/.gpu.lock") else None
    print(f"WP3 {torch.cuda.get_device_name()} weights per CTA ~{args.mb} MB flags {flags}", flush=True)
    for G in gs_list:
        stream_rate = {}
        for (n, tm, nwg, ns, gs, mode) in sorted(cfgs, key=lambda c: (c[2], c[0], 0 if c[5] == 1 else 1, c[5])):
            unit_bytes = 32 * 4 * tm * nwg * 1152
            upl = max(1, per_cta // unit_bytes)
            if G * upl * unit_bytes > pool.numel():
                upl = pool.numel() // (G * unit_bytes)
            spans = []
            if lk: fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                ok = True
                for r in range(args.reps):
                    tim.zero_()
                    flush.sum(); torch.cuda.synchronize()
                    try:
                        m.wp3_run(pool, b, out, tim, G, upl, n, tm, nwg, ns, gs, mode)
                        torch.cuda.synchronize()
                    except RuntimeError as e:
                        print(f"WP3 N{n} TM{tm} NWG{nwg} mode{mode}: {str(e).splitlines()[0][:100]}", flush=True); ok = False; break
                    t = tim[: G * 4].view(G, 4).cpu().double()
                    cta = (t[:, 1] - t[:, 0]) / 1e3
                    spans.append((cta.median().item(), (t[:, 1].max().item() - t[:, 0].min().item()) / 1e3))
            finally:
                if lk: fcntl.flock(lk, fcntl.LOCK_UN)
            if not ok:
                continue
            med = sorted(spans)[len(spans) // 2]
            mb = upl * unit_bytes / (1 << 20)
            us_per_mb = med[0] / mb
            tbs = G * upl * unit_bytes / (med[1] * 1e-6) / 1e12
            tag_ = {0: "compute ", 1: "stream  ", 3: "dq-only ", 4: "mma-only"}[mode]
            line = (f"WP3 G{G:3d} NWG{nwg} TM{tm} N{n:2d} ns{ns} gs{gs} {tag_}: {us_per_mb:6.2f} us/MB/CTA ({upl} units of "
                    f"{unit_bytes // 1024} KB), span {med[1]:7.1f} us = {tbs:.2f} TB/s")
            if mode == 1:
                stream_rate[(nwg, tm, n)] = us_per_mb
            elif (nwg, tm, n) in stream_rate:
                line += f"  -> {us_per_mb / stream_rate[(nwg, tm, n)]:.2f}x the stream"
            print(line, flush=True)


if __name__ == "__main__":
    main()
