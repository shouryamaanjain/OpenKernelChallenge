"""pg: own TMA + wgmma BF16 GEMM for the layer's T > 32 projections, out[T, N] = x[T, K] @ W[N, K]^T (fp32 accumulate).
CTA = 1 producer warpgroup (one TMA thread) + 2 consumer warpgroups. Consumer c owns tokens [64 MT c, 64 MT (c + 1))
(MT = T / 128 m64 tiles) and all NW weight rows of the CTA's tile: wgmma m64 n<NW> k16, both operands K-major 128B-
swizzled from shared memory (x tile = A, W tile = B). Grid = (N / NW) tiles x S K-splits (CTA = tile * S + split).
S == 1: direct stores. S > 1: every CTA stores its fp32 partial in fragment order (coalesced float4s) to a workspace,
arrives on a monotonic per-tile counter, waits for the tile's S partials, and reduces 1/S of the tile (distributed).
PDL: the first stages' W loads are issued before griddepcontrol.wait (weights do not depend on the previous kernel).
make_src(cfgs) -> (cuda_src, cpp_src, fn names); cfg = (T, NW, ST, MC, out 'bf16' | 'f32')."""

HEAD = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#define DEV __device__ __forceinline__

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
#ifdef PG_WATCHDOG
// dev builds: a wait that never completes traps (the launch fails) instead of hanging the GPU
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  for (uint32_t n = 0;; ++n) {
    uint32_t ok;
    asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }"
                 : "=r"(ok) : "r"(bar), "r"(phase) : "memory");
    if (ok) return;
    if (n > (1u << 22)) asm volatile("trap;");
  }
}
#else
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
#endif
DEV uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
DEV uint64_t pol_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
DEV void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
               " [%0], [%1, {%2, %3}], [%4], %5, %6;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "h"(mask), "l"(pol) : "memory");
}
DEV void mbar_arrive_remote(uint32_t bar, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(bar), "r"(rank));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(r) : "memory");
}
DEV void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B)
DEV uint64_t make_desc(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEV void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
#ifdef PG_TRACE
__device__ unsigned long long g_tr[1024 * 8];
DEV unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define TR(i) g_tr[blockIdx.x * 8 + (i)] = gtime()
#else
#define TR(i)
#endif
template <int N> struct MMA;
"""


def mma_wrapper(n):
    nreg = n // 2
    outs = ", ".join(f"%{i}" for i in range(nreg))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return (f"template <> struct MMA<{n}> {{\n  static DEV void run(float* d, uint64_t a, uint64_t b, int sc) {{\n"
            f'    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\n"\n'
            f'      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, %{nreg}, %{nreg + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
            f'      : {cons} : "l"(a), "l"(b), "r"(sc));\n  }}\n}};\n')


KERNEL = r"""
template <typename OutT> DEV void st_pair(OutT* p, float a, float b);
template <> DEV void st_pair<float>(float* p, float a, float b) { *reinterpret_cast<float2*>(p) = make_float2(a, b); }
template <> DEV void st_pair<__nv_bfloat16>(__nv_bfloat16* p, float a, float b) {
  *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(a, b);
}

// fragment (m64 nNW, fp32): thread (warp w, lane l) holds d[4 j + 2 h + e] = D[16 w + l / 4 + 8 h][8 j + 2 (l % 4) + e]
#ifdef PG_NOMC
#define MCX 1
#else
#define MCX MC
#endif
#ifdef PG_RA
#define MCL 1
#define MCA MC
#else
#define MCL MCX
#define MCA MCX
#endif
template <int T, int NW, int ST, int MC, typename OutT>
__global__ void __launch_bounds__(384, 1) pg_kernel(const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmX,
                                                    OutT* __restrict__ out, float* __restrict__ ws, unsigned* __restrict__ cnt,
                                                    int N, int nkb, int S, int pdl) {
  constexpr int MT = T / 128;
  constexpr int XB = T * 128, WB = NW * 128, SB = XB + WB;
  constexpr int NJ = NW / 8;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem), fbar = sbase + ST * SB, ebar = fbar + 8 * ST;
  const int tid = threadIdx.x, wg = tid >> 7;
  // cluster of MC CTAs = MC adjacent tiles at the same K split; x tile multicast (each CTA loads T / MC rows)
  const int rank = MC > 1 ? (int)(blockIdx.x % MC) : 0, cl = blockIdx.x / MC;
  const int tile = (cl / S) * MC + rank, split = cl - (cl / S) * S;
  const int kb0 = (split * nkb) / S, nk = ((split + 1) * nkb) / S - kb0;
  const int n0 = tile * NW;
  if (tid == 0) {
    TR(0);
    for (int s = 0; s < ST; ++s) { mbar_init(fbar + 8 * s, 1); mbar_init(ebar + 8 * s, 2 * MCA); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmX) : "memory");
  }
  if constexpr (MC > 1) cluster_sync(); else __syncthreads();
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (tid == 0) {
      const uint64_t pw = pol_first(), px = pol_last();
      const int npre = nk < ST ? nk : ST;
      for (int i = 0; i < npre; ++i) {
        mbar_expect_tx(fbar + 8 * i, SB);
        tma_2d(sbase + i * SB + XB, &tmW, (kb0 + i) * 64, n0, fbar + 8 * i, pw);
      }
      if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < npre; ++i) {
        if constexpr (MCL > 1) tma_2d_mc(sbase + i * SB + rank * (XB / MC), &tmX, (kb0 + i) * 64, rank * (T / MC), fbar + 8 * i, (1 << MC) - 1, px);
        else tma_2d(sbase + i * SB, &tmX, (kb0 + i) * 64, 0, fbar + 8 * i, px);
      }
      TR(1);
      for (int i = npre; i < nk; ++i) {
        const int s = i % ST;
        mbar_wait(ebar + 8 * s, ((i / ST) & 1) ^ 1);
        mbar_expect_tx(fbar + 8 * s, SB);
        tma_2d(sbase + s * SB + XB, &tmW, (kb0 + i) * 64, n0, fbar + 8 * s, pw);
        if constexpr (MCL > 1) tma_2d_mc(sbase + s * SB + rank * (XB / MC), &tmX, (kb0 + i) * 64, rank * (T / MC), fbar + 8 * s, (1 << MC) - 1, px);
        else tma_2d(sbase + s * SB, &tmX, (kb0 + i) * 64, 0, fbar + 8 * s, px);
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    const int c = wg - 1, ct = tid - 128, w = (tid >> 5) & 3, l = tid & 31;
    float acc[MT][NW / 2];
    for (int i = 0; i < nk; ++i) {
      const int s = i % ST;
      mbar_wait(fbar + 8 * s, (i / ST) & 1);
      if (i == 0 && ct == 0) TR(2);
      wg_fence();
      const uint32_t xs = sbase + s * SB + c * MT * 64 * 128, wsd = sbase + s * SB + XB;
      #pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t db = make_desc(wsd + kk * 32);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) MMA<NW>::run(acc[mt], make_desc(xs + mt * 8192 + kk * 32), db, (i > 0 || kk > 0) ? 1 : 0);
      }
      wg_commit();
      if (i > 0) {
        wg_wait<1>();
        if ((tid & 127) == 0) {
          mbar_arrive(ebar + 8 * ((i - 1) % ST));
          if constexpr (MCA > 1) {
            #pragma unroll
            for (int r = 0; r < MC; ++r) if (r != rank) mbar_arrive_remote(ebar + 8 * ((i - 1) % ST), r);
          }
        }
      }
    }
    wg_wait<0>();
    if (ct == 0) TR(3);
    if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (S == 1) {
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int t = c * 64 * MT + mt * 64 + 16 * w + (l >> 2);
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const int n = n0 + 8 * j + 2 * (l & 3);
          st_pair<OutT>(out + (size_t)t * N + n, acc[mt][4 * j], acc[mt][4 * j + 1]);
          st_pair<OutT>(out + (size_t)(t + 8) * N + n, acc[mt][4 * j + 2], acc[mt][4 * j + 3]);
        }
      }
      if (ct == 0) TR(6);
      if constexpr (MC > 1) cluster_sync();
      return;
    }
    // partial in fragment order: float4 index ((mt * NJ + j) * 256 + ct)
    constexpr int Q = MT * NJ * 256;
    float4* wp = reinterpret_cast<float4*>(ws) + (size_t)(tile * S + split) * Q;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      #pragma unroll
      for (int j = 0; j < NJ; ++j)
        wp[(mt * NJ + j) * 256 + ct] = make_float4(acc[mt][4 * j], acc[mt][4 * j + 1], acc[mt][4 * j + 2], acc[mt][4 * j + 3]);
    }
    bar_named(1, 256);
    if (ct == 0) {
      TR(4);
      unsigned old;
      asm volatile("atom.add.release.gpu.global.u32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + tile) : "memory");
      const unsigned target = (old / S + 1) * S;
      unsigned v;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt + tile) : "memory");
        if ((int)(v - target) >= 0) break;
      }
      TR(5);
    }
    bar_named(1, 256);
    const float4* wt = reinterpret_cast<const float4*>(ws) + (size_t)tile * S * Q;
    const int q0 = (split * Q) / S, q1 = ((split + 1) * Q) / S;
    // all loads of a pass in flight at once (S <= 16): up to 2 float4 positions x S partials per thread
    for (int qb = q0; qb < q1; qb += 512) {
      float4 v[2][16];
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int q = qb + u * 256 + ct;
        #pragma unroll
        for (int s2 = 0; s2 < 16; ++s2)
          if (s2 < S && q < q1) v[u][s2] = __ldcg(wt + (size_t)s2 * Q + q);
      }
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int q = qb + u * 256 + ct;
        if (q >= q1) break;
        float4 a = v[u][0];
        #pragma unroll
        for (int s2 = 1; s2 < 16; ++s2)
          if (s2 < S) { a.x += v[u][s2].x; a.y += v[u][s2].y; a.z += v[u][s2].z; a.w += v[u][s2].w; }
        const int th = q & 255, mj = q >> 8, mt = mj / NJ, j = mj - mt * NJ;
        const int cc = th >> 7, ww = (th >> 5) & 3, ll = th & 31;
        const int t = cc * 64 * MT + mt * 64 + 16 * ww + (ll >> 2), n = n0 + 8 * j + 2 * (ll & 3);
        st_pair<OutT>(out + (size_t)t * N + n, a.x, a.y);
        st_pair<OutT>(out + (size_t)(t + 8) * N + n, a.z, a.w);
      }
    }
    if (ct == 0) TR(6);
    if constexpr (MC > 1) cluster_sync();
  }
}
#ifdef PG_TRACE
void pg_trace(torch::Tensor o) { cudaMemcpyFromSymbol(o.data_ptr(), g_tr, sizeof(unsigned long long) * 1024 * 8); }
#endif

static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}
// bf16 [rows][cols] row-major; box = 64 cols x box_rows rows, 128B swizzle
static void make_map(CUtensorMap* m, const void* base, int rows, int cols, int box_rows) {
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = get_encode()(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
}

template <int T, int NW, int ST, int MC, typename OutT>
int64_t pg_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t S, int64_t pdl) {
  const int K = (int)x.size(1), N = (int)w.size(0);
  if ((int)x.size(0) != T || N % NW || K % 64) return -1;
  const int nkb = K / 64;
  if (S < 1 || S > nkb) return -2;
  const int tiles = N / NW;
  if (S > 1 && (size_t)ws.numel() * ws.element_size() < (size_t)tiles * S * T * NW * 4) return -3;
  if (S > 1 && cnt.numel() < tiles) return -4;
  if (tiles % MC) return -5;
  CUtensorMap tw, tx;
  make_map(&tw, w.data_ptr(), N, K, NW);
#if defined(PG_NOMC) || defined(PG_RA)
  make_map(&tx, x.data_ptr(), T, K, T);
#else
  make_map(&tx, x.data_ptr(), T, K, T / MC);
#endif
  constexpr int SB = (T + NW) * 128;
  const int smem = ST * SB + 2 * 8 * ST + 1024;
  auto kern = pg_kernel<T, NW, ST, MC, OutT>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(tiles * S); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  if (MC > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = MC; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1; ++na;
  }
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1; ++na;
  }
  cfg.attrs = at; cfg.numAttrs = na;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tw, tx, reinterpret_cast<OutT*>(out.data_ptr()), reinterpret_cast<float*>(ws.data_ptr()),
                                     reinterpret_cast<unsigned*>(cnt.data_ptr()), N, nkb, (int)S, (int)pdl);
  return e == cudaSuccess ? 0 : -10 - (int)e;
}
"""


def cfg_name(c):
    T, NW, ST, MC, out = c
    return f"pg_{T}_{NW}_{ST}_{MC}_{out}"


def make_src(cfgs):
    ns = sorted({c[1] for c in cfgs})
    body = [HEAD] + [mma_wrapper(n) for n in ns] + [KERNEL]
    cpp, fns = [], []
    for c in cfgs:
        T, NW, ST, MC, out = c
        nm = cfg_name(c)
        ot = "__nv_bfloat16" if out == "bf16" else "float"
        sig = (f"int64_t {nm}(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t S, int64_t pdl)")
        body.append(f"{sig} {{ return pg_run<{T}, {NW}, {ST}, {MC}, {ot}>(x, w, out, ws, cnt, S, pdl); }}\n")
        cpp.append(sig + ";")
        fns.append(nm)
    return "".join(body), "\n".join(cpp), fns
