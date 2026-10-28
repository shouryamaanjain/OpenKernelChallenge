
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
template <> struct MMA<64> {
  static DEV void run(float* d, uint64_t a, uint64_t b, int sc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(a), "l"(b), "r"(sc));
  }
};

DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV void st_cluster_v4(uint32_t addr, int rank, float4 v) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(r), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEV float4 ld_shared_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEV void tma_store_2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" :: "l"(map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
template <typename OutT> DEV void sts_pair(uint32_t addr, float a, float b);
template <> DEV void sts_pair<float>(uint32_t addr, float a, float b) {
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(addr), "f"(a), "f"(b) : "memory");
}
template <> DEV void sts_pair<__nv_bfloat16>(uint32_t addr, float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  asm volatile("st.shared.b32 [%0], %1;" :: "r"(addr), "r"(*reinterpret_cast<uint32_t*>(&h)) : "memory");
}
template <typename OutT> DEV void st_pair(OutT* p, float a, float b);
template <> DEV void st_pair<float>(float* p, float a, float b) { *reinterpret_cast<float2*>(p) = make_float2(a, b); }
template <> DEV void st_pair<__nv_bfloat16>(__nv_bfloat16* p, float a, float b) {
  *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(a, b);
}
// One 64-token block of a consumer's accumulators (fragment: d[4 j + 2 h + e] = D[16 w + l / 4 + 8 h][8 j + 2 (l % 4) + e])
// -> 128B-swizzled output chunks of 128 B per row (OCW columns) at obuf -> TMA store at (n0, t0). 128 threads (one WG).
template <int NW, typename OutT>
DEV void store_block(const float* a, uint32_t obuf, const CUtensorMap* tmO, int n0, int t0, int lt, int bar_id) {
  constexpr int OCW = 128 / (int)sizeof(OutT);
  const int w = lt >> 5, l = lt & 31;
  #pragma unroll
  for (int j = 0; j < NW / 8; ++j) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int t = 16 * w + (l >> 2) + 8 * h;
      const int byte = (8 * j + 2 * (l & 3)) * (int)sizeof(OutT);
      const int ch = byte >> 7, u = (byte >> 4) & 7, within = byte & 15;
      sts_pair<OutT>(obuf + ch * 8192 + t * 128 + ((u ^ (t & 7)) << 4) + within, a[4 * j + 2 * h], a[4 * j + 2 * h + 1]);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_named(bar_id, 128);
  if (lt == 0) {
    #pragma unroll
    for (int ch = 0; ch < NW / OCW; ++ch) tma_store_2d(tmO, obuf + ch * 8192, n0 + ch * OCW, t0);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}

template <int T, int NW, int ST, int MC, int RED, int LB, typename OutT>
__global__ void __launch_bounds__(384, LB) pg2_kernel(const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmX,
                                                     const __grid_constant__ CUtensorMap tmO, OutT* __restrict__ out,
                                                     float* __restrict__ ws, unsigned* __restrict__ cnt, int N, int nkb, int S, int pdl) {
  constexpr int MT = T / 128;
  constexpr int XB = T * 128, WB = NW * 128, SB = XB + WB;
  constexpr int NJ = NW / 8;
  constexpr int OCW = 128 / (int)sizeof(OutT);
  constexpr bool TMAST = (NW % OCW) == 0;
  constexpr int XCH = RED == 2 ? MT * 64 * NW * 4 : 0;
  constexpr bool CL = (RED == 2) || (MC > 1);
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem), xch = sbase + ST * SB, fbar = xch + XCH, ebar = fbar + 8 * ST;
  const int tid = threadIdx.x, wg = tid >> 7;
  int rank, tile, split;
  if constexpr (RED == 2) { rank = blockIdx.x & 1; tile = blockIdx.x >> 1; split = rank; }
  else {
    rank = MC > 1 ? (int)(blockIdx.x % MC) : 0;
    const int cl = blockIdx.x / MC;
    tile = (cl / S) * MC + rank; split = cl - (cl / S) * S;
  }
  const int kb0 = (split * nkb) / S, nk = ((split + 1) * nkb) / S - kb0;
  const int n0 = tile * NW;
  if (tid == 0) {
    TR(0);
    for (int s = 0; s < ST; ++s) { mbar_init(fbar + 8 * s, 1); mbar_init(ebar + 8 * s, 2 * MC); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmX) : "memory");
  }
  __syncthreads();
  if constexpr (MC > 1) cluster_arrive();   // split-phase: waited before the first multicast / remote arrive
  if (wg == 0) {
    if constexpr (LB == 1) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (tid < 32) {
      const uint64_t pw = pol_first(), px = pol_last();
      const int npre = nk < ST ? nk : ST;
      if (tid == 0) {
        for (int i = 0; i < npre; ++i) {
          mbar_expect_tx(fbar + 8 * i, SB);
          tma_2d(sbase + i * SB + XB, &tmW, (kb0 + i) * 64, n0, fbar + 8 * i, pw);
        }
        if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
      }
      if constexpr (MC > 1) { __syncwarp(); cluster_wait(); }
      if (tid == 0) {
        for (int i = 0; i < npre; ++i) {
          if constexpr (MC > 1) tma_2d_mc(sbase + i * SB + rank * (XB / MC), &tmX, (kb0 + i) * 64, rank * (T / MC), fbar + 8 * i, (1 << MC) - 1, px);
          else tma_2d(sbase + i * SB, &tmX, (kb0 + i) * 64, 0, fbar + 8 * i, px);
        }
        TR(1);
        for (int i = npre; i < nk; ++i) {
          const int s = i % ST;
          mbar_wait(ebar + 8 * s, ((i / ST) & 1) ^ 1);
          mbar_expect_tx(fbar + 8 * s, SB);
          tma_2d(sbase + s * SB + XB, &tmW, (kb0 + i) * 64, n0, fbar + 8 * s, pw);
          if constexpr (MC > 1) tma_2d_mc(sbase + s * SB + rank * (XB / MC), &tmX, (kb0 + i) * 64, rank * (T / MC), fbar + 8 * s, (1 << MC) - 1, px);
          else tma_2d(sbase + s * SB, &tmX, (kb0 + i) * 64, 0, fbar + 8 * s, px);
        }
        // every load of this CTA is issued: the dependent grid (bnd5 / moeprep / attention) may start its pre-wait work
        if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      }
    } else if constexpr (MC > 1) {
      cluster_wait();
    }
    return;
  }
  // LB 2 (80 registers / thread at launch): no register moves (an inc above the pool the producer frees blocks forever)
  if constexpr (LB == 1) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  const int c = wg - 1, ct = tid - 128, lt = tid & 127, w = (tid >> 5) & 3, l = tid & 31;
  if constexpr (MC > 1) cluster_wait();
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
      if (lt == 0) {
        mbar_arrive(ebar + 8 * ((i - 1) % ST));
        if constexpr (MC > 1) {
          #pragma unroll
          for (int r = 0; r < MC; ++r) if (r != rank) mbar_arrive_remote(ebar + 8 * ((i - 1) % ST), r);
        }
      }
    }
  }
  wg_wait<0>();
  if (ct == 0) TR(3);
  if constexpr (RED == 0) {
    if constexpr (TMAST) {
      bar_named(1, 256);   // both consumers are done reading the stages: the output tiles reuse them
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        store_block<NW, OutT>(acc[mt], sbase + (c * MT + mt) * (64 * NW * (int)sizeof(OutT)), &tmO, n0, c * 64 * MT + mt * 64, lt, 2 + c);
    } else {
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
    }
    if (ct == 0) TR(6);
    if constexpr (MC > 1) { cluster_arrive(); cluster_wait(); }
    return;
  } else if constexpr (RED == 2) {
    // consumer c's tokens are finalized by CTA c: the other CTA's consumer c sends its accumulators here
    if (c != rank) {
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int j = 0; j < NJ; ++j)
          st_cluster_v4(xch + (((mt * NJ + j) * 128 + lt) << 4), c,
                        make_float4(acc[mt][4 * j], acc[mt][4 * j + 1], acc[mt][4 * j + 2], acc[mt][4 * j + 3]));
      }
    }
    if (ct == 0) TR(4);
    cluster_arrive(); cluster_wait();
    if (ct == 0) TR(5);
    if (c == rank) {
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const float4 v = ld_shared_v4(xch + (((mt * NJ + j) * 128 + lt) << 4));
          acc[mt][4 * j] += v.x; acc[mt][4 * j + 1] += v.y; acc[mt][4 * j + 2] += v.z; acc[mt][4 * j + 3] += v.w;
        }
      }
      if constexpr (TMAST) {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          store_block<NW, OutT>(acc[mt], sbase + mt * (64 * NW * (int)sizeof(OutT)), &tmO, n0, c * 64 * MT + mt * 64, lt, 2 + c);
      } else {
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
      }
    }
    if (ct == 0) TR(6);
    return;
  } else {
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
      for (uint32_t n = 0;; ++n) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt + tile) : "memory");
        if ((int)(v - target) >= 0) break;
#ifdef PG_WATCHDOG
        if (n > (1u << 24)) asm volatile("trap;");
#endif
      }
      TR(5);
    }
    bar_named(1, 256);
    const float4* wt = reinterpret_cast<const float4*>(ws) + (size_t)tile * S * Q;
    const int q0 = (split * Q) / S, q1 = ((split + 1) * Q) / S;
    // one float4 position per thread and pass, its S (<= 8) partial loads in flight together
    for (int q = q0 + ct; q < q1; q += 256) {
      float4 v[8];
      #pragma unroll
      for (int s2 = 0; s2 < 8; ++s2)
        if (s2 < S) v[s2] = __ldcg(wt + (size_t)s2 * Q + q);
      float4 a = v[0];
      #pragma unroll
      for (int s2 = 1; s2 < 8; ++s2)
        if (s2 < S) { a.x += v[s2].x; a.y += v[s2].y; a.z += v[s2].z; a.w += v[s2].w; }
      const int th = q & 255, mj = q >> 8, mt = mj / NJ, j = mj - mt * NJ;
      const int cc = th >> 7, ww = (th >> 5) & 3, ll = th & 31;
      const int t = cc * 64 * MT + mt * 64 + 16 * ww + (ll >> 2), n = n0 + 8 * j + 2 * (ll & 3);
      st_pair<OutT>(out + (size_t)t * N + n, a.x, a.y);
      st_pair<OutT>(out + (size_t)(t + 8) * N + n, a.z, a.w);
    }
    if (ct == 0) TR(6);
    if constexpr (MC > 1) { cluster_arrive(); cluster_wait(); }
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
// [rows][cols] row-major; box = box_cols x box_rows, 128B swizzle
static void make_map(CUtensorMap* m, const void* base, CUtensorMapDataType dt, int esz, int rows, int cols, int box_cols, int box_rows) {
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * esz};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = get_encode()(m, dt, 2, const_cast<void*>(base), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
}

template <int T, int NW, int ST, int MC, int RED, int LB, typename OutT>
int64_t pg2_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t S, int64_t pdl) {
  const int K = (int)x.size(1), N = (int)w.size(0);
  if ((int)x.size(0) != T || N % NW || K % 64) return -1;
  const int nkb = K / 64;
  if (S < 1 || S > nkb) return -2;
  if (RED == 0 && S != 1) return -2;
  if (RED == 2 && (S != 2 || MC != 1)) return -2;
  if (RED == 1 && (S < 2 || S > 8)) return -2;
  const int tiles = N / NW;
  if (RED == 1 && (size_t)ws.numel() * ws.element_size() < (size_t)tiles * S * T * NW * 4) return -3;
  if (RED == 1 && cnt.numel() < tiles) return -4;
  if (tiles % MC) return -5;
  constexpr int OCW = 128 / (int)sizeof(OutT);
  CUtensorMap tw, tx, to;
  make_map(&tw, w.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, N, K, 64, NW);
  make_map(&tx, x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, T, K, 64, T / MC);
  make_map(&to, out.data_ptr(), sizeof(OutT) == 2 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT32, sizeof(OutT), T, N, OCW, 64);
  constexpr int SB = (T + NW) * 128;
  constexpr int XCH = RED == 2 ? (T / 128) * 64 * NW * 4 : 0;
  const int smem = ST * SB + XCH + 2 * 8 * ST + 1024;
  auto kern = pg2_kernel<T, NW, ST, MC, RED, LB, OutT>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(tiles * S); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  const int cdim = RED == 2 ? 2 : MC;
  if (cdim > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = cdim; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1; ++na;
  }
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1; ++na;
  }
  cfg.attrs = at; cfg.numAttrs = na;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tw, tx, to, reinterpret_cast<OutT*>(out.data_ptr()), reinterpret_cast<float*>(ws.data_ptr()),
                                     reinterpret_cast<unsigned*>(cnt.data_ptr()), N, nkb, (int)S, (int)pdl);
  return e == cudaSuccess ? 0 : -10 - (int)e;
}
// ---------------------------------------------------------------------------------------------
// pgb: the o-proj / unpooler GEMM (RED 0 mainloop) fused with the following residual boundary (bnd5):
// b = bf16(x W^T) * gb, s_out = alpha s + beta b rb, h = bf16(rms(s_out) * gnext), rb = rsqrt(mean b^2 + eps_b).
// The CTA's stream tile s[:, n0 : n0 + NW] is loaded before the PDL wait (two 32-column fp32 boxes, 128B swizzle);
// after the mainloop every quad adds its tokens' partial moments (sum b^2, (alpha s)^2, alpha s beta b, (beta b)^2)
// into mom[parity][t][4] (red.add), one grid barrier (all CTAs co-resident: grid <= SMs), then the CTA writes its
// s_out / h tile. mom has two halves used by alternate calls (parity = calls so far, from the monotonic counter);
// each call zeroes the other half. b itself is never stored.
// ---------------------------------------------------------------------------------------------
struct BndArgs {
  float* s_out; __nv_bfloat16* h_out;
  const float* alpha; const float* beta; const float* gnext; const float* gb;
  float* mom; unsigned* bcnt; float4* zp; int zn4; float eps_b, eps_s;
};
template <int T, int NW, int ST, int LB>
__global__ void __launch_bounds__(384, LB) pgb_kernel(const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmX,
                                                      const __grid_constant__ CUtensorMap tmS, const BndArgs a, int nkb, int pdl) {
  constexpr int MT = T / 128;
  constexpr int XB = T * 128, WB = NW * 128, SB = XB + WB;
  constexpr int NJ = NW / 8;
  constexpr int SHALF = T * 128;   // one 32-column fp32 half of the stream tile
  static_assert(NW == 64, "pgb: stream tile = two 32-column boxes");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem), stile = sbase + ST * SB, fbar = stile + 2 * SHALF, ebar = fbar + 8 * ST, sbar = ebar + 8 * ST;
  __shared__ unsigned s_k;
  const int tid = threadIdx.x, wg = tid >> 7;
  const int n0 = blockIdx.x * NW, nk = nkb;
  if (tid == 0) {
    TR(0);
    for (int s = 0; s < ST; ++s) { mbar_init(fbar + 8 * s, 1); mbar_init(ebar + 8 * s, 2); }
    mbar_init(sbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmX) : "memory");
  }
  __syncthreads();
  if (wg == 0) {
    if constexpr (LB == 1) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (tid == 0) {
      const uint64_t pw = pol_first(), px = pol_last();
      const int npre = nk < ST ? nk : ST;
      // the stream rows and the weights do not depend on the previous kernel
      mbar_expect_tx(sbar, 2 * SHALF);
      tma_2d(stile, &tmS, n0, 0, sbar, px);
      tma_2d(stile + SHALF, &tmS, n0 + 32, 0, sbar, px);
      for (int i = 0; i < npre; ++i) {
        mbar_expect_tx(fbar + 8 * i, SB);
        tma_2d(sbase + i * SB + XB, &tmW, i * 64, n0, fbar + 8 * i, pw);
      }
      if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < npre; ++i) tma_2d(sbase + i * SB, &tmX, i * 64, 0, fbar + 8 * i, px);
      TR(1);
      for (int i = npre; i < nk; ++i) {
        const int s = i % ST;
        mbar_wait(ebar + 8 * s, ((i / ST) & 1) ^ 1);
        mbar_expect_tx(fbar + 8 * s, SB);
        tma_2d(sbase + s * SB + XB, &tmW, i * 64, n0, fbar + 8 * s, pw);
        tma_2d(sbase + s * SB, &tmX, i * 64, 0, fbar + 8 * s, px);
      }
      if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    return;
  }
  if constexpr (LB == 1) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  const int c = wg - 1, ct = tid - 128, lt = tid & 127, w = (tid >> 5) & 3, l = tid & 31;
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
      if (lt == 0) mbar_arrive(ebar + 8 * ((i - 1) % ST));
    }
  }
  wg_wait<0>();
  if (ct == 0) { TR(3); s_k = *(volatile unsigned*)a.bcnt / gridDim.x; }
  bar_named(1, 256);
  const unsigned k = s_k;
  float* M = a.mom + (k & 1) * (T * 4);
  mbar_wait(sbar, 0);
  // b = bf16(acc) * gb; per-token partial moments over this thread's columns, then over the quad
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int t = c * 64 * MT + mt * 64 + 16 * w + (l >> 2) + 8 * h;
      float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
      #pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int nl = 8 * j + 2 * (l & 3), n = n0 + nl;
        const float2 al = __ldg((const float2*)(a.alpha + n)), be = __ldg((const float2*)(a.beta + n));
        float2 bv = make_float2(__bfloat162float(__float2bfloat16_rn(acc[mt][4 * j + 2 * h])), __bfloat162float(__float2bfloat16_rn(acc[mt][4 * j + 2 * h + 1])));
        if (a.gb) { const float2 g = __ldg((const float2*)(a.gb + n)); bv.x *= g.x; bv.y *= g.y; }
        const uint32_t sa = stile + (nl >> 5) * SHALF + t * 128 + ((((nl & 31) >> 2) ^ (t & 7)) << 4) + ((nl & 3) << 2);
        float2 sv;
        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(sv.x), "=f"(sv.y) : "r"(sa));
        const float as0 = al.x * sv.x, as1 = al.y * sv.y, bb0 = be.x * bv.x, bb1 = be.y * bv.y;
        m0 += bv.x * bv.x + bv.y * bv.y; m1 += as0 * as0 + as1 * as1; m2 += as0 * bb0 + as1 * bb1; m3 += bb0 * bb0 + bb1 * bb1;
      }
      #pragma unroll
      for (int o = 1; o < 4; o <<= 1) {
        m0 += __shfl_xor_sync(0xffffffffu, m0, o); m1 += __shfl_xor_sync(0xffffffffu, m1, o);
        m2 += __shfl_xor_sync(0xffffffffu, m2, o); m3 += __shfl_xor_sync(0xffffffffu, m3, o);
      }
      if ((l & 3) == 0) {
        float* mp = M + t * 4;
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(mp), "f"(m0) : "memory");
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(mp + 1), "f"(m1) : "memory");
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(mp + 2), "f"(m2) : "memory");
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(mp + 3), "f"(m3) : "memory");
      }
    }
  }
  // grid barrier: every CTA's moment atomics happen before its thread's release increment (bar.sync)
  bar_named(1, 256);
  if (ct == 0) {
    TR(4);
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(a.bcnt) : "memory");
    const unsigned target = (k + 1) * gridDim.x;
    unsigned v;
    for (uint32_t it = 0;; ++it) {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a.bcnt) : "memory");
      if ((int)(v - target) >= 0) break;
#ifdef PG_WATCHDOG
      if (it > (1u << 24)) asm volatile("trap;");
#endif
    }
    TR(5);
  }
  bar_named(1, 256);
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int t = c * 64 * MT + mt * 64 + 16 * w + (l >> 2) + 8 * h;
      const float4 mm = __ldcg((const float4*)(M + t * 4));
      const float rb = rsqrtf(mm.x * (1.f / 8192.f) + a.eps_b);
      const float rs = rsqrtf((mm.y + 2.f * rb * mm.z + rb * rb * mm.w) * (1.f / 8192.f) + a.eps_s);
      #pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int nl = 8 * j + 2 * (l & 3), n = n0 + nl;
        const float2 al = __ldg((const float2*)(a.alpha + n)), be = __ldg((const float2*)(a.beta + n));
        const float2 gn = __ldg((const float2*)(a.gnext + n));
        float2 bv = make_float2(__bfloat162float(__float2bfloat16_rn(acc[mt][4 * j + 2 * h])), __bfloat162float(__float2bfloat16_rn(acc[mt][4 * j + 2 * h + 1])));
        if (a.gb) { const float2 g = __ldg((const float2*)(a.gb + n)); bv.x *= g.x; bv.y *= g.y; }
        const uint32_t sa = stile + (nl >> 5) * SHALF + t * 128 + ((((nl & 31) >> 2) ^ (t & 7)) << 4) + ((nl & 3) << 2);
        float2 sv;
        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(sv.x), "=f"(sv.y) : "r"(sa));
        float2 o;
        o.x = al.x * sv.x + be.x * bv.x * rb; o.y = al.y * sv.y + be.y * bv.y * rb;
        *reinterpret_cast<float2*>(a.s_out + (size_t)t * 8192 + n) = o;
        *reinterpret_cast<__nv_bfloat162*>(a.h_out + (size_t)t * 8192 + n) = __floats2bfloat162_rn(o.x * rs * gn.x, o.y * rs * gn.y);
      }
    }
  }
  // the other moment half is clean for the next call; bnd5's extra zeroing (zb)
  if (blockIdx.x == 0) {
    float* M2 = a.mom + ((k + 1) & 1) * (T * 4);
    for (int i = ct; i < T * 4; i += 256) M2[i] = 0.f;
  }
  for (int i = blockIdx.x * 256 + ct; i < a.zn4; i += gridDim.x * 256) a.zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ct == 0) TR(6);
}

template <int T, int NW, int ST, int LB>
int64_t pgb_run(torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
                torch::Tensor gb, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, torch::Tensor bcnt, torch::Tensor zb,
                double eps_b, double eps_s, int64_t pdl) {
  const int K = (int)x.size(1), N = (int)w.size(0);
  if ((int)x.size(0) != T || N != 8192 || N % NW || K % 64 || s.size(0) != T || s.size(1) != 8192) return -1;
  if (mom.numel() < 2 * T * 4) return -3;
  const int nkb = K / 64, G = N / NW;
  CUtensorMap tw, tx, ts;
  make_map(&tw, w.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, N, K, 64, NW);
  make_map(&tx, x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, T, K, 64, T);
  make_map(&ts, s.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, T, 8192, 32, T);
  BndArgs a;
  a.s_out = s_out.data_ptr<float>(); a.h_out = reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr());
  a.alpha = alpha.data_ptr<float>(); a.beta = beta.data_ptr<float>(); a.gnext = gnext.data_ptr<float>();
  a.gb = gb.numel() ? gb.data_ptr<float>() : nullptr;
  a.mom = mom.data_ptr<float>(); a.bcnt = reinterpret_cast<unsigned*>(bcnt.data_ptr());
  a.zp = reinterpret_cast<float4*>(zb.data_ptr()); a.zn4 = (int)(zb.numel() / 4);
  a.eps_b = (float)eps_b; a.eps_s = (float)eps_s;
  constexpr int SB = (T + NW) * 128;
  const int smem = ST * SB + 2 * T * 128 + 2 * 8 * ST + 8 + 1024;
  auto kern = pgb_kernel<T, NW, ST, LB>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tw, tx, ts, a, nkb, (int)pdl);
  return e == cudaSuccess ? 0 : -10 - (int)e;
}
int64_t pgb_128_64_8_2(torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext, torch::Tensor gb, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, torch::Tensor bcnt, torch::Tensor zb, double eps_b, double eps_s, int64_t pdl) { return pgb_run<128, 64, 8, 2>(x, w, s, alpha, beta, gnext, gb, s_out, h_out, mom, bcnt, zb, eps_b, eps_s, pdl); }
int64_t pgb_256_64_4_1(torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext, torch::Tensor gb, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, torch::Tensor bcnt, torch::Tensor zb, double eps_b, double eps_s, int64_t pdl) { return pgb_run<256, 64, 4, 1>(x, w, s, alpha, beta, gnext, gb, s_out, h_out, mom, bcnt, zb, eps_b, eps_s, pdl); }
