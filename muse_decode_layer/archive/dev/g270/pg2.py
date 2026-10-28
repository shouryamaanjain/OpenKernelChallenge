"""pg2: pg (dev/g270/pg.py) with selectable K-split reductions and a TMA-store epilogue.
out[T, N] = x[T, K] @ W[N, K]^T, fp32 accumulate. CTA = 1 producer warpgroup (one TMA thread) + 2 consumer warpgroups;
consumer c owns tokens [64 MT c, 64 MT (c + 1)) (MT = T / 128) x the tile's NW weight rows (wgmma m64 n<NW> k16, both
operands K-major 128B-swizzled in shared memory: x tile = A, W tile = B).
RED 0: no K split (S = 1); MC = 2 clusters two adjacent tiles and multicasts the x tile (each CTA loads half).
RED 1: S K-splits through a global fp32 workspace (fragment-order partials, monotonic per-tile counter, every CTA of
       the tile reduces 1/S of it); MC = 2 as in RED 0 (the cluster = 2 tiles at the same split).
RED 2: S = 2 K-halves of one tile as a cluster pair: CTA r finalizes consumer r's tokens; the other consumer's
       accumulators go to the peer's shared memory (DSMEM float4 stores), one cluster barrier.
Epilogue (RED 0 / 2, NW a multiple of 128 B of output): accumulators -> 128B-swizzled shared tile -> TMA store.
PDL: the first stages' W loads are issued before griddepcontrol.wait.
LB 2: launch registers capped at 80 / thread (no setmaxnreg; NW <= 72 fits) and (with a smaller ST) shared memory left
for a co-resident dependent CTA;
the producer triggers griddepcontrol.launch_dependents once its last load is issued.
make_src(cfgs) -> (cuda_src, cpp_src, fn names); cfg = (T, NW, ST, MC, RED, LB, out 'bf16' | 'f32')."""
import pg

HEAD2 = r"""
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

static int g_pg_carve = -1;   // shared-memory carveout preference of pg2 / pgb launches (percent; -1: the driver's)
void pg_set_carve(int64_t c) { g_pg_carve = (int)c; }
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
  cudaLaunchAttribute at[3];
  int na = 0;
  if (g_pg_carve >= 0) {
    at[na].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[na].val.sharedMemCarveout = (unsigned)g_pg_carve; ++na;
  }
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
// into mom[parity][CTA % 16][t][4] (red.add), one grid barrier (all CTAs co-resident: grid <= SMs), then the CTA sums
// the 16 groups per token and writes its s_out / h tile. mom's two parity halves serve alternate calls (parity = calls
// so far, from the monotonic counter); each call zeroes the other half. b itself is never stored.
// ---------------------------------------------------------------------------------------------
struct BndArgs {
  float* s_out; __nv_bfloat16* h_out;
  const float* alpha; const float* beta; const float* gnext; const float* gb;
  float* mom; unsigned* bcnt; float4* zp; int zn4; float eps_b, eps_s;
};
template <int T, int NW, int ST, int LB>
__global__ void __launch_bounds__(384, LB) pgb_kernel(const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmX,
                                                      const __grid_constant__ CUtensorMap tmS, const __grid_constant__ CUtensorMap tmSO,
                                                      const __grid_constant__ CUtensorMap tmH, const BndArgs a, int nkb, int pdl) {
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
  __shared__ __align__(16) float pcol[4][NW];   // alpha, beta, gnext, gb (1 if none) of the CTA's columns
  {
    const int q = ct >> 6, n = n0 + (ct & 63);
    const float* src = q == 0 ? a.alpha : q == 1 ? a.beta : q == 2 ? a.gnext : a.gb;
    pcol[q][ct & 63] = (q == 3 && !a.gb) ? 1.f : __ldg(src + n);
  }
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
  // moments: [parity][16 groups][T][4]; CTA b adds into group b % 16 (16x fewer atomics per address)
  float* Mp = a.mom + (k & 1) * (16 * T * 4);
  float* M = Mp + (blockIdx.x & 15) * (T * 4);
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
        const int nl = 8 * j + 2 * (l & 3);
        const float2 al = *(const float2*)&pcol[0][nl], be = *(const float2*)&pcol[1][nl], g = *(const float2*)&pcol[3][nl];
        float2 bv = make_float2(__bfloat162float(__float2bfloat16_rn(acc[mt][4 * j + 2 * h])) * g.x,
                                __bfloat162float(__float2bfloat16_rn(acc[mt][4 * j + 2 * h + 1])) * g.y);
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
  // the 16 group sums of every token, once per CTA, into shared memory (the stage buffers are free now)
  float4* msum = reinterpret_cast<float4*>(smem);
  const uint32_t htile = sbase + 8192;   // h tile [T][64] bf16, 128B-swizzled rows (stage memory, free now)
  for (int t = ct; t < T; t += 256) {
    float4 v[16];
    #pragma unroll
    for (int g2 = 0; g2 < 16; ++g2) v[g2] = __ldcg((const float4*)(Mp + (g2 * T + t) * 4));
    float4 sm = v[0];
    #pragma unroll
    for (int g2 = 1; g2 < 16; ++g2) { sm.x += v[g2].x; sm.y += v[g2].y; sm.z += v[g2].z; sm.w += v[g2].w; }
    msum[t] = sm;
  }
  bar_named(1, 256);
  if (ct == 0) TR(7);
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int t = c * 64 * MT + mt * 64 + 16 * w + (l >> 2) + 8 * h;
      const float4 mm = msum[t];
      const float rb = rsqrtf(mm.x * (1.f / 8192.f) + a.eps_b);
      const float rs = rsqrtf((mm.y + 2.f * rb * mm.z + rb * rb * mm.w) * (1.f / 8192.f) + a.eps_s);
      #pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int nl = 8 * j + 2 * (l & 3);
        const float2 al = *(const float2*)&pcol[0][nl], be = *(const float2*)&pcol[1][nl];
        const float2 gn = *(const float2*)&pcol[2][nl], g = *(const float2*)&pcol[3][nl];
        float2 bv = make_float2(__bfloat162float(__float2bfloat16_rn(acc[mt][4 * j + 2 * h])) * g.x,
                                __bfloat162float(__float2bfloat16_rn(acc[mt][4 * j + 2 * h + 1])) * g.y);
        const uint32_t sa = stile + (nl >> 5) * SHALF + t * 128 + ((((nl & 31) >> 2) ^ (t & 7)) << 4) + ((nl & 3) << 2);
        float2 sv;
        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(sv.x), "=f"(sv.y) : "r"(sa));
        float2 o;
        o.x = al.x * sv.x + be.x * bv.x * rb; o.y = al.y * sv.y + be.y * bv.y * rb;
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(sa), "f"(o.x), "f"(o.y) : "memory");   // s_out in place
        __nv_bfloat162 hv = __floats2bfloat162_rn(o.x * rs * gn.x, o.y * rs * gn.y);
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(htile + t * 128 + ((j ^ (t & 7)) << 4) + ((l & 3) << 2)),
                     "r"(*reinterpret_cast<uint32_t*>(&hv)) : "memory");
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_named(1, 256);
  if (ct == 0) {
    tma_store_2d(&tmSO, stile, n0, 0);
    tma_store_2d(&tmSO, stile + SHALF, n0 + 32, 0);
    tma_store_2d(&tmH, htile, n0, 0);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  }
  // the other moment half is clean for the next call; bnd5's extra zeroing (zb)
  {
    float* M2 = a.mom + ((k + 1) & 1) * (16 * T * 4);
    for (int i = blockIdx.x * 256 + ct; i < 16 * T * 4; i += gridDim.x * 256) M2[i] = 0.f;
  }
  for (int i = blockIdx.x * 256 + ct; i < a.zn4; i += gridDim.x * 256) a.zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ct == 0) { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); TR(6); }
}

template <int T, int NW, int ST, int LB>
int64_t pgb_run(torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
                torch::Tensor gb, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, torch::Tensor bcnt, torch::Tensor zb,
                double eps_b, double eps_s, int64_t pdl) {
  const int K = (int)x.size(1), N = (int)w.size(0);
  if ((int)x.size(0) != T || N != 8192 || N % NW || K % 64 || s.size(0) != T || s.size(1) != 8192) return -1;
  if (mom.numel() < 2 * 16 * T * 4) return -3;
  const int nkb = K / 64, G = N / NW;
  CUtensorMap tw, tx, ts;
  make_map(&tw, w.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, N, K, 64, NW);
  make_map(&tx, x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, T, K, 64, T);
  make_map(&ts, s.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, T, 8192, 32, T);
  CUtensorMap tso, th;
  make_map(&tso, s_out.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, T, 8192, 32, T);
  make_map(&th, h_out.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, T, 8192, 64, T);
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
  cudaLaunchAttribute at[2];
  int na = 0;
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[na].val.programmaticStreamSerializationAllowed = 1; ++na;
  }
  if (g_pg_carve >= 0) {
    at[na].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[na].val.sharedMemCarveout = (unsigned)g_pg_carve; ++na;
  }
  cfg.attrs = at; cfg.numAttrs = na;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tw, tx, ts, tso, th, a, nkb, (int)pdl);
  return e == cudaSuccess ? 0 : -10 - (int)e;
}
"""


def stages(T, NW, RED, budget=232448):
    """deepest pipeline within the dynamic shared memory budget (bytes; default: the whole 227 KB)"""
    sb = (T + NW) * 128
    xch = (T // 128) * 64 * NW * 4 if RED == 2 else 0
    st = 1
    while (st + 1) * sb + xch + 16 * (st + 1) + 1024 <= budget:
        st += 1
    return st


def stages_bnd(T, NW, budget=232448):
    sb = (T + NW) * 128
    st = 1
    while (st + 1) * sb + 2 * T * 128 + 16 * (st + 1) + 8 + 1024 <= budget:
        st += 1
    return st


def cfg_name(c):
    if c[0] == "bnd":
        _, T, NW, ST, LB = c
        return f"pgb_{T}_{NW}_{ST}_{LB}"
    T, NW, ST, MC, RED, LB, out = c
    return f"pg2_{T}_{NW}_{ST}_{MC}_{RED}_{LB}_{out}"


def make_src(cfgs):
    """cfg = (T, NW, ST, MC, RED, LB, out) for pg2, or ("bnd", T, NW, ST, LB) for the fused GEMM + boundary (pgb)"""
    ns = sorted({c[2] if c[0] == "bnd" else c[1] for c in cfgs} | {64})
    body = [pg.HEAD] + [pg.mma_wrapper(n) for n in ns] + [HEAD2]
    cpp, fns = ["void pg_set_carve(int64_t c);"], ["pg_set_carve"]
    for c in cfgs:
        if c[0] == "bnd":
            _, T, NW, ST, LB = c
            nm = cfg_name(c)
            sig = (f"int64_t {nm}(torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext, "
                   f"torch::Tensor gb, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, torch::Tensor bcnt, torch::Tensor zb, "
                   f"double eps_b, double eps_s, int64_t pdl)")
            body.append(f"{sig} {{ return pgb_run<{T}, {NW}, {ST}, {LB}>(x, w, s, alpha, beta, gnext, gb, s_out, h_out, mom, bcnt, zb, eps_b, eps_s, pdl); }}\n")
            cpp.append(sig + ";")
            fns.append(nm)
            continue
        T, NW, ST, MC, RED, LB, out = c
        nm = cfg_name(c)
        ot = "__nv_bfloat16" if out == "bf16" else "float"
        sig = f"int64_t {nm}(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t S, int64_t pdl)"
        body.append(f"{sig} {{ return pg2_run<{T}, {NW}, {ST}, {MC}, {RED}, {LB}, {ot}>(x, w, out, ws, cnt, S, pdl); }}\n")
        cpp.append(sig + ";")
        fns.append(nm)
    return "".join(body), "\n".join(cpp), fns
