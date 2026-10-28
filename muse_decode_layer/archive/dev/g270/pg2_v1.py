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
make_src(cfgs) -> (cuda_src, cpp_src, fn names); cfg = (T, NW, ST, MC, RED, out 'bf16' | 'f32')."""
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

template <int T, int NW, int ST, int MC, int RED, typename OutT>
__global__ void __launch_bounds__(384, 1) pg2_kernel(const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmX,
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
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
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
      }
    } else if constexpr (MC > 1) {
      cluster_wait();
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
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
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
      for (;;) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt + tile) : "memory");
        if ((int)(v - target) >= 0) break;
      }
      TR(5);
    }
    bar_named(1, 256);
    const float4* wt = reinterpret_cast<const float4*>(ws) + (size_t)tile * S * Q;
    const int q0 = (split * Q) / S, q1 = ((split + 1) * Q) / S;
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

template <int T, int NW, int ST, int MC, int RED, typename OutT>
int64_t pg2_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t S, int64_t pdl) {
  const int K = (int)x.size(1), N = (int)w.size(0);
  if ((int)x.size(0) != T || N % NW || K % 64) return -1;
  const int nkb = K / 64;
  if (S < 1 || S > nkb) return -2;
  if (RED == 0 && S != 1) return -2;
  if (RED == 2 && (S != 2 || MC != 1)) return -2;
  if (RED == 1 && S < 2) return -2;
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
  auto kern = pg2_kernel<T, NW, ST, MC, RED, OutT>;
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
"""


def stages(T, NW, RED):
    sb = (T + NW) * 128
    xch = (T // 128) * 64 * NW * 4 if RED == 2 else 0
    st = 1
    while (st + 1) * sb + xch + 16 * (st + 1) + 1024 <= 232448:
        st += 1
    return st


def cfg_name(c):
    T, NW, ST, MC, RED, out = c
    return f"pg2_{T}_{NW}_{ST}_{MC}_{RED}_{out}"


def make_src(cfgs):
    ns = sorted({c[1] for c in cfgs})
    body = [pg.HEAD] + [pg.mma_wrapper(n) for n in ns] + [HEAD2]
    cpp, fns = [], []
    for c in cfgs:
        T, NW, ST, MC, RED, out = c
        nm = cfg_name(c)
        ot = "__nv_bfloat16" if out == "bf16" else "float"
        sig = f"int64_t {nm}(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t S, int64_t pdl)"
        body.append(f"{sig} {{ return pg2_run<{T}, {NW}, {ST}, {MC}, {RED}, {ot}>(x, w, out, ws, cnt, S, pdl); }}\n")
        cpp.append(sig + ";")
        fns.append(nm)
    return "".join(body), "\n".join(cpp), fns
