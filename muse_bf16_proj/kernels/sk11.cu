// Skinny kernel for 9 <= m <= 32 (MT = 2 or 4 token tiles of 8) on 12-bit compressed BF16 weights.
//
// CTA c belongs to cluster c / KP (KP CTAs, one per K part) and owns strip group c / KP: NSG = NS * SUB
// consecutive 16-row strips. Warps form SUB sub-groups; sub-group j handles strips [j * NS, j * NS + NS)
// of the group and its warps take the CTA's k-blocks round robin. For each k-block a warp loads the NS
// weight units and the x fragments once, so x is reused across NS strips from registers. Partial sums
// stay in registers until the end: per strip, the sub-group's warps reduce through shared memory, the
// escape corrections are added, and the KP CTAs of the cluster reduce over distributed shared memory.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace s11 {

constexpr int UNIT = 1536;

struct Params {
  const uint8_t* w;
  const __nv_bfloat16* x;
  __nv_bfloat16* out;
  const uint2* esc;   // [G][emax] {row | strip_in_group << 8 | col << 16, wbits | vbits << 16}
  int emax;
  int m, N, K, KB, kbs;
  uint32_t base4;
  int S;              // strips in the matrix (rows / 16)
};

__device__ __forceinline__ uint4 ldg_w(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_x(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float bf16bits(uint32_t b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void dsmem_st(float* local_addr, uint32_t rank, float v) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(local_addr), ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(rank));
  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(ra), "f"(v) : "memory");
}

// decode one 16x64 unit into A fragments and multiply with MT token tiles
template <int MT>
__device__ __forceinline__ void unit_mma(float (&acc)[MT][4], const uint4 (&wv)[3], const uint4 (&xv)[MT][2], uint32_t base4) {
  const uint32_t lg[4] = {wv[0].x, wv[0].y, wv[0].z, wv[0].w};
  const uint32_t lg8[4] = {wv[1].x, wv[1].y, wv[1].z, wv[1].w};
  const uint32_t cw[4] = {wv[2].x, wv[2].y, wv[2].z, wv[2].w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint32_t hg = (cw[s] & 0x07070707u) + base4 + ((cw[s] & 0x08080808u) << 4);
    const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + base4 + (cw[s] & 0x80808080u);
    uint32_t a[4];
    a[0] = prmt(lg[s], hg, 0x5140);
    a[1] = prmt(lg8[s], hg8, 0x5140);
    a[2] = prmt(lg[s], hg, 0x7362);
    a[3] = prmt(lg8[s], hg8, 0x7362);
#pragma unroll
    for (int t = 0; t < MT; t++) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[t][s >> 1]);
      mma16816(acc[t], a, xw[(s & 1) * 2], xw[(s & 1) * 2 + 1]);
    }
  }
}

template <int MT, int NS, int SUB, int KP, int U, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, 1) skinny11(const __grid_constant__ Params p) {
  constexpr int NT = NWARPS * 32;
  constexpr int MTOK = MT * 8;
  constexpr int NSG = NS * SUB;
  constexpr int WPS = NWARPS / SUB;      // warps per sub-group
  constexpr int RED = 16 * MTOK;         // floats per strip partial ([tok][row])
  constexpr int RECV = NSG * RED / KP + 1;
  extern __shared__ __align__(16) float smem[];
  float* red = smem;                                  // [NWARPS][NS][RED]
  float* corr = smem + NWARPS * NS * RED;             // [NSG][RED] escape corrections
  float* recv = corr + NSG * RED;                     // [KP][RECV]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x;
  const int grp = c / KP, kp = c - grp * KP;
  const int sub = warp / WPS, wsub = warp - sub * WPS;
  const int strip0 = grp * NSG + sub * NS;
  const int kb0 = (kp * p.KB) / KP, kb1 = ((kp + 1) * p.KB) / KP;
  const int g = lane >> 2, cc = lane & 3;
  const __nv_bfloat16* xr[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    int tok = t * 8 + g;
    tok = tok < p.m ? tok : p.m - 1;
    xr[t] = p.x + (size_t)tok * p.K + cc * 16;
  }
  float acc[NS][MT][4];
#pragma unroll
  for (int s = 0; s < NS; s++)
#pragma unroll
    for (int t = 0; t < MT; t++) acc[s][t][0] = acc[s][t][1] = acc[s][t][2] = acc[s][t][3] = 0.f;
  bool sval[NS];
#pragma unroll
  for (int s = 0; s < NS; s++) sval[s] = strip0 + s < p.S;
  // escape record of this lane (warp w owns records [w * rpw, (w + 1) * rpw))
  uint2 erec = make_uint2(0xffffffffu, 0u);
  {
    const int rpw = (p.emax + NWARPS - 1) / NWARPS;
    const int e = warp * rpw + lane;
    if (lane < rpw && e < p.emax) erec = p.esc[(size_t)c * p.emax + e];
  }
  for (int i = tid; i < NSG * RED; i += NT) corr[i] = 0.f;
  __syncthreads();

  bool first = true;
  for (int kbb = kb0 + wsub; kbb < kb1; kbb += WPS * U) {
    uint4 wb[U][NS][3], xb[U][MT][2];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int kb = kbb + u * WPS;
      if (kb < kb1) {
#pragma unroll
        for (int s = 0; s < NS; s++) {
          if (sval[s]) {
            const uint8_t* wp = p.w + ((size_t)((strip0 + s) << p.kbs) + kb) * UNIT + lane * 16;
            wb[u][s][0] = ldg_w(wp); wb[u][s][1] = ldg_w(wp + 512); wb[u][s][2] = ldg_w(wp + 1024);
          }
        }
#pragma unroll
        for (int t = 0; t < MT; t++) {
          xb[u][t][0] = ldg_x(xr[t] + kb * 64);
          xb[u][t][1] = ldg_x(xr[t] + kb * 64 + 8);
        }
      }
    }
    float exv[MTOK];
    if (first) {
      // escape x values: loaded with the first batch, applied after it
      const int col = int(erec.x >> 16);
#pragma unroll
      for (int t = 0; t < MTOK; t++)
        exv[t] = (erec.x != 0xffffffffu && t < p.m) ? __bfloat162float(p.x[(size_t)t * p.K + col]) : 0.f;
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int kb = kbb + u * WPS;
      if (kb < kb1) {
#pragma unroll
        for (int s = 0; s < NS; s++)
          if (sval[s]) unit_mma<MT>(acc[s], wb[u][s], xb[u], p.base4);
      }
    }
    if (first) {
      if (erec.x != 0xffffffffu) {
        const int row = int(erec.x & 0xFF), sg = int((erec.x >> 8) & 0xFF);
        const float wv = bf16bits(erec.y & 0xFFFF), vv = bf16bits(erec.y >> 16);
#pragma unroll
        for (int t = 0; t < MTOK; t++)
          if (t < p.m) atomicAdd(&corr[sg * RED + t * 16 + row], exv[t] * wv - exv[t] * vv);
      }
      first = false;
    }
  }
  if (first && erec.x != 0xffffffffu) {  // warp had no k-blocks: still apply its escapes
    const int row = int(erec.x & 0xFF), sg = int((erec.x >> 8) & 0xFF), col = int(erec.x >> 16);
    const float wv = bf16bits(erec.y & 0xFFFF), vv = bf16bits(erec.y >> 16);
    for (int t = 0; t < p.m; t++) {
      const float xv = __bfloat162float(p.x[(size_t)t * p.K + col]);
      atomicAdd(&corr[sg * RED + t * 16 + row], xv * wv - xv * vv);
    }
  }

  // one-round cross-warp reduction
  const int o0 = (2 * cc) * 16 + g, o1 = (2 * cc + 1) * 16 + g;
#pragma unroll
  for (int s = 0; s < NS; s++) {
#pragma unroll
    for (int t = 0; t < MT; t++) {
      float* r = red + (warp * NS + s) * RED + t * 8 * 16;
      r[o0] = acc[s][t][0]; r[o1] = acc[s][t][1]; r[o0 + 8] = acc[s][t][2]; r[o1 + 8] = acc[s][t][3];
    }
  }
  __syncthreads();
  const int per = 16 * p.m;
  const int ntot = NSG * per;
  const uint32_t rank = KP > 1 ? cluster_rank() : 0;
  float keep[(NSG * RED + NT - 1) / NT];
  int ki = 0;
  for (int e = tid; e < ntot; e += NT, ki++) {
    const int sg = e / per, rem = e - sg * per;   // rem = t * 16 + row
    const int j = sg / NS, s = sg - j * NS;
    float v = corr[sg * RED + rem];
#pragma unroll
    for (int ww = 0; ww < WPS; ww++) v += red[((j * WPS + ww) * NS + s) * RED + rem];
    if (KP == 1) {
      const int strip = grp * NSG + sg;
      if (strip < p.S) p.out[(size_t)(rem >> 4) * p.N + strip * 16 + (rem & 15)] = __float2bfloat16(v);
    } else {
      const uint32_t owner = (uint32_t)(e % KP);
      if (owner != rank) dsmem_st(&recv[rank * RECV + e / KP], owner, v);
      keep[ki] = v;
    }
  }
  if (KP == 1) return;
  cluster_sync();
  ki = 0;
  for (int e = tid; e < ntot; e += NT, ki++) {
    if ((uint32_t)(e % KP) != rank) continue;
    float v = keep[ki];
#pragma unroll
    for (int r = 0; r < KP; r++)
      if ((uint32_t)r != rank) v += recv[r * RECV + e / KP];
    const int sg = e / per, rem = e - sg * per;
    const int strip = grp * NSG + sg;
    if (strip < p.S) p.out[(size_t)(rem >> 4) * p.N + strip * 16 + (rem & 15)] = __float2bfloat16(v);
  }
}

template <int MT, int NS, int SUB, int KP, int U, int NWARPS>
void launch11(const Params& p, int G, cudaStream_t st) {
  constexpr int RED = 16 * MT * 8, NSG = NS * SUB;
  const int smem = (NWARPS * NS * RED + NSG * RED + KP * (NSG * RED / KP + 1)) * 4;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(skinny11<MT, NS, SUB, KP, U, NWARPS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  if (KP > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(G, 1, 1);
    cfg.blockDim = dim3(NWARPS * 32, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = KP; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, skinny11<MT, NS, SUB, KP, U, NWARPS>, p);
  } else {
    skinny11<MT, NS, SUB, KP, U, NWARPS><<<G, NWARPS * 32, smem, st>>>(p);
  }
}

}  // namespace s11

// cfg = MT * 100000 + NS * 10000 + SUB * 1000 + KP * 100 + U * 10 + (NWARPS / 4)
void skinny11(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t emax, int64_t N,
              int64_t base, int64_t S, int64_t G, int64_t cfg) {
  s11::Params p;
  p.w = w.data_ptr<uint8_t>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.esc = reinterpret_cast<const uint2*>(esc.data_ptr<int>());
  p.emax = emax;
  p.m = x.size(0);
  p.K = x.size(1);
  p.N = N;
  p.KB = p.K / 64;
  p.kbs = 31 - __builtin_clz(p.KB);
  p.base4 = uint32_t(base) * 0x01010101u;
  p.S = S;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
#define S11(mt, ns, sub, kp, u, nw) \
  if (cfg == mt * 100000 + ns * 10000 + sub * 1000 + kp * 100 + u * 10 + nw / 4) { s11::launch11<mt, ns, sub, kp, u, nw>(p, G, st); return; }
  S11_CONFIGS
  TORCH_CHECK(false, "skinny11: unsupported cfg ", cfg);
}
