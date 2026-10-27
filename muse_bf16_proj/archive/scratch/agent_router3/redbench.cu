// agent_router3: microbenchmark of cross-CTA K-split reductions for the router (fp32 partial tiles E experts x T tokens,
// S CTAs per output tile, 1 CTA per SM). Each CTA holds its partial in registers in a wgmma accumulator layout and
// adds it into out [m, 256] (fp32) by one of:
//   0 red.global.add.f32 (W-as-A layout: rows = experts)     1 red.global.add.v2.f32 (x-as-A layout: rows = tokens)
//   2 red.global.add.v4.f32 (x-as-A + one shuffle)            3 smem stage + cp.reduce.async.bulk (1D, one per token row)
//   4 smem stage + cp.reduce.async.bulk.tensor.2d (one op)    5 smem stage + plain TMA store to a private workspace
//   6 cluster DSMEM st.async reduce-scatter + red.v4 of the owned part
//   7 cluster DSMEM bulk copies (cp.async.bulk shared::cluster) + local sum + bulk tensor reduce of the owned rows
// partial value of (ks, token t, expert e) = ((ks * 7 + t * 3 + e) % 17) * 0.125 (exact sums).
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace rb {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV float pv(int ks, int t, int e) { return (float)((ks * 7 + t * 3 + e) % 17) * 0.125f; }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {   // bounded: traps instead of hanging the GPU
  uint32_t ok = 0;
  for (int i = 0; i < (1 << 22) && !ok; i++)
    asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(ok) : "r"(bar), "r"(phase) : "memory");
  if (!ok) __trap();
}

template <int MODE, int E, int T, int CL>
__global__ void __launch_bounds__(128, 1)
kern(float* __restrict__ out, const __grid_constant__ CUtensorMap omap, int S, float* __restrict__ ws, int reps) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  float* st = (float*)smem;                       // staged partial [T][E]
  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  const int ks = blockIdx.x % S, tile = blockIdx.x / S;
  constexpr int ET = 256 / E;
  const int et = tile % ET, t0 = (tile / ET) * T, e0 = et * E;
  constexpr int NR = E * T / 128;                 // registers per thread
  float acc[NR];
  if (MODE == 0) {   // W-as-A: D[64 experts][T tokens] per 64-expert block; E must be 64
#pragma unroll
    for (int j = 0; j < T / 8; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int e = 16 * w + (l >> 2) + 8 * (r >> 1), t = 8 * j + 2 * (l & 3) + (r & 1);
        acc[4 * j + r] = pv(ks, t0 + t, e0 + e);
      }
  } else {           // x-as-A: D[64 tokens][E experts] per 64-token chunk c
#pragma unroll
    for (int c = 0; c < T / 64; c++)
#pragma unroll
      for (int j = 0; j < E / 8; j++)
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int t = 64 * c + 16 * w + (l >> 2) + 8 * (r >> 1), e = 8 * j + 2 * (l & 3) + (r & 1);
          acc[c * (E / 2) + 4 * j + r] = pv(ks, t0 + t, e0 + e);
        }
  }
  for (int rep = 0; rep < reps; rep++) {
#pragma unroll
    for (int i = 0; i < NR; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
    if (MODE == 0) {
#pragma unroll
      for (int j = 0; j < T / 8; j++)
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int e = 16 * w + (l >> 2) + 8 * (r >> 1), t = 8 * j + 2 * (l & 3) + (r & 1);
          asm volatile("red.global.add.f32 [%0], %1;" :: "l"(out + (size_t)(t0 + t) * 256 + e0 + e), "f"(acc[4 * j + r]) : "memory");
        }
    } else if (MODE == 1) {
#pragma unroll
      for (int c = 0; c < T / 64; c++)
#pragma unroll
        for (int j = 0; j < E / 8; j++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int t = 64 * c + 16 * w + (l >> 2) + 8 * h, e = 8 * j + 2 * (l & 3);
            asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(out + (size_t)(t0 + t) * 256 + e0 + e),
                         "f"(acc[c * (E / 2) + 4 * j + 2 * h]), "f"(acc[c * (E / 2) + 4 * j + 2 * h + 1]) : "memory");
          }
    } else if (MODE == 2) {
      // lanes l, l ^ 1 hold experts (e, e+1) / (e+2, e+3) of tokens tk and tk + 8: even lane takes row tk, odd row tk + 8
      const bool odd = l & 1;
#pragma unroll
      for (int c = 0; c < T / 64; c++)
#pragma unroll
        for (int j = 0; j < E / 8; j++) {
          float* a = acc + c * (E / 2) + 4 * j;
          const float s0 = odd ? a[0] : a[2], s1 = odd ? a[1] : a[3];
          const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
          const int t = 64 * c + 16 * w + (l >> 2) + (odd ? 8 : 0), e = 8 * j + 2 * (l & 3) - (odd ? 2 : 0);
          const float v0 = odd ? r0 : a[0], v1 = odd ? r1 : a[1], v2 = odd ? a[2] : r0, v3 = odd ? a[3] : r1;
          asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)(t0 + t) * 256 + e0 + e),
                       "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
        }
    } else if (MODE == 8) {
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < NR; i++) a += acc[i];
      if (a == -1.2345f) out[tid] = a;     // never true: keeps acc alive
    } else if (MODE == 9) {
#pragma unroll
      for (int c = 0; c < T / 64; c++)
#pragma unroll
        for (int j = 0; j < E / 8; j++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int t = 64 * c + 16 * w + (l >> 2) + 8 * h, e = 8 * j + 2 * (l & 3);
            *(float2*)(st + t * E + e) = make_float2(acc[c * (E / 2) + 4 * j + 2 * h], acc[c * (E / 2) + 4 * j + 2 * h + 1]);
          }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
      if (st[tid] == -1.2345f) out[tid] = 1.f;
    } else if (MODE == 3 || MODE == 4 || MODE == 5) {
#pragma unroll
      for (int c = 0; c < T / 64; c++)
#pragma unroll
        for (int j = 0; j < E / 8; j++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int t = 64 * c + 16 * w + (l >> 2) + 8 * h, e = 8 * j + 2 * (l & 3);
            *(float2*)(st + t * E + e) = make_float2(acc[c * (E / 2) + 4 * j + 2 * h], acc[c * (E / 2) + 4 * j + 2 * h + 1]);
          }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
      if (MODE == 3) {
        for (int t = tid; t < T; t += 128)
          asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                       :: "l"(out + (size_t)(t0 + t) * 256 + e0), "r"(s2u(st + t * E)), "n"(E * 4) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      } else if (MODE == 4) {
        if (tid == 0) {
          asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                       :: "l"((uint64_t)&omap), "r"(e0), "r"(t0), "r"(s2u(st)) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        }
      } else {
        if (tid == 0) {
          asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                       :: "l"(ws + (size_t)blockIdx.x * E * T), "r"(s2u(st)), "n"(E * T * 4) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        }
      }
      __syncthreads();
    }
  }
  if (MODE == 11 || MODE == 12 || MODE == 13 || MODE == 14) {
    // swizzled stage: element (t, e) of half hf = e / 32 at float offset hf * T * 32 + t * 32 + ((chunk ^ (t & 7)) * 4 + e % 4),
    // chunk = (e % 32) / 4 (the 128B swizzle the tensor map applies)
#pragma unroll
    for (int c = 0; c < T / 64; c++)
#pragma unroll
      for (int j = 0; j < E / 8; j++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int t = 64 * c + 16 * w + (l >> 2) + 8 * h, e = 8 * j + 2 * (l & 3);
          const int hf = e >> 5, ch = (e & 31) >> 2;
          *(float2*)(st + hf * T * 32 + t * 32 + ((ch ^ (t & 7)) << 2) + (e & 3)) =
              make_float2(acc[c * (E / 2) + 4 * j + 2 * h], acc[c * (E / 2) + 4 * j + 2 * h + 1]);
        }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (MODE == 13) {
      if (st[tid] == -1.2345f) out[tid] = 1.f;
    } else if (tid == 0) {
      constexpr int R = 16, NCH = (E / 32) * (T / R);
      for (int i = 0; i < NCH; i++) {
        const int q = MODE == 14 ? i : (i + ks * (NCH / S > 0 ? NCH / S : 1) + ks) % NCH;
        const int hf = q / (T / R), rb = q % (T / R);
        const uint32_t src = s2u(st + hf * T * 32 + rb * R * 32);
        if (MODE == 12) {
          asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                       :: "l"(ws + (size_t)blockIdx.x * E * T + q * R * 32), "r"(src), "n"(R * 128) : "memory");
        } else {
          asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                       :: "l"((uint64_t)&omap), "r"(e0 + 32 * hf), "r"(t0 + rb * R), "r"(src) : "memory");
        }
      }
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  }
  if (MODE == 10) {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < NR; i++) a += acc[i];
    if (a == -1.2345f) out[tid] = a;
  }
  if (MODE == 6 || MODE == 7) {
    // cluster of CL consecutive CTAs (same tile, consecutive ks); rank = ks % CL
    const int rank = ks % CL;
    float* recv = st + E * T;                      // [CL][E T / CL] receive slots (own slot included)
    uint64_t* rbar = (uint64_t*)(smem + 2 * E * T * 4 + 64 * 1024);
    constexpr int OWNB = E * T * 4 / CL;           // bytes each rank owns
    if (tid == 0) {
      mbar_init(s2u(rbar), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect_tx(s2u(rbar), (CL - 1) * OWNB);
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (MODE == 6) {
      // float4 slot v = j * 128 + tid holds acc[4 j .. 4 j + 3]; owner v / OWN (OWN = NR / 4 * 128 / CL slots)
      constexpr int NV = NR / 4 * 128, OWN = NV / CL;
#pragma unroll
      for (int j = 0; j < NR / 4; j++) {
        const int v = j * 128 + tid, o = v / OWN;
        const uint32_t loc = s2u(recv) + (uint32_t)((rank * OWN + v % OWN) * 16);
        if (o == rank) {
          asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(loc), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
        } else {
          uint32_t dst, bar;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(o));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]), "r"(bar) : "memory");
        }
      }
      __syncthreads();
      mbar_wait_cl(s2u(rbar), 0);
      const float4* rv = (const float4*)recv;
      for (int q = tid; q < OWN; q += 128) {
        float4 a = rv[q];
#pragma unroll
        for (int r = 1; r < CL; r++) { const float4 b = rv[r * OWN + q]; a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
        // slot v = rank * OWN + q -> thread src = v % 128, j = v / 128: acc[4j..] of thread src (x-as-A layout)
        const int v = rank * OWN + q, j_ = v / 128, src = v % 128, sw = src >> 5, sl = src & 31;
        const int c = j_ / (E / 8), jj = j_ % (E / 8);
        const int t = 64 * c + 16 * sw + (sl >> 2), e = 8 * jj + 2 * (sl & 3);
        asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(out + (size_t)(t0 + t) * 256 + e0 + e), "f"(a.x), "f"(a.y) : "memory");
        asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(out + (size_t)(t0 + t + 8) * 256 + e0 + e), "f"(a.z), "f"(a.w) : "memory");
      }
    } else {
      // stage [T][E] rows; rank r owns rows [r T / CL, (r + 1) T / CL): bulk-copy every other rank's rows to it
#pragma unroll
      for (int c = 0; c < T / 64; c++)
#pragma unroll
        for (int j = 0; j < E / 8; j++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int t = 64 * c + 16 * w + (l >> 2) + 8 * h, e = 8 * j + 2 * (l & 3);
            *(float2*)(st + t * E + e) = make_float2(acc[c * (E / 2) + 4 * j + 2 * h], acc[c * (E / 2) + 4 * j + 2 * h + 1]);
          }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
      if (tid < CL && tid != rank) {
        const int o = tid;
        uint32_t dst, bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(s2u(recv) + (uint32_t)(rank * OWNB)), "r"(o));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(o));
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(dst), "r"(s2u(st) + (uint32_t)(o * OWNB)), "n"(OWNB), "r"(bar) : "memory");
      }
      mbar_wait_cl(s2u(rbar), 0);
      // own rows: st (own copy) + the CL - 1 received copies -> back into st's own rows, then one tensor reduce
      float4* mine = (float4*)(st + rank * (OWNB / 4));
      const float4* rv = (const float4*)recv;
      for (int q = tid; q < OWNB / 16; q += 128) {
        float4 a = mine[q];
#pragma unroll
        for (int r = 0; r < CL; r++) {
          if (r == rank) continue;
          const float4 b = rv[r * (OWNB / 16) + q]; a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        }
        mine[q] = a;
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
      if (tid == 0) {
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(e0), "r"(t0 + rank * (T / CL)), "r"(s2u(mine)) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      }
    }
    // keep every rank's smem alive until all pushes into it are consumed (st.async / bulk complete_tx already waited)
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
}
}  // namespace rb

static PFN_cuTensorMapEncodeTiled_v12000 rb_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
  }
  return fn;
}

void rb_run(torch::Tensor out, torch::Tensor ws, int64_t MODE, int64_t E, int64_t T, int64_t CL, int64_t S, int64_t reps) {
  const int m = out.size(0);
  CUtensorMap omap;
  const int boxt = (MODE == 7) ? (int)(T / CL) : (MODE >= 11) ? 16 : (int)T;
  const bool swz = MODE >= 11;
  cuuint64_t dims[2] = {256, (cuuint64_t)m};
  cuuint64_t strides[1] = {256 * 4};
  cuuint32_t box[2] = {(cuuint32_t)(swz ? 32 : E), (cuuint32_t)boxt};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = rb_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, out.data_ptr(), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, swz ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "encode failed ", (int)r);
  const int tiles = (256 / (int)E) * (m / (int)T), G = tiles * (int)S;
  auto stream = at::cuda::getCurrentCUDAStream();
  const int SMEM = 200 * 1024;
#define RBL(mode, e, t, cl)                                                                                        \
  if (MODE == mode && E == e && T == t && CL == cl) {                                                               \
    auto kf = rb::kern<mode, e, t, cl>;                                                                             \
    static bool init = false;                                                                                       \
    if (!init) {                                                                                                    \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);                                  \
      cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                                  \
      init = true;                                                                                                  \
    }                                                                                                               \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(128); lc.dynamicSmemBytes = SMEM; lc.stream = stream;       \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t err = cudaLaunchKernelEx(&lc, kf, out.data_ptr<float>(), omap, (int)S, ws.data_ptr<float>(), (int)reps); \
    TORCH_CHECK(err == cudaSuccess, "rb launch: ", cudaGetErrorString(err));                                        \
    return;                                                                                                         \
  }
  RBL(0, 64, 128, 1) RBL(1, 64, 128, 1) RBL(2, 64, 128, 1) RBL(3, 64, 128, 1) RBL(4, 64, 128, 1) RBL(5, 64, 128, 1)
  RBL(1, 32, 128, 1) RBL(2, 32, 128, 1) RBL(4, 32, 128, 1)
  RBL(1, 64, 256, 1) RBL(2, 64, 256, 1) RBL(4, 64, 256, 1) RBL(5, 64, 256, 1)
  RBL(6, 64, 128, 2) RBL(7, 64, 128, 2)
  RBL(6, 64, 256, 2) RBL(7, 64, 256, 2) RBL(7, 64, 256, 4)
  RBL(1, 64, 64, 1) RBL(2, 64, 64, 1) RBL(4, 64, 64, 1)
  RBL(8, 64, 128, 1) RBL(9, 64, 128, 1) RBL(10, 64, 128, 2) RBL(10, 64, 128, 4) RBL(8, 64, 256, 1) RBL(9, 64, 256, 1)
  RBL(6, 64, 128, 4) RBL(7, 64, 128, 4)
  RBL(11, 64, 128, 1) RBL(12, 64, 128, 1) RBL(13, 64, 128, 1) RBL(14, 64, 128, 1) RBL(11, 32, 128, 1) RBL(11, 64, 64, 1)
  RBL(11, 64, 256, 1) RBL(12, 64, 256, 1) RBL(13, 64, 256, 1) RBL(14, 64, 256, 1) RBL(13, 32, 128, 1) RBL(13, 64, 64, 1)
  RBL(11, 128, 128, 1) RBL(13, 128, 128, 1) RBL(8, 128, 128, 1) RBL(11, 128, 64, 1) RBL(11, 32, 256, 1)
  TORCH_CHECK(false, "rb: no instantiation");
}
