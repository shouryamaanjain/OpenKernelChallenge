// Small-batch dense projections of Muse Spark decode: y = x @ w.T on mma.sync, FP32 accumulation, one rounding.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cooperative_groups.h>
#include <cstdint>
#include <algorithm>
#include <optional>
#include <type_traits>

namespace sglang {

namespace device::dense_proj {

// Weights are read once per call: keep them out of L1.
SGL_DEVICE uint4 load_weight(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

SGL_DEVICE uint32_t word(const uint4 (&v)[2], int i) {
  return reinterpret_cast<const uint32_t*>(v)[i];
}

// FP32 -> TF32, round to nearest even: the operand rounding of cuBLAS's TF32 GEMMs (measured on H100).
SGL_DEVICE uint32_t tf32(uint32_t u) {
  return (u + 0xfffu + ((u >> 13) & 1u)) & ~0x1fffu;
}
SGL_DEVICE void round_tf32(uint4& v) {
  v = make_uint4(tf32(v.x), tf32(v.y), tf32(v.z), tf32(v.w));
}

// BF16 pairs hi, lo of 8 FP32 values, as torch's hi = v.to(bf16), lo = (v - hi).to(bf16) (the stock split router).
SGL_DEVICE void split8(const uint4 (&v)[2], uint4& hi, uint4& lo) {
  uint32_t *h = &hi.x, *l = &lo.x;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float f0 = __uint_as_float(word(v, 2 * i)), f1 = __uint_as_float(word(v, 2 * i + 1));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f0, f1);
    const __nv_bfloat162 c = __floats2bfloat162_rn(f0 - __low2float(b), f1 - __high2float(b));
    h[i] = reinterpret_cast<const uint32_t&>(b);
    l[i] = reinterpret_cast<const uint32_t&>(c);
  }
}

template <bool kTF32>
SGL_DEVICE void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  if constexpr (kTF32) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  } else {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
}

// 32 k of rows g and g + 8 (a) against token g (b), lane (g, t) holding k 8 t .. 8 t + 7 of each: two BF16 m16n8k16
// whose k order is the same permutation of the 32 k in both operands.
SGL_DEVICE void mma_k32(float (&c)[4], const uint4 (&a)[2], uint4 b) {
  mma<false>(c, a[0].x, a[1].x, a[0].y, a[1].y, b.x, b.y);
  mma<false>(c, a[0].z, a[1].z, a[0].w, a[1].w, b.z, b.w);
}

}  // namespace device::dense_proj

/**
 * \brief y[m, n] = x[m, k] @ w[n, k].T for m <= kMT. BF16 w and x: BF16 y. FP32 w: FP32 y, with the products of
 * stock's FP32 GEMMs on Hopper: FP32 x as TF32 (cuBLAS with TF32 allowed), BF16 x against w's BF16 hi + lo split.
 *
 * A warp owns 16 rows of w and kNS steps of 32 k, kP steps in flight; a CTA is kRT x kWK warps (row tiles x k
 * slices) over a k / kCS slice, whose x is staged in shared memory. Partial sums are added in a fixed order: warps,
 * then the kCS CTAs of a cluster.
 */
template <typename WT, typename XT, int kMT, int kNS, int kWK, int kRT, int kCS, int kP, bool kUsePDL>
__global__ void __launch_bounds__(kRT* kWK * 32) muse_spark_skinny_gemm_kernel(
    const WT* __restrict__ w, const XT* __restrict__ x, WT* __restrict__ y, int m, int n, int k) {
  using namespace device;
  using namespace device::dense_proj;
  constexpr bool kTF32 = std::is_same_v<XT, fp32_t>, kSplit = std::is_same_v<WT, fp32_t> && !kTF32;
  constexpr int kWV = sizeof(WT) / 2, kXV = sizeof(XT) / 2;  // 16-B loads per 8 k
  // x row stride (elements): tokens g and g + 1 of a quarter warp's 16-B loads land in different banks
  constexpr int kSlice = kNS * kWK * 32, kStride = kSlice + (kTF32 ? 4 : 32), kOut = kRT * 16 * kMT;
  static_assert(kMT % 8 == 0 && (kTF32 || kNS * kWK % 2 == 0), "token tiles of 8; see kStride");
  extern __shared__ __align__(16) uint8_t smem[];
  XT* xs = reinterpret_cast<XT*>(smem);  // [kMT][kStride]; after the main loop [kWK][kOut] fp32 partials
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int r = warp / kWK, wk = warp % kWK, row0 = blockIdx.x / kCS * kRT * 16;
  const int64_t k0 = static_cast<int64_t>(blockIdx.x % kCS) * kSlice;
  const WT* wp = w + static_cast<int64_t>(row0 + r * 16 + g) * k + k0 + 8 * t;
  uint4 wr[kP][2][2];
  const auto load = [&](int s) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int v = 0; v < kWV; ++v)
        wr[s % kP][h][v] = load_weight(wp + h * 8 * static_cast<int64_t>(k) + (s * kWK + wk) * 32 + v * 4);
  };
#pragma unroll
  for (int s = 0; s < kP; ++s) load(s);
  PDLWaitPrimary<kUsePDL>();
  // every 16 B of the x slice in flight at once; rows past m are zero-filled
  constexpr int kRowLoads = kSlice * sizeof(XT) / 16, kPer = 16 / sizeof(XT);
  for (int i = threadIdx.x; i < kMT * kRowLoads; i += blockDim.x) {
    const int tok = i / kRowLoads, c = i % kRowLoads * kPer;
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(xs + tok * kStride + c));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst),
                 "l"(x + static_cast<int64_t>(tok < m ? tok : 0) * k + k0 + c),
                 "r"(tok < m ? 16 : 0)
                 : "memory");
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  float acc[kMT / 8][4] = {};
#pragma unroll
  for (int s = 0; s < kNS; ++s) {
    uint4 wh[2], wl[2], (&cur)[2][2] = wr[s % kP];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if constexpr (kTF32) round_tf32(cur[h][0]), round_tf32(cur[h][1]);
      if constexpr (kSplit) split8(cur[h], wh[h], wl[h]);
      if constexpr (!kTF32 && !kSplit) wh[h] = cur[h][0];
    }
#pragma unroll
    for (int j = 0; j < kMT / 8; ++j) {
      const XT* xp = xs + (8 * j + g) * kStride + (s * kWK + wk) * 32 + 8 * t;
      const uint4 xv[2] = {reinterpret_cast<const uint4*>(xp)[0], reinterpret_cast<const uint4*>(xp)[kXV - 1]};
      if constexpr (kTF32) {
        // m16n8k8 i takes k 8 t + 2 i (its k t) and 8 t + 2 i + 1 (its k t + 4) of each operand
#pragma unroll
        for (int i = 0; i < 4; ++i)
          mma<true>(
              acc[j],
              word(cur[0], 2 * i),
              word(cur[1], 2 * i),
              word(cur[0], 2 * i + 1),
              word(cur[1], 2 * i + 1),
              tf32(word(xv, 2 * i)),
              tf32(word(xv, 2 * i + 1)));
      } else {
        mma_k32(acc[j], wh, xv[0]);
        if constexpr (kSplit) mma_k32(acc[j], wl, xv[0]);
      }
    }
    if (s + kP < kNS) load(s + kP);
  }
  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  // C fragment: rows g and g + 8, tokens 8 j + 2 t and + 1; partials are [row tile][token][16 rows]
  float* part = reinterpret_cast<float*>(smem);
  float* mine = part + wk * kOut + r * 16 * kMT;
#pragma unroll
  for (int j = 0; j < kMT / 8; ++j) {
    float* p = mine + (8 * j + 2 * t) * 16 + g;
    p[0] = acc[j][0], p[16] = acc[j][1], p[8] = acc[j][2], p[24] = acc[j][3];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < kOut; i += blockDim.x) {
    float v = part[i];
#pragma unroll
    for (int q = 1; q < kWK; ++q) v += part[q * kOut + i];
    part[i] = v;
  }
  int first = 0, last = kOut;
  if constexpr (kCS > 1) {
    cooperative_groups::this_cluster().sync();
    first = static_cast<int>(cooperative_groups::this_cluster().block_rank()) * (kOut / kCS), last = first + kOut / kCS;
  }
  for (int i = first + threadIdx.x; i < last; i += blockDim.x) {
    float v = part[i];
    if constexpr (kCS > 1) {
      v = 0.0f;
#pragma unroll
      for (int q = 0; q < kCS; ++q) v += cooperative_groups::this_cluster().map_shared_rank(part, q)[i];
    }
    const int tok = i / 16 % kMT;
    if (tok < m) y[static_cast<int64_t>(tok) * n + row0 + i / (16 * kMT) * 16 + i % 16] = static_cast<WT>(v);
  }
  if constexpr (kCS > 1) cooperative_groups::this_cluster().sync();  // peers still read this CTA's partials
}

/// \brief Launches muse_spark_skinny_gemm_kernel: x [m, k] XT, w [n, k] WT, y [m, n] WT.
template <typename WT, typename XT, int kMT, int kNS, int kWK, int kRT, int kCS, int kP, bool kUsePDL>
struct MuseSparkSkinnyGemm {
  static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView y) {
    using namespace host;
    auto M = SymbolicSize{"m"}, N = SymbolicSize{"n"}, K = SymbolicSize{"k"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<XT>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({N, K}).with_dtype<WT>().with_device(device).ensure_alignment(16).verify(w);
    TensorMatcher({M, N}).with_dtype<WT>().with_device(device).verify(y);
    const int64_t m = M.unwrap(), n = N.unwrap(), k = K.unwrap();
    CHECK_HOST(m >= 1 && m <= kMT && n % (16 * kRT) == 0 && k == kNS * kWK * 32 * kCS) << "unsupported shape";
    constexpr int kSlice = kNS * kWK * 32, kStride = kSlice + (sizeof(XT) == 4 ? 4 : 32);
    constexpr int kSmem = std::max<int>(kMT * kStride * sizeof(XT), kWK * kRT * 64 * kMT);
    const auto kernel = muse_spark_skinny_gemm_kernel<WT, XT, kMT, kNS, kWK, kRT, kCS, kP, kUsePDL>;
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    LaunchKernel(static_cast<uint32_t>(n / (16 * kRT) * kCS), kRT * kWK * 32, device.unwrap(), kSmem)
        .config({.use_pdl = kUsePDL, .cluster_dim = kCS > 1 ? std::optional(dim3(kCS)) : std::nullopt})(
            kernel,
            static_cast<const WT*>(w.data_ptr()),
            static_cast<const XT*>(x.data_ptr()),
            static_cast<WT*>(y.data_ptr()),
            static_cast<int>(m),
            static_cast<int>(n),
            static_cast<int>(k));
  }
};

}  // namespace sglang
