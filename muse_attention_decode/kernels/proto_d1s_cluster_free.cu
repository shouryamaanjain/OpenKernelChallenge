// Post-challenge research prototype (not part of any submission): cluster-free decode-1 sliding attention,
// 128 CTAs x 256 threads, one 16 B K + V load per thread, and five merge variants (MODE 0-5). Measured on the
// local H100 (tools/d1sproto.py): gather 2.0 us, + math 3.5 us, exact global merge 9.8 us, static-offset atomic
// merge 6.6 us, cluster-8 pre-merge 8.3 us, atomic merge with 1/l folded into the consumer 4.4 us (production ~4.9 us).


#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
constexpr int ROWS = 32, NCTA_H = 64, HG = 8, D = 64;
template <int MODE> __global__ void __launch_bounds__(256) d1s_kernel(const __nv_bfloat16* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ slots, float ks, float vs, float scale, float* __restrict__ part, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
  __shared__ float qs[HG][D];
  __shared__ __align__(16) uint8_t kt[ROWS][D + 16];
  __shared__ __align__(16) uint8_t vt[ROWS][D];
  __shared__ float ps[HG][ROWS];
  __shared__ float mh[HG], lh[HG];
  __shared__ int last;
  __shared__ float mo[HG * D], ml[HG];
  const int h = blockIdx.x / NCTA_H, c = blockIdx.x % NCTA_H, t = threadIdx.x;
  // loads: thread t -> row t / 8 (0..31), 16 B chunk (t % 8): chunks 0-3 = K (64 B), 4-7 = V (64 B)
  {
    const int r = t >> 3, ch = t & 7;
    const int s = __ldg(slots + c * ROWS + r);
    const uint8_t* src = (ch < 4 ? kc : vc) + (size_t)s * 128 + h * 64 + (ch & 3) * 16;
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(src));
    *reinterpret_cast<uint4*>((ch < 4 ? &kt[r][0] : &vt[r][0]) + (ch & 3) * 16) = v;
  }
  if (MODE == 2) { if (t == 0) part[blockIdx.x] = kt[0][0] + vt[0][0]; return; }
  for (int i = t; i < HG * D; i += 256) qs[i / D][i % D] = __bfloat162float(q[(h * HG + i / D) * D + i % D]) * scale;
  __syncthreads();
  // scores: thread t -> q-head t / 32, row t % 32
  {
    const int hh = t >> 5, r = t & 31;
    float s = 0.f;
#pragma unroll
    for (int d = 0; d < D; d += 4) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(&kt[r][d]);
      const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffff), __NV_E4M3);
      const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16), __NV_E4M3);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&lo)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&hi));
      s += qs[hh][d] * f0.x + qs[hh][d + 1] * f0.y + qs[hh][d + 2] * f1.x + qs[hh][d + 3] * f1.y;
    }
    s *= ks;
    float m = s;
    if (MODE >= 3) m = 0.f; else
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float p = __expf(s - m);
    float l = p;
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    ps[hh][r] = p;
    if (r == 0) { mh[hh] = m; lh[hh] = l; }
  }
  __syncthreads();
  // PV: thread t -> q-head t / 32, dims (t % 32) * 2 .. +2
  float* P = part + ((size_t)h * NCTA_H + c) * (HG * (D + 2));
  {
    const int hh = t >> 5, d0 = (t & 31) * 2;
    float o0 = 0.f, o1 = 0.f;
#pragma unroll 8
    for (int r = 0; r < ROWS; r++) {
      const __half2_raw hv = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(&vt[r][d0]), __NV_E4M3);
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hv));
      o0 += ps[hh][r] * f.x; o1 += ps[hh][r] * f.y;
    }
    if (MODE == 4) {
      mo[hh * D + d0] = o0 * vs; mo[hh * D + d0 + 1] = o1 * vs;
      if ((t & 31) == 0) ml[hh] = lh[hh];
    } else if (MODE == 3 || MODE == 5) {
      atomicAdd(part + (h * HG + hh) * D + d0, o0 * vs); atomicAdd(part + (h * HG + hh) * D + d0 + 1, o1 * vs);
      if ((t & 31) == 0) atomicAdd(part + 1024 + h * HG + hh, lh[hh]);
    } else {
    P[hh * (D + 2) + d0] = o0 * vs; P[hh * (D + 2) + d0 + 1] = o1 * vs;
    if ((t & 31) == 0) { P[hh * (D + 2) + D] = mh[hh]; P[hh * (D + 2) + D + 1] = lh[hh]; }
    }
  }
  if (MODE == 4) {
    cg::cluster_group cl = cg::this_cluster();
    cl.sync();
    if (cl.block_rank() == 0) {
      const int hh = t >> 5, d0 = (t & 31) * 2;
      float a0 = 0.f, a1 = 0.f, al = 0.f;
#pragma unroll
      for (int rr = 0; rr < 8; rr++) {
        const float* M = cl.map_shared_rank(mo, rr);
        a0 += M[hh * D + d0]; a1 += M[hh * D + d0 + 1];
        if ((t & 31) == 0) al += cl.map_shared_rank(ml, rr)[hh];
      }
      atomicAdd(part + (h * HG + hh) * D + d0, a0); atomicAdd(part + (h * HG + hh) * D + d0 + 1, a1);
      if ((t & 31) == 0) atomicAdd(part + 1024 + h * HG + hh, al);
    }
    cl.sync();
    if (cl.block_rank() != 0) return;
    __threadfence(); __syncthreads();
    if (t == 0) last = (atomicAdd(cnt + h, 1) == NCTA_H / 8 - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int hh = t >> 5, d0 = (t & 31) * 2;
    const float il = 1.f / __ldcg(part + 1024 + h * HG + hh);
    float* A = part + (h * HG + hh) * D + d0;
    const float2 v = __ldcg(reinterpret_cast<const float2*>(A));
    out[(h * HG + hh) * D + d0] = __float2bfloat16(v.x * il); out[(h * HG + hh) * D + d0 + 1] = __float2bfloat16(v.y * il);
    __syncthreads();
    A[0] = 0.f; A[1] = 0.f;
    if ((t & 31) == 0) part[1024 + h * HG + hh] = 0.f;
    if (t == 0) cnt[h] = 0;
    return;
  }
  if (MODE == 5) return;
  if (MODE == 3) {
    __threadfence(); __syncthreads();
    if (t == 0) last = (atomicAdd(cnt + h, 1) == NCTA_H - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int hh = t >> 5, d0 = (t & 31) * 2;
    const float il = 1.f / __ldcg(part + 1024 + h * HG + hh);
    float* A = part + (h * HG + hh) * D + d0;
    const float2 v = __ldcg(reinterpret_cast<const float2*>(A));
    out[(h * HG + hh) * D + d0] = __float2bfloat16(v.x * il); out[(h * HG + hh) * D + d0 + 1] = __float2bfloat16(v.y * il);
    __syncthreads();
    A[0] = 0.f; A[1] = 0.f;
    if ((t & 31) == 0) part[1024 + h * HG + hh] = 0.f;
    if (t == 0) cnt[h] = 0;
    return;
  }
  if (MODE == 1) return;
  __threadfence();
  __syncthreads();
  if (t == 0) last = (atomicAdd(cnt + h, 1) == NCTA_H - 1);
  __syncthreads();
  if (!last) return;
  __threadfence();
  // combine 64 partials for this head, warp-parallel: warp hh = q-head; lane holds partials j = lane, lane + 32
  {
    const int hh = t >> 5, lane = t & 31, d0 = lane * 2;
    constexpr int PS = HG * (D + 2);
    const float* B = part + (size_t)h * NCTA_H * PS + hh * (D + 2);
    const float ma = __ldcg(B + lane * PS + D), mb = __ldcg(B + (lane + 32) * PS + D);
    const float la = __ldcg(B + lane * PS + D + 1), lb = __ldcg(B + (lane + 32) * PS + D + 1);
    float M = fmaxf(ma, mb);
    for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    const float wa = __expf(ma - M), wb = __expf(mb - M);
    float L = wa * la + wb * lb;
    for (int o = 16; o > 0; o >>= 1) L += __shfl_xor_sync(0xffffffffu, L, o);
    float o0 = 0.f, o1 = 0.f;
#pragma unroll 16
    for (int jj = 0; jj < NCTA_H; jj++) {
      const float w = __shfl_sync(0xffffffffu, jj < 32 ? wa : wb, jj & 31);
      const float2 v = __ldcg(reinterpret_cast<const float2*>(B + jj * PS + d0));
      o0 += w * v.x; o1 += w * v.y;
    }
    const float il = 1.f / L;
    out[(h * HG + hh) * D + d0] = __float2bfloat16(o0 * il);
    out[(h * HG + hh) * D + d0 + 1] = __float2bfloat16(o1 * il);
    if (t == 0) cnt[h] = 0;   // self-reset for the next call
  }
}
void run(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor slots, double ks, double vs, double scale,
         torch::Tensor part, torch::Tensor cnt, torch::Tensor out, int64_t mode) {
  if (mode == 4) {
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(128); cfg.blockDim = dim3(256); cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 8; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, d1s_kernel<4>, (const __nv_bfloat16*)q.data_ptr(), (const uint8_t*)kc.data_ptr<uint8_t>(), (const uint8_t*)vc.data_ptr<uint8_t>(),
        (const int*)slots.data_ptr<int>(), (float)ks, (float)vs, (float)scale, part.data_ptr<float>(), cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
    return;
  }
  auto kf = mode == 0 ? d1s_kernel<0> : mode == 1 ? d1s_kernel<1> : mode == 2 ? d1s_kernel<2> : mode == 3 ? d1s_kernel<3> : d1s_kernel<5>;
  kf<<<128, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)q.data_ptr(), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
      slots.data_ptr<int>(), (float)ks, (float)vs, (float)scale, part.data_ptr<float>(), cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
}
