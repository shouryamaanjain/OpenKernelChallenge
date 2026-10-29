# 7-way split-K reduction micro-benchmark for qkv m=128 (agent_m256): 126 CTAs (18 row tiles x 7 K ranks, no clusters,
# 384 threads, ~200 KB smem so 1 CTA/SM), each CTA holds a 128-row x 128-token FP32 partial in registers (256 consumer
# threads x 64 floats = 16 n-blocks x 4) and owns n-blocks [o0, o1) of its tile (sizes 3,3,2,2,2,2,2). It must send the
# non-owned n-blocks to their owners and sum the owned n-blocks of the 6 partners. Time per CTA (thread 0 clock64)
# from "partial ready" to "owned sums done". Protocols:
#   0 PLAIN: st.global.v4 data -> bar -> thread 0 fence.acq_rel.gpu + red.release.gpu.add on the tile counter;
#     everyone: thread 0 polls the counter (ld.acquire) until 7 arrivals of this call, bar, ld.global.v4 x 6 partners
#   1 LL: 8 B words {fp32 data, u32 epoch} (st.global.v4 = 2 words); readers re-load 16 B until both epochs match
#   2 PLAIN-W: like 0 but every warp releases its own counter arrival (no CTA bar before the fence)
# usage: python scratch/agent_m256/redx.py
import os, statistics, torch, fcntl
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
DEV long long ck() { long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t; }
constexpr int S = 7;
DEV int own0(int r) { return r < 2 ? 3 * r : 6 + 2 * (r - 2); }   // n-block chunk starts: 0,3,6,8,10,12,14 (end 16)
DEV int own1(int r) { return r < 1 ? 3 : r < 2 ? 6 : 8 + 2 * (r - 2); }
template <int MODE>
__global__ void __launch_bounds__(384, 1) kern(long long* tl, float* out, float* stg, unsigned* cnt, unsigned epoch) {
  extern __shared__ __align__(1024) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5;
  const int b = blockIdx.x, rt = b / S, ks = b % S;
  if (tid >= 256) return;   // the producer warpgroup idles here
  const int t = tid & 127, h = tid >> 7;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = (float)(i + 0.5f * ks + tid);
  asm volatile("bar.sync 1, 256;" ::: "memory");
  long long c0 = 0, g0 = 0;
  if (tid == 0) { c0 = ck(); g0 = gt(); }
  // staging: PLAIN [rt][src ks][16 n-blocks][2 h][128 t][4 floats]; LL: same with 8 floats (data, epoch pairs)
  constexpr int W = MODE == 1 ? 8 : 4;
  float* base = stg + (size_t)rt * S * 16 * 256 * W;
  float* mine = base + (size_t)ks * 16 * 256 * W;
  const int o0 = own0(ks), o1 = own1(ks);
#pragma unroll
  for (int i = 0; i < 16; i++) {
    if (i >= o0 && i < o1) continue;
    float* d = mine + ((size_t)i * 256 + h * 128 + t) * W;
    if constexpr (MODE == 1) {
      const float e = __uint_as_float(epoch);
      asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(d), "f"(acc[4 * i]), "f"(e), "f"(acc[4 * i + 1]), "f"(e) : "memory");
      asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(d + 4), "f"(acc[4 * i + 2]), "f"(e), "f"(acc[4 * i + 3]), "f"(e) : "memory");
    } else {
      asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(d), "f"(acc[4 * i]), "f"(acc[4 * i + 1]), "f"(acc[4 * i + 2]), "f"(acc[4 * i + 3]) : "memory");
    }
  }
  long long c1 = 0;
  if (tid == 0) c1 = ck();
  if constexpr (MODE == 0) {
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (tid == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(cnt + rt) : "memory");
      unsigned v;
      do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt + rt) : "memory"); } while (v < S * epoch);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
  } else if constexpr (MODE == 2) {
    __syncwarp();
    if ((tid & 31) == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(cnt + rt) : "memory");
    }
    if (tid == 0) {
      unsigned v;
      do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt + rt) : "memory"); } while (v < 8u * S * epoch);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
  }
  long long c2 = 0;
  if (tid == 0) c2 = ck();
  // owned n-blocks: add the 6 partners' values (PLAIN: all loads first, then the adds: one round trip)
  if constexpr (MODE != 1) {
    float4 v[S - 1][3];
#pragma unroll
    for (int j = 0; j < S - 1; j++) {
      const int s = j < ks ? j : j + 1;
      const float* src = base + (size_t)s * 16 * 256 * W;
#pragma unroll
      for (int i = 0; i < 3; i++) {
        const int nb = o0 + i < o1 ? o0 + i : o0;
        const float* q = src + ((size_t)nb * 256 + h * 128 + t) * W;
        asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v[j][i].x), "=f"(v[j][i].y), "=f"(v[j][i].z), "=f"(v[j][i].w) : "l"(q));
      }
    }
#pragma unroll
    for (int j = 0; j < S - 1; j++)
#pragma unroll
      for (int i = 0; i < 3; i++)
        if (o0 + i < o1) { acc[4 * i] += v[j][i].x; acc[4 * i + 1] += v[j][i].y; acc[4 * i + 2] += v[j][i].z; acc[4 * i + 3] += v[j][i].w; }
  }
  for (int s = 0; s < S && MODE == 1; s++) {
    if (s == ks) continue;
    const float* src = base + (size_t)s * 16 * 256 * W;
#pragma unroll
    for (int i = 0; i < 3; i++) {
      const int nb = o0 + i;
      if (nb >= o1) break;
      const float* q = src + ((size_t)nb * 256 + h * 128 + t) * W;
      if constexpr (MODE == 1) {
        float4 a, c;
        do { asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w) : "l"(q) : "memory"); }
        while (__float_as_uint(a.y) != epoch || __float_as_uint(a.w) != epoch);
        do { asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(c.x), "=f"(c.y), "=f"(c.z), "=f"(c.w) : "l"(q + 4) : "memory"); }
        while (__float_as_uint(c.y) != epoch || __float_as_uint(c.w) != epoch);
        acc[4 * i] += a.x; acc[4 * i + 1] += a.z; acc[4 * i + 2] += c.x; acc[4 * i + 3] += c.z;
      } else {
        float4 a;
        asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w) : "l"(q) : "memory");
        acc[4 * i] += a.x; acc[4 * i + 1] += a.y; acc[4 * i + 2] += a.z; acc[4 * i + 3] += a.w;
      }
    }
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (tid == 0) {
    const long long c3 = ck(), g3 = gt();
    tl[b * 8 + 0] = c1 - c0; tl[b * 8 + 1] = c2 - c1; tl[b * 8 + 2] = c3 - c2; tl[b * 8 + 3] = c3 - c0; tl[b * 8 + 4] = g3 - g0;
  }
  float s_ = 0.f;
#pragma unroll
  for (int i = 0; i < 12; i++) s_ += acc[i];
  if (s_ == 1234.5f) out[b] = s_;
}
void run(torch::Tensor tl, torch::Tensor out, torch::Tensor stg, torch::Tensor cnt, int64_t mode, int64_t epoch) {
  void* fs[3] = {(void*)kern<0>, (void*)kern<1>, (void*)kern<2>};
  const int smem = 200 * 1024;
  cudaFuncSetAttribute(fs[mode], cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  long long* a0 = (long long*)tl.data_ptr(); float* a1 = (float*)out.data_ptr(); float* a2 = (float*)stg.data_ptr();
  unsigned* a3 = (unsigned*)cnt.data_ptr(); unsigned a4 = (unsigned)epoch;
  void* args[5] = {&a0, &a1, &a2, &a3, &a4};
  cudaError_t e = cudaLaunchKernel(fs[mode], dim3(126), dim3(384), args, smem, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
'''
ext = load_inline("redx_m256b", cpp_sources="void run(torch::Tensor tl, torch::Tensor out, torch::Tensor stg, torch::Tensor cnt, int64_t mode, int64_t epoch);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
_lk = open('/work/.gpu.lock', 'w'); fcntl.flock(_lk, fcntl.LOCK_EX)
tl = torch.zeros(126 * 8, dtype=torch.int64, device="cuda")
out = torch.zeros(126, device="cuda")
stg = torch.zeros(18 * 7 * 16 * 256 * 8, dtype=torch.float32, device="cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
names = ["PLAIN (CTA fence + counter)", "LL (epoch-tagged words)", "PLAIN-W (per-warp fence)"]
for mode in (0, 1, 2):
    cnt = torch.zeros(18, dtype=torch.int32, device="cuda")
    stg.zero_()
    res = []
    for ep in range(1, 31):
        tl.zero_(); FL.sum(); torch.cuda.synchronize()
        ext.run(tl, out, stg, cnt, mode, ep); torch.cuda.synchronize()
        d = tl.view(126, 8).cpu().double()
        res.append([float(d[:, k].median()) for k in range(4)] + [float(d[:, 3].max()), float(d[:, 4].max())])
    med = [statistics.median(r[k] for r in res) for k in range(6)]
    print(f"{names[mode]:30s}: stores {med[0]:5.0f} | sync {med[1]:5.0f} | loads+adds {med[2]:5.0f} | total {med[3]:5.0f} clk "
          f"(median CTA; max CTA {med[4]:5.0f}) | max CTA {med[5] / 1e3:5.2f} us", flush=True)
