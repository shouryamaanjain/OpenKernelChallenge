# Per-SM throughput of the cp.async ring vs LDG batches, with optional decode/mma work, n CTAs x per units each.
import sys, statistics, fcntl, torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
__device__ __forceinline__ uint4 ldg(const void* p) { uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
// WORK: 0 xor only, 1 decode+mma
template <int R, int WORK>
__global__ void __launch_bounds__(512, 1) ring(const uint8_t* __restrict__ src, int per, float* out) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int c = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint8_t* wl = src + ((size_t)c * per + warp) * 1536 + lane * 16;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * (R * 1536);
  const int nu = per / 16;
  auto issue = [&](int n) { const uint32_t sb = ring + (n % R) * 1536; const uint8_t* p = wl + (size_t)(16 * n) * 1536;
    cp16(sb + lane * 16, p); cp16(sb + 512 + lane * 16, p + 512); cp16(sb + 1024 + lane * 16, p + 1024); };
#pragma unroll
  for (int n = 0; n < R; n++) { if (n < nu) issue(n); cp_commit(); }
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t ax = 0;
  for (int n = 0; n < nu; n++) {
    cp_wait<R - 1>();
    const uint32_t sb = ring + (n % R) * 1536;
    const uint4 w0 = lds128(sb + lane * 16), w1 = lds128(sb + 512 + lane * 16), w2 = lds128(sb + 1024 + lane * 16);
    if (WORK == 0) { ax ^= w0.x ^ w0.y ^ w0.z ^ w0.w ^ w1.x ^ w1.y ^ w1.z ^ w1.w ^ w2.x ^ w2.y ^ w2.z ^ w2.w; }
    else {
      const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
      const uint32_t b4 = 0x3c3c3c3cu;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const uint32_t hg = (cw[s] & 0x07070707u) + b4 + ((cw[s] & 0x08080808u) << 4);
        const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + b4 + (cw[s] & 0x80808080u);
        mma16816(acc, prmt(lg[s], hg, 0x5140), prmt(lg8[s], hg8, 0x5140), prmt(lg[s], hg, 0x7362), prmt(lg8[s], hg8, 0x7362), lg[s], cw[s]);
      }
    }
    __syncwarp();
    if (n + R < nu) issue(n + R);
    cp_commit();
  }
  if (ax == 0x12345 || acc[0] == 1.2345f) out[threadIdx.x] = acc[1] + ax;
}
template <int U, int WORK>
__global__ void __launch_bounds__(512, 1) bat(const uint8_t* __restrict__ src, int per, float* out) {
  const int c = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint8_t* base = src + (size_t)c * per * 1536 + lane * 16;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t ax = 0;
  for (int i0 = w; i0 < per; i0 += 16 * U) {
    uint4 v[U][3];
#pragma unroll
    for (int u = 0; u < U; u++) { const uint8_t* p = base + (size_t)(i0 + u * 16) * 1536; v[u][0] = ldg(p); v[u][1] = ldg(p + 512); v[u][2] = ldg(p + 1024); }
#pragma unroll
    for (int u = 0; u < U; u++) {
      if (WORK == 0) ax ^= v[u][0].x ^ v[u][0].y ^ v[u][0].z ^ v[u][0].w ^ v[u][1].x ^ v[u][1].y ^ v[u][1].z ^ v[u][1].w ^ v[u][2].x ^ v[u][2].y ^ v[u][2].z ^ v[u][2].w;
      else {
        const uint32_t lg[4] = {v[u][0].x, v[u][0].y, v[u][0].z, v[u][0].w}, lg8[4] = {v[u][1].x, v[u][1].y, v[u][1].z, v[u][1].w}, cw[4] = {v[u][2].x, v[u][2].y, v[u][2].z, v[u][2].w};
        const uint32_t b4 = 0x3c3c3c3cu;
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const uint32_t hg = (cw[s] & 0x07070707u) + b4 + ((cw[s] & 0x08080808u) << 4);
          const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + b4 + (cw[s] & 0x80808080u);
          mma16816(acc, prmt(lg[s], hg, 0x5140), prmt(lg8[s], hg8, 0x5140), prmt(lg[s], hg, 0x7362), prmt(lg8[s], hg8, 0x7362), lg[s], cw[s]);
        }
      }
    }
  }
  if (ax == 0x12345 || acc[0] == 1.2345f) out[threadIdx.x] = acc[1] + ax;
}
void run(torch::Tensor src, int64_t n, int64_t per, int64_t kind, int64_t R, int64_t work, torch::Tensor out) {
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* s = (const uint8_t*)src.data_ptr(); float* o = out.data_ptr<float>();
#define RG(r, wk) if (kind == 0 && R == r && work == wk) { auto k = ring<r, wk>; int sm = 16 * r * 1536; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); k<<<(int)n, 512, sm, st>>>(s, (int)per, o); return; }
#define BT(u, wk) if (kind == 1 && R == u && work == wk) { bat<u, wk><<<(int)n, 512, 0, st>>>(s, (int)per, o); return; }
  RG(3, 0) RG(4, 0) RG(6, 0) RG(8, 0) RG(3, 1) RG(4, 1) RG(6, 1) RG(8, 1)
  BT(2, 0) BT(4, 0) BT(2, 1) BT(4, 1)
}
"""
ext = load_inline("ringbw", cpp_sources="void run(torch::Tensor src, int64_t n, int64_t per, int64_t kind, int64_t R, int64_t work, torch::Tensor out);",
                  cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
src = torch.randint(0, 255, (132 * 512 * 1536,), dtype=torch.uint8, device="cuda")
out = torch.zeros(1024, dtype=torch.float32, device="cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def gt(fn, reps=30):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ts)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda')
fixed = gt(lambda: z.add_(1), 100)
print(f"fixed {fixed:.2f}")
for n, per in ((72, 256), (128, 256), (64, 64)):
    res = []
    for kind, R in ((1, 2), (1, 4), (0, 3), (0, 4), (0, 6), (0, 8)):
        for work in (0, 1):
            t = gt(lambda: ext.run(src, n, per, kind, R, work, out)) - fixed
            res.append(f"{'bat' if kind else 'ring'}{R}{'+mma' if work else ''} {t:.2f}")
    print(f"n={n} per={per} ({n*per*1.536e-3:.1f} MB): " + " | ".join(res), flush=True)
