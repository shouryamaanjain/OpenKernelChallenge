# Streaming W (DRAM) + extra per-CTA traffic from a shared L2-resident buffer (like x at m=16/32): does it slow the stream?
import os, sys, torch, statistics
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
// each unit: 1536 B of W (DRAM, private) + XB bytes of x (shared buffer, L2-resident after first touch)
template <int R>
__global__ void __launch_bounds__(512, 1) kern(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, long long chunk, int xb, int xmod, long long* tl, float* sink) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  long long t0 = gt();
  const uint8_t* base = w + (size_t)blockIdx.x * chunk;
  const int nu = (int)(chunk / 1536);
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * R * 3072;
  auto issue = [&](int n) {
    const int u = warp + 16 * n;
    const uint8_t* p = base + (size_t)u * 1536 + lane * 16;
    const uint32_t sb = ring + (n % R) * 3072;
    cp16(sb + lane * 16, p); cp16(sb + 512 + lane * 16, p + 512); cp16(sb + 1024 + lane * 16, p + 1024);
    // x: xb bytes per unit (multiple of 512), from a rotating window of the shared buffer
    const uint8_t* xp = x + (size_t)(((blockIdx.x * 7 + u) % xmod) * xb) + lane * 16;
    for (int o = 0; o < xb; o += 512) cp16(sb + 1536 + o + lane * 16, xp + o);
  };
  const int mine = (nu - warp + 15) / 16;
  for (int n = 0; n < R; n++) { if (n < mine) issue(n); cp_commit(); }
  float acc = 0.f; long long tf = 0;
  for (int n = 0; n < mine; n++) {
    cp_wait<R - 1>(); __syncwarp();
    if (n == 0) tf = gt();
    const uint32_t sb = ring + (n % R) * 3072;
    uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(sb + lane * 4));
    uint32_t v2; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v2) : "r"(sb + 1536 + lane * 4));
    acc += __int_as_float((v ^ v2) & 0x3f800001u);
    __syncwarp();
    if (n + R < mine) issue(n + R);
    cp_commit();
  }
  cp_wait<0>();
  __syncthreads();
  long long te = gt();
  if (acc == 12345.f) sink[0] = acc;
  if (threadIdx.x == 0) {
    uint32_t smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    tl[blockIdx.x * 4 + 0] = smid; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = tf; tl[blockIdx.x * 4 + 3] = te;
  }
}
void run(torch::Tensor w, torch::Tensor x, torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t chunk, int64_t xb, int64_t xmod) {
  auto st = at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(kern<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200000);
  kern<4><<<G, 512, 200000, st>>>((const uint8_t*)w.data_ptr(), (const uint8_t*)x.data_ptr(), chunk, (int)xb, (int)xmod, (long long*)tl.data_ptr(), (float*)sink.data_ptr());
}
'''
ext = load_inline("xtraffic", cpp_sources="void run(torch::Tensor w, torch::Tensor x, torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t chunk, int64_t xb, int64_t xmod);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
nsm = torch.cuda.get_device_properties(0).multi_processor_count
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
total = 50_331_648
w = torch.randint(0, 255, (total + (1 << 20),), dtype=torch.uint8, device='cuda')
x = torch.randint(0, 255, (4 << 20,), dtype=torch.uint8, device='cuda')
sink = torch.zeros(4, device='cuda')
G = 128
chunk = (total // G) // 1536 * 1536
tl = torch.zeros(G * 4, dtype=torch.int64, device='cuda')
for xb, xmod in ((0, 1), (512, 1024), (1024, 512), (1536, 341)):   # x bytes per 1536-B unit: 0, 1/3, 2/3, 1x
    ends, firsts = [], []
    for rep in range(11):
        FL.sum(); torch.cuda.synchronize()
        ext.run(w, x, tl, sink, G, chunk, xb, xmod); torch.cuda.synchronize()
        d = tl.view(G, 4).cpu(); t0 = d[:, 1].min()
        ends.append(float((d[:, 3] - t0).max()) / 1e3); firsts.append(float((d[:, 2] - t0).median()) / 1e3)
        e = sorted(((d[:, 3] - t0).double() / 1e3).tolist())
    print(f"x bytes/unit {xb:5d} (x per CTA {xb * chunk // 1536 // 1024} KB): kernel end median {statistics.median(ends):.2f} us | first {statistics.median(firsts):.2f} | last run CTA ends min {e[0]:.2f} med {e[len(e)//2]:.2f} max {e[-1]:.2f}")
