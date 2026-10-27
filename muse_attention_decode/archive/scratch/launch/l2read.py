# One CTA (128 threads) reads N 16-byte lines per thread from an L2-resident buffer written by other SMs; clock64.
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
template <int N, int KIND>
__global__ void rd(const uint4* buf, float* out, long long* cyc, int stride_lines) {
  // CTAs 1..: write the buffer (others' writes); CTA 0 waits a bit then reads
  const int NR = stride_lines;   // number of reader CTAs
  if (blockIdx.x >= NR) {
    for (int i = (blockIdx.x - NR) * blockDim.x + threadIdx.x; i < 128 * N * NR; i += (gridDim.x - NR) * blockDim.x)
      const_cast<uint4*>(buf)[i] = make_uint4(i, 1, i, 1);
    return;
  }
  buf += (size_t)blockIdx.x * 128 * N;
  long long w0 = clock64(); while (clock64() - w0 < 20000) {}
  __syncthreads();
  long long t0 = clock64();
  uint4 v[N];
  #pragma unroll
  for (int i = 0; i < N; i++) {
    const uint4* p = buf + threadIdx.x + i * 128;
    if (KIND == 0) asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v[i].x), "=r"(v[i].y), "=r"(v[i].z), "=r"(v[i].w) : "l"(p) : "memory");
    else if (KIND == 1) v[i] = __ldcg(p);
    else asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v[i].x), "=r"(v[i].y), "=r"(v[i].z), "=r"(v[i].w) : "l"(p) : "memory");
  }
  float s = 0.f;
  #pragma unroll
  for (int i = 0; i < N; i++) s += __uint_as_float(v[i].x) + (float)v[i].y;
  __syncthreads();
  long long t1 = clock64();
  out[threadIdx.x] = s;
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
void run(torch::Tensor buf, torch::Tensor out, torch::Tensor cyc, int64_t n, int64_t kind, int64_t nr) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  auto* b = (const uint4*)buf.data_ptr(); auto* o = out.data_ptr<float>(); auto* c = (long long*)cyc.data_ptr();
#define L(N, K) if (n == N && kind == K) rd<N, K><<<132, 128, 0, st>>>(b, o, c, nr);
  L(1,0) L(4,0) L(8,0) L(18,0) L(1,1) L(4,1) L(8,1) L(18,1) L(1,2) L(4,2) L(8,2) L(18,2)
}
"""
cpp = "void run(torch::Tensor buf, torch::Tensor out, torch::Tensor cyc, int64_t n, int64_t kind, int64_t nr);"
mod = load_inline("l2read_v3", cpp_sources=cpp, cuda_sources=src, functions=["run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
buf = torch.zeros(16 * 128 * 18 * 4, dtype=torch.int32, device="cuda")
out = torch.zeros(128, dtype=torch.float32, device="cuda"); cyc = torch.zeros(132, dtype=torch.int64, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for nr in (1, 16):
  for kind, nm in ((0, "ld.relaxed.gpu.v4"),):
    for n in (1, 8, 18):
        vals = []
        for _ in range(20):
            flush.sum()
            mod.run(buf, out, cyc, n, kind, nr); torch.cuda.synchronize(); vals.append(cyc[:nr].max().item())
        vals.sort()
        print(f"readers={nr:2d} {nm:20s} {n:2d} lines/thread: max over readers {vals[10]:6d} clk")
