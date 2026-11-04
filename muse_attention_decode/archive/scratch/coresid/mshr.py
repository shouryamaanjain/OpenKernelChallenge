# Per-SM gather latency vs number of outstanding line requests: one CTA per SM (32 CTAs, 256 threads), each thread issues
# loads of random rows (16-byte LDG per lane, `lanes` lanes per row => row bytes = 16 * lanes), all independent, then waits;
# time from the first issue to all landed (globaltimer), cold L2 (128 MB memset between reps). Rows of R bytes at random
# 256-byte-aligned slots of a 20 MB pool (like the K cache rows of 2 heads x 64 B, or one head's 64 B half).
import os, torch
from torch.utils.cpp_extension import load_inline
CUDA = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint4 ldnc(const void* a) { uint4 v; asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a)); return v; }
template <int LANES, int PER>   // LANES lanes x 16 B per row; each thread issues PER loads
__global__ void __launch_bounds__(256, 1) gat(const uint8_t* pool, const int* idx, unsigned long long* st, unsigned* sink) {
  const int tid = threadIdx.x;
  const int rows_per_pass = 256 / LANES;
  __syncthreads();
  const unsigned long long t0 = gt();
  uint4 acc = make_uint4(0, 0, 0, 0);
  uint4 v[PER];
  #pragma unroll
  for (int i = 0; i < PER; i++) {
    const int r = blockIdx.x * (rows_per_pass * PER) + i * rows_per_pass + tid / LANES;
    v[i] = ldnc(pool + (size_t)idx[r] * 256 + (tid % LANES) * 16);
  }
  #pragma unroll
  for (int i = 0; i < PER; i++) { acc.x ^= v[i].x; acc.y ^= v[i].y; acc.z ^= v[i].z; acc.w ^= v[i].w; }
  __syncthreads();
  const unsigned long long t1 = gt();
  if (tid == 0) { st[2 * blockIdx.x] = t0; st[2 * blockIdx.x + 1] = t1; }
  if (acc.x == 0x12345678u) sink[0] = acc.y;
}
void run(torch::Tensor pool, torch::Tensor idx, torch::Tensor st, torch::Tensor sink, int64_t lanes, int64_t per) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  auto P = (const uint8_t*)pool.data_ptr(); auto I = (const int*)idx.data_ptr(); auto S = (unsigned long long*)st.data_ptr(); auto K = (unsigned*)sink.data_ptr();
  #define L(a, b) if (lanes == a && per == b) { gat<a, b><<<32, 256, 0, s>>>(P, I, S, K); return; }
  L(4, 1) L(4, 2) L(4, 4) L(4, 8) L(8, 1) L(8, 2) L(8, 4) L(8, 8)
}
"""
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("attn_mshr_probe_v1", cpp_sources="void run(torch::Tensor pool, torch::Tensor idx, torch::Tensor st, torch::Tensor sink, int64_t lanes, int64_t per);",
                cuda_sources=CUDA, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
dev = "cuda"
NSLOT = 80000
pool = torch.randint(0, 255, (NSLOT * 256,), dtype=torch.uint8, device=dev)
st = torch.zeros(64, dtype=torch.int64, device=dev); sink = torch.zeros(4, dtype=torch.int32, device=dev)
flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
print("lanes = 4 -> 64 B rows (one head's half row), lanes = 8 -> 128 B rows; requests per SM = 256 / lanes * per")
for lanes in (4, 8):
    for per in (1, 2, 4, 8):
        nreq = 256 // lanes * per
        idx = torch.randperm(NSLOT, device=dev)[: 32 * nreq].to(torch.int32)
        res = []
        for rep in range(15):
            flush.fill_(rep); torch.cuda.synchronize()
            m.run(pool, idx, st, sink, lanes, per); torch.cuda.synchronize()
            s = st.view(32, 2).cpu().double()
            res.append(float(((s[:, 1] - s[:, 0]) / 1000.0).median()))
        res.sort()
        print(f"row {16 * lanes:3d} B  requests/SM {nreq:4d}  bytes/SM {nreq * 16 * lanes:6d}: median per-CTA gather {res[len(res) // 2]:.3f} us (min {res[0]:.3f})")
