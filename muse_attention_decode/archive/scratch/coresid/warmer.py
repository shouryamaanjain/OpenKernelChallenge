# Code-warmer concept test. Cold code: a 256 KB straight-line evictor kernel on every SM + a 128 MB L2 flush, then the test
# kernel: 8 "real" warps do a 3-load dependent chain (cold DRAM) and then run a ~24 KB straight-line "post" region (a __noinline__
# function); optional warp 8 (the warmer) runs the same post() at entry on dummy data (no loads), so the region's instruction
# lines are fetched during the real warps' data wait. Measure the real warps' end time (globaltimer) per mode:
# mode 0: cold, no warmer | 1: cold + warmer | 2: warm code (no evictor), no warmer.
import os, torch
from torch.utils.cpp_extension import load_inline
CUDA = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __noinline__ float post(float x, float y) {
  #pragma unroll
  for (int i = 0; i < 1500; i++) { x = fmaf(x, 1.0000001f, y); y = fmaf(y, 0.9999999f, x * 1e-7f); }
  return x + y;
}
__global__ void __launch_bounds__(288, 1) testk(const int* chain, float* out, unsigned long long* st, int warmer) {
  const int tid = threadIdx.x, warp = tid >> 5;
  const unsigned long long t0 = gt();
  if (warp == 8) {   // the warmer (only launched when warmer != 0)
    const float r = post(1.0f + tid * 1e-3f, 0.5f);
    if (r == 12345.f) out[0] = r;
    return;
  }
  const int a = __ldg(chain + blockIdx.x * 64);         // cold load 1
  const int b = __ldg(chain + 1024 + (a & 1023));       // dependent 2
  const int c = __ldg(chain + 2048 + (b & 1023));       // dependent 3
  const unsigned long long t1 = gt();
  const float r = post((float)c + tid, (float)a);
  const unsigned long long t2 = gt();
  if (tid == 0) { st[3 * blockIdx.x] = t0; st[3 * blockIdx.x + 1] = t1; st[3 * blockIdx.x + 2] = t2; }
  if (r == 12345.f) out[1] = r;
}
__global__ void evictor(float* o) {
  float x = threadIdx.x * 1e-3f, y = 0.5f;
  #pragma unroll
  for (int i = 0; i < 8192; i++) { x = fmaf(x, 1.0000001f, y); y = fmaf(y, 0.9999999f, x * 1e-7f); }
  if (x == 1234.f) o[0] = x + y;
}
void run(torch::Tensor chain, torch::Tensor out, torch::Tensor st, int64_t warmer) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  testk<<<32, warmer ? 288 : 256, 0, s>>>((const int*)chain.data_ptr(), (float*)out.data_ptr(), (unsigned long long*)st.data_ptr(), (int)warmer);
}
void evict(torch::Tensor out) { evictor<<<264, 128, 0, at::cuda::getCurrentCUDAStream()>>>((float*)out.data_ptr()); }
"""
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("attn_warmer_probe_v1", cpp_sources="void run(torch::Tensor chain, torch::Tensor out, torch::Tensor st, int64_t warmer); void evict(torch::Tensor out);",
                cuda_sources=CUDA, functions=["run", "evict"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
dev = "cuda"
chain = torch.randint(0, 1 << 20, (4096,), dtype=torch.int32, device=dev)
out = torch.zeros(4, dtype=torch.float32, device=dev)
st = torch.zeros(3 * 32, dtype=torch.int64, device=dev)
flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
for mode in (0, 1, 2, 0, 1, 2):
    res = []
    for rep in range(20):
        if mode != 2: m.evict(out)
        flush.fill_(rep); torch.cuda.synchronize()
        m.run(chain, out, st, 1 if mode == 1 else 0); torch.cuda.synchronize()
        s = st.view(32, 3).cpu().double()
        res.append((float(((s[:, 1] - s[:, 0]) / 1000.0).median()), float(((s[:, 2] - s[:, 0]) / 1000.0).median()), float(((s[:, 2] - s[:, 0]) / 1000.0).max())))
    res.sort(key=lambda r: r[1])
    r = res[len(res) // 2]
    print(f"mode {mode} ({['cold', 'cold+warmer', 'warm'][mode]}): chain landed {r[0]:.2f} | post done p50 {r[1]:.2f} max {r[2]:.2f} us (per CTA, from its start)")
