# v1f tail protocol cost: 120 CTAs (clusters of 4, 512 thr) each store a 64 x 65 fp32 partial (plain st.global.v4), fence +
# atom.add.release on a per-head counter, poll (ld.acquire) until the head's 60 CTAs arrived, then CTA c sums row c (and c+60
# for c < 4) over the head's 60 partials and stores 64 bf16. Timed with globaltimer from the earliest CTA start; cold L2 between
# reps (a 128 MB memset). Compare with the current tail (~3.5 us local H100 after the slowest warpgroup's loop end).
import os, torch
from torch.utils.cpp_extension import load_inline
CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void __launch_bounds__(512, 1) gbtail(float* part, int* ctr, __nv_bfloat16* out, unsigned long long* st, int skew_ns) {
  const int cid = blockIdx.x, head = cid / 60, c = cid % 60, tid = threadIdx.x;
  const unsigned long long t0 = gt();
  if (skew_ns > 0) { const unsigned long long s = (unsigned long long)((cid * 7919) % 1000) * skew_ns / 1000; while (gt() - t0 < s) { } }
  const unsigned long long t1 = gt();
  // 1. plain stores of this CTA's partial: 64 rows x 65 floats (+pad to 68) = 4352 floats -> 1088 float4, 512 threads
  float* mine = part + ((size_t)head * 60 + c) * 64 * 68;
  for (int i = tid; i < 64 * 17; i += 512) { float4 v = make_float4(1.f + c, 2.f, 3.f, (float)(i & 7)); reinterpret_cast<float4*>(mine)[i] = v; }
  __syncthreads();
  int target = 0;
  if (tid == 0) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    int r; asm volatile("atom.add.release.gpu.s32 %0, [%1], 1;" : "=r"(r) : "l"(ctr + head * 32) : "memory");
    target = (r / 60 + 1) * 60;
    int v; do { asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(ctr + head * 32) : "memory"); } while (v < target);
  }
  __syncthreads();
  const unsigned long long t2 = gt();
  // 2. CTA c finalizes row c (and c + 60 for c < 4) in ONE pass: thread -> (partial p = tid >> 4 (+32), float4 q = tid & 15),
  // all loads issued before any use (2 per thread per row), then a 32 x 16 smem reduction
  __shared__ float4 red[32][16];
  for (int rr = 0; rr < (c < 4 ? 2 : 1); rr++) {
    const int row = rr ? c + 60 : c;
    const int p0 = tid >> 4, q = tid & 15;
    const float* base = part + (size_t)head * 60 * 64 * 68 + row * 68;
    const float4 v0 = reinterpret_cast<const float4*>(base + (size_t)p0 * 64 * 68)[q];
    const float4 v1 = (p0 + 32 < 60) ? reinterpret_cast<const float4*>(base + (size_t)(p0 + 32) * 64 * 68)[q] : make_float4(0.f, 0.f, 0.f, 0.f);
    red[p0][q] = make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w);
    __syncthreads();
    if (tid < 16) {
      float4 s = red[0][tid];
      #pragma unroll 8
      for (int k = 1; k < 32; k++) { s.x += red[k][tid].x; s.y += red[k][tid].y; s.z += red[k][tid].z; s.w += red[k][tid].w; }
      __nv_bfloat162 a = __floats2bfloat162_rn(s.x, s.y), b = __floats2bfloat162_rn(s.z, s.w);
      uint2 o; o.x = *reinterpret_cast<unsigned*>(&a); o.y = *reinterpret_cast<unsigned*>(&b);
      reinterpret_cast<uint2*>(out + ((size_t)head * 64 + row) * 64)[tid] = o;
    }
    __syncthreads();
  }
  const unsigned long long t3 = gt();
  if (tid == 0) { st[4 * cid] = t0; st[4 * cid + 1] = t1; st[4 * cid + 2] = t2; st[4 * cid + 3] = t3; }
}
void run(torch::Tensor part, torch::Tensor ctr, torch::Tensor out, torch::Tensor st, int64_t skew) {
  cudaLaunchConfig_t l = {}; l.gridDim = dim3(120); l.blockDim = dim3(512); l.dynamicSmemBytes = 0; l.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute a[1]; a[0].id = cudaLaunchAttributeClusterDimension; a[0].val.clusterDim.x = 4; a[0].val.clusterDim.y = 1; a[0].val.clusterDim.z = 1;
  l.attrs = a; l.numAttrs = 1;
  cudaLaunchKernelEx(&l, gbtail, (float*)part.data_ptr(), (int*)ctr.data_ptr(), (__nv_bfloat16*)out.data_ptr(), (unsigned long long*)st.data_ptr(), (int)skew);
}
"""
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("attn_gbtail_probe_v2", cpp_sources="void run(torch::Tensor part, torch::Tensor ctr, torch::Tensor out, torch::Tensor st, int64_t skew);",
                cuda_sources=CUDA, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
dev = "cuda"
part = torch.zeros(2 * 60 * 64 * 68, dtype=torch.float32, device=dev)
ctr = torch.zeros(64, dtype=torch.int32, device=dev)
out = torch.zeros(2 * 64 * 64, dtype=torch.bfloat16, device=dev)
st = torch.zeros(4 * 120, dtype=torch.int64, device=dev)
flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
for skew in (0, 800):
    res = []
    for rep in range(12):
        flush.fill_(rep)
        torch.cuda.synchronize()
        m.run(part, ctr, out, st, skew)
        torch.cuda.synchronize()
        s = st.view(120, 4).cpu().double()
        t0 = s[:, 0].min()
        last_arrive_ready = s[:, 1].max()          # the slowest CTA is ready to store (skew emulates loop-end spread)
        res.append(((s[:, 3].max() - last_arrive_ready) / 1000.0, (s[:, 2].max() - last_arrive_ready) / 1000.0))
    res.sort()
    print(f"skew {skew} ns: tail after the slowest CTA's start (us): median total {res[len(res)//2][0]:.2f} | barrier released {res[len(res)//2][1]:.2f} | min/max total {res[0][0]:.2f}/{res[-1][0]:.2f}")
print("check", float(out[0, 0] if out.dim() > 1 else out[0]))
