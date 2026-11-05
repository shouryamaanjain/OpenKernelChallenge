"""Routing count at bs 256 (2048 ids, 32 local experts, J256-like skew): match_any-aggregated shared atomics (the
kernel's) vs one shared atomic per id. One CTA of 384 threads per SM, warm code (2nd launch), clock64 per CTA.
usage: python bench/cntbench.py"""
import os, fcntl, sys
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
CU = r'''
#include <torch/extension.h>
#include <stdint.h>
template <int MODE>
__global__ void __launch_bounds__(384, 1) k(const int* ids, int npairs, int* out, long long* cyc) {
  __shared__ unsigned char eid[4096];
  __shared__ int cnt[32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int idv[8];
#pragma unroll
  for (int u = 0; u < 8; u++) { const int i = tid + u * 384; idv[u] = i < npairs ? ids[i] : 0; }
  if (tid < 32) cnt[tid] = 0;
  __syncthreads();
  const long long t0 = clock64();
  if (MODE == 0) {  // the kernel: ids -> smem, barrier, match_any per 32 ids, one atomic per distinct expert
#pragma unroll
    for (int u = 0; u < 8; u++) { const int i = tid + u * 384; if (i < npairs) eid[i] = (unsigned)idv[u] < 32u ? (unsigned char)idv[u] : 32; }
    __syncthreads();
#pragma unroll 1
    for (int b = warp * 32; b < npairs; b += 384) {
      const int i = b + lane;
      const int e = i < npairs ? eid[i] : 32;
      const unsigned m = __match_any_sync(0xffffffffu, e);
      if (e < 32 && lane == __ffs(m) - 1) atomicAdd(&cnt[e], __popc(m));
    }
  } else if (MODE == 1) {  // one shared atomic per id, straight from registers
#pragma unroll
    for (int u = 0; u < 8; u++) { const int i = tid + u * 384; if (i < npairs && (unsigned)idv[u] < 32u) atomicAdd(&cnt[idv[u]], 1); }
  } else if (MODE == 3) {  // as MODE 0, match_any emulated by 6 ballots (e <= 32)
#pragma unroll
    for (int u = 0; u < 8; u++) { const int i = tid + u * 384; if (i < npairs) eid[i] = (unsigned)idv[u] < 32u ? (unsigned char)idv[u] : 32; }
    __syncthreads();
#pragma unroll 1
    for (int b = warp * 32; b < npairs; b += 384) {
      const int i = b + lane;
      const int e = i < npairs ? eid[i] : 32;
      unsigned m = 0xffffffffu;
#pragma unroll
      for (int bt = 0; bt < 6; bt++) { const unsigned bb = __ballot_sync(0xffffffffu, (e >> bt) & 1); m &= ((e >> bt) & 1) ? bb : ~bb; }
      if (e < 32 && lane == __ffs(m) - 1) atomicAdd(&cnt[e], __popc(m));
    }
  } else {  // match_any straight from registers (no smem round trip / barrier)
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const int i = tid + u * 384;
      const int e = i < npairs && (unsigned)idv[u] < 32u ? idv[u] : 32;
      const unsigned m = __match_any_sync(0xffffffffu, e);
      if (e < 32 && lane == __ffs(m) - 1) atomicAdd(&cnt[e], __popc(m));
    }
  }
  __syncthreads();
  const long long t1 = clock64();
  if (tid < 32) out[blockIdx.x * 32 + tid] = cnt[tid];
  if (tid == 0) cyc[blockIdx.x] = t1 - t0;
}
torch::Tensor run(torch::Tensor ids, int64_t mode) {
  auto out = torch::zeros({132 * 32}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  auto cyc = torch::zeros({132}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  const int n = ids.numel();
  if (mode == 0) k<0><<<132, 384>>>((const int*)ids.data_ptr(), n, (int*)out.data_ptr(), (long long*)cyc.data_ptr());
  if (mode == 1) k<1><<<132, 384>>>((const int*)ids.data_ptr(), n, (int*)out.data_ptr(), (long long*)cyc.data_ptr());
  if (mode == 3) k<3><<<132, 384>>>((const int*)ids.data_ptr(), n, (int*)out.data_ptr(), (long long*)cyc.data_ptr());
  if (mode == 2) k<2><<<132, 384>>>((const int*)ids.data_ptr(), n, (int*)out.data_ptr(), (long long*)cyc.data_ptr());
  return torch::cat({out.view({132, 32}).select(0, 0).to(torch::kInt64), cyc});
}
'''
m = load_inline('cntbench3', 'torch::Tensor run(torch::Tensor ids, int64_t mode);', cuda_sources=[CU], functions=['run'],
                verbose=False, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for bs, seed in ((256, 20059), (32, 20276)):
    d = ref.generate_input(bs=bs, sharding='ep8', seed=seed, device='cuda')
    ids = d['topk_ids'].flatten().contiguous()
    res = {}
    for mode in (0, 1, 2, 3):
        m.run(ids, mode); torch.cuda.synchronize()
        r = m.run(ids, mode); torch.cuda.synchronize()
        cnts, cyc = r[:32], r[32:]
        res[mode] = (cnts, cyc.double().median().item())
    assert all(torch.equal(res[0][0], res[k][0]) for k in (1, 2, 3))
    print(f"bs {bs}: match_any via smem {res[0][1]:6.0f} cyc | one atomic per id {res[1][1]:6.0f} | match_any from registers {res[2][1]:6.0f} | 6-ballot match via smem {res[3][1]:6.0f} (warm code)", flush=True)
