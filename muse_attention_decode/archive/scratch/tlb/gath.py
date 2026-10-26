# Cold-L2 random-row gather latency per CTA: R rows of 128 B (K and V) vs 64 B half rows, 16 or 32 CTAs (1 per SM).
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ void cpa(unsigned dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
template <int RB>   // row bytes gathered per K and V row (128 or 64)
__global__ void __launch_bounds__(128) gk(const int* idx, const unsigned char* kc, const unsigned char* vc, int rows, unsigned long long* out) {
  extern __shared__ __align__(16) unsigned char sm[];
  const int tid = threadIdx.x;
  __shared__ int sidx[512];
  for (int i = tid; i < rows; i += 128) sidx[i] = idx[blockIdx.x * rows + i];
  __syncthreads();
  unsigned long long t0 = gt();
  constexpr int TPR = RB / 16;            // threads per row
  const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);
  for (int r = tid / TPR; r < rows; r += 128 / TPR) {
    const long long off = (long long)sidx[r] * 128 + (tid % TPR) * 16;
    cpa(sbase + r * RB * 2 + (tid % TPR) * 16, kc + off);
    cpa(sbase + r * RB * 2 + RB + (tid % TPR) * 16, vc + off);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  unsigned long long t1 = gt();
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  unsigned long long t2 = gt();
  if (tid == 0) { out[blockIdx.x * 3] = t0; out[blockIdx.x * 3 + 1] = t1; out[blockIdx.x * 3 + 2] = t2; }
}
void run(torch::Tensor idx, torch::Tensor kc, torch::Tensor vc, int64_t rows, int64_t ctas, int64_t rb, torch::Tensor out) {
  auto o = reinterpret_cast<unsigned long long*>(out.data_ptr<int64_t>());
  size_t sm = rows * rb * 2;
  if (rb == 128) { cudaFuncSetAttribute(gk<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200000); gk<128><<<ctas, 128, sm>>>(idx.data_ptr<int>(), kc.data_ptr<unsigned char>(), vc.data_ptr<unsigned char>(), rows, o); }
  else { cudaFuncSetAttribute(gk<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200000); gk<64><<<ctas, 128, sm>>>(idx.data_ptr<int>(), kc.data_ptr<unsigned char>(), vc.data_ptr<unsigned char>(), rows, o); }
}
"""
m = load_inline("gath_t1", cpp_sources="void run(torch::Tensor idx, torch::Tensor kc, torch::Tensor vc, int64_t rows, int64_t ctas, int64_t rb, torch::Tensor out);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
N = 80008
kc = torch.randint(0, 255, (N * 128,), dtype=torch.uint8, device="cuda")
vc = torch.randint(0, 255, (N * 128,), dtype=torch.uint8, device="cuda")
B = torch.ones(384 << 20 >> 2, dtype=torch.float32, device="cuda")
out = torch.zeros(64 * 3, dtype=torch.int64, device="cuda")
for ctas, rows, rb in ((16, 128, 128), (16, 128, 64), (32, 128, 64), (32, 64, 128), (16, 64, 128), (16, 256, 128), (64, 64, 64), (8, 256, 128)):
    idx = torch.randperm(N, device="cuda")[: ctas * rows].to(torch.int32).contiguous()
    res = []
    for rep in range(9):
        B.sum(); torch.cuda.synchronize()
        m.run(idx, kc, vc, rows, ctas, rb, out); torch.cuda.synchronize()
        o = out[: ctas * 3].view(ctas, 3).cpu()
        t0 = o[:, 0].min()
        res.append(((o[:, 1] - o[:, 0]).double().median().item() / 1000, ((o[:, 2] - t0).double().max().item()) / 1000, ((o[:, 2] - o[:, 0]).double().median().item()) / 1000))
    res = res[2:]
    med = [sorted(r[i] for r in res)[len(res) // 2] for i in range(3)]
    print(f"ctas {ctas:3d} rows {rows:4d} x {rb:3d} B (K+V {ctas * rows * rb * 2 / 1024:6.0f} KB, {rows * rb * 2 / 1024:5.1f} KB/CTA): issue {med[0]:.2f} us, landed (per CTA median) {med[2]:.2f} us, all {med[1]:.2f} us")
