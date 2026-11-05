"""Cost of a predicated second mma.sync per decoded word (A16P: one decode loop for 8- and 16-column A units):
the kernel's stage_mma vs the same loop with `if (two) mma(acc1, ..., bq1)` (two false / true at run time), 8 warps.
usage: python bench/a16pred.py"""
import os, fcntl
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
from torch.utils.cpp_extension import load_inline
src = open('/work/muse_moe_w4a16/bench/aproto.py').read()
dev = src[src.index("CU = r'''") + 9:src.index("__device__ __forceinline__ void mbar_init")]
CU = dev + r'''
__device__ __forceinline__ void stage_mma16p(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                             const uint4 (&bq1)[8][2], float (&acc0)[4], float (&acc1)[4], bool two) {
  const unsigned char* piece = st_smem + warp * 4 * GRAN;
#pragma unroll
  for (int G = 0; G < 4; G++) {
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        const uint4& b1 = bq1[j][s >> 1];
        mma16816(acc0, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
        if (two) mma16816(acc1, a0, a1, a2, a3, (s & 1) ? b1.z : b1.x, (s & 1) ? b1.w : b1.y);
      }
    }
  }
}
template <int MODE>
__global__ void __launch_bounds__(256, 1) k(const uint4* src, float* out, long long* cyc, int iters, int two_) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < 2 * STAGE / 16; i += blockDim.x) reinterpret_cast<uint4*>(sm)[i] = src[i];
  for (int i = tid; i < 64; i += blockDim.x) { unsigned char* g = sm + (i >> 5) * STAGE + (i & 31) * GRAN + 1024; for (int b = 0; b < 128; b++) g[b] = 0x40; }
  uint4 bq[8][2], bq1[8][2];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    bq[j][0] = make_uint4(0x3f803f80u + lane, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u); bq[j][1] = bq[j][0];
    bq1[j][0] = make_uint4(0x3f803f80u, 0x3f803f80u + lane, 0x3f803f80u, 0x3f803f80u); bq1[j][1] = bq1[j][0];
  }
  __syncthreads();
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
  const bool two = two_ != 0;
  const long long t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; it++) {
    if (MODE == 0) stage_mma(sm + (it & 1) * STAGE, warp & 7, lane, bq, acc);
    else stage_mma16p(sm + (it & 1) * STAGE, warp & 7, lane, bq, bq1, acc, acc1, two);
  }
  const long long t1 = clock64();
  out[blockIdx.x * blockDim.x + tid] = acc[0] + acc[1] + acc[2] + acc[3] + acc1[0] + acc1[3];
  if (tid == 0) cyc[blockIdx.x] = t1 - t0;
}
torch::Tensor run(torch::Tensor src, int64_t mode, int64_t iters, int64_t two) {
  auto o = torch::zeros({132 * 256}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  auto c = torch::zeros({132}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  const uint4* s = (const uint4*)src.data_ptr();
  if (mode == 0) { cudaFuncSetAttribute(k<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * STAGE); k<0><<<132, 256, 2 * STAGE>>>(s, (float*)o.data_ptr(), (long long*)c.data_ptr(), iters, two); }
  else { cudaFuncSetAttribute(k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * STAGE); k<1><<<132, 256, 2 * STAGE>>>(s, (float*)o.data_ptr(), (long long*)c.data_ptr(), iters, two); }
  return c;
}
'''
m = load_inline('a16pred1', 'torch::Tensor run(torch::Tensor src, int64_t mode, int64_t iters, int64_t two);', cuda_sources=[CU],
                functions=['run'], verbose=False, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math'])
src = torch.randint(0, 2**31 - 1, (2 * 36864 // 4,), dtype=torch.int64, device='cuda').to(torch.int32)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
IT = 3000
for mode, two, nm in ((0, 0, 'stage_mma (A8)'), (1, 0, 'A16P, two = false'), (1, 1, 'A16P, two = true')):
    vals = []
    for _ in range(5):
        c = m.run(src, mode, IT, two); torch.cuda.synchronize()
        vals.append(c.double().median().item() / IT)
    v = sorted(vals)[2]
    print(f"{nm:20s}: {v:6.0f} cycles per call (= per 36 KB unit) -> {v / 64:5.2f} cycles per warp-word per SMSP", flush=True)
