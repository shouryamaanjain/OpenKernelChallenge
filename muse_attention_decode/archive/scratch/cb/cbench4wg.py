# 4 one-head consumer warpgroups (512 threads, <= 128 regs): WG (h, par): head h, tiles par, par + 2, ...
# vs the 2 two-head warpgroup layout. Same static smem tiles; real sink on P. Prints per-tile clk.
import torch, sys, re
from torch.utils.cpp_extension import load_inline
src_all = open("/work/muse_attention_decode/sub_v140.py").read()
cuda = src_all[src_all.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
helpers = cuda[:cuda.index("template <int L, int STAGES, bool TCM>")]
kern = r'''
constexpr int CB_NK = 8, CB_NV = 4;
constexpr int KTB = 64 * 64, VTB = 72 * 64;
template <int MODE>
__global__ void __launch_bounds__(512, 1) cb4(int ntiles, float* outp, int64_t* clk) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* Q8 = smem;
  uint8_t* kring = smem + 2 * KTB;
  uint8_t* vt = kring + CB_NK * 2 * KTB;
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  for (int i = tid; i < (2 * KTB + CB_NK * 2 * KTB + CB_NV * 2 * VTB) / 4; i += 512) {
    uint32_t h = (uint32_t)i * 2654435761u ^ (blockIdx.x * 40503u);
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    reinterpret_cast<uint32_t*>(smem)[i] = h & 0xB7B7B7B7u;
  }
  __syncthreads();
  for (int k = tid; k < CB_NV * 2 * 32; k += 512)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VTB + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();
  const uint32_t kring_u = smem_u32(kring), vt_u = smem_u32(vt);
  const int w = __shfl_sync(0xffffffffu, wg, 0);
  const int h = w >> 1, par = w & 1;   // head, tile parity
  const float cs = 0.125f * 5.47f * 1.4426950408889634f;
  long long c0 = clock64();
  uint32_t sink = 0;
  const uint64_t dq = desc_sw64(smem_u32(Q8 + h * KTB));
  float o[36];
  #pragma unroll
  for (int i = 0; i < 36; i++) o[i] = 0.f;
  float m[2] = {-INFINITY, -INFINITY};
  float s[32];
  uint32_t p[2][4];
  auto issue_qk = [&](int it) {
    const uint32_t ka = kring_u + (it % CB_NK) * 2 * KTB + h * KTB;
    const uint64_t dk = desc_sw64(ka);
    fence_f(s);
    wg_fence();
    wgmma_ss_n64(s, dq, dk, 0);
    wgmma_ss_n64(s, dq + 2, dk + 2, 1);
  };
  auto issue_pv = [&](int it) {
    fence_u4(p[0]); fence_u4(p[1]);
    fence_f(o);
    wg_fence();
    const uint64_t dv = desc_sw64(vt_u + (it % CB_NV) * 2 * VTB + h * VTB);
    wgmma_n72(o, p[0], dv);
    wgmma_n72(o, p[1], dv + 2);
  };
  issue_qk(par);
  wg_commit();
  wg_wait0();
  #pragma unroll 1
  for (int it = par; it < ntiles; it += 2) {
    fence_f(s);
    float mx[2];
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      float a0 = fmaxf(s[2 * hf], s[2 * hf + 1]), a1 = fmaxf(s[4 + 2 * hf], s[4 + 2 * hf + 1]);
      #pragma unroll
      for (int i = 2; i < 8; i += 2) {
        a0 = fmaxf(a0, fmaxf(s[4 * i + 2 * hf], s[4 * i + 2 * hf + 1]));
        a1 = fmaxf(a1, fmaxf(s[4 * i + 4 + 2 * hf], s[4 * i + 4 + 2 * hf + 1]));
      }
      mx[hf] = fmaxf(a0, a1);
    }
    #pragma unroll
    for (int k = 0; k < 2; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 1));
    #pragma unroll
    for (int k = 0; k < 2; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 2));
    float al[2], nm[2];
    #pragma unroll
    for (int k = 0; k < 2; k++) {
      const float mn = fmaxf(m[k], mx[k] * cs);
      al[k] = (mn == m[k]) ? 1.f : ex2(m[k] - mn);
      m[k] = mn;
      nm[k] = (mn == -INFINITY) ? 0.f : OFFSET - mn;
    }
    float e[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) e[i] = ex2(fmaf(s[i], cs, (i & 2) ? nm[1] : nm[0]));
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const float* d = e + 16 * kk;
      p[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]);
      p[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);
      p[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]);
      p[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);
      #pragma unroll
      for (int q = 0; q < 4; q++) sink += p[kk][q];
    }
    if (__any_sync(0xffffffffu, al[0] != 1.f || al[1] != 1.f)) {
      #pragma unroll
      for (int i = 0; i < 9; i++) { o[4 * i] *= al[0]; o[4 * i + 1] *= al[0]; o[4 * i + 2] *= al[1]; o[4 * i + 3] *= al[1]; }
    }
    issue_pv(it);
    issue_qk(it + 2);
    wg_commit();
    wg_wait0();
    fence_f(o); fence_f(s);
    fence_u4(p[0]); fence_u4(p[1]);
  }
  long long c1 = clock64();
  float acc = 0.f;
  #pragma unroll
  for (int i = 0; i < 36; i++) acc += o[i];
  outp[blockIdx.x * 512 + tid] = acc + (float)(sink & 0xff);
  if (wtid == 0) clk[blockIdx.x * 4 + w] = c1 - c0;
}
}
void run(torch::Tensor out, torch::Tensor clk, int64_t mode, int64_t ntiles) {
  const int smem = 2 * KTB + CB_NK * 2 * KTB + CB_NV * 2 * VTB;
  cudaFuncSetAttribute(cb4<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cb4<0><<<132, 512, smem>>>((int)ntiles, out.data_ptr<float>(), clk.data_ptr<int64_t>());
  cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) printf("launch error: %s\n", cudaGetErrorString(e));
}
'''
src = "#include <torch/extension.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n" + helpers + kern
m = load_inline("cb4wg_v1", cpp_sources="void run(torch::Tensor out, torch::Tensor clk, int64_t mode, int64_t ntiles);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas", "-v"], verbose=False)
out = torch.zeros(132 * 512, device="cuda")
clk = torch.zeros(132 * 4, dtype=torch.int64, device="cuda")
NT = 168
m.run(out, clk, 0, NT); torch.cuda.synchronize()
ts = []
for r in range(5):
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record(); m.run(out, clk, 0, NT); e1.record(); torch.cuda.synchronize()
    ts.append(e0.elapsed_time(e1) * 1e3)
c = clk.float()
print(f"4 one-head WGs: kernel {min(ts):7.1f} us   per-WG-iter {c.mean().item() / (NT / 2):7.0f} clk   per tile (both heads) {c.mean().item() / (NT / 2) / 2:7.0f} clk")
