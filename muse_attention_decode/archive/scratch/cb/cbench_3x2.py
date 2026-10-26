# 3 consumer WGs, each both heads of tiles w, w+3, ... (f16 S + LLX2 softmax_h), vs 4 one-head WGs. Static or
# transposed V^T (MODE & 1: each WG transposes both heads' V of its tile into private V^T buffers).
import torch, sys
from torch.utils.cpp_extension import load_inline
src_all = open("/work/muse_attention_decode/sub_v178.py").read()
cuda = src_all[src_all.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
helpers = cuda[:cuda.index("template <int L, int STAGES, bool TCM>")]
kern = r'''
constexpr int CB_NK = 9;
constexpr int KTB = 64 * 64, VTB = 72 * 64;
template <int MODE>
__global__ void __launch_bounds__(384, 1) cb3(int ntiles, float* outp, int64_t* clk) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* Q8 = smem;                               // [2][64][64]
  uint8_t* kring = smem + 2 * KTB;                  // [CB_NK][2 heads][K 64x64]
  uint8_t* vland = kring + CB_NK * 2 * KTB;         // [CB_NK][2 heads][V 64x64]
  uint8_t* vtp = vland + CB_NK * 2 * KTB;           // [3 WGs][2 heads][72][64]
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  const int total = (2 * KTB + 2 * CB_NK * 2 * KTB + 6 * VTB) / 4;
  for (int i = tid; i < total; i += 384) {
    uint32_t hsh = (uint32_t)i * 2654435761u ^ (blockIdx.x * 40503u);
    hsh ^= hsh >> 13; hsh *= 0x5bd1e995u; hsh ^= hsh >> 15;
    reinterpret_cast<uint32_t*>(smem)[i] = hsh & 0xB7B7B7B7u;
  }
  __syncthreads();
  for (int k = tid; k < 6 * 32; k += 384)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * VTB + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();
  const int w = __shfl_sync(0xffffffffu, wg, 0);
  const uint32_t kring_u = smem_u32(kring), vland_u = smem_u32(vland), vtw = smem_u32(vtp) + w * 2 * VTB;
  const float cs = 0.125f * 5.47f * 1.4426950408889634f;
  const float cs8 = 8.f * cs;
  const uint32_t a8 = f16x2(cs8, cs8);
  uint32_t ldo[2], sto[2];
  #pragma unroll
  for (int ui = 0; ui < 2; ui++) {
    const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
    const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
    ldo[ui] = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
    const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
    sto[ui] = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
  }
  long long c0 = clock64();
  uint32_t sink = 0;
  const uint64_t dq0 = desc_sw64(smem_u32(Q8)), dq1 = desc_sw64(smem_u32(Q8 + KTB));
  float o0[36], o1[36];
  #pragma unroll
  for (int i = 0; i < 36; i++) { o0[i] = 0.f; o1[i] = 0.f; }
  float R0[2] = {-320.f, -320.f}, R1[2] = {-320.f, -320.f};
  uint32_t s0[16], s1[16];
  uint32_t p0[2][4], p1[2][4];
  auto issue_qk = [&](int it) {
    const uint32_t ka = kring_u + (it % CB_NK) * 2 * KTB;
    const uint64_t dk0 = desc_sw64(ka), dk1 = desc_sw64(ka + KTB);
    fence_u16(s0); fence_u16(s1);
    wg_fence();
    wgmma_ss_n64h(s0, dq0, dk0, 0); wgmma_ss_n64h(s0, dq0 + 2, dk0 + 2, 1);
    wgmma_ss_n64h(s1, dq1, dk1, 0); wgmma_ss_n64h(s1, dq1 + 2, dk1 + 2, 1);
  };
  issue_qk(w);
  wg_commit();
  wg_wait0();
  #pragma unroll 1
  for (int it = w; it < ntiles; it += 3) {
    if (MODE & 1) {
      #pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const uint32_t sV = vland_u + (it % CB_NK) * 2 * KTB + hh * KTB;
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + ldo[ui]));
          const uint32_t e0 = __byte_perm(r0, r1, 0x6420), oo0 = __byte_perm(r0, r1, 0x7531);
          const uint32_t e1 = __byte_perm(r2, r3, 0x6420), oo1 = __byte_perm(r2, r3, 0x7531);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(vtw + hh * VTB + sto[ui]), "r"(e0), "r"(oo0), "r"(e1), "r"(oo1) : "memory");
        }
      }
    }
    fence_u16(s0); fence_u16(s1);
    float al0[2], al1[2];
    softmax_h(s0, R0, cs8, a8, p0, al0);
    softmax_h(s1, R1, cs8, a8, p1, al1);
    #pragma unroll
    for (int kk = 0; kk < 2; kk++)
      #pragma unroll
      for (int q = 0; q < 4; q++) sink += p0[kk][q] ^ p1[kk][q];
    if (__any_sync(0xffffffffu, al0[0] != 1.f || al0[1] != 1.f || al1[0] != 1.f || al1[1] != 1.f)) {
      #pragma unroll
      for (int i = 0; i < 9; i++) {
        o0[4 * i] *= al0[0]; o0[4 * i + 1] *= al0[0]; o0[4 * i + 2] *= al0[1]; o0[4 * i + 3] *= al0[1];
        o1[4 * i] *= al1[0]; o1[4 * i + 1] *= al1[0]; o1[4 * i + 2] *= al1[1]; o1[4 * i + 3] *= al1[1];
      }
    }
    if (MODE & 1) { fence_async_smem(); named_bar(1 + w, 128); }
    fence_u4(p0[0]); fence_u4(p0[1]); fence_u4(p1[0]); fence_u4(p1[1]);
    fence_f(o0); fence_f(o1);
    wg_fence();
    const uint64_t dv0 = desc_sw64(vtw), dv1 = desc_sw64(vtw + VTB);
    wgmma_n72(o0, p0[0], dv0); wgmma_n72(o0, p0[1], dv0 + 2);
    wgmma_n72(o1, p1[0], dv1); wgmma_n72(o1, p1[1], dv1 + 2);
    issue_qk(it + 3);
    wg_commit();
    wg_wait0();
    fence_f(o0); fence_f(o1); fence_u16(s0); fence_u16(s1);
    fence_u4(p0[0]); fence_u4(p0[1]); fence_u4(p1[0]); fence_u4(p1[1]);
  }
  long long c1 = clock64();
  float acc = 0.f;
  #pragma unroll
  for (int i = 0; i < 36; i++) acc += o0[i] + o1[i];
  outp[blockIdx.x * 384 + tid] = acc + (float)(sink & 0xff);
  if (wtid == 0) clk[blockIdx.x * 4 + w] = c1 - c0;
}
}
void run(torch::Tensor out, torch::Tensor clk, int64_t mode, int64_t ntiles) {
  const int smem = 2 * KTB + 2 * CB_NK * 2 * KTB + 6 * VTB;
  switch (mode) {
#define CC(M) case M: cudaFuncSetAttribute(cb3<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); cb3<M><<<132, 384, smem>>>((int)ntiles, out.data_ptr<float>(), clk.data_ptr<int64_t>()); break;
    CC(0) CC(1)
  }
  cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) printf("launch error: %s\n", cudaGetErrorString(e));
}
'''
src = "#include <torch/extension.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n" + helpers + kern
m = load_inline("cb_3x2_v1", cpp_sources="void run(torch::Tensor out, torch::Tensor clk, int64_t mode, int64_t ntiles);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas", "-v"], verbose=False)
out = torch.zeros(132 * 384, device="cuda")
clk = torch.zeros(132 * 4, dtype=torch.int64, device="cuda")
NT = 168
for mode in (0, 1):
    m.run(out, clk, mode, NT); torch.cuda.synchronize()
    ts = []
    for r in range(5):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); m.run(out, clk, mode, NT); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    c = clk.view(132, 4)[:, :3].float()
    iters = NT / 3
    print(f"3 WGs x 2 heads mode {mode} ({'transpose' if mode & 1 else 'static V^T'}): kernel {min(ts):7.1f} us  per-WG-iter {c.mean().item() / iters:6.0f} clk  per tile {c.mean().item() / iters / 3:6.0f} clk", flush=True)
