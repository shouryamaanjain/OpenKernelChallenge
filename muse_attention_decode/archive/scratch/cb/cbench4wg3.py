# 4 one-head consumer warpgroups (512 threads, <= 128 regs): WG (h, par): head h, tiles par, par + 2, ...
# vs the 2 two-head warpgroup layout. Same static smem tiles; real sink on P. Prints per-tile clk.
import torch, sys, re
from torch.utils.cpp_extension import load_inline
src_all = open("/work/muse_attention_decode/sub_v140.py").read()
cuda = src_all[src_all.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
helpers = cuda[:cuda.index("template <int L, int STAGES, bool TCM>")]
kern = r'''

// 2^y on the FMA pipe (no MUFU): round y to an integer with the 1.5*2^23 trick, degree-2 minimax 2^f on [-0.5, 0.5]
// (max rel error 1.7e-3, far below the e4m3 step of P), exponent added with one shift-add.
DEVI float ex2_sw(float y) {
  y = fmaxf(y, -127.f);
  const float t = y + 12582912.f;
  const float f = y - (t - 12582912.f);
  const float p = fmaf(fmaf(0.2384273458661399f, f, 0.7034460305407311f), f, 1.0004430982468795f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
}
constexpr int CB_NK = 8, CB_NV = 4;
constexpr int KTB = 64 * 64, VTB = 72 * 64;
template <int MODE>
__global__ void __launch_bounds__(512, 1) cb4(int ntiles, float* outp, int64_t* clk) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* Q8 = smem;
  uint8_t* kring = smem + 2 * KTB;
  uint8_t* vt = kring + CB_NK * 2 * KTB;
  uint8_t* vland = vt + CB_NV * 2 * VTB;      // [CB_NK][2][64][64] landed V
  uint8_t* vtp = vland + CB_NK * 2 * KTB;     // [4 WG][72][64] private V^T
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  for (int i = tid; i < (2 * KTB + CB_NK * 2 * KTB + CB_NV * 2 * VTB + CB_NK * 2 * KTB) / 4; i += 512) {
    uint32_t h = (uint32_t)i * 2654435761u ^ (blockIdx.x * 40503u);
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    reinterpret_cast<uint32_t*>(smem)[i] = h & 0xB7B7B7B7u;
  }
  __syncthreads();
  for (int k = tid; k < CB_NV * 2 * 32; k += 512)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VTB + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  for (int k = tid; k < 4 * 32; k += 512)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * VTB + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();
  const uint32_t kring_u = smem_u32(kring), vt_u = smem_u32(vt);
  const int w = __shfl_sync(0xffffffffu, wg, 0);
  const int h = w >> 1, par = w & 1;   // head, tile parity
  const float cs = 0.125f * 5.47f * 1.4426950408889634f;
  uint32_t ldo[2], sto[2];
  #pragma unroll
  for (int ui = 0; ui < 2; ui++) {
    const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
    const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
    ldo[ui] = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
    const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
    sto[ui] = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
  }
  const uint32_t vland_u = smem_u32(vland), vtp_u = smem_u32(vtp + w * VTB);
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
    const uint64_t dv = MODE == 1 ? desc_sw64(vtp_u) : desc_sw64(vt_u + (it % CB_NV) * 2 * VTB + h * VTB);
    wgmma_n72(o, p[0], dv);
    wgmma_n72(o, p[1], dv + 2);
  };
  issue_qk(par);
  wg_commit();
  wg_wait0();
  #pragma unroll 1
  for (int it = par; it < ntiles; it += 2) {
    if (MODE == 1) {   // transpose this head's V tile into the private V^T buffer
      const uint32_t sV = vland_u + (it % CB_NK) * 2 * KTB + h * KTB;
      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + ldo[ui]));
        const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
        const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(vtp_u + sto[ui]), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
    }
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
    for (int i = 0; i < 32; i++) {
      const float y = fmaf(s[i], cs, (i & 2) ? nm[1] : nm[0]);
      const bool sw = (MODE == 2 && (i & 7) == 7) || (MODE == 3 && (i & 3) == 3) || (MODE == 4 && ((i & 7) == 3 || (i & 7) == 7 || (i & 7) == 5)) || (MODE == 5 && (i & 15) == 15);
      e[i] = sw ? ex2_sw(y) : ex2(y);
    }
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
    if (MODE == 1) { fence_async_smem(); named_bar(1 + w, 128); }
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
  const int smem = 2 * KTB + CB_NK * 2 * KTB + CB_NV * 2 * VTB + CB_NK * 2 * KTB + 4 * VTB;
  switch (mode) {
#define CC(M) case M: cudaFuncSetAttribute(cb4<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); cb4<M><<<132, 512, smem>>>((int)ntiles, out.data_ptr<float>(), clk.data_ptr<int64_t>()); break;
    CC(0) CC(2) CC(3) CC(4) CC(5)
  }
  cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) printf("launch error: %s\n", cudaGetErrorString(e));
}
'''
src = "#include <torch/extension.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n" + helpers + kern
m = load_inline("cb4wg_v3", cpp_sources="void run(torch::Tensor out, torch::Tensor clk, int64_t mode, int64_t ntiles);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas", "-v"], verbose=False)
out = torch.zeros(132 * 512, device="cuda")
clk = torch.zeros(132 * 4, dtype=torch.int64, device="cuda")
NT = 168
for mode in (0, 5, 2, 3, 4):
    m.run(out, clk, mode, NT); torch.cuda.synchronize()
    ts = []
    for r in range(5):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); m.run(out, clk, mode, NT); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    c = clk.float()
    print(f"4 one-head WGs mode {mode} ({['static V^T, all MUFU', '', 'sw exp 1/8', 'sw exp 1/4', 'sw exp 3/8', 'sw exp 1/16'][mode]}): kernel {min(ts):7.1f} us   per-WG-iter {c.mean().item() / (NT / 2):7.0f} clk   per tile {c.mean().item() / (NT / 2) / 2:7.0f} clk")
