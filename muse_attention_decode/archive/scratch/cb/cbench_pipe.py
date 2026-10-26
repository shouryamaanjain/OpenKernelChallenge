# 4 one-head consumer WGs (attn8q layout, static smem tiles, real sink). Modes (bitmask):
#  1 = transpose V into a private V^T (as attn8q), 2 = LLX exps (no MUFU), 4 = skip the softmax (P = const),
#  8 = skip QK wgmma, 16 = skip PV wgmma, 32 = 2 WGs only (WG 2,3 exit)
import torch, sys
from torch.utils.cpp_extension import load_inline
src_all = open("/work/muse_attention_decode/sub_v166.py").read()
cuda = src_all[src_all.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
helpers = cuda[:cuda.index("template <int L, int STAGES, bool TCM>")] + open("/work/muse_attention_decode/scratch/cb/f16sm.h").read()
kern = r'''
constexpr int CB_NK = 8, CB_NV = 4;
constexpr int KTB = 64 * 64, VTB = 72 * 64;
// 2 one-head consumer WGs, software-pipelined (attn8_kernel<PIPE>): step(it) = [P.V(it) + Q.K^T(it+2)] || softmax(it+1).
// MODE bits: 1 = transpose own V (ldmatrix/stmatrix + WG barrier) before each P.V, 2 = LLX exps, 4 = skip softmax
template <int MODE>
__global__ void __launch_bounds__(256, 1) cbp(int ntiles, float* outp, int64_t* clk) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* Q8 = smem;
  uint8_t* kring = smem + 2 * KTB;
  uint8_t* vt = kring + CB_NK * 2 * KTB;
  uint8_t* vland = vt + CB_NV * 2 * VTB;
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  for (int i = tid; i < (2 * KTB + CB_NK * 2 * KTB + CB_NV * 2 * VTB + CB_NK * 2 * KTB) / 4; i += 256) {
    uint32_t hsh = (uint32_t)i * 2654435761u ^ (blockIdx.x * 40503u);
    hsh ^= hsh >> 13; hsh *= 0x5bd1e995u; hsh ^= hsh >> 15;
    reinterpret_cast<uint32_t*>(smem)[i] = hsh & 0xB7B7B7B7u;
  }
  __syncthreads();
  for (int k = tid; k < CB_NV * 2 * 32; k += 256)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VTB + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();
  const uint32_t kring_u = smem_u32(kring), vt_u = smem_u32(vt), vland_u = smem_u32(vland);
  const int h = __shfl_sync(0xffffffffu, wg, 0);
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
  long long c0 = clock64();
  uint32_t sink = 0;
  const uint64_t dq = desc_sw64(smem_u32(Q8 + h * KTB));
  float o[36];
  #pragma unroll
  for (int i = 0; i < 36; i++) o[i] = 0.f;
  float m[2] = {-INFINITY, -INFINITY};
  float sa[32], sb[32];
  uint32_t pa[2][4], pb[2][4];
  auto transpose = [&](int it) {
    const uint32_t sV = vland_u + (it % CB_NK) * 2 * KTB + h * KTB;
    const uint32_t sVt = vt_u + (it % CB_NV) * 2 * VTB + h * VTB;
    #pragma unroll
    for (int ui = 0; ui < 2; ui++) {
      uint32_t r0, r1, r2, r3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + ldo[ui]));
      const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
      const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(sVt + sto[ui]), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
    }
  };
  auto issue_qk = [&](int it, float (&sacc)[32]) {
    const uint64_t dk = desc_sw64(kring_u + (it % CB_NK) * 2 * KTB + h * KTB);
    fence_f(sacc);
    wg_fence();
    wgmma_ss_n64(sacc, dq, dk, 0);
    wgmma_ss_n64(sacc, dq + 2, dk + 2, 1);
  };
  auto issue_pv = [&](int it, uint32_t (&pp)[2][4]) {
    fence_u4(pp[0]); fence_u4(pp[1]);
    fence_f(o);
    wg_fence();
    const uint64_t dv = desc_sw64(vt_u + (it % CB_NV) * 2 * VTB + h * VTB);
    wgmma_n72(o, pp[0], dv);
    wgmma_n72(o, pp[1], dv + 2);
  };
  auto softmax = [&](float (&sacc)[32], uint32_t (&pp)[2][4], float (&alpha)[2]) {
    fence_f(sacc);
    if (MODE & 4) {
      #pragma unroll
      for (int i = 0; i < 32; i++) sink += __float_as_uint(sacc[i]);
      alpha[0] = alpha[1] = 1.f;
      return;
    }
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      float mx0 = fmaxf(sacc[2 * hf], sacc[2 * hf + 1]), mx1 = fmaxf(sacc[4 + 2 * hf], sacc[4 + 2 * hf + 1]);
      #pragma unroll
      for (int i = 2; i < 8; i += 2) {
        mx0 = fmaxf(mx0, fmaxf(sacc[4 * i + 2 * hf], sacc[4 * i + 2 * hf + 1]));
        mx1 = fmaxf(mx1, fmaxf(sacc[4 * i + 4 + 2 * hf], sacc[4 * i + 4 + 2 * hf + 1]));
      }
      float mx = fmaxf(mx0, mx1);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mn = fmaxf(m[hf], mx * cs);
      alpha[hf] = (mn == m[hf]) ? 1.f : ex2(m[hf] - mn);
      m[hf] = mn;
    }
    const float nm0 = (m[0] == -INFINITY) ? 0.f : OFFSET - m[0];
    const float nm1 = (m[1] == -INFINITY) ? 0.f : OFFSET - m[1];
    float e[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) {
      if (MODE & 2) e[i] = fmaxf(fmaf(sacc[i], 8.f * cs, fmaf(8.f, ((i & 2) ? nm1 : nm0) + 7.f, LLMAGIC)), LLMAGIC);
      else e[i] = ex2(fmaf(sacc[i], cs, (i & 2) ? nm1 : nm0));
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const float* d = e + 16 * kk;
      if (MODE & 2) {
        pp[kk][0] = pack4_ll(d[0], d[1], d[4], d[5]); pp[kk][1] = pack4_ll(d[2], d[3], d[6], d[7]);
        pp[kk][2] = pack4_ll(d[8], d[9], d[12], d[13]); pp[kk][3] = pack4_ll(d[10], d[11], d[14], d[15]);
      } else {
        pp[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]); pp[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);
        pp[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]); pp[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);
      }
      #pragma unroll
      for (int q = 0; q < 4; q++) sink += pp[kk][q];
    }
  };
  auto step = [&](int it, float (&snext)[32], float (&sfree)[32], uint32_t (&pcur)[2][4], uint32_t (&pnext)[2][4]) {
    if (MODE & 1) { transpose(it); fence_async_smem(); named_bar(1 + h, 128); }
    issue_pv(it, pcur);
    issue_qk(it + 2, sfree);
    wg_commit();
    float alpha[2] = {1.f, 1.f};
    softmax(snext, pnext, alpha);
    wg_wait0();
    fence_f(o); fence_f(sfree);
    fence_u4(pcur[0]); fence_u4(pcur[1]);
    if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
      #pragma unroll
      for (int i = 0; i < 9; i++) { o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0]; o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1]; }
    }
  };
  uint32_t ha[16], hb[16];
  #pragma unroll
  for (int i = 0; i < 16; i++) { ha[i] = 0x3c003c00u + i; hb[i] = 0x3c003c00u + 2 * i; }
  float R[2] = {-391.f, -391.f};
  const float cs8 = 8.f * cs;
  const uint32_t a8 = f16x2(cs8, cs8);
  auto issue_qkh = [&](int it, uint32_t (&sacc)[16]) {
    const uint64_t dk = desc_sw64(kring_u + (it % CB_NK) * 2 * KTB + h * KTB);
    fence_u16(sacc);
    wg_fence();
    wgmma_ss_n64h(sacc, dq, dk, 0);
    wgmma_ss_n64h(sacc, dq + 2, dk + 2, 1);
  };
  auto softmaxh = [&](uint32_t (&sacc)[16], uint32_t (&pp)[2][4], float (&alpha)[2]) {
    fence_u16(sacc);
    softmax_h(sacc, R, cs8, a8, pp, alpha);
    #pragma unroll
    for (int kk = 0; kk < 2; kk++)
      #pragma unroll
      for (int q = 0; q < 4; q++) sink += pp[kk][q];
  };
  auto steph = [&](int it, uint32_t (&snext)[16], uint32_t (&sfree)[16], uint32_t (&pcur)[2][4], uint32_t (&pnext)[2][4]) {
    if (MODE & 1) { transpose(it); fence_async_smem(); named_bar(1 + h, 128); }
    issue_pv(it, pcur);
    issue_qkh(it + 2, sfree);
    wg_commit();
    float alpha[2] = {1.f, 1.f};
    softmaxh(snext, pnext, alpha);
    wg_wait0();
    fence_f(o); fence_u16(sfree);
    fence_u4(pcur[0]); fence_u4(pcur[1]);
    if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
      #pragma unroll
      for (int i = 0; i < 9; i++) { o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0]; o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1]; }
    }
  };
  if (MODE & 64) {
    issue_qkh(0, ha);
    issue_qkh(1, hb);
    wg_commit();
    wg_wait0();
    fence_u16(hb);
    float alpha0[2];
    softmaxh(ha, pa, alpha0);
    #pragma unroll 1
    for (int it = 0; it < ntiles; it += 2) {
      steph(it, hb, ha, pa, pb);
      steph(it + 1, ha, hb, pb, pa);
    }
  } else {
  issue_qk(0, sa);
  issue_qk(1, sb);
  wg_commit();
  wg_wait0();
  fence_f(sb);
  float alpha0[2];
  softmax(sa, pa, alpha0);
  #pragma unroll 1
  for (int it = 0; it < ntiles; it += 2) {
    step(it, sb, sa, pa, pb);
    step(it + 1, sa, sb, pb, pa);
  }
  }
  long long c1 = clock64();
  float acc = 0.f;
  #pragma unroll
  for (int i = 0; i < 36; i++) acc += o[i];
  outp[blockIdx.x * 256 + tid] = acc + (float)(sink & 0xff);
  if (wtid == 0) clk[blockIdx.x * 4 + h] = c1 - c0;
}
}
void run(torch::Tensor out, torch::Tensor clk, int64_t mode, int64_t ntiles) {
  const int smem = 2 * KTB + CB_NK * 2 * KTB + CB_NV * 2 * VTB + CB_NK * 2 * KTB;
  switch (mode) {
#define CC(M) case M: cudaFuncSetAttribute(cbp<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); cbp<M><<<132, 256, smem>>>((int)ntiles, out.data_ptr<float>(), clk.data_ptr<int64_t>()); break;
    CC(0) CC(1) CC(2) CC(3) CC(4) CC(5) CC(64) CC(65)
  }
  cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) printf("launch error: %s\n", cudaGetErrorString(e));
}
'''
src = "#include <torch/extension.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n" + helpers + kern
m = load_inline("cb_pipe_v2", cpp_sources="void run(torch::Tensor out, torch::Tensor clk, int64_t mode, int64_t ntiles);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(132 * 256, device="cuda")
clk = torch.zeros(132 * 4, dtype=torch.int64, device="cuda")
NT = 168
names = {1: "transpose", 2: "LLX", 4: "no softmax", 64: "f16 S"}
for mode in [int(x) for x in sys.argv[1].split(",")]:
    m.run(out, clk, mode, NT); torch.cuda.synchronize()
    ts = []
    for r in range(5):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); m.run(out, clk, mode, NT); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    c = clk.view(132, 4)[:, :2].float()
    desc = "+".join(v for k, v in names.items() if mode & k) or "base (MUFU, static V^T)"
    print(f"PIPE 2 WGs mode {mode:2d} {desc:24s}: kernel {min(ts):7.1f} us  per tile (both heads) {c.mean().item() / NT:6.0f} clk", flush=True)
