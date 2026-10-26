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
template <int MODE>
__global__ void __launch_bounds__(512, 1) cb4(int ntiles, float* outp, int64_t* clk) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* Q8 = smem;
  uint8_t* kring = smem + 2 * KTB;
  uint8_t* vt = kring + CB_NK * 2 * KTB;
  uint8_t* vland = vt + CB_NV * 2 * VTB;
  uint8_t* vtp = vland + CB_NK * 2 * KTB;
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  for (int i = tid; i < (2 * KTB + CB_NK * 2 * KTB + CB_NV * 2 * VTB + CB_NK * 2 * KTB + 8 * VTB) / 4; i += 512) {
    uint32_t hsh = (uint32_t)i * 2654435761u ^ (blockIdx.x * 40503u);
    hsh ^= hsh >> 13; hsh *= 0x5bd1e995u; hsh ^= hsh >> 15;
    reinterpret_cast<uint32_t*>(smem)[i] = hsh & 0xB7B7B7B7u;
  }
  __syncthreads();
  for (int k = tid; k < CB_NV * 2 * 32; k += 512)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VTB + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  for (int k = tid; k < 8 * 32; k += 512)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * VTB + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();
  if ((MODE & 32) && wg >= 2) return;
  const uint32_t kring_u = smem_u32(kring), vt_u = smem_u32(vt);
  const int w = __shfl_sync(0xffffffffu, wg, 0);
  const int h = w >> 1, par = (MODE & 32) ? 0 : (w & 1);
  const int step = (MODE & 32) ? 1 : 2;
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
  const uint32_t vland_u = smem_u32(vland), vtp_u = smem_u32(vtp + ((MODE & 128) ? w * 2 * VTB : w * VTB));
  long long c0 = clock64();
  uint32_t sink = 0;
  const uint64_t dq = desc_sw64(smem_u32(Q8 + h * KTB));
  float o[36];
  #pragma unroll
  for (int i = 0; i < 36; i++) o[i] = 0.f;
  float m[2] = {-INFINITY, -INFINITY};
  float s[32];
  #pragma unroll
  for (int i = 0; i < 32; i++) s[i] = 0.01f * i;
  uint32_t sh[16];
  #pragma unroll
  for (int i = 0; i < 16; i++) sh[i] = 0x3c003c00u + i;
  float R[2] = {-391.f, -391.f};
  const float cs8 = 8.f * cs;
  const uint32_t a8 = f16x2(cs8, cs8);
  uint32_t p[2][4];
  #pragma unroll
  for (int i = 0; i < 4; i++) { p[0][i] = 0x30303030u + i; p[1][i] = 0x31313131u + i; }
  auto issue_qk = [&](int it) {
    if (MODE & 8) return;
    const uint32_t ka = kring_u + (it % CB_NK) * 2 * KTB + h * KTB;
    const uint64_t dk = desc_sw64(ka);
    if (MODE & 64) {
      fence_u16(sh);
      wg_fence();
      wgmma_ss_n64h(sh, dq, dk, 0);
      wgmma_ss_n64h(sh, dq + 2, dk + 2, 1);
    } else {
      fence_f(s);
      wg_fence();
      wgmma_ss_n64(s, dq, dk, 0);
      wgmma_ss_n64(s, dq + 2, dk + 2, 1);
    }
  };
  auto issue_pv = [&](int it) {
    if (MODE & 16) return;
    fence_u4(p[0]); fence_u4(p[1]);
    fence_f(o);
    wg_fence();
    const uint64_t dv = (MODE & 1) ? desc_sw64(vtp_u) : desc_sw64(vt_u + (it % CB_NV) * 2 * VTB + h * VTB);
    wgmma_n72(o, p[0], dv);
    wgmma_n72(o, p[1], dv + 2);
  };
  if (MODE & 128) {
    uint32_t h0[16], h1[16];
    uint32_t q0[2][4], q1[2][4];
    #pragma unroll
    for (int i = 0; i < 16; i++) { h0[i] = sh[i]; h1[i] = sh[i] ^ 0x00010001u; }
    auto qkh = [&](int it, uint32_t (&sacc)[16]) {
      const uint64_t dk = desc_sw64(kring_u + (it % CB_NK) * 2 * KTB + h * KTB);
      fence_u16(sacc); wg_fence();
      wgmma_ss_n64h(sacc, dq, dk, 0); wgmma_ss_n64h(sacc, dq + 2, dk + 2, 1);
    };
    auto pvh = [&](int it, uint32_t (&pp)[2][4]) {
      fence_u4(pp[0]); fence_u4(pp[1]); fence_f(o); wg_fence();
      const uint64_t dv = (MODE & 1) ? desc_sw64(vtp_u + (((it - par) / step) & 1) * VTB) : desc_sw64(vt_u + (it % CB_NV) * 2 * VTB + h * VTB);
      wgmma_n72(o, pp[0], dv); wgmma_n72(o, pp[1], dv + 2);
    };
    auto tr = [&](int it) {   // V(it) -> this WG's V^T buffer (it - par) / step & 1 (double-buffered)
      const uint32_t sV = vland_u + (it % CB_NK) * 2 * KTB + h * KTB;
      const uint32_t dst = vtp_u + (((it - par) / step) & 1) * VTB;
      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + ldo[ui]));
        const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
        const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(dst + sto[ui]), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
    };
    auto stp = [&](int it, uint32_t (&snext)[16], uint32_t (&sfree)[16], uint32_t (&pcur)[2][4], uint32_t (&pnext)[2][4]) {
      pvh(it, pcur);
      qkh(it + 2 * step, sfree);
      wg_commit();
      if (MODE & 1) tr(it + step);
      fence_u16(snext);
      float al[2];
      softmax_h(snext, R, cs8, a8, pnext, al);
      #pragma unroll
      for (int kk = 0; kk < 2; kk++)
        #pragma unroll
        for (int q = 0; q < 4; q++) sink += pnext[kk][q];
      if (MODE & 1) { fence_async_smem(); named_bar(1 + w, 128); }
      wg_wait0();
      fence_f(o); fence_u16(sfree); fence_u4(pcur[0]); fence_u4(pcur[1]);
      if (__any_sync(0xffffffffu, al[0] != 1.f || al[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) { o[4 * i] *= al[0]; o[4 * i + 1] *= al[0]; o[4 * i + 2] *= al[1]; o[4 * i + 3] *= al[1]; }
      }
    };
    qkh(par, h0); qkh(par + step, h1); wg_commit(); wg_wait0();
    if (MODE & 1) { tr(par); fence_async_smem(); named_bar(1 + w, 128); }
    { float al[2]; fence_u16(h0); softmax_h(h0, R, cs8, a8, q0, al); }
    #pragma unroll 1
    for (int it = par; it < ntiles; it += 2 * step) {
      stp(it, h1, h0, q0, q1);
      stp(it + step, h0, h1, q1, q0);
    }
    #pragma unroll
    for (int i = 0; i < 16; i++) sh[i] = h0[i] ^ h1[i];
  } else {
  issue_qk(par);
  wg_commit();
  wg_wait0();
  #pragma unroll 1
  for (int it = par; it < ntiles; it += step) {
    if (MODE & 1) {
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
    if (MODE & 64) {
      fence_u16(sh);
      float al[2];
      softmax_h(sh, R, cs8, a8, p, al);
      #pragma unroll
      for (int kk = 0; kk < 2; kk++)
        #pragma unroll
        for (int q = 0; q < 4; q++) sink += p[kk][q];
      if (__any_sync(0xffffffffu, al[0] != 1.f || al[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) { o[4 * i] *= al[0]; o[4 * i + 1] *= al[0]; o[4 * i + 2] *= al[1]; o[4 * i + 3] *= al[1]; }
      }
    } else if (!(MODE & 4)) {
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
        if (MODE & 2) e[i] = fmaxf(fmaf(s[i], 8.f * cs, fmaf(8.f, ((i & 2) ? nm[1] : nm[0]) + 7.f, LLMAGIC)), LLMAGIC);
        else e[i] = ex2(fmaf(s[i], cs, (i & 2) ? nm[1] : nm[0]));
      }
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = e + 16 * kk;
        if (MODE & 2) {
          p[kk][0] = pack4_ll(d[0], d[1], d[4], d[5]); p[kk][1] = pack4_ll(d[2], d[3], d[6], d[7]);
          p[kk][2] = pack4_ll(d[8], d[9], d[12], d[13]); p[kk][3] = pack4_ll(d[10], d[11], d[14], d[15]);
        } else {
          p[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]); p[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);
          p[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]); p[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);
        }
        #pragma unroll
        for (int q = 0; q < 4; q++) sink += p[kk][q];
      }
      if (__any_sync(0xffffffffu, al[0] != 1.f || al[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) { o[4 * i] *= al[0]; o[4 * i + 1] *= al[0]; o[4 * i + 2] *= al[1]; o[4 * i + 3] *= al[1]; }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 32; i++) sink += __float_as_uint(s[i]);
    }
    if (MODE & 1) { fence_async_smem(); named_bar(1 + w, 128); }
    issue_pv(it);
    issue_qk(it + step);
    wg_commit();
    wg_wait0();
    fence_f(o); fence_f(s); fence_u16(sh);
    fence_u4(p[0]); fence_u4(p[1]);
  }
  }
  long long c1 = clock64();
  float acc = 0.f;
  #pragma unroll
  for (int i = 0; i < 36; i++) acc += o[i];
  #pragma unroll
  for (int i = 0; i < 32; i++) acc += s[i];
  #pragma unroll
  for (int i = 0; i < 16; i++) acc += __uint_as_float(sh[i] & 0x3fff3fffu);
  outp[blockIdx.x * 512 + tid] = acc + (float)(sink & 0xff);
  if (wtid == 0) clk[blockIdx.x * 4 + w] = c1 - c0;
}
}
void run(torch::Tensor out, torch::Tensor clk, int64_t mode, int64_t ntiles) {
  const int smem = 2 * KTB + CB_NK * 2 * KTB + CB_NV * 2 * VTB + CB_NK * 2 * KTB + 8 * VTB;
  switch (mode) {
#define CC(M) case M: cudaFuncSetAttribute(cb4<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); cb4<M><<<132, 512, smem>>>((int)ntiles, out.data_ptr<float>(), clk.data_ptr<int64_t>()); break;
    CC(0) CC(1) CC(2) CC(3) CC(4) CC(5) CC(8) CC(16) CC(24) CC(12) CC(20) CC(28) CC(33) CC(35) CC(34) CC(32) CC(36) CC(37) CC(26) CC(58) CC(56) CC(6) CC(64) CC(65) CC(88) CC(96) CC(97) CC(192) CC(193)
  }
  cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) printf("launch error: %s\n", cudaGetErrorString(e));
}
'''
src = "#include <torch/extension.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n" + helpers + kern
m = load_inline("cb_ll_v4", cpp_sources="void run(torch::Tensor out, torch::Tensor clk, int64_t mode, int64_t ntiles);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(132 * 512, device="cuda")
clk = torch.zeros(132 * 4, dtype=torch.int64, device="cuda")
NT = 168
names = {1: "transpose", 2: "LLX", 4: "no softmax", 8: "no QK", 16: "no PV", 32: "2 WGs", 64: "f16 S", 128: "pipelined"}
for mode in [int(x) for x in sys.argv[1].split(",")]:
    m.run(out, clk, mode, NT); torch.cuda.synchronize()
    ts = []
    for r in range(5):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); m.run(out, clk, mode, NT); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    c = clk.view(132, 4).float()
    if mode & 32: c = c[:, :2]
    iters = NT / (1 if mode & 32 else 2)
    desc = "+".join(v for k, v in names.items() if mode & k) or "base (MUFU, static V^T)"
    print(f"mode {mode:2d} {desc:32s}: kernel {min(ts):7.1f} us  per-WG-iter {c.mean().item() / iters:6.0f} clk  per tile {c.mean().item() / iters / (1 if mode & 32 else 2) * (2 if mode & 32 else 1) / 2:6.0f} clk", flush=True)
