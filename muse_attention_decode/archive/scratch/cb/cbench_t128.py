# Consumer microbenchmark: TWO one-head warpgroups on 128-key tiles (one CTA per SM, static smem tiles, own V
# transposes, F16S + LLX2 softmax from sub_v193) vs the attn8q layout (cbench_ll3 mode 65: four one-head warpgroups
# on 64-key tiles). Same work: 84 two-head 128-key tiles = 168 two-head 64-key tiles per CTA.
# Modes: 0 = full, 1 = no transposes (static V^T), 2 = no softmax (P = const), 4 = 3 warps... (unused)
import torch, sys
from torch.utils.cpp_extension import load_inline
src_all = open("/work/muse_attention_decode/sub_v193.py").read()
cuda = src_all[src_all.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
helpers = cuda[:cuda.index("// Shared-memory map (bytes): tile ring | page-table ring")]
kern = r'''
constexpr int T_NK = 4;                  // K / V landing slots (128 keys, both heads)
constexpr int KHB = 128 * 64;            // one head's 128-key K (or V) tile, 64B-swizzled
constexpr int VTB2 = 72 * 64;            // a 64-key V^T half + ones rows
DEVI void wgmma_ss_n128h(uint32_t (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    "%32, %33, p, 1, 1;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
    : "l"(da), "l"(db), "r"(scale_d));
}
template <int N> DEVI void fence_un(uint32_t (&r)[N]) {
  #pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+r"(r[i]) :: "memory");
}
// softmax numerators of a 64 x 128 tile (sh[2j + r]: row g + 8r, keys 8j + 2t, +1, j < 16), as softmax_h
DEVI void softmax_h128(const uint32_t (&sh)[32], float (&R)[2], float cs8, uint32_t a8, uint32_t (&pp)[4][4], float (&alpha)[2]) {
  uint32_t a = hmax2u(sh[0], sh[2]), b = hmax2u(sh[1], sh[3]);
  uint32_t a1 = hmax2u(sh[4], sh[6]), b1 = hmax2u(sh[5], sh[7]);
  #pragma unroll
  for (int j = 4; j < 16; j += 2) { a = hmax2u(a, sh[2 * j]); b = hmax2u(b, sh[2 * j + 1]); a1 = hmax2u(a1, sh[2 * j + 2]); b1 = hmax2u(b1, sh[2 * j + 3]); }
  a = hmax2u(a, a1); b = hmax2u(b, b1);
  uint32_t mm = hmax2u(__byte_perm(a, b, 0x5410), __byte_perm(a, b, 0x7632));
  mm = hmax2u(mm, __shfl_xor_sync(0xffffffffu, mm, 1));
  mm = hmax2u(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
  const float2 mf = __half22float2(*reinterpret_cast<const __half2*>(&mm));
  const float rn0 = fmaxf(R[0], ceilf(cs8 * mf.x)), rn1 = fmaxf(R[1], ceilf(cs8 * mf.y));
  alpha[0] = (rn0 == R[0]) ? 1.f : ex2((R[0] - rn0) * 0.125f);
  alpha[1] = (rn1 == R[1]) ? 1.f : ex2((R[1] - rn1) * 0.125f);
  R[0] = rn0; R[1] = rn1;
  const uint32_t c0 = f16x2(1720.f - rn0, 1720.f - rn0), c1 = f16x2(1720.f - rn1, 1720.f - rn1);
  uint32_t t[32];
  #pragma unroll
  for (int j = 0; j < 16; j++) {
    t[2 * j] = hmax2u(hfma2u(sh[2 * j], a8, c0), 0x66006600u) * 128u + 0xffcd0000u;
    t[2 * j + 1] = hmax2u(hfma2u(sh[2 * j + 1], a8, c1), 0x66006600u) * 128u + 0xffcd0000u;
  }
  #pragma unroll
  for (int kk = 0; kk < 4; kk++) {
    pp[kk][0] = cvt_e4m3x4_f16x2(t[8 * kk], t[8 * kk + 2]);
    pp[kk][1] = cvt_e4m3x4_f16x2(t[8 * kk + 1], t[8 * kk + 3]);
    pp[kk][2] = cvt_e4m3x4_f16x2(t[8 * kk + 4], t[8 * kk + 6]);
    pp[kk][3] = cvt_e4m3x4_f16x2(t[8 * kk + 5], t[8 * kk + 7]);
  }
}
template <int MODE>
__global__ void __launch_bounds__(256, 1) cbt(int ntiles, float* outp, int64_t* clk) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* Q8 = smem;                         // [2][64][64]
  uint8_t* kring = Q8 + 2 * 64 * 64;          // [T_NK][2][128][64]
  uint8_t* vland = kring + T_NK * 2 * KHB;    // [T_NK][2][128][64]
  uint8_t* vtp = vland + T_NK * 2 * KHB;      // [2 WGs][2 halves][72][64]
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid & 127) >> 5, lane = tid & 31;
  const int total = (2 * 64 * 64 + 2 * T_NK * 2 * KHB + 4 * VTB2) / 4;
  for (int i = tid; i < total; i += 256) {
    uint32_t hsh = (uint32_t)i * 2654435761u ^ (blockIdx.x * 40503u);
    hsh ^= hsh >> 13; hsh *= 0x5bd1e995u; hsh ^= hsh >> 15;
    reinterpret_cast<uint32_t*>(smem)[i] = hsh & 0xB7B7B7B7u;
  }
  __syncthreads();
  for (int k = tid; k < 4 * 32; k += 256)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * VTB2 + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();
  const int h = __shfl_sync(0xffffffffu, wg, 0);
  const uint32_t kring_u = smem_u32(kring), vland_u = smem_u32(vland), vtw = smem_u32(vtp) + h * 2 * VTB2;
  const uint64_t dq = desc_sw64(smem_u32(Q8 + h * 64 * 64));
  const float cs = 0.125f * 5.47f * 1.4426950408889634f;
  uint32_t ldo0, sto0;
  {
    const int u = 2 * warp, kb = 16 * (u & 3), cd = 2 * (u >> 2);
    const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
    const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
    ldo0 = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
    sto0 = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
    asm volatile("" : "+r"(ldo0), "+r"(sto0));
  }
  float o[36];
  #pragma unroll
  for (int i = 0; i < 36; i++) o[i] = 0.f;
  float R[2] = {-391.f, -391.f};
  const float cs8 = 8.f * cs;
  const uint32_t a8 = f16x2(cs8, cs8);
  uint32_t sh[32];
  uint32_t pr[4][4];
  uint32_t sink = 0;
  auto issue_qk = [&](int it) {
    const uint64_t dk = desc_sw64(kring_u + (it % T_NK) * 2 * KHB + h * KHB);
    fence_un(sh);
    wg_fence();
    wgmma_ss_n128h(sh, dq, dk, 0);
    wgmma_ss_n128h(sh, dq + 2, dk + 2, 1);
  };
  long long c0 = clock64();
  issue_qk(0);
  wg_commit();
  wg_wait0();
  #pragma unroll 1
  for (int it = 0; it < ntiles; it++) {
    uint32_t tv[2][2][4];
    if (!(MODE & 1)) {
      const uint32_t sV = vland_u + (it % T_NK) * 2 * KHB + h * KHB;
      #pragma unroll
      for (int hv = 0; hv < 2; hv++)
        #pragma unroll
        for (int ui = 0; ui < 2; ui++)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(tv[hv][ui][0]), "=r"(tv[hv][ui][1]), "=r"(tv[hv][ui][2]), "=r"(tv[hv][ui][3]) : "r"(sV + hv * 64 * 64 + ldo0 + 1024 * ui));
    }
    fence_un(sh);
    float alpha[2] = {1.f, 1.f};
    if (!(MODE & 2)) {
      softmax_h128(sh, R, cs8, a8, pr, alpha);
    } else {
      #pragma unroll
      for (int kk = 0; kk < 4; kk++)
        #pragma unroll
        for (int q = 0; q < 4; q++) pr[kk][q] = sh[(4 * kk + q) & 31];
    }
    #pragma unroll
    for (int kk = 0; kk < 4; kk++)
      #pragma unroll
      for (int q = 0; q < 4; q++) sink += pr[kk][q];
    if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
      #pragma unroll
      for (int i = 0; i < 9; i++) { o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0]; o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1]; }
    }
    if (!(MODE & 1)) {
      #pragma unroll
      for (int hv = 0; hv < 2; hv++)
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          const uint32_t e0 = __byte_perm(tv[hv][ui][0], tv[hv][ui][1], 0x6420), o0 = __byte_perm(tv[hv][ui][0], tv[hv][ui][1], 0x7531);
          const uint32_t e1 = __byte_perm(tv[hv][ui][2], tv[hv][ui][3], 0x6420), o1 = __byte_perm(tv[hv][ui][2], tv[hv][ui][3], 0x7531);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(vtw + hv * VTB2 + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
        }
      fence_async_smem();
      named_bar(1 + h, 128);
    }
    fence_u4(pr[0]); fence_u4(pr[1]); fence_u4(pr[2]); fence_u4(pr[3]);
    fence_f(o);
    wg_fence();
    const uint64_t dv0 = desc_sw64(vtw), dv1 = desc_sw64(vtw + VTB2);
    wgmma_n72(o, pr[0], dv0);
    wgmma_n72(o, pr[1], dv0 + 2);
    wgmma_n72(o, pr[2], dv1);
    wgmma_n72(o, pr[3], dv1 + 2);
    issue_qk(it + 1);
    wg_commit();
    wg_wait0();
    fence_f(o);
    fence_un(sh);
    fence_u4(pr[0]); fence_u4(pr[1]); fence_u4(pr[2]); fence_u4(pr[3]);
  }
  long long c1 = clock64();
  float acc = 0.f;
  #pragma unroll
  for (int i = 0; i < 36; i++) acc += o[i];
  #pragma unroll
  for (int i = 0; i < 32; i++) acc += __uint_as_float(sh[i] & 0x3fff3fffu);
  outp[blockIdx.x * 256 + tid] = acc + (float)(sink & 0xff);
  if ((tid & 127) == 0) clk[blockIdx.x * 2 + h] = c1 - c0;
}
}   // the helpers' anonymous namespace
void run(torch::Tensor out, torch::Tensor clk, int64_t mode, int64_t ntiles) {
  const int smem = 2 * 64 * 64 + 2 * T_NK * 2 * KHB + 4 * VTB2;
  switch (mode) {
#define CC(M) case M: cudaFuncSetAttribute(cbt<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); cbt<M><<<132, 256, smem>>>((int)ntiles, out.data_ptr<float>(), clk.data_ptr<int64_t>()); break;
    CC(0) CC(1) CC(2) CC(3)
  }
  cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) printf("launch error: %s\n", cudaGetErrorString(e));
}
'''
src = "#include <torch/extension.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n" + helpers + kern
m = load_inline("cb_t128_v1", cpp_sources="void run(torch::Tensor out, torch::Tensor clk, int64_t mode, int64_t ntiles);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(132 * 256, device="cuda")
clk = torch.zeros(132 * 2, dtype=torch.int64, device="cuda")
NT = 84
names = {1: "static V^T", 2: "no softmax"}
for mode in [int(x) for x in sys.argv[1].split(",")]:
    m.run(out, clk, mode, NT); torch.cuda.synchronize()
    ts = []
    for r in range(5):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); m.run(out, clk, mode, NT); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    c = clk.view(132, 2).float()
    desc = "+".join(v for k, v in names.items() if mode & k) or "full (own transposes)"
    print(f"T128 mode {mode} {desc:28s}: kernel {min(ts):7.1f} us  per-WG-iter (128 keys) {c.mean().item() / NT:6.0f} clk  per 64-key two-head tile {c.mean().item() / NT / 2:6.0f} clk", flush=True)
