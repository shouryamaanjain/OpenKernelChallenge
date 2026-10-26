# Verify the register layout of the f16-accumulator FP8 wgmma (m64n64k32.f16.e4m3.e4m3) against the f32 one.
import torch
from torch.utils.cpp_extension import load_inline
src_all = open("/work/muse_attention_decode/sub_v166.py").read()
cuda = src_all[src_all.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
helpers = cuda[:cuda.index("template <int L, int STAGES, bool TCM>")]
kern = r'''
DEVI void wgmma_ss_n64h(uint32_t (&d)[16], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
    "%16, %17, p, 1, 1;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
    : "l"(da), "l"(db), "r"(scale_d));
}
__global__ void t(const uint8_t* q, const uint8_t* k, float* o32, float* o16) {
  __shared__ __align__(1024) uint8_t sq[64 * 64];
  __shared__ __align__(1024) uint8_t sk[64 * 64];
  const int tid = threadIdx.x;
  // 64B-swizzled K-major tiles, as the kernels store them: row r, 16B chunk c -> r*64 + ((c ^ ((r>>1)&3))<<4)
  for (int i = tid; i < 64 * 4; i += 128) {
    const int r = i >> 2, c = i & 3;
    *reinterpret_cast<uint4*>(sq + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = *reinterpret_cast<const uint4*>(q + r * 64 + c * 16);
    *reinterpret_cast<uint4*>(sk + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = *reinterpret_cast<const uint4*>(k + r * 64 + c * 16);
  }
  fence_async_smem();
  __syncthreads();
  const uint64_t dq = desc_sw64(smem_u32(sq)), dk = desc_sw64(smem_u32(sk));
  float s[32];
  uint32_t h[16];
  #pragma unroll
  for (int i = 0; i < 32; i++) s[i] = 0.f;
  #pragma unroll
  for (int i = 0; i < 16; i++) h[i] = 0u;
  wg_fence();
  wgmma_ss_n64(s, dq, dk, 0);
  wgmma_ss_n64(s, dq + 2, dk + 2, 1);
  wgmma_ss_n64h(h, dq, dk, 0);
  wgmma_ss_n64h(h, dq + 2, dk + 2, 1);
  wg_commit();
  wg_wait0();
  for (int i = 0; i < 32; i++) o32[tid * 32 + i] = s[i];
  for (int i = 0; i < 16; i++) { __half2 v = *reinterpret_cast<__half2*>(&h[i]); float2 f = __half22float2(v); o16[tid * 32 + 2 * i] = f.x; o16[tid * 32 + 2 * i + 1] = f.y; }
}
}
void run(torch::Tensor q, torch::Tensor k, torch::Tensor o32, torch::Tensor o16) {
  t<<<1, 128>>>((const uint8_t*)q.data_ptr(), (const uint8_t*)k.data_ptr(), o32.data_ptr<float>(), o16.data_ptr<float>());
}
'''
src = "#include <torch/extension.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n" + helpers + kern
m = load_inline("f16acc_t1", cpp_sources="void run(torch::Tensor q, torch::Tensor k, torch::Tensor o32, torch::Tensor o16);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
q = (torch.randn(64, 64, device="cuda") * 0.5).to(torch.float8_e4m3fn)
k = (torch.randn(64, 64, device="cuda") * 0.5).to(torch.float8_e4m3fn)
o32 = torch.zeros(128 * 32, device="cuda"); o16 = torch.zeros(128 * 32, device="cuda")
m.run(q.view(torch.uint8), k.view(torch.uint8), o32, o16); torch.cuda.synchronize()
S = q.float() @ k.float().t()
# expected f32 layout: thread tid: warp w = tid>>5, g = (tid&31)>>2, t = tid&3; s[4j+e]: row 16w + g + 8*(e>>1), col 8j + 2t + (e&1)
exp = torch.zeros(128, 32, device="cuda")
for tid in range(128):
    w, g, t = tid >> 5, (tid & 31) >> 2, tid & 3
    for j in range(8):
        for e in range(4):
            exp[tid, 4 * j + e] = S[16 * w + g + 8 * (e >> 1), 8 * j + 2 * t + (e & 1)]
print("f32 layout max err", (o32.view(128, 32) - exp).abs().max().item())
# f16 candidate layout: h[2j + r] = (row 16w + g + 8r, cols 8j + 2t, +1) -> o16[2*(2j+r) + e]
exp16 = torch.zeros(128, 32, device="cuda")
for tid in range(128):
    w, g, t = tid >> 5, (tid & 31) >> 2, tid & 3
    for j in range(8):
        for r in range(2):
            for e in range(2):
                exp16[tid, 2 * (2 * j + r) + e] = S[16 * w + g + 8 * r, 8 * j + 2 * t + e]
print("f16 layout (h[2j+r] = row g+8r, n-block j) max err", (o16.view(128, 32) - exp16).abs().max().item(), " max |S|", S.abs().max().item())
