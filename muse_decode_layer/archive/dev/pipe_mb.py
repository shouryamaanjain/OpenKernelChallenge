"""Instruction pipe throughput microbenchmark (Hopper): 16 warps per SM, each thread runs 8 independent chains of one
instruction type (or a mix), cycles per warp-instruction per SMSP. Used to cost E2M1 -> bf16 decode variants.
python pipe_mb.py  (inside the okc container; takes the GPU lock)"""
import fcntl, torch
from torch.utils.cpp_extension import load_inline

OPS = {
    "lop3": 'asm volatile("lop3.b32 %0, %0, %1, %2, 0x6a;" : "+r"(x[c]) : "r"(k1), "r"(k2));',
    "and": 'asm volatile("and.b32 %0, %0, %1;" : "+r"(x[c]) : "r"(k1));',
    "shf": 'asm volatile("shf.l.wrap.b32 %0, %0, %0, 10;" : "+r"(x[c]));',
    "shl": 'asm volatile("shl.b32 %0, %0, 3;" : "+r"(x[c]));',
    "imad": 'asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(x[c]) : "r"(k1), "r"(k2));',
    "iadd3": 'asm volatile("add.u32 %0, %0, %1;" : "+r"(x[c]) : "r"(k1));',
    "prmt": 'asm volatile("prmt.b32 %0, %0, %1, 0x3210;" : "+r"(x[c]) : "r"(k1));',
    "prmt2": 'asm volatile("prmt.b32 %0, %1, %2, %0;" : "+r"(x[c]) : "r"(k1), "r"(k2));',
    "hmul2bf": 'asm volatile("mul.rn.bf16x2 %0, %0, %1;" : "+r"(x[c]) : "r"(k1));',
    "hfma2bf": 'asm volatile("fma.rn.bf16x2 %0, %0, %1, %2;" : "+r"(x[c]) : "r"(k1), "r"(k2));',
    "hmul2h": 'asm volatile("mul.rn.f16x2 %0, %0, %1;" : "+r"(x[c]) : "r"(k1));',
    "ffma": 'asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+r"(x[c]) : "r"(k1), "r"(k2));',
    "fmul": 'asm volatile("mul.rn.f32 %0, %0, %1;" : "+r"(x[c]) : "r"(k1));',
    "cvt_e4m3": 'asm volatile("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %1, %2; mov.b32 %0, {t, t};}" : "=r"(x[c]) : "r"(x[c]), "r"(k2));',
    "cvt_f16_e4m3": 'asm volatile("{.reg .b16 t; mov.b32 {t, _}, %0; cvt.rn.f16x2.e4m3x2 %0, t;}" : "+r"(x[c]));',
    "cvt_bf16_f32": 'asm volatile("cvt.rn.bf16x2.f32 %0, %0, %1;" : "+r"(x[c]) : "r"(k1));',
    "i2f": 'asm volatile("cvt.rn.f32.u32 %0, %0;" : "+r"(x[c]));',
    "imadwide": 'asm volatile("{.reg .b64 w; mul.wide.u32 w, %0, %1; mov.b64 {%0, _}, w;}" : "+r"(x[c]) : "r"(k1));',
    "imadwide2": 'asm volatile("{.reg .b64 w; .reg .b32 l, h; mul.wide.u32 w, %0, %1; mov.b64 {l, h}, w; or.b32 %0, l, h;}" : "+r"(x[c]) : "r"(k1));',
    "imadhi": 'asm volatile("mul.hi.u32 %0, %0, %1;" : "+r"(x[c]) : "r"(k1));',
    "shf_r_hi": 'asm volatile("shf.r.wrap.b32 %0, %0, %1, 7;" : "+r"(x[c]) : "r"(k1));',
}
MIXES = [("imadwide",), ("imadwide2",), ("imadhi",), ("imadwide2", "hmul2bf"), ("imadwide2", "hmul2bf", "hmul2bf"), ("lop3",), ("and",), ("shf",), ("shl",), ("imad",), ("iadd3",), ("prmt",), ("prmt2",), ("hmul2bf",), ("hfma2bf",),
         ("hmul2h",), ("ffma",), ("fmul",), ("cvt_f16_e4m3",), ("cvt_bf16_f32",), ("i2f",),
         ("lop3", "hmul2bf"), ("lop3", "imad"), ("lop3", "ffma"), ("lop3", "prmt"), ("prmt", "hmul2bf"), ("imad", "hmul2bf"),
         ("ffma", "hmul2bf"), ("lop3", "shf"), ("lop3", "lop3", "hmul2bf"), ("lop3", "imad", "hmul2bf"), ("prmt", "ffma"),
         ("lop3", "lop3", "imad", "hmul2bf")]

body = []
for i, mix in enumerate(MIXES):
    steps = "\n".join("#pragma unroll\n      for (int c = 0; c < 8; c++) { " + OPS[op] + " }" for op in mix)
    body.append(f"""
template <> __device__ __forceinline__ void mixop<{i}>(uint32_t* x, uint32_t k1, uint32_t k2) {{
{steps}
}}""")

SRC = r"""
#include <torch/extension.h>
#include <stdint.h>
template <int M> __device__ __forceinline__ void mixop(uint32_t* x, uint32_t k1, uint32_t k2);
""" + "\n".join(body) + r"""
template <int M>
__global__ void __launch_bounds__(512, 1) pk(int iters, uint32_t* out, long long* cyc, uint32_t k1, uint32_t k2) {
  uint32_t x[8];
#pragma unroll
  for (int c = 0; c < 8; c++) x[c] = threadIdx.x * 0x9E3779B9u + c * 0x3f803f80u;
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int u = 0; u < 4; u++) mixop<M>(x, k1, k2);
  }
  long long t1 = clock64();
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
  uint32_t s = 0;
#pragma unroll
  for (int c = 0; c < 8; c++) s ^= x[c];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
torch::Tensor run(int64_t m, int64_t iters) {
  const int G = 132;
  auto out = torch::empty({G * 512}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  auto cyc = torch::zeros({G}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  switch (m) {
""" + "\n".join(f"    case {i}: pk<{i}><<<G, 512>>>((int)iters, (uint32_t*)out.data_ptr<int>(), (long long*)cyc.data_ptr<int64_t>(), 0x3f813f81u, 0x00010001u); break;" for i in range(len(MIXES))) + r"""
  }
  return cyc;
}
"""
m = load_inline("pipe_mb", cpp_sources="torch::Tensor run(int64_t m, int64_t iters);", cuda_sources=SRC, functions=["run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
iters = 2048
for i, mix in enumerate(MIXES):
    m.run(i, 16); torch.cuda.synchronize()
    cyc = m.run(i, iters).float(); torch.cuda.synchronize()
    ninstr = iters * 4 * 8 * len(mix) * 16 / 4      # warp-instructions per SMSP (16 warps / 4 SMSPs)
    per = cyc.median().item() / ninstr
    print(f"{'+'.join(mix):28s} {per:5.2f} cycles per warp-instruction per SMSP ({1 / per:4.2f} per cycle)", flush=True)
