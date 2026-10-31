# Does mma.sync m16n8k16 bf16 keep subnormal A inputs exact? A = E2M1 codes by bit placement (value * 2^-126),
# B = activations pre-scaled by 2^60; compare D against an exact fp64 reference.
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_bf16.h>
#include <stdint.h>
__global__ void k(const uint32_t* A, const uint32_t* B, float* D) {
  int lane = threadIdx.x;
  uint32_t a0 = A[lane*4+0], a1 = A[lane*4+1], a2 = A[lane*4+2], a3 = A[lane*4+3];
  uint32_t b0 = B[lane*2+0], b1 = B[lane*2+1];
  float d0=0,d1=0,d2=0,d3=0;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
  D[lane*4+0]=d0; D[lane*4+1]=d1; D[lane*4+2]=d2; D[lane*4+3]=d3;
}
torch::Tensor run(torch::Tensor A, torch::Tensor B) {
  auto D = torch::zeros({128}, A.options().dtype(torch::kFloat32));
  k<<<1,32>>>((const uint32_t*)A.data_ptr(), (const uint32_t*)B.data_ptr(), D.data_ptr<float>());
  return D;
}
"""
m = load_inline("subn_mma_t", cpp_sources="torch::Tensor run(torch::Tensor A, torch::Tensor B);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
torch.manual_seed(0)
def bf16_bits_to_float(bits):  # int32 tensor of 16-bit patterns -> float64 values
    return (bits.to(torch.int32) << 16).view(torch.float32).double()
for trial in range(4):
    codes = torch.randint(0, 16, (16, 16), dtype=torch.int32)        # [row m][k]
    s, mag = codes >> 3, codes & 7
    bits = (s << 15) | (mag << 6)                                     # e1 e0 m at bf16 bits 8,7,6
    Aval = bf16_bits_to_float(bits)                                   # = true * 2^-126 (0.5 code subnormal)
    x = torch.randn(16, 8, dtype=torch.float64)                       # [k][n]
    if trial >= 2: x = x * 1e-3
    xb = (x * 2.0**60).to(torch.bfloat16)                             # exact power-of-2 pre-scale
    Bval = xb.double()
    ref = Aval @ Bval                                                 # [16][8]
    # fragments (PTX m16n8k16 layout): a0 (r=g, k=2c..2c+1), a1 (r=g+8, k=2c..), a2 (r=g, k=2c+8..), a3 (r=g+8, k=2c+8..)
    Ap = torch.zeros(32*4, dtype=torch.int64); Bp = torch.zeros(32*2, dtype=torch.int64)
    xbits = (xb.view(torch.int16).to(torch.int64) & 0xFFFF)
    for lane in range(32):
        g, c = lane >> 2, lane & 3
        def pk(lo, hi): return (int(lo) & 0xFFFF) | ((int(hi) & 0xFFFF) << 16)
        Ap[lane*4+0] = pk(bits[g, 2*c], bits[g, 2*c+1]); Ap[lane*4+1] = pk(bits[g+8, 2*c], bits[g+8, 2*c+1])
        Ap[lane*4+2] = pk(bits[g, 2*c+8], bits[g, 2*c+9]); Ap[lane*4+3] = pk(bits[g+8, 2*c+8], bits[g+8, 2*c+9])
        Bp[lane*2+0] = pk(xbits[2*c, g], xbits[2*c+1, g]); Bp[lane*2+1] = pk(xbits[2*c+8, g], xbits[2*c+9, g])
    A_t = Ap.to(torch.int32).cuda() if False else torch.tensor([int(v) - (1<<32) if v >= (1<<31) else int(v) for v in Ap.tolist()], dtype=torch.int32).cuda()
    B_t = torch.tensor([int(v) - (1<<32) if v >= (1<<31) else int(v) for v in Bp.tolist()], dtype=torch.int32).cuda()
    D = m.run(A_t, B_t).cpu().double()
    out = torch.zeros(16, 8, dtype=torch.float64)
    for lane in range(32):
        g, c = lane >> 2, lane & 3
        out[g, 2*c], out[g, 2*c+1], out[g+8, 2*c], out[g+8, 2*c+1] = D[lane*4], D[lane*4+1], D[lane*4+2], D[lane*4+3]
    rel = ((out - ref).norm() / ref.norm()).item()
    # same with the subnormal codes zeroed (what a flush would give)
    flushA = Aval.clone(); flushA[(mag >> 1) == 0] = 0.0
    relflush = ((flushA @ Bval - ref).norm() / ref.norm()).item()
    print(f"trial {trial}: rel err vs exact {rel:.3e}   (if subnormals were flushed: {relflush:.3e})  max|ref| {ref.abs().max().item():.3e}")
