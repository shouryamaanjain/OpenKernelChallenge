"""Does mma.sync m16n8k16 bf16 keep subnormal bf16 A inputs (e.g. 0.5 x 2^-126) and produce subnormal-free fp32 when B
is scaled by 2^100? Compare against fp64."""
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
__global__ void k(const uint32_t* a, const uint32_t* b, float* d) {
  const int lane = threadIdx.x;
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t a0 = a[lane * 4 + 0], a1 = a[lane * 4 + 1], a2 = a[lane * 4 + 2], a3 = a[lane * 4 + 3];
  uint32_t b0 = b[lane * 2 + 0], b1 = b[lane * 2 + 1];
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  for (int i = 0; i < 4; i++) d[lane * 4 + i] = c[i];
}
void run(torch::Tensor a, torch::Tensor b, torch::Tensor d) {
  k<<<1, 32>>>((const uint32_t*)a.data_ptr(), (const uint32_t*)b.data_ptr(), d.data_ptr<float>());
}
"""
m = load_inline("mma_denorm", cpp_sources="void run(torch::Tensor a, torch::Tensor b, torch::Tensor d);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
# A [16 x 16] in the m16n8k16 fragment layout; values = e2m1 codes x 2^-126 as bf16 (incl. subnormal 0.5 x 2^-126)
vals = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
g = torch.Generator().manual_seed(0)
A = (vals[torch.randint(0, 8, (16, 16), generator=g)] * torch.where(torch.rand(16, 16, generator=g) < 0.5, -1.0, 1.0)) * 2.0 ** -126
B = torch.randn((16, 8), generator=g, dtype=torch.float64).to(torch.bfloat16).double() * 2.0 ** 100
Ab = A.to(torch.bfloat16); Bb = B.to(torch.bfloat16)
assert torch.equal(Ab.double(), A), "A not exact in bf16"
assert torch.equal(Bb.double(), B), "B not exact in bf16"
# fragment packing (row-major A, col-major B), per lane: g = lane >> 2, c = lane & 3
def pack2(x, y):
    xi = x.view(torch.int16).to(torch.int32) & 0xFFFF; yi = y.view(torch.int16).to(torch.int32) & 0xFFFF
    return (xi | (yi << 16)).to(torch.int32)
a = torch.zeros((32, 4), dtype=torch.int32); b = torch.zeros((32, 2), dtype=torch.int32)
for lane in range(32):
    gg, c = lane >> 2, lane & 3
    a[lane, 0] = pack2(Ab[gg, 2 * c], Ab[gg, 2 * c + 1]); a[lane, 1] = pack2(Ab[gg + 8, 2 * c], Ab[gg + 8, 2 * c + 1])
    a[lane, 2] = pack2(Ab[gg, 2 * c + 8], Ab[gg, 2 * c + 9]); a[lane, 3] = pack2(Ab[gg + 8, 2 * c + 8], Ab[gg + 8, 2 * c + 9])
    b[lane, 0] = pack2(Bb[2 * c, gg], Bb[2 * c + 1, gg]); b[lane, 1] = pack2(Bb[2 * c + 8, gg], Bb[2 * c + 9, gg])
d = torch.zeros((32, 4), dtype=torch.float32, device="cuda")
m.run(a.cuda(), b.cuda(), d)
D = torch.zeros((16, 8), dtype=torch.float64)
dd = d.cpu().double()
for lane in range(32):
    gg, c = lane >> 2, lane & 3
    D[gg, 2 * c], D[gg, 2 * c + 1], D[gg + 8, 2 * c], D[gg + 8, 2 * c + 1] = dd[lane]
R = A @ B
print("max rel err", ((D - R).abs().max() / R.abs().max()).item(), "| D range", D.abs().max().item())
# same with only the subnormal codes (+-0.5): does the tensor core keep them?
A2 = torch.where(A.abs() == 0.5 * 2.0 ** -126, A, torch.zeros_like(A))
Ab = A2.to(torch.bfloat16)
for lane in range(32):
    gg, c = lane >> 2, lane & 3
    a[lane, 0] = pack2(Ab[gg, 2 * c], Ab[gg, 2 * c + 1]); a[lane, 1] = pack2(Ab[gg + 8, 2 * c], Ab[gg + 8, 2 * c + 1])
    a[lane, 2] = pack2(Ab[gg, 2 * c + 8], Ab[gg, 2 * c + 9]); a[lane, 3] = pack2(Ab[gg + 8, 2 * c + 8], Ab[gg + 8, 2 * c + 9])
m.run(a.cuda(), b.cuda(), d)
dd = d.cpu().double()
for lane in range(32):
    gg, c = lane >> 2, lane & 3
    D[gg, 2 * c], D[gg, 2 * c + 1], D[gg + 8, 2 * c], D[gg + 8, 2 * c + 1] = dd[lane]
R = A2 @ B
print("subnormal-only: max rel err", ((D - R).abs().max() / R.abs().max()).item(), "| D max", D.abs().max().item(), "R max", R.abs().max().item())
