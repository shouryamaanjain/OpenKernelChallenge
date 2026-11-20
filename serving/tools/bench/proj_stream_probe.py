"""How fast can one kernel stream the qkv_gate weight (2304 x 8192 bf16, 37.7 MB) on this GPU, by access pattern?

  flock /home/ubuntu/okc-work/.gpu.lock docker exec okc-serve python /work/serving/rig/bench/proj_stream_probe.py

frag: the dense_proj kernel's pattern: a warp reads rows g and g + 8 of a 16-row tile, lane (g, t) 16 B at k 8 t
      (8 rows x 64 B per instruction), kP steps of 32 k in flight, warps split k.
row:  a warp reads one row 512 B at a time (fully contiguous instruction), kP in flight.
Each CTA sums what it read into one word (so loads are not dead). CUDA graph, cold L2, median, fixed cost subtracted.
"""

import sys

import torch
from torch.utils.cpp_extension import load_inline

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

SRC = r"""
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ uint4 ldw(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
// grid: (rows/16) * CS CTAs, WK warps each; warp covers NS steps of 32 k
template <int NS, int WK, int P>
__global__ void frag(const __nv_bfloat16* w, unsigned* out, int k, int cs) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int slice = NS * WK * 32;
  const __nv_bfloat16* wp = w + (long)(blockIdx.x / cs * 16 + g) * k + (long)(blockIdx.x % cs) * slice + 8 * t;
  uint4 r[P][2];
  unsigned acc = 0;
#pragma unroll
  for (int s = 0; s < P; ++s) { r[s][0] = ldw(wp + (s * WK + warp) * 32); r[s][1] = ldw(wp + 8L * k + (s * WK + warp) * 32); }
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    acc ^= r[s % P][0].x ^ r[s % P][0].w ^ r[s % P][1].y ^ r[s % P][1].z;
    if (s + P < NS) { r[s % P][0] = ldw(wp + ((s + P) * WK + warp) * 32); r[s % P][1] = ldw(wp + 8L * k + ((s + P) * WK + warp) * 32); }
  }
  if (acc == 0x12345678u) out[blockIdx.x] = acc;
}
// grid: rows / RPC CTAs of RPC warps; warp w streams row (blockIdx * RPC + w) in 512-B pieces, P in flight
template <int P>
__global__ void rowk(const __nv_bfloat16* w, unsigned* out, int k, int split) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const long row = blockIdx.x / split * (blockDim.x / 32) + warp;
  const int per = k / split, pieces = per / 256;
  const __nv_bfloat16* wp = w + row * k + (long)(blockIdx.x % split) * per + 8 * lane;
  unsigned acc = 0;
  uint4 r[P];
#pragma unroll
  for (int s = 0; s < P; ++s) r[s] = ldw(wp + s * 256);
  for (int s = 0; s < pieces; s += P) {
#pragma unroll
    for (int j = 0; j < P; ++j) {
      acc ^= r[j].x ^ r[j].w;
      if (s + j + P < pieces) r[j] = ldw(wp + (s + j + P) * 256);
    }
  }
  if (acc == 0x12345678u) out[blockIdx.x] = acc;
}
void run_frag(torch::Tensor w, torch::Tensor out, int ns, int wk, int p, int cs) {
  const int k = w.size(1), rows = w.size(0);
  auto st = at::cuda::getCurrentCUDAStream();
  auto wp = (const __nv_bfloat16*)w.data_ptr(); auto op = (unsigned*)out.data_ptr();
  dim3 grid(rows / 16 * cs);
#define F(NS, WK, P) if (ns == NS && wk == WK && p == P) { frag<NS, WK, P><<<grid, WK * 32, 0, st>>>(wp, op, k, cs); return; }
  F(16, 2, 4) F(16, 2, 8) F(8, 4, 4) F(8, 4, 8) F(32, 2, 4) F(32, 2, 8) F(16, 4, 4) F(16, 4, 8) F(32, 1, 8) F(32, 1, 16) F(64, 1, 8) F(64, 1, 16)
  TORCH_CHECK(false, "no instance");
}
void run_row(torch::Tensor w, torch::Tensor out, int rpc, int split, int p) {
  const int k = w.size(1), rows = w.size(0);
  auto st = at::cuda::getCurrentCUDAStream();
  auto wp = (const __nv_bfloat16*)w.data_ptr(); auto op = (unsigned*)out.data_ptr();
  dim3 grid(rows / rpc * split);
  if (p == 4) rowk<4><<<grid, rpc * 32, 0, st>>>(wp, op, k, split);
  else if (p == 8) rowk<8><<<grid, rpc * 32, 0, st>>>(wp, op, k, split);
  else rowk<2><<<grid, rpc * 32, 0, st>>>(wp, op, k, split);
}
"""
CPP = "void run_frag(torch::Tensor w, torch::Tensor out, int ns, int wk, int p, int cs);\nvoid run_row(torch::Tensor w, torch::Tensor out, int rpc, int split, int p);"


def main():
    mod = load_inline("proj_stream_probe", cpp_sources=CPP, cuda_sources=SRC, functions=["run_frag", "run_row"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    w = torch.randn(2304, 8192, device="cuda").to(torch.bfloat16)
    out = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")
    fixed = B.fixed_cost(200)
    cases = []
    for ns, wk, p in ((16, 2, 4), (16, 2, 8), (8, 4, 4), (8, 4, 8), (32, 2, 4), (32, 2, 8), (16, 4, 8), (32, 1, 8), (32, 1, 16), (64, 1, 16)):
        cs = 8192 // (ns * wk * 32)
        cases.append((f"frag ns={ns} wk={wk} P={p} cs={cs} grid={144 * cs} x {wk} warps", lambda ns=ns, wk=wk, p=p, cs=cs: mod.run_frag(w, out, ns, wk, p, cs)))
    for rpc, split, p in ((8, 1, 8), (8, 2, 8), (8, 4, 8), (4, 4, 8), (16, 2, 8), (8, 8, 4), (4, 8, 8)):
        cases.append((f"row rpc={rpc} split={split} P={p} grid={2304 // rpc * split} x {rpc} warps", lambda rpc=rpc, split=split, p=p: mod.run_row(w, out, rpc, split, p)))
    x8 = torch.randn(8, 8192, device="cuda", dtype=torch.bfloat16)
    cases.append(("torch F.linear m=8 (cuBLAS)", lambda: torch.nn.functional.linear(x8, w)))
    graphs = [B.capture(f)[0] for _, f in cases]
    t = B.time_graphs(graphs, 300, fixed)
    for (name, _), v in zip(cases, t):
        print(f"{v:7.2f} us  {37.75 / v:5.2f} TB/s  {name}")


if __name__ == "__main__":
    main()
