"""DRAM microbenchmark for the paged-KV read pattern of decode attention (page size 1, 128-B K and V lines per token).
Patterns over a pool of `total` pages of which `live` are used (the reference draws scattered pages via randperm):
  rand   : live pages in random (page-table) order  -- what a per-request gather does today
  sorted : live pages in ascending address order     -- an owner-computes sweep over the pool (holes = dead pages)
  dense  : every page of the pool in order           -- plain streaming reference
Each lane-octet reads one 128-B K line and the matching V line (16 B per lane each); U independent steps in flight.
usage (inside the container, under the GPU lock):
  flock /work/.gpu.lock python dev/mb/kvgather.py [--batch 32 --ctx 80000 --cps 2 --unroll 8]
"""
import argparse, os, time, torch
from torch.utils.cpp_extension import load_inline

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--ctx", type=int, default=80000)
ap.add_argument("--spread", type=float, default=0.075)
ap.add_argument("--cps", type=int, default=2, help="CTAs per SM")
ap.add_argument("--unroll", type=int, default=8)
ap.add_argument("--reps", type=int, default=5)
args = ap.parse_args()

src = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#ifndef LOADFN
#define LOADFN __ldg
#endif
template <int U>
__global__ void __launch_bounds__(256) gather_kernel(const uint4* __restrict__ K, const uint4* __restrict__ V,
                                                     const int* __restrict__ order, int n, uint32_t* __restrict__ sink) {
  // warp w handles pages order[base + 4*i + lane/8] for i in its range; lane%8 picks the 16-B piece of the 128-B line
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gw = blockIdx.x * 8 + warp, nw = gridDim.x * 8;
  const int per_step = 4;                       // pages per warp per step
  const int steps = (n + per_step - 1) / per_step;
  uint32_t acc = 0;
  for (int s0 = gw * U; s0 < steps; s0 += nw * U) {
    uint4 kv[U], vv[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int s = s0 + u;
      const int pi = s * per_step + (lane >> 3);
      int page = 0;
      if (s < steps && pi < n) page = __ldg(order + pi);
      const size_t off = (size_t)page * 8 + (lane & 7);
      kv[u] = LOADFN(K + off);
      vv[u] = LOADFN(V + off);
    }
#pragma unroll
    for (int u = 0; u < U; u++) acc ^= kv[u].x ^ kv[u].w ^ vv[u].y ^ vv[u].z;
  }
  if (acc == 0x12345678u) sink[gw] = acc;      // practically never: keeps the loads alive
}
// plain streaming reference: every lane reads consecutive 16-B pieces, U in flight, grid-stride
template <int U>
__global__ void __launch_bounds__(256) stream_kernel(const uint4* __restrict__ K, size_t n16, uint32_t* __restrict__ sink) {
  const size_t tid = (size_t)blockIdx.x * 256 + threadIdx.x, nt = (size_t)gridDim.x * 256;
  uint32_t acc = 0;
  for (size_t i = tid; i < n16; i += nt * U) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; u++) { const size_t j = i + (size_t)u * nt; v[u] = (j < n16) ? LOADFN(K + j) : make_uint4(0, 0, 0, 0); }
#pragma unroll
    for (int u = 0; u < U; u++) acc ^= v[u].x ^ v[u].w;
  }
  if (acc == 0x12345678u) sink[tid & 1023] = acc;
}
void stream(torch::Tensor K, torch::Tensor sink, int64_t grid, int64_t unroll) {
  auto s = at::cuda::getCurrentCUDAStream();
  const uint4* k = reinterpret_cast<const uint4*>(K.data_ptr<uint8_t>());
  uint32_t* sk = reinterpret_cast<uint32_t*>(sink.data_ptr<int>());
  const size_t n16 = K.numel() / 16;
  switch (unroll) {
    case 4: stream_kernel<4><<<(int)grid, 256, 0, s>>>(k, n16, sk); break;
    case 8: stream_kernel<8><<<(int)grid, 256, 0, s>>>(k, n16, sk); break;
    case 16: stream_kernel<16><<<(int)grid, 256, 0, s>>>(k, n16, sk); break;
    default: TORCH_CHECK(false, "unroll");
  }
}
void gather(torch::Tensor K, torch::Tensor V, torch::Tensor order, torch::Tensor sink, int64_t grid, int64_t unroll) {
  const int n = (int)order.numel();
  auto s = at::cuda::getCurrentCUDAStream();
  const uint4* k = reinterpret_cast<const uint4*>(K.data_ptr<uint8_t>());
  const uint4* v = reinterpret_cast<const uint4*>(V.data_ptr<uint8_t>());
  const int* o = order.data_ptr<int>();
  uint32_t* sk = reinterpret_cast<uint32_t*>(sink.data_ptr<int>());
  switch (unroll) {
    case 4: gather_kernel<4><<<(int)grid, 256, 0, s>>>(k, v, o, n, sk); break;
    case 8: gather_kernel<8><<<(int)grid, 256, 0, s>>>(k, v, o, n, sk); break;
    case 16: gather_kernel<16><<<(int)grid, 256, 0, s>>>(k, v, o, n, sk); break;
    default: TORCH_CHECK(false, "unroll");
  }
}
'''
mod = load_inline("kvgather_mb_" + os.environ.get("LOADFN", "__ldg").strip("_"), cpp_sources="void gather(torch::Tensor K, torch::Tensor V, torch::Tensor order, torch::Tensor sink, int64_t grid, int64_t unroll);\nvoid stream(torch::Tensor K, torch::Tensor sink, int64_t grid, int64_t unroll);",
                  cuda_sources=src, functions=["gather", "stream"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DLOADFN=" + os.environ.get("LOADFN", "__ldg")],
                  build_directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".kvgather_build"), verbose=False)

dev = "cuda"
torch.manual_seed(1)
B, ctx, sp = args.batch, args.ctx, args.spread
longest = int(ctx * (1 + sp) + 0.999)
lens = (ctx * (1 + sp * (2 * torch.rand(B) - 1))).long().clamp(1, longest)
total = B * longest
live = int(lens.sum())
perm = torch.randperm(total).to(torch.int32)
live_rand = perm[:live].to(dev)                 # page-table order (random addresses)
live_sorted = torch.sort(perm[:live])[0].to(dev)
dense = torch.arange(total, dtype=torch.int32, device=dev)
K = torch.randint(0, 255, (total * 128,), dtype=torch.uint8, device=dev)
V = torch.randint(0, 255, (total * 128,), dtype=torch.uint8, device=dev)
sink = torch.zeros(132 * 8 * 8, dtype=torch.int32, device=dev)
flush = torch.empty(96 << 20, dtype=torch.uint8, device=dev)
sms = torch.cuda.get_device_properties(0).multi_processor_count
grid = sms * args.cps
print(f"pool {total} pages ({total * 256 / 1e6:.0f} MB K+V), live {live} ({100 * live / total:.1f}%), grid {grid} x 256 thr, unroll {args.unroll}, {torch.cuda.get_device_name()}")

def bench_stream(unroll):
    ts = []
    for _ in range(args.reps):
        flush.fill_(1); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); mod.stream(K, sink, grid, unroll); mod.stream(V, sink, grid, unroll); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    ts.sort(); t = ts[len(ts) // 2]
    print(f"  stream   U{unroll:2d}: {t:8.1f} us  {2 * K.numel() / t / 1e6:.2f} TB/s  ({2 * K.numel() / 1e6:.0f} MB)")

def bench(order, name, unroll):
    ts = []
    for _ in range(args.reps):
        flush.fill_(1)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        mod.gather(K, V, order, sink, grid, unroll)
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    ts.sort()
    t = ts[len(ts) // 2]
    byts = order.numel() * 256
    print(f"  {name:8s} U{unroll:2d}: {t:8.1f} us  {byts / t / 1e6:.2f} TB/s  ({byts / 1e6:.0f} MB)")

for U in sorted({args.unroll, 4, 16}):
    bench_stream(U)
    bench(dense, "dense", U)
    bench(live_sorted, "sorted", U)
    bench(live_rand, "rand", U)
