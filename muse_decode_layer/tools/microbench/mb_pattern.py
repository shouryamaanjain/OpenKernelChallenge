# Does the per-warp-contiguous access pattern (2112 streams of 512 B steps) hurt DRAM bandwidth
# versus CTA-interleaved (each CTA reads 8 KB contiguous per step)?
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ uint4 ldg_nc(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// units of 512 B (32 lanes x 16 B). mode 0: warp-contiguous; mode 1: CTA-interleaved
template <int U, int MODE>
__global__ void k(const uint4* __restrict__ p, int units, float* out) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int cbeg = (long)units * blockIdx.x / gridDim.x, cend = (long)units * (blockIdx.x + 1) / gridDim.x;
    uint32_t acc = 0;
    if (MODE == 0) {
        int len = cend - cbeg;
        int wb = cbeg + (long)len * warp / nw, we = cbeg + (long)len * (warp + 1) / nw;
        for (int u0 = wb; u0 < we; u0 += U) {
            uint4 v[U];
            #pragma unroll
            for (int i = 0; i < U; i++) if (u0 + i < we) v[i] = ldg_nc(p + (size_t)(u0 + i) * 32 + lane); else v[i] = make_uint4(0,0,0,0);
            #pragma unroll
            for (int i = 0; i < U; i++) acc ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;
        }
    } else {
        for (int u0 = cbeg + warp; u0 < cend; u0 += U * nw) {
            uint4 v[U];
            #pragma unroll
            for (int i = 0; i < U; i++) { int u = u0 + i * nw; if (u < cend) v[i] = ldg_nc(p + (size_t)u * 32 + lane); else v[i] = make_uint4(0,0,0,0); }
            #pragma unroll
            for (int i = 0; i < U; i++) acc ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;
        }
    }
    if (acc == 0x12345678u) out[0] = acc;
}
void run(torch::Tensor p, torch::Tensor out, int blocks, int threads, int u, int mode) {
    auto st = at::cuda::getCurrentCUDAStream();
    int units = p.numel() / 512;
    #define L(UU, M) k<UU, M><<<blocks, threads, 0, st>>>((const uint4*)p.data_ptr(), units, out.data_ptr<float>())
    if (mode == 0) { if (u == 4) L(4, 0); else if (u == 8) L(8, 0); else L(16, 0); }
    else { if (u == 4) L(4, 1); else if (u == 8) L(8, 1); else L(16, 1); }
}
"""
mod = load_inline("mb_pattern", cpp_sources="void run(torch::Tensor p, torch::Tensor out, int blocks, int threads, int u, int mode);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
def graph_time(fn, reps=30):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize()
    v = sorted(a.elapsed_time(b) * 1e3 for a, b in ts); return v[len(v) // 2]
z = torch.zeros(1, device="cuda"); fixed = graph_time(lambda: z.add_(1))
out = torch.zeros(4, device="cuda")
for mb in (17, 38, 67):
    p = torch.empty(mb << 20, dtype=torch.uint8, device="cuda")
    res = []
    for blocks, threads in ((132, 512), (132, 1024), (264, 512)):
        for u in (4, 8, 16):
            for mode in (0, 1):
                t = graph_time(lambda: mod.run(p, out, blocks, threads, u, mode)) - fixed
                res.append(f"{blocks}x{threads} u{u} m{mode}: {mb * 1.048576 / t:.2f}")
    print(f"{mb} MB:\n  " + "\n  ".join(res))
