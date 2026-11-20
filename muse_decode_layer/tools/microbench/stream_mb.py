"""Streaming microbenchmark: which TMA bulk-copy structure streams fastest from DRAM (cold L2)?
Each CTA streams a contiguous region of `per_cta` bytes. Variants:
  0: per-warp rings (16 warps), each warp copies CH-byte pieces of each CTA-chunk (moe5-like: warps interleaved)
  1: per-warp rings, each warp streams its own contiguous 1/16 of the CTA region (old moe_gemv-like)
  2: single producer thread, copies of CH bytes, S stages, consumers release (wgemm-like)
usage: python stream_mb.py"""
import os
import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define DEV __device__ __forceinline__
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}

// variant 0/1: per-warp rings
__global__ void __launch_bounds__(512, 1) warp_rings(const unsigned char* __restrict__ src, long per_cta, int ch, int S, int mode, int* sink, int hint) {
    extern __shared__ __align__(128) unsigned char smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned char* ring = smem + (size_t)warp * S * ch;
    uint64_t* bars = (uint64_t*)(smem + 16 * S * ch) + warp * S;
    const unsigned char* base = src + per_cta * blockIdx.x;
    const long nchunks = per_cta / ((long)ch * 16);   // pieces per warp
    uint64_t pol = 0;
    if (hint) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    auto addr = [&](long i) -> const unsigned char* {
        if (mode == 0) return base + (i * 16 + warp) * (long)ch;             // warps interleaved
        return base + ((long)warp * nchunks + i) * ch;                         // warp-contiguous
    };
    if (lane == 0) {
        for (int i = 0; i < S; i++) mbar_init(smem_u32(&bars[i]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < S && i < nchunks; i++) {
            mbar_expect_tx(smem_u32(&bars[i]), ch);
            if (hint) bulk_g2s_hint(smem_u32(ring + i * ch), addr(i), ch, smem_u32(&bars[i]), pol);
            else bulk_g2s(smem_u32(ring + i * ch), addr(i), ch, smem_u32(&bars[i]));
        }
    }
    __syncwarp();
    int acc = 0;
    for (long i = 0; i < nchunks; i++) {
        const int slot = i % S;
        mbar_wait(smem_u32(&bars[slot]), (i / S) & 1);
        acc += ring[slot * ch + lane * 4];
        __syncwarp();
        if (lane == 0 && i + S < nchunks) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbar_expect_tx(smem_u32(&bars[slot]), ch);
            if (hint) bulk_g2s_hint(smem_u32(ring + slot * ch), addr(i + S), ch, smem_u32(&bars[slot]), pol);
            else bulk_g2s(smem_u32(ring + slot * ch), addr(i + S), ch, smem_u32(&bars[slot]));
        }
    }
    if (acc == 0x7fffffff) sink[0] = acc;
}

// variant 2: single producer, CTA-wide stages of ch bytes, 16 consumer warps each touch every stage
__global__ void __launch_bounds__(544, 1) producer(const unsigned char* __restrict__ src, long per_cta, int ch, int S, int* sink, int hint) {
    extern __shared__ __align__(128) unsigned char smem[];
    uint64_t* full = (uint64_t*)(smem + (size_t)S * ch);
    uint64_t* empty = full + S;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned char* base = src + per_cta * blockIdx.x;
    const long n = per_cta / ch;
    uint64_t pol = 0;
    if (hint) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    if (threadIdx.x == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 16); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 16) {
        if (lane == 0) {
            for (long i = 0; i < n; i++) {
                const int slot = i % S;
                if (i >= S) mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
                mbar_expect_tx(smem_u32(&full[slot]), ch);
                if (hint) bulk_g2s_hint(smem_u32(smem + slot * ch), base + i * ch, ch, smem_u32(&full[slot]), pol);
                else bulk_g2s(smem_u32(smem + slot * ch), base + i * ch, ch, smem_u32(&full[slot]));
            }
        }
        return;
    }
    int acc = 0;
    for (long i = 0; i < n; i++) {
        const int slot = i % S;
        mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
        acc += smem[slot * ch + warp * 128 + lane * 4];
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&empty[slot]));
    }
    if (acc == 0x7fffffff) sink[0] = acc;
}

void run(torch::Tensor buf, int64_t per_cta, int64_t ch, int64_t S, int64_t variant, torch::Tensor sink, int64_t hint, int64_t grid) {
    auto st = at::cuda::getCurrentCUDAStream();
    if (variant <= 1) {
        size_t sm = (size_t)16 * S * ch + 16 * S * 8;
        cudaFuncSetAttribute(warp_rings, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
        warp_rings<<<grid, 512, sm, st>>>((const unsigned char*)buf.data_ptr(), per_cta, (int)ch, (int)S, (int)variant, sink.data_ptr<int>(), (int)hint);
    } else {
        size_t sm = (size_t)S * ch + 2 * S * 8;
        cudaFuncSetAttribute(producer, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
        producer<<<grid, 544, sm, st>>>((const unsigned char*)buf.data_ptr(), per_cta, (int)ch, (int)S, sink.data_ptr<int>(), (int)hint);
    }
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
"""
ext = load_inline("stream_mb2", cpp_sources="void run(torch::Tensor buf, int64_t per_cta, int64_t ch, int64_t S, int64_t variant, torch::Tensor sink, int64_t hint, int64_t grid);",
                  cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
FLUSH = torch.ones(64 << 20, dtype=torch.float32, device="cuda")


def bench(fn, reps=25):
    g = torch.cuda.CUDAGraph()
    fn(); torch.cuda.synchronize()
    with torch.cuda.graph(g):
        fn()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        FLUSH.sum()
        st.record(); g.replay(); en.record(); torch.cuda.synchronize()
        ts.append(st.elapsed_time(en) * 1000)
    ts.sort()
    return ts[len(ts) // 2]


buf = torch.zeros(700 << 20, dtype=torch.uint8, device="cuda")
sink = torch.zeros(1, dtype=torch.int32, device="cuda")
g0 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g0):
    sink.add_(0)
base = bench(lambda: sink.add_(0))
print(f"empty graph {base:.1f} us")
for total_mb in (37.7, 132.0):
    per_cta = int(total_mb * 1e6 / 132) // 36864 * 36864
    tot = per_cta * 132
    for name, var, ch, S in [("warp-interleaved 2304x3", 0, 2304, 3), ("warp-interleaved 2304x5", 0, 2304, 5),
                             ("warp-contig 2304x3", 1, 2304, 3), ("warp-contig 4608x2", 1, 4608, 2), ("warp-contig 4608x3", 1, 4608, 3),
                             ("producer 16K x6", 2, 16384, 6), ("producer 36.9K x3", 2, 36864, 3), ("producer 9216 x10", 2, 9216, 10)]:
        for hint in (0, 1):
            t = bench(lambda: ext.run(buf, per_cta, ch, S, var, sink, hint, 132))
            print(f"{total_mb:6.1f} MB  {name:26s} hint={hint}  {t - base:6.1f} us  {tot / 1e6 / (t - base):.2f} TB/s")
