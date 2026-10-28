"""Throughput of skinny tensor-core ops on one SM: (a) wgmma m64n8k16 SS (2 warpgroups, operands in smem, 4 per
group, commit + wait<1> per group like wgemm), (b) mma.sync m16n8k16 (8 warps, A/B in registers, 4 independent
accumulators). Prints cycles per instruction and per 8192 MACs (= one m64n8k16). usage: python wgmma_n8.py"""
import os
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
import torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <cuda.h>
#include <stdint.h>
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO 1024
    uint64_t d = 0;
    d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
    d |= (uint64_t)1 << 16;
    d |= (uint64_t)(1024 >> 4) << 32;
    d |= (uint64_t)1 << 62;
    return d;
}
__global__ void __launch_bounds__(256, 1) k_wgmma(long long* out, int iters, int N_PER_GROUP) {
    extern __shared__ __align__(1024) unsigned char sm[];
    for (int i = threadIdx.x; i < 32768 / 4; i += blockDim.x) ((uint32_t*)sm)[i] = 0x3c003c00u;
    __syncthreads();
    const int wg = threadIdx.x >> 7;
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    const uint32_t a0 = (uint32_t)__cvta_generic_to_shared(sm) + wg * 64 * 128;
    const uint32_t b0 = (uint32_t)__cvta_generic_to_shared(sm) + 16384;
    long long t0 = clock64();
    for (int it = 0; it < iters; it++) {
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            uint64_t da = make_desc(a0 + k * 32), db = make_desc(b0 + k * 32);
            asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db));
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    long long t1 = clock64();
    if (threadIdx.x == 0) { out[0] = t1 - t0; }
    if (d[0] == 123.f) out[1] = (long long)d[1];
}
__global__ void __launch_bounds__(256, 1) k_mma(long long* out, int iters) {
    float d[4][4];
    #pragma unroll
    for (int q = 0; q < 4; q++) for (int i = 0; i < 4; i++) d[q][i] = 0.f;
    uint32_t a[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u}, b0 = 0x3c003c00u, b1 = 0x3c003c00u;
    a[0] ^= threadIdx.x;
    long long t0 = clock64();
    for (int it = 0; it < iters; it++) {
        #pragma unroll
        for (int q = 0; q < 4; q++)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[q][0]), "+f"(d[q][1]), "+f"(d[q][2]), "+f"(d[q][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
    long long t1 = clock64();
    if (threadIdx.x == 0) out[0] = t1 - t0;
    float s = 0.f;
    for (int q = 0; q < 4; q++) for (int i = 0; i < 4; i++) s += d[q][i];
    if (s == 123.f) out[1] = 1;
}
void run_wgmma(torch::Tensor out, int64_t iters) {
    cudaFuncSetAttribute(k_wgmma, cudaFuncAttributeMaxDynamicSharedMemorySize, 40960);
    k_wgmma<<<1, 256, 40960>>>((long long*)out.data_ptr<int64_t>(), (int)iters, 4);
}
void run_mma(torch::Tensor out, int64_t iters) { k_mma<<<1, 256>>>((long long*)out.data_ptr<int64_t>(), (int)iters); }
"""
CPP = "void run_wgmma(torch::Tensor out, int64_t iters);\nvoid run_mma(torch::Tensor out, int64_t iters);"
m = load_inline("mb_wgmma_n8", cpp_sources=CPP, cuda_sources=SRC, functions=["run_wgmma", "run_mma"],
                extra_cuda_cflags=["-O3"], verbose=False)
out = torch.zeros(4, dtype=torch.int64, device="cuda")
for name, fn in (("wgmma m64n8k16 SS, 2 WGs x 4 per group", m.run_wgmma), ("mma.sync m16n8k16, 8 warps x 4 indep", m.run_mma)):
    for iters in (1000, 4000):
        fn(out, iters); torch.cuda.synchronize()
        fn(out, iters); torch.cuda.synchronize()
        cyc = int(out[0])
        if "wgmma" in name:
            n_instr_sm = iters * 4 * 2           # per SM: 2 warpgroups x 4 wgmma per iteration
            macs = n_instr_sm * 64 * 8 * 16
        else:
            n_instr_sm = iters * 4 * 8           # 8 warps x 4 mma per iteration
            macs = n_instr_sm * 16 * 8 * 16
        print(f"{name}: iters {iters}: {cyc} cycles, {cyc / n_instr_sm:.1f} cycles per instruction (SM), "
              f"{cyc / (macs / 8192):.1f} cycles per 8192 MACs, {macs / cyc:.0f} MACs/cycle/SM", flush=True)
