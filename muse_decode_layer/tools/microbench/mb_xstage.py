# x-staging latency at kernel start: 132 CTAs each TMA-load TR rows x KB cols (bf16) of a [32][8192] tensor.
import sys, torch
sys.path.insert(0, "/work/harness")
from torch.utils.cpp_extension import load_inline
from run import flush_l2
src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ unsigned long long g_t[132][2];
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__global__ void __launch_bounds__(512, 1) kx(const uint16_t* __restrict__ x, int TR, int KB, int nb, int mode, float* out) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) uint64_t bar;
    unsigned long long t0 = gt();
    const int band = (blockIdx.x * nb) / gridDim.x;
    if (threadIdx.x == 0) {
        uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar);
        asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(b));
        asm volatile("fence.mbarrier_init.release.cluster;");
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(TR * KB * 2));
        for (int n = 0; n < TR; n++) {
            const uint16_t* srcp = mode == 0 ? x + (size_t)n * 8192 + band * KB                       // shared band (as in the kernel)
                                             : x + (size_t)blockIdx.x * TR * KB + (size_t)n * KB;     // private contiguous region
            uint32_t d = (uint32_t)__cvta_generic_to_shared(smem + n * (KB * 2 + 32));
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(d), "l"(srcp), "r"(KB * 2), "r"(b) : "memory");
        }
    }
    __syncthreads();
    uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar);
    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(b), "r"(0) : "memory");
    if (threadIdx.x == 0) { g_t[blockIdx.x][0] = t0; g_t[blockIdx.x][1] = gt(); out[blockIdx.x] = smem[5]; }
}
void run(torch::Tensor x, int64_t TR, int64_t KB, int64_t nb, int64_t mode, torch::Tensor out) {
    size_t sm = TR * (KB * 2 + 32);
    cudaFuncSetAttribute(kx, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    kx<<<132, 512, sm, at::cuda::getCurrentCUDAStream()>>>((const uint16_t*)x.data_ptr(), TR, KB, nb, mode, out.data_ptr<float>());
}
torch::Tensor times() {
    auto o = torch::empty({132 * 2}, torch::dtype(torch::kInt64));
    cudaMemcpyFromSymbol(o.data_ptr<int64_t>(), g_t, sizeof(unsigned long long) * 132 * 2);
    return o;
}
"""
ext = load_inline("mb_xstage1", cpp_sources="void run(torch::Tensor x, int64_t TR, int64_t KB, int64_t nb, int64_t mode, torch::Tensor out); torch::Tensor times();",
                  cuda_sources=src, functions=["run", "times"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
x = torch.randn(132 * 32 * 1024 * 2, device="cuda").to(torch.bfloat16)   # big enough for private regions
out = torch.zeros(132, device="cuda")
for (TR, KB, nb) in ((1, 8192, 1), (8, 4096, 2), (16, 2048, 4), (32, 1024, 8)):
    for mode in (0, 1):
        for flush in (True, False):
            res = []
            for _ in range(10):
                if flush: flush_l2()
                torch.cuda.synchronize()
                ext.run(x, TR, KB, nb, mode, out); torch.cuda.synchronize()
                t = ext.times().view(132, 2).double()
                d = (t[:, 1] - t[:, 0]) / 1e3
                res.append((d.median().item(), d.max().item()))
            res.sort()
            print(f"TR={TR:2d} KB={KB:5d} {'shared-band' if mode == 0 else 'private    '} {'cold' if flush else 'warm'}: per-CTA load med {res[5][0]:5.2f} max {res[5][1]:5.2f} us")
