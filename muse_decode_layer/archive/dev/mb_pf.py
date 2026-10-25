# prefetch throughput: one warp per SM issues L2 prefetches (LSU prefetch.global.L2 vs TMA cp.async.bulk.prefetch.L2)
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
__global__ void kpf(const char* __restrict__ p, long bytes_per_cta, int mode, int nw) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned long long t0 = gt();
    const char* base = p + (size_t)blockIdx.x * bytes_per_cta;
    if (warp < nw) {
        if (mode == 0) {
            for (long off = (warp * 32 + lane) * 128L; off < bytes_per_cta; off += 32L * 128 * nw)
                asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(base + off));
        } else if (mode == 1) {
            for (long off = (warp * 32 + lane) * 128L; off < bytes_per_cta; off += 32L * 128 * nw)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(base + off));
        } else {
            if (lane == 0)
                for (long off = warp * 16384L; off < bytes_per_cta; off += 16384L * nw)
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base + off), "r"(16384) : "memory");
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { g_t[blockIdx.x][0] = t0; g_t[blockIdx.x][1] = gt(); }
}
// second kernel: read the same data with TMA-free plain loads, measure time (shows whether data is in L2)
__global__ void kread(const int4* __restrict__ p, long n16_per_cta, float* out) {
    unsigned long long t0 = gt();
    const int4* base = p + (size_t)blockIdx.x * n16_per_cta;
    int acc = 0;
    for (long i = threadIdx.x; i < n16_per_cta; i += blockDim.x) { int4 v = __ldcg(base + i); acc ^= v.x ^ v.w; }
    if (acc == 0x1234567) out[0] = acc;
    __syncthreads();
    if (threadIdx.x == 0) { g_t[blockIdx.x][0] = t0; g_t[blockIdx.x][1] = gt(); }
}
void run_pf(torch::Tensor p, long bytes_per_cta, int64_t mode, int64_t nw) {
    kpf<<<132, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)p.data_ptr(), bytes_per_cta, (int)mode, (int)nw);
}
void run_read(torch::Tensor p, long bytes_per_cta, torch::Tensor out) {
    kread<<<132, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const int4*)p.data_ptr(), bytes_per_cta / 16, out.data_ptr<float>());
}
torch::Tensor times() {
    auto o = torch::empty({132 * 2}, torch::dtype(torch::kInt64));
    cudaMemcpyFromSymbol(o.data_ptr<int64_t>(), g_t, sizeof(unsigned long long) * 132 * 2);
    return o;
}
"""
ext = load_inline("mb_pf1", cpp_sources="void run_pf(torch::Tensor p, long bytes_per_cta, int64_t mode, int64_t nw); void run_read(torch::Tensor p, long bytes_per_cta, torch::Tensor out); torch::Tensor times();",
                  cuda_sources=src, functions=["run_pf", "run_read", "times"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
MB = 30
bpc = MB * 1024 * 1024 // 132 // 16384 * 16384
p = torch.randint(0, 255, (bpc * 132,), dtype=torch.uint8, device="cuda")
out = torch.zeros(1, device="cuda")
def span():
    t = ext.times().view(132, 2).double()
    return ((t[:, 1].max() - t[:, 0].min()) / 1e3).item()
for mode, name in ((0, "LSU prefetch evict_last"), (1, "LSU prefetch"), (2, "TMA bulk prefetch")):
    for nw in (1, 4, 16):
        flush_l2(); torch.cuda.synchronize()
        ext.run_pf(p, bpc, mode, nw); torch.cuda.synchronize(); s1 = span()
        ext.run_read(p, bpc, out); torch.cuda.synchronize(); s2 = span()
        print(f"{name:24s} warps={nw:2d}: prefetch kernel span {s1:7.1f} us | subsequent read of {MB} MB: {s2:6.1f} us")
flush_l2(); torch.cuda.synchronize(); ext.run_read(p, bpc, out); torch.cuda.synchronize()
print(f"cold read (no prefetch): {span():.1f} us")
