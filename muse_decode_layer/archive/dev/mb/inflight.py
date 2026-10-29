# Streaming bandwidth vs TMA bytes in flight per SM, and the latency of a flag (set by an idle SM, polled by another
# idle SM) during the stream. Global-queue model: flag latency ~ total in-flight bytes / DRAM bandwidth.
# 130 streaming CTAs (one per SM), each NSLOT slots of SLOT bytes in flight; CTAs 130/131 = setter / observer.
# usage: python inflight.py
import sys, torch
from torch.utils.cpp_extension import load_inline

src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ unsigned long long g_t0[132], g_t1[132], g_set, g_obs;
__device__ int g_flag;
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void wait_par(uint32_t bar, uint32_t ph) {
    asm volatile("{\n.reg .pred P;\nW_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__global__ void __launch_bounds__(64, 1) kstream(const char* __restrict__ p, long bpc, int nslot, int slot, int set_us) {
    extern __shared__ __align__(1024) unsigned char sm[];
    __shared__ __align__(8) uint64_t bar[16];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        for (int i = 0; i < 16; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(su(&bar[i])));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (blockIdx.x < 130) {
        if (warp == 0 && lane == 0) {
            g_t0[blockIdx.x] = gt();
            const char* base = p + (size_t)blockIdx.x * bpc;
            const int n = (int)(bpc / slot);
            for (int i = 0; i < n; i++) {
                const int s = i % nslot;
                if (i >= nslot) wait_par(su(&bar[s]), ((i / nslot) - 1) & 1);
                asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(su(&bar[s])), "r"(slot) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(su(sm + s * slot)), "l"(base + (size_t)i * slot), "r"(slot), "r"(su(&bar[s])) : "memory");
            }
            for (int i = (n > nslot ? n - nslot : 0); i < n; i++) wait_par(su(&bar[i % nslot]), (i / nslot) & 1);
            g_t1[blockIdx.x] = gt();
        }
    } else if (blockIdx.x == 130 && threadIdx.x == 0) {
        const unsigned long long t0 = gt();
        while (gt() - t0 < (unsigned long long)set_us * 1000ull) { }
        g_set = gt();
        asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(&g_flag), "r"(1) : "memory");
    } else if (blockIdx.x == 131 && threadIdx.x == 0) {
        while (ld_acq(&g_flag) == 0) { }
        g_obs = gt();
    }
}
void run(torch::Tensor buf, int64_t bpc, int64_t nslot, int64_t slot, int64_t set_us) {
    int z = 0; auto st = at::cuda::getCurrentCUDAStream();
    cudaMemcpyToSymbolAsync(g_flag, &z, 4, 0, cudaMemcpyHostToDevice, st);
    const int smem = (int)(nslot * slot);
    cudaFuncSetAttribute(kstream, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
    kstream<<<132, 64, smem, st>>>((const char*)buf.data_ptr(), bpc, (int)nslot, (int)slot, (int)set_us);
    { cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "launch ", cudaGetErrorString(e), " smem ", smem); }
}
std::vector<double> res() {
    unsigned long long a[132], b[132], s, o;
    cudaMemcpyFromSymbol(a, g_t0, sizeof(a)); cudaMemcpyFromSymbol(b, g_t1, sizeof(b));
    cudaMemcpyFromSymbol(&s, g_set, 8); cudaMemcpyFromSymbol(&o, g_obs, 8);
    unsigned long long mn = a[0], mx = b[0];
    for (int i = 0; i < 130; i++) { if (a[i] < mn) mn = a[i]; if (b[i] > mx) mx = b[i]; }
    return {(double)(mx - mn) / 1000.0, (double)((long long)(o - s)) / 1000.0, (double)((long long)(s - mn)) / 1000.0};
}
"""
cpp = "void run(torch::Tensor buf, int64_t bpc, int64_t nslot, int64_t slot, int64_t set_us); std::vector<double> res();"
m = load_inline("inflight_mb", cpp_sources=cpp, cuda_sources=src, functions=["run", "res"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
bpc = 3 << 20   # 3 MB per CTA -> 390 MB total
buf = torch.empty(130 * bpc + (1 << 20), dtype=torch.uint8, device="cuda")
buf.fill_(1)
for slot, nslots in ((16384, (1, 2, 3, 4, 6, 8, 12)), (36864, (1, 2, 3, 4, 6))):
    for ns in nslots:
        out = []
        for rep in range(5):
            m.run(buf, bpc - bpc % slot, ns, slot, 25)
            torch.cuda.synchronize()
            out.append(m.res())
        span = sorted(o[0] for o in out)[2]
        lat = sorted(o[1] for o in out)
        gbs = 130 * (bpc - bpc % slot) / (span * 1e-6) / 1e12
        print("slot %5d x %2d = %3d KB/SM (%5.1f MB total): stream %.2f TB/s | flag latency min %.2f med %.2f max %.2f us"
              % (slot, ns, slot * ns // 1024, 130 * slot * ns / 1e6, gbs, lat[0], lat[2], lat[4]))
