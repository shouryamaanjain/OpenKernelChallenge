# Does a cluster peer on a NON-streaming SM relay a global flag to a TMA-streaming SM faster than the streaming SM's
# own poll? (pmode lesson: polls / fences on an SM queue behind its ~110 KB of in-flight TMA bytes, ~5 us H100.)
# Clusters of 2: rank 0 streams (TMA ring, NSLOT x 16 KB in flight); rank 1 streams too if both=1. A setter (cluster 0
# rank 1) stores the flag at ~SET_US after its start. Per cluster c >= 1 we record (globaltimer, ns):
#   p0 = rank 0's own acquire poll sees the flag; p1 = rank 1's poll sees it; r0 = rank 0 sees rank 1's relay
#   (remote mbarrier arrive, or st.async + complete_tx with relay=2).
# usage: python syncrelay.py [both=0] [relay=1] [nslot=8]
import sys, torch, statistics
from torch.utils.cpp_extension import load_inline

src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ unsigned long long g_t[66][4];
__device__ unsigned long long g_set;
__device__ int g_flag;
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t crank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ int ld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void wait_par(uint32_t bar, uint32_t ph) {
    asm volatile("{\n.reg .pred P;\nW_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
template <int NSLOT>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(128, 1)
krelay(const char* __restrict__ p, long bpc, int both, int relay, int set_us) {
    extern __shared__ __align__(1024) unsigned char sm[];
    __shared__ __align__(8) uint64_t bar[NSLOT];
    __shared__ __align__(8) uint64_t rbar;
    __shared__ __align__(16) int rbox[4];
    const uint32_t rank = crank();
    const int cl = blockIdx.x >> 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        for (int i = 0; i < NSLOT; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(su(&bar[i])));
        asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(su(&rbar)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    const bool streams = (cl >= 1) && ((rank == 0) || both);
    if (warp == 0 && lane == 0 && streams) {
        const char* base = p + (size_t)blockIdx.x * bpc;
        const int n = (int)(bpc / 16384);
        for (int i = 0; i < n; i++) {
            const int s = i % NSLOT;
            if (i >= NSLOT) wait_par(su(&bar[s]), ((i / NSLOT) - 1) & 1);
            asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(su(&bar[s])), "r"(16384) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(su(sm + s * 16384)), "l"(base + (size_t)i * 16384), "r"(16384), "r"(su(&bar[s])) : "memory");
        }
        for (int i = (n > NSLOT ? n - NSLOT : 0); i < n; i++) wait_par(su(&bar[i % NSLOT]), (i / NSLOT) & 1);
    }
    if (cl == 0) {
        if (rank == 0 && warp == 1 && lane == 0) {   // observer on a non-streaming SM
            while (ld_acq(&g_flag) == 0) { }
            g_t[0][3] = gt();
        }
        if (rank == 1 && warp == 1 && lane == 0) {   // setter
            const unsigned long long t0 = gt();
            while (gt() - t0 < (unsigned long long)set_us * 1000ull) { }
            g_set = gt();
            asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(&g_flag), "r"(1) : "memory");
        }
    } else {
        if (warp == 1 && lane == 0) {   // own poll (both ranks)
            while (ld_acq(&g_flag) == 0) { }
            g_t[cl][rank] = gt();
            if (rank == 1) {   // relay to rank 0
                if (relay == 1) {
                    uint32_t rb; asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rb) : "r"(su(&rbar)));
                    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rb) : "memory");
                } else {
                    uint32_t rb, rx; asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rb) : "r"(su(&rbar)));
                    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rx) : "r"(su(&rbox[0])));
                    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(rx), "r"(1), "r"(rb) : "memory");
                }
            }
        }
        if (rank == 0 && warp == 2 && lane == 0) {   // relay receiver
            if (relay == 2) asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(su(&rbar)), "r"(4) : "memory");
            wait_par(su(&rbar), 0);
            g_t[cl][2] = gt();
        }
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
void run(torch::Tensor buf, int64_t bpc, int64_t both, int64_t relay, int64_t nslot, int64_t set_us) {
    int z = 0; cudaMemcpyToSymbolAsync(g_flag, &z, 4, 0, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream());
    auto st = at::cuda::getCurrentCUDAStream();
    if (nslot == 8) {
        cudaFuncSetAttribute(krelay<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 16384);
        krelay<8><<<132, 128, 8 * 16384, st>>>((const char*)buf.data_ptr(), bpc, (int)both, (int)relay, (int)set_us);
    } else if (nslot == 4) {
        cudaFuncSetAttribute(krelay<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 16384);
        krelay<4><<<132, 128, 4 * 16384, st>>>((const char*)buf.data_ptr(), bpc, (int)both, (int)relay, (int)set_us);
    } else {
        cudaFuncSetAttribute(krelay<12>, cudaFuncAttributeMaxDynamicSharedMemorySize, 12 * 16384);
        krelay<12><<<132, 128, 12 * 16384, st>>>((const char*)buf.data_ptr(), bpc, (int)both, (int)relay, (int)set_us);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "launch");
}
torch::Tensor times() {
    unsigned long long h[66][4], s;
    cudaMemcpyFromSymbol(h, g_t, sizeof(h)); cudaMemcpyFromSymbol(&s, g_set, 8);
    auto t = torch::empty({66, 4}, torch::kFloat64);
    for (int c = 0; c < 66; c++) for (int j = 0; j < 4; j++) t[c][j] = (double)((long long)(h[c][j] - s)) / 1000.0;
    t[0][0] = (double)((long long)(h[0][3] - s)) / 1000.0;
    return t;
}
"""
cpp = "void run(torch::Tensor buf, int64_t bpc, int64_t both, int64_t relay, int64_t nslot, int64_t set_us); torch::Tensor times();"
m = load_inline("syncrelay_mb", cpp_sources=cpp, cuda_sources=src, functions=["run", "times"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
both = int(sys.argv[1]) if len(sys.argv) > 1 else 0
relay = int(sys.argv[2]) if len(sys.argv) > 2 else 1
nslot = int(sys.argv[3]) if len(sys.argv) > 3 else 8
bpc = 6 << 20
buf = torch.empty(132 * bpc, dtype=torch.uint8, device="cuda")
buf.fill_(1)
for rep in range(4):
    m.run(buf, bpc, both, relay, nslot, 30)
    torch.cuda.synchronize()
    tt = m.times()
    obs = tt[0, 0].item()
    t = tt[1:]
    def q(col):
        v = sorted(t[:, col].tolist())
        return "%6.2f %6.2f %6.2f" % (v[0], v[len(v) // 2], v[-1])
    print("both=%d relay=%d nslot=%d | idle-SM observer %6.2f | rank0 own poll %s | rank1 poll %s | rank0 via relay %s" % (both, relay, nslot, obs, q(0), q(1), q(2)))
