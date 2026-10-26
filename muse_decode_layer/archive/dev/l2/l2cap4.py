# L2 capacity / prefetch effectiveness: read X MB cold, then again (warm); and prefetch X MB (TMA bulk prefetch, LSU
# prefetch evict_last), let it drain, then read. Reads: per-CTA slices via plain ld.cg (LSU) and via TMA bulk_g2s.
import sys, torch
sys.path.insert(0, "/work/harness")
from torch.utils.cpp_extension import load_inline
from run import flush_l2
src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ unsigned long long g_t[264][2];
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void kpf(const char* __restrict__ p, long bpc, int mode) {
    const char* base = p + (size_t)blockIdx.x * bpc;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (mode == 0) {   // TMA bulk prefetch, 16 KB pieces, warp 0 lane 0
        if (threadIdx.x == 0)
            for (long off = 0; off < bpc; off += 16384)
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base + off), "r"(16384) : "memory");
    } else {           // LSU prefetch evict_last, all threads
        for (long off = threadIdx.x * 128L; off < bpc; off += blockDim.x * 128L)
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(base + off));
    }
}
__global__ void kspin(long ns) { unsigned long long t0 = gt(); while (gt() < t0 + ns) {} }
__global__ void kread(const int4* __restrict__ p, long n16pc, float* out) {
    unsigned long long t0 = gt();
    const int4* base = p + (size_t)blockIdx.x * n16pc;
    int acc = 0;
    #pragma unroll 4
    for (long i = threadIdx.x; i < n16pc; i += blockDim.x) { int4 v = __ldcg(base + i); acc ^= v.x ^ v.w; }
    if (acc == 0x1234567) out[0] = acc;
    __syncthreads();
    if (threadIdx.x == 0) { g_t[blockIdx.x][0] = t0; g_t[blockIdx.x][1] = gt(); }
}
// TMA read: 8 slots of 16 KB, bulk_g2s with mbarriers
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ int g_sm[2][132];
__global__ void kread_tma(const char* __restrict__ p, long bpc, int pfmode) {
    extern __shared__ __align__(128) unsigned char sm[];
    __shared__ __align__(8) uint64_t bar[8];
    unsigned long long t0 = gt();
    const char* base = p + (size_t)blockIdx.x * bpc;
    const int n = (int)(bpc / 16384);
    if (threadIdx.x == 0) { int sid; asm volatile("mov.u32 %0, %%smid;" : "=r"(sid)); g_sm[pfmode ? 1 : 0][blockIdx.x] = sid; }
    if (pfmode == 1) {
        if (threadIdx.x == 0)
            for (long off = 0; off < bpc; off += 16384)
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base + off), "r"(16384) : "memory");
        return;
    }
    if (pfmode == 2) {
        if (threadIdx.x == 0)
            for (long off = 0; off < bpc; off += 2048)
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base + off), "r"(2048) : "memory");
        return;
    }
    if (pfmode == 3) {
        for (long off = threadIdx.x * 128L; off < bpc; off += 32 * 128L)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(base + off));
        return;
    }
    if (pfmode == 4) {
        for (long off = threadIdx.x * 128L; off < bpc; off += 32 * 128L)
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(base + off));
        return;
    }
    if (pfmode == 6) {   // real loads: 4 B per 32-B sector
        int acc = 0;
        for (long off = threadIdx.x * 32L; off < bpc; off += 32 * 32L) { int v; asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(base + off)); acc ^= v; }
        if (acc == 0x7654321) g_sm[0][0] = acc;
        return;
    }
    if (pfmode == 7) {   // real loads: 4 B per 256 B with the L2::256B prefetch-size hint
        int acc = 0;
        for (long off = threadIdx.x * 256L; off < bpc; off += 32 * 256L) { int v; asm volatile("ld.global.L1::no_allocate.L2::256B.b32 %0, [%1];" : "=r"(v) : "l"(base + off)); acc ^= v; }
        if (acc == 0x7654321) g_sm[0][0] = acc;
        return;
    }
    if (pfmode == 8) {   // real loads: 4 B per 128 B line
        int acc = 0;
        for (long off = threadIdx.x * 128L; off < bpc; off += 32 * 128L) { int v; asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(base + off)); acc ^= v; }
        if (acc == 0x7654321) g_sm[0][0] = acc;
        return;
    }
    if (pfmode == 5) {   // paced bulk prefetch: 16 KB every 2 us per SM (~1 TB/s total)
        if (threadIdx.x == 0)
            for (long off = 0; off < bpc; off += 16384) {
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base + off), "r"(16384) : "memory");
                unsigned long long t1 = gt(); while (gt() < t1 + 1500) {}
            }
        return;
    }
    if (threadIdx.x == 0) {
        for (int i = 0; i < 8; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(su(&bar[i])));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < n; i++) {
            const int s = i & 7;
            if (i >= 8) {
                const uint32_t ph = ((i >> 3) - 1) & 1;
                asm volatile("{\n.reg .pred P;\nW: mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W;\n}\n" :: "r"(su(&bar[s])), "r"(ph) : "memory");
            }
            asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(su(&bar[s])), "r"(16384) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(su(sm + s * 16384)), "l"(base + (size_t)i * 16384), "r"(16384), "r"(su(&bar[s])) : "memory");
        }
        for (int i = (n > 8 ? n - 8 : 0); i < n; i++) {
            const int s = i & 7; const uint32_t ph = (i >> 3) & 1;
            asm volatile("{\n.reg .pred P;\nW2: mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W2;\n}\n" :: "r"(su(&bar[s])), "r"(ph) : "memory");
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { g_t[blockIdx.x][0] = t0; g_t[blockIdx.x][1] = gt(); }
}
void run_pf(torch::Tensor p, long bpc, int64_t mode) { kpf<<<132, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)p.data_ptr(), bpc, (int)mode); }
void run_spin(int64_t ns) { kspin<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(ns); }
void run_read(torch::Tensor p, long bpc, torch::Tensor out) { kread<<<132, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const int4*)p.data_ptr(), bpc / 16, out.data_ptr<float>()); }
void run_read_tma(torch::Tensor p, long bpc, int64_t pfmode) {
    cudaFuncSetAttribute(kread_tma, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 16384);
    kread_tma<<<132, 32, 8 * 16384, at::cuda::getCurrentCUDAStream()>>>((const char*)p.data_ptr(), bpc, (int)pfmode);
}
torch::Tensor smids() {
    auto o = torch::empty({264}, torch::dtype(torch::kInt32));
    cudaMemcpyFromSymbol(o.data_ptr<int>(), g_sm, sizeof(int) * 264);
    return o;
}
torch::Tensor times() {
    auto o = torch::empty({132 * 2}, torch::dtype(torch::kInt64));
    cudaMemcpyFromSymbol(o.data_ptr<int64_t>(), g_t, sizeof(unsigned long long) * 132 * 2);
    return o;
}
"""
ext = load_inline("l2cap4", cpp_sources="void run_pf(torch::Tensor p, long bpc, int64_t mode); void run_spin(int64_t ns); void run_read(torch::Tensor p, long bpc, torch::Tensor out); void run_read_tma(torch::Tensor p, long bpc, int64_t pfmode); torch::Tensor times(); torch::Tensor smids();",
                  cuda_sources=src, functions=["run_pf", "run_spin", "run_read", "run_read_tma", "times", "smids"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(1, device="cuda")
def span():
    t = ext.times().view(132, 2).double()
    return ((t[:, 1].max() - t[:, 0].min()) / 1e3).item()
def rd(p, bpc, tma):
    if tma: ext.run_read_tma(p, bpc, 0)
    else: ext.run_read(p, bpc, out)
    torch.cuda.synchronize(); return span()
import statistics
for MB in (8, 16, 32):
    bpc = MB * 1024 * 1024 // 132 // 16384 * 16384
    p = torch.randint(0, 255, (bpc * 132,), dtype=torch.uint8, device="cuda")
    res = {"cold": [], "warm": [], "bulk16k": [], "ld_sector": [], "ld_256B": [], "ld_line": []}
    for rep in range(5):
        flush_l2(); torch.cuda.synchronize(); res["cold"].append(rd(p, bpc, 1)); res["warm"].append(rd(p, bpc, 1))
        for mode, k in ((1, "bulk16k"), (6, "ld_sector"), (7, "ld_256B"), (8, "ld_line")):
            flush_l2(); torch.cuda.synchronize()
            ext.run_read_tma(p, bpc, mode); ext.run_spin(40000); torch.cuda.synchronize()
            res[k].append(rd(p, bpc, 1))
    print(f"{MB:3d} MB TMA read: " + "  ".join(f"{k} {statistics.median(v):5.1f}" for k, v in res.items()) + " us", flush=True)
    del p
