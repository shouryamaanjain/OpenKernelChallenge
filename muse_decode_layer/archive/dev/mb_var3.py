# Per-warp bulk-copy rings (each warp streams its own contiguous share), various chunk sizes / depths.
import sys, torch
sys.path.insert(0, "/work/harness")
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
__device__ unsigned long long g_t[132][3];
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
template <int CH, int NS, int NW>
__global__ void __launch_bounds__(NW * 32, 1) kwarp(const char* __restrict__ p, long nbytes, float* out) {
    extern __shared__ __align__(128) char smem[];
    __shared__ __align__(8) unsigned long long full[NW][NS];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long nch_total = nbytes / CH;
    const long per = nch_total / (gridDim.x * NW);
    const long beg = (blockIdx.x * NW + warp) * per;
    char* ring = smem + warp * NS * CH;
    if (lane == 0) { for (int s = 0; s < NS; s++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared(&full[warp][s]))); asm volatile("fence.mbarrier_init.release.cluster;"); }
    __syncwarp();
    unsigned long long t0 = gt();
    auto issue = [&](long c) {
        int s = c % NS;
        unsigned b = (unsigned)__cvta_generic_to_shared(&full[warp][s]);
        unsigned d = (unsigned)__cvta_generic_to_shared(ring + s * CH);
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(CH));
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(d), "l"(p + (beg + c) * CH), "r"(CH), "r"(b) : "memory");
    };
    if (lane == 0) for (int c = 0; c < NS && c < per; c++) issue(c);
    int acc = 0;
    for (long c = 0; c < per; c++) {
        int s = c % NS;
        unsigned b = (unsigned)__cvta_generic_to_shared(&full[warp][s]);
        unsigned ph = (c / NS) & 1;
        asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(b), "r"(ph));
        const int4* q = (const int4*)(ring + s * CH);
        #pragma unroll 4
        for (int i = lane; i < CH / 16; i += 32) { int4 v = q[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
        __syncwarp();
        if (lane == 0 && c + NS < per) issue(c + NS);
    }
    if (acc == 0x12345678) out[0] = acc;
    __syncthreads();
    if (threadIdx.x == 0) { g_t[blockIdx.x][0] = t0; g_t[blockIdx.x][1] = gt(); }
}
#define L1(CH, NS, NW) { auto k = kwarp<CH, NS, NW>; size_t sm = CH * NS * NW; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); \
        k<<<132, NW * 32, sm, st>>>((const char*)p.data_ptr(), p.numel(), out.data_ptr<float>()); }
void run(torch::Tensor p, torch::Tensor ctr, torch::Tensor out, int mode) {
    auto st = at::cuda::getCurrentCUDAStream();
    if (mode == 0) L1(2048, 3, 16)
    else if (mode == 1) L1(2048, 6, 16)
    else if (mode == 2) L1(4096, 3, 16)
    else if (mode == 3) L1(4096, 2, 16)
    else if (mode == 4) L1(8192, 2, 12)
    else if (mode == 5) L1(4096, 4, 12)
    else if (mode == 6) L1(3072, 4, 16)
}
torch::Tensor times() {
    auto o = torch::empty({132 * 3}, torch::dtype(torch::kInt64));
    cudaMemcpyFromSymbol(o.data_ptr<int64_t>(), g_t, sizeof(unsigned long long) * 132 * 3);
    return o;
}
"""
cpp = "void run(torch::Tensor p, torch::Tensor ctr, torch::Tensor out, int mode); torch::Tensor times();"
ext = load_inline("mb_var4", cpp_sources=cpp, cuda_sources=src, functions=["run", "times"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
from run import flush_l2
names = ["2K x3 x16w", "2K x6 x16w", "4K x3 x16w", "4K x2 x16w", "8K x2 x12w", "4K x4 x12w", "3K x4 x16w"]
for MB in (38, 75):
    nbytes = MB * 1024 * 1024 // (8192 * 132 * 16) * 8192 * 132 * 16
    p = torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device="cuda")
    ctr = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.zeros(1, device="cuda")
    for mode in range(7):
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            ext.run(p, ctr, out, mode); torch.cuda.synchronize()
            with torch.cuda.graph(g, stream=s):
                ext.run(p, ctr, out, mode)
        spreads = []
        for r in range(20):
            flush_l2(); torch.cuda.synchronize()
            g.replay(); torch.cuda.synchronize()
            t = ext.times().view(132, 3)
            st0 = t[:, 0].min().item()
            dur = ((t[:, 1] - t[:, 0]).float() / 1e3)
            spreads.append((dur.min().item(), dur.median().item(), dur.max().item(), (t[:, 1].max() - st0).item() / 1e3))
        sp = sorted(spreads, key=lambda x: x[3])[len(spreads) // 2]
        print(f"{MB:3d} MB {names[mode]:12s}: CTA dur min {sp[0]:.1f} med {sp[1]:.1f} max {sp[2]:.1f} | span {sp[3]:.1f}  ({nbytes / sp[3] / 1e6:.2f} TB/s)")
