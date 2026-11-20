# Per-CTA streaming variance: static equal partition vs dynamic chunk grabbing (atomic counter).
# 132 CTAs, one producer thread per CTA issuing cp.async.bulk into an NS-stage ring, consumers xor the data.
import sys, torch
sys.path.insert(0, "/work/harness")
from torch.utils.cpp_extension import load_inline

src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
__device__ unsigned long long g_t[132][3];
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }

template <int CH, int NS, bool DYN, int GRAB>
__global__ void __launch_bounds__(256, 1) kstream(const char* __restrict__ p, long nbytes, int* ctr, float* out) {
    extern __shared__ __align__(128) char smem[];
    __shared__ __align__(8) unsigned long long full[NS], empty[NS];
    __shared__ int chunk_of[NS];
    const long nch_total = nbytes / CH;
    if (threadIdx.x == 0) {
        for (int s = 0; s < NS; s++) {
            asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared(&full[s])));
            asm volatile("mbarrier.init.shared.b64 [%0], 7;" :: "r"((unsigned)__cvta_generic_to_shared(&empty[s])));
        }
        asm volatile("fence.mbarrier_init.release.cluster;");
    }
    __syncthreads();
    unsigned long long t0 = gt();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp == 0) {
        if (lane == 0) {
            // producer
            long per = nch_total / gridDim.x;
            long sbeg = blockIdx.x * per, send = sbeg + per;
            long cur = 0, curend = 0;
            if (!DYN) { cur = sbeg; curend = send; }
            int it = 0;
            for (;;) {
                if (cur >= curend) {
                    if (!DYN) break;
                    long g = atomicAdd(ctr, 1);
                    cur = g * GRAB; curend = min(nch_total, cur + GRAB);
                    if (cur >= nch_total) break;
                }
                int s = it % NS;
                if (it >= NS) {
                    unsigned b = (unsigned)__cvta_generic_to_shared(&empty[s]);
                    unsigned ph = ((it / NS) - 1) & 1;
                    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(b), "r"(ph));
                }
                unsigned b = (unsigned)__cvta_generic_to_shared(&full[s]);
                unsigned d = (unsigned)__cvta_generic_to_shared(smem + s * CH);
                chunk_of[s] = 1;
                asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(CH));
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(d), "l"(p + cur * CH), "r"(CH), "r"(b) : "memory");
                cur++; it++;
            }
            // sentinel: mark end by arriving with 0 tx on a fresh stage
            int s = it % NS;
            if (it >= NS) {
                unsigned b = (unsigned)__cvta_generic_to_shared(&empty[s]);
                unsigned ph = ((it / NS) - 1) & 1;
                asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(b), "r"(ph));
            }
            chunk_of[s] = 0;
            unsigned b = (unsigned)__cvta_generic_to_shared(&full[s]);
            asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(b));
        }
    } else {
        int acc = 0;
        for (int it = 0;; it++) {
            int s = it % NS;
            unsigned b = (unsigned)__cvta_generic_to_shared(&full[s]);
            unsigned ph = (it / NS) & 1;
            asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(b), "r"(ph));
            if (chunk_of[s] == 0) break;
            const int4* q = (const int4*)(smem + s * CH);
            for (int i = threadIdx.x - 32; i < CH / 16; i += 224) { int4 v = q[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"((unsigned)__cvta_generic_to_shared(&empty[s])));
        }
        if (acc == 0x12345678) out[0] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) { g_t[blockIdx.x][0] = t0; g_t[blockIdx.x][1] = gt(); }
}

void run(torch::Tensor p, torch::Tensor ctr, torch::Tensor out, int mode) {
    auto st = at::cuda::getCurrentCUDAStream();
    const int CH = 16384, NS = 12;
    size_t sm = CH * NS;
    if (mode == 0) { auto k = kstream<CH, NS, false, 1>; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
        k<<<132, 256, sm, st>>>((const char*)p.data_ptr(), p.numel(), ctr.data_ptr<int>(), out.data_ptr<float>()); }
    else if (mode == 1) { auto k = kstream<CH, NS, true, 1>; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
        k<<<132, 256, sm, st>>>((const char*)p.data_ptr(), p.numel(), ctr.data_ptr<int>(), out.data_ptr<float>()); }
    else if (mode == 2) { auto k = kstream<CH, NS, true, 4>; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
        k<<<132, 256, sm, st>>>((const char*)p.data_ptr(), p.numel(), ctr.data_ptr<int>(), out.data_ptr<float>()); }
}
torch::Tensor times() {
    auto o = torch::empty({132 * 3}, torch::dtype(torch::kInt64));
    cudaMemcpyFromSymbol(o.data_ptr<int64_t>(), g_t, sizeof(unsigned long long) * 132 * 3);
    return o;
}
"""
cpp = "void run(torch::Tensor p, torch::Tensor ctr, torch::Tensor out, int mode); torch::Tensor times();"
ext = load_inline("mb_var2", cpp_sources=cpp, cuda_sources=src, functions=["run", "times"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)

from run import flush_l2
for MB in (16, 38, 75):
    nbytes = MB * 1024 * 1024 // (16384 * 132) * 16384 * 132
    p = torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device="cuda")
    ctr = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.zeros(1, device="cuda")
    for mode in (0, 1, 2):
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            ctr.zero_(); ext.run(p, ctr, out, mode); torch.cuda.synchronize()
            with torch.cuda.graph(g, stream=s):
                ctr.zero_()
                ext.run(p, ctr, out, mode)
        ts, spreads = [], []
        for r in range(20):
            flush_l2(); torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
            t = ext.times().view(132, 3)
            st0 = t[:, 0].min().item()
            dur = ((t[:, 1] - t[:, 0]).float() / 1e3)
            spreads.append((dur.min().item(), dur.median().item(), dur.max().item(), (t[:, 1].max() - st0).item() / 1e3))
        ts.sort()
        sp = sorted(spreads, key=lambda x: x[3])[len(spreads) // 2]
        print(f"{MB:3d} MB mode {mode}: replay med {ts[len(ts)//2]:7.1f} us  ({nbytes / ts[len(ts)//2] / 1e6:.2f} TB/s) | CTA dur min {sp[0]:.1f} med {sp[1]:.1f} max {sp[2]:.1f} | span {sp[3]:.1f}")
