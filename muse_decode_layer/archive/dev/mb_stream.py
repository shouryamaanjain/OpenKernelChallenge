# HBM streaming read bandwidth under CUDA-graph replay with cold L2 (as the judge times).
import torch
from torch.utils.cpp_extension import load_inline

src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda/barrier>

template <int U>
__global__ void stream_read(const int4* __restrict__ p, long n16, float* out) {
    // each block handles a contiguous chunk; each thread U independent loads per iteration
    long per_block = (n16 + gridDim.x - 1) / gridDim.x;
    long beg = blockIdx.x * per_block, end = min(n16, beg + per_block);
    int acc = 0;
    for (long i = beg + threadIdx.x; i < end; i += (long)blockDim.x * U) {
        int4 v[U];
        #pragma unroll
        for (int u = 0; u < U; u++) {
            long j = i + (long)u * blockDim.x;
            if (j < end) asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p + j));
            else v[u] = make_int4(0,0,0,0);
        }
        #pragma unroll
        for (int u = 0; u < U; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (acc == 0x12345678) out[0] = acc;
}

// TMA bulk copy streaming: one elected thread issues cp.async.bulk of CH bytes into a ring of NS stages.
template <int CH, int NS>
__global__ void stream_bulk(const char* __restrict__ p, long nbytes, float* out) {
    extern __shared__ __align__(128) char smem[];
    __shared__ __align__(8) unsigned long long bar[NS];
    long per_block = ((nbytes / gridDim.x) / CH) * CH;
    long beg = blockIdx.x * per_block;
    int nch = per_block / CH;
    if (threadIdx.x == 0) {
        for (int s = 0; s < NS; s++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared(&bar[s])));
        asm volatile("fence.mbarrier_init.release.cluster;");
    }
    __syncthreads();
    auto issue = [&](int c) {
        int s = c % NS;
        unsigned b = (unsigned)__cvta_generic_to_shared(&bar[s]);
        unsigned d = (unsigned)__cvta_generic_to_shared(smem + s * CH);
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(CH));
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(d), "l"(p + beg + (long)c * CH), "r"(CH), "r"(b) : "memory");
    };
    if (threadIdx.x == 0) for (int c = 0; c < NS && c < nch; c++) issue(c);
    int acc = 0;
    for (int c = 0; c < nch; c++) {
        int s = c % NS;
        unsigned b = (unsigned)__cvta_generic_to_shared(&bar[s]);
        unsigned phase = (c / NS) & 1;
        asm volatile("{ .reg .pred P; WAIT_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra WAIT_%=; }" :: "r"(b), "r"(phase));
        const int* q = (const int*)(smem + s * CH);
        for (int i = threadIdx.x; i < CH / 4; i += blockDim.x) acc ^= q[i];
        __syncthreads();
        if (threadIdx.x == 0 && c + NS < nch) issue(c + NS);
    }
    if (acc == 0x12345678) out[0] = acc;
}

void run_stream(torch::Tensor p, torch::Tensor out, int blocks, int threads, int u) {
    auto st = at::cuda::getCurrentCUDAStream();
    if (u == 4) stream_read<4><<<blocks, threads, 0, st>>>((const int4*)p.data_ptr(), p.numel() / 16, out.data_ptr<float>());
    else if (u == 8) stream_read<8><<<blocks, threads, 0, st>>>((const int4*)p.data_ptr(), p.numel() / 16, out.data_ptr<float>());
    else stream_read<16><<<blocks, threads, 0, st>>>((const int4*)p.data_ptr(), p.numel() / 16, out.data_ptr<float>());
}
void run_bulk(torch::Tensor p, torch::Tensor out, int blocks, int ch, int ns) {
    auto st = at::cuda::getCurrentCUDAStream();
    if (ch == 16384 && ns == 8) {
        auto k = stream_bulk<16384, 8>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 16384 * 8);
        k<<<blocks, 256, 16384 * 8, st>>>((const char*)p.data_ptr(), p.numel(), out.data_ptr<float>());
    } else if (ch == 8192 && ns == 16) {
        auto k = stream_bulk<8192, 16>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 8192 * 16);
        k<<<blocks, 256, 8192 * 16, st>>>((const char*)p.data_ptr(), p.numel(), out.data_ptr<float>());
    } else {
        auto k = stream_bulk<32768, 6>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768 * 6);
        k<<<blocks, 256, 32768 * 6, st>>>((const char*)p.data_ptr(), p.numel(), out.data_ptr<float>());
    }
}
"""
mod = load_inline("mb_stream", cpp_sources="void run_stream(torch::Tensor p, torch::Tensor out, int blocks, int threads, int u); void run_bulk(torch::Tensor p, torch::Tensor out, int blocks, int ch, int ns);",
                  cuda_sources=src, functions=["run_stream", "run_bulk"], extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)

flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
def graph_time(fn, reps=30):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record()
        ts.append((a, b))
    torch.cuda.synchronize()
    v = sorted(a.elapsed_time(b) * 1e3 for a, b in ts)
    return v[len(v) // 2]

x = torch.zeros(1, device="cuda")
fixed = graph_time(lambda: x.add_(1))
print(f"graph fixed cost {fixed:.2f} us")
out = torch.zeros(4, device="cuda")
for mb in (8, 17, 38, 67):
    p = torch.empty(mb << 20, dtype=torch.uint8, device="cuda")
    res = []
    for blocks, threads, u in ((132, 512, 8), (132, 1024, 4), (132, 1024, 8), (264, 512, 8), (264, 256, 16), (528, 256, 8), (264, 512, 16)):
        t = graph_time(lambda: mod.run_stream(p, out, blocks, threads, u)) - fixed
        res.append(f"ld {blocks}x{threads}u{u}: {mb * 1.048576 / t:.2f}")
    for blocks, ch, ns in ((132, 16384, 8), (132, 8192, 16), (132, 32768, 6)):
        t = graph_time(lambda: mod.run_bulk(p, out, blocks, ch, ns)) - fixed
        res.append(f"bulk {blocks} {ch}x{ns}: {mb * 1.048576 / t:.2f}")
    print(f"{mb} MB TB/s:", " | ".join(res))
