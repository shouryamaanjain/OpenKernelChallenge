# Microbenchmark: HBM streaming read bandwidth, and fp32 atomic (red) throughput on this GPU.
import torch, time
from torch.utils.cpp_extension import load_inline

src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void stream_read(const int4* __restrict__ p, long n16, float* out) {
    long tid = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    int acc = 0;
    #pragma unroll 8
    for (long i = tid; i < n16; i += stride) {
        int4 v;
        asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678) out[0] = acc;
}

__global__ void red_scalar(float* out, int n_out, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nthreads = gridDim.x * blockDim.x;
    for (int r = 0; r < reps; r++)
        for (int i = tid; i < n_out; i += nthreads)
            atomicAdd(out + i, 1.0f);
}
__global__ void red_v4(float* out, int n_out, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nthreads = gridDim.x * blockDim.x;
    for (int r = 0; r < reps; r++)
        for (int i = tid * 4; i < n_out; i += nthreads * 4) {
            float a = 1.f;
            asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(out + i), "f"(a), "f"(a), "f"(a), "f"(a) : "memory");
        }
}

void run_stream(torch::Tensor p, torch::Tensor out, int blocks, int threads) {
    stream_read<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>((const int4*)p.data_ptr(), p.numel() / 16, out.data_ptr<float>());
}
void run_red(torch::Tensor out, int reps, int v4, int blocks) {
    if (v4) red_v4<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<float>(), out.numel(), reps);
    else red_scalar<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<float>(), out.numel(), reps);
}
"""
mod = load_inline("mb_atomic", cpp_sources="void run_stream(torch::Tensor p, torch::Tensor out, int blocks, int threads); void run_red(torch::Tensor out, int reps, int v4, int blocks);",
                  cuda_sources=src, functions=["run_stream", "run_red"], extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)

def bench(fn, reps=20):
    fn(); torch.cuda.synchronize()
    flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
    ts = []
    for _ in range(reps):
        flush.zero_()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]

out = torch.zeros(4, device="cuda")
for mb in (8, 17, 38, 67):
    p = torch.empty(mb << 20, dtype=torch.uint8, device="cuda")
    for blocks, threads in ((132, 1024), (264, 512), (528, 256), (1056, 256), (2112, 256)):
        t = bench(lambda: mod.run_stream(p, out, blocks, threads))
        print(f"stream {mb} MB blocks {blocks}x{threads}: {t:.1f} us  {mb * 1.048576 / t:.2f} TB/s")
for n_out in (4096 * 32, 2304 * 32, 4096 * 8):
    o = torch.zeros(n_out, device="cuda")
    for reps in (4, 8):
        for v4 in (0, 1):
            t = bench(lambda: mod.run_red(o, reps, v4, 264))
            n = n_out * reps
            print(f"red n_out {n_out} reps {reps} v4 {v4}: {t:.1f} us  {n / t / 1e3:.1f} G float-adds/s")
