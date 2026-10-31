"""How much does a cuBLAS unpooler GEMM (T x 4096 @ 4096 x 8192, bf16 weights 67 MB) gain when part of its weights
were warmed into L2 earlier in the same call, and do those lines survive a big L2::evict_first stream (the MoE's TMA
weight stream) in between?  Each measurement: graph 1 = [flush 128 MB] -> [warm fraction f of U's rows by one 4-byte
load per 32-B sector] -> [optional evict_first stream of S MB]; graph 2 = the GEMM alone (timed with events).
usage (container, under the GPU lock): flock /work/.gpu.lock python dev/mb/l2warm.py [--T 128] [--reps 20]
"""
import argparse, os, torch
from torch.utils.cpp_extension import load_inline

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=128)
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--stream_mb", type=int, default=400)
args = ap.parse_args()

src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
// warm: rows r of U (row = 8 KB) with (r % den) < num, one 4-byte ld.global.cg per 32-B sector
__global__ void warm_kernel(const uint32_t* __restrict__ U, int rows, int row_words, int num, int den, uint32_t* sink) {
  uint32_t acc = 0;
  const int sec_per_row = row_words / 8;   // 8 words = 32 B
  const long total = (long)rows * sec_per_row;
  for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
    const int r = (int)(i / sec_per_row);
    if (r % den >= num) continue;
    const int s = (int)(i % sec_per_row);
    uint32_t v;
    asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(U + (size_t)r * row_words + s * 8));
    acc ^= v;
  }
  if (acc == 0x9E3779B9u) sink[threadIdx.x] = acc;
}
// evict_first stream (the MoE weight stream stand-in): 16-B loads with an L2::evict_first policy
__global__ void stream_ef_kernel(const uint4* __restrict__ p, long n16, uint32_t* sink) {
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  uint32_t acc = 0;
  for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (long)gridDim.x * blockDim.x) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i), "l"(pol));
    acc ^= v.x ^ v.w;
  }
  if (acc == 0x9E3779B9u) sink[threadIdx.x] = acc;
}
void warm(torch::Tensor U, int64_t num, int64_t den, torch::Tensor sink) {
  const int rows = (int)U.size(0), row_words = (int)(U.size(1) * U.element_size() / 4);
  warm_kernel<<<264, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint32_t*)U.data_ptr(), rows, row_words, (int)num, (int)den,
                                                                  (uint32_t*)sink.data_ptr());
}
void stream_ef(torch::Tensor B, torch::Tensor sink) {
  stream_ef_kernel<<<264, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)B.data_ptr(), (long)(B.numel() * B.element_size() / 16),
                                                                      (uint32_t*)sink.data_ptr());
}
'''
mod = load_inline("l2warm_mb", cpp_sources="void warm(torch::Tensor U, int64_t num, int64_t den, torch::Tensor sink);\nvoid stream_ef(torch::Tensor B, torch::Tensor sink);",
                  cuda_sources=src, functions=["warm", "stream_ef"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                  build_directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".l2warm_build"), verbose=False)
dev = "cuda"
torch.manual_seed(0)
T = args.T
U = (torch.randn(8192, 4096, device=dev) / 64).to(torch.bfloat16)
y = torch.randn(T, 4096, device=dev).to(torch.bfloat16)
out = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
flush = torch.ones(32 << 20, dtype=torch.float32, device=dev)   # 128 MB, read-only flush (as the judge)
big = torch.empty(args.stream_mb << 20, dtype=torch.uint8, device=dev)
sink = torch.zeros(1024, dtype=torch.int32, device=dev)
s = torch.cuda.Stream()


def capture(fn):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        fn(); torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            fn()
    return g


gemm = capture(lambda: torch.matmul(y, U.t(), out=out))
print(f"{torch.cuda.get_device_name()}  T={T}  U 67 MB  stream {args.stream_mb} MB", flush=True)
for num, den in [(0, 1), (1, 5), (2, 5), (3, 5), (4, 5), (1, 1)]:
    for stream in (False, True):
        def pre(num=num, den=den, stream=stream):
            flush.sum()
            if num:
                mod.warm(U, num, den, sink)
            if stream:
                mod.stream_ef(big, sink)
        gp = capture(pre)
        ts = []
        for _ in range(args.reps):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(s):
                gp.replay(); e0.record(s); gemm.replay(); e1.record(s)
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
        ts.sort()
        print(f"warm {num}/{den} ({67 * num / den:5.1f} MB){' + ef stream' if stream else '            '}: GEMM {ts[len(ts) // 2]:6.1f} us (min {ts[0]:6.1f})", flush=True)

# control: no flush at all (the previous replay left whatever fits in L2), and a smaller weight (33 MB) fully warm
ts = []
for _ in range(args.reps):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(s):
        gemm.replay(); e0.record(s); gemm.replay(); e1.record(s)
    torch.cuda.synchronize()
    ts.append(e0.elapsed_time(e1) * 1e3)
ts.sort(); print(f"no flush (back to back)          : GEMM {ts[len(ts) // 2]:6.1f} us (min {ts[0]:6.1f})", flush=True)
Uh = U[:4096].contiguous(); outh = torch.empty(T, 4096, device=dev, dtype=torch.bfloat16)
gh = capture(lambda: torch.matmul(y, Uh.t(), out=outh))
for warmed in (False, True):
    def preh(warmed=warmed):
        flush.sum()
        if warmed: mod.warm(Uh, 1, 1, sink)
    gp = capture(preh)
    ts = []
    for _ in range(args.reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(s):
            gp.replay(); e0.record(s); gh.replay(); e1.record(s)
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    ts.sort(); print(f"half U (33.5 MB) {'warm' if warmed else 'cold'}           : GEMM {ts[len(ts) // 2]:6.1f} us (min {ts[0]:6.1f})", flush=True)
