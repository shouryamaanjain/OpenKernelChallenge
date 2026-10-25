# Cost of the final output stores after a 50 MB stream: none / plain st.v4 at end / early warm-up store + end store /
# end store with .cs / spread stores: half the output stored mid-stream.
import os, sys, torch, statistics
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
template <int R>
__global__ void __launch_bounds__(512, 1) kern(const uint8_t* __restrict__ w, long long chunk, uint4* out, int N16, int m, int mode, float* sink) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint8_t* base = w + (size_t)blockIdx.x * chunk;
  const int nu = (int)(chunk / 1536);
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * R * 1536;
  // output: this CTA writes, for each token t < m, 8 x 16 B = 128 B at row offset blockIdx.x * 128 B (like mk SPC=4)
  const int t = threadIdx.x >> 3, j = threadIdx.x & 7;      // 512 threads: 64 tokens x 8 chunks
  uint4* op = out + (size_t)t * N16 + blockIdx.x * 8 + j;
  if (mode == 2 && t < m) *op = make_uint4(0, 0, 0, 0);     // early warm-up store
  if (mode == 4 && t < m && threadIdx.x % 8 == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(op));
  auto issue = [&](int n) {
    const uint8_t* p = base + (size_t)(warp + 16 * n) * 1536 + lane * 16;
    const uint32_t sb = ring + (n % R) * 1536;
    cp16(sb + lane * 16, p); cp16(sb + 512 + lane * 16, p + 512); cp16(sb + 1024 + lane * 16, p + 1024);
  };
  const int mine = (nu - warp + 15) / 16;
  for (int n = 0; n < R; n++) { if (n < mine) issue(n); cp_commit(); }
  float acc = 0.f;
  for (int n = 0; n < mine; n++) {
    cp_wait<R - 1>(); __syncwarp();
    const uint32_t sb = ring + (n % R) * 1536;
    uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(sb + lane * 4));
    acc += __int_as_float(v & 0x3f800001u);
    __syncwarp();
    if (n + R < mine) issue(n + R);
    cp_commit();
  }
  cp_wait<0>();
  __syncthreads();
  if (acc == 12345.f) sink[0] = acc;
  if (mode >= 1 && t < m) {
    uint4 val = make_uint4(__float_as_uint(acc), 1, 2, 3);
    if (mode == 3) asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(op), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
    else *op = val;
  }
}
void run(torch::Tensor w, torch::Tensor out, torch::Tensor sink, int64_t G, int64_t chunk, int64_t m, int64_t mode) {
  auto st = at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(kern<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200000);
  kern<6><<<G, 512, 200000, st>>>((const uint8_t*)w.data_ptr(), chunk, (uint4*)out.data_ptr(), (int)(out.size(1) * 2 / 16), (int)m, (int)mode, (float*)sink.data_ptr());
}
'''
ext = load_inline("storetest", cpp_sources="void run(torch::Tensor w, torch::Tensor out, torch::Tensor sink, int64_t G, int64_t chunk, int64_t m, int64_t mode);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
total = 50_331_648
w = torch.randint(0, 255, (total + (1 << 20),), dtype=torch.uint8, device='cuda')
sink = torch.zeros(4, device='cuda')
G = 128
chunk = (total // G) // 1536 * 1536
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tgraphs(gs, reps=40):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
for m in (32, 8):
    outs = [torch.empty((m, 8192), dtype=torch.bfloat16, device='cuda') for _ in range(5)]
    names = ["no store", "store at end", "warm store + end", "end .cs", "L2 prefetch + end"]
    gs = [graph(lambda o=outs[i], md=i: ext.run(w, o, sink, G, chunk, m, md)) for i in range(5)] + [gfix]
    ts = tgraphs(gs)
    print(f"m={m}: " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])))
