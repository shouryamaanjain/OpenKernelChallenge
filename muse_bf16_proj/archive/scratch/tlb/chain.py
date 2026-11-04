# Dependent-load chains after the harness flush: per-load cost for L loads in ONE 2 MB page vs in L distinct pages.
# Kernel time from CUDA events around a graph replay (as the judge), grid G CTAs x 1 thread each.
import torch, sys, statistics
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cstdint>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ uint32_t ldcg(const uint8_t* p) { uint32_t v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__global__ void chain(const uint8_t* w, const long long* offs, int L, long long cta_stride, uint32_t* sink) {
  if (threadIdx.x) return;
  const uint8_t* base = w + (long long)blockIdx.x * cta_stride;
  uint32_t acc = 0;
  for (int i = 0; i < L; i++) acc = ldcg(base + offs[i] + acc);   // w is all zeros: acc stays 0, but the chain is dependent
  if (acc == 0x12345678u) sink[0] = acc;
}
void run(torch::Tensor w, torch::Tensor offs, int L, long long cta_stride, torch::Tensor sink, int grid) {
  chain<<<grid, 32, 0, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)w.data_ptr(), (const long long*)offs.data_ptr(), L, cta_stride, (uint32_t*)sink.data_ptr());
}
'''
m = load_inline("tlb_chain", cpp_sources="void run(torch::Tensor w, torch::Tensor offs, int L, long long cta_stride, torch::Tensor sink, int grid);",
                cuda_sources=src, functions=["run"], verbose=False, extra_cuda_cflags=["-O3", "-arch=sm_90a"])
MB = 1 << 20
G = int(sys.argv[1]) if len(sys.argv) > 1 else 1
L = 64
w = torch.zeros((L * 2 + 70) * MB if G == 1 else (G * 2 + 8) * MB, dtype=torch.uint8, device='cuda')
sink = torch.zeros(4, dtype=torch.int32, device='cuda')
_F = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def gtime(graph, reps=60, flush=True):
    ts = []
    for _ in range(reps):
        if flush: _F.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); graph.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ts)
cfgs = {
  'same page, 64 KB apart': ([i * 65536 + 128 * i for i in range(L)], 64 * 65536 * 0 + 2 * MB if G > 1 else 0),
  'distinct pages (2 MB + 64 KB apart)': ([i * (2 * MB + 65536) for i in range(L)], L * (2 * MB + 65536)),
  'same 64 KB, 4 KB apart': ([i * 4096 for i in range(L)], 2 * MB),
}
cfgs = {
  'same page, 32 KB apart': ([(i % 64) * 32768 + 128 * i for i in range(L)], 2 * MB),
  'distinct pages (2 MB + 64 KB apart)': ([i * (2 * MB + 65536) for i in range(L)], L * (2 * MB + 65536)),
}
for name, (offs, cstride) in cfgs.items():
    if G > 1 and name.startswith('same page'): cstride = 2 * MB
    if (G - 1) * cstride + offs[-1] + 64 > w.numel(): print(name, 'skip (buffer)'); continue
    ot = torch.tensor(offs, dtype=torch.int64, device='cuda')
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        m.run(w, ot, L, cstride, sink, G)
    out = []
    for Lr in (1, 2, 8, 32, 64):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            m.run(w, ot, Lr, cstride, sink, G)
        out.append((Lr, gtime(g), gtime(g, flush=False)))
    print(f"G={G} {name:38s}: " + " | ".join(f"L={a}: {b:6.2f} / {c:6.2f}" for a, b, c in out) + "   (flushed / warm us)")
