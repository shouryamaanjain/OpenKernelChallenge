# Time-to-first-byte after the harness L2 flush: does the first access to a W page pay a TLB miss?
# Each CTA (thread 0) does dependent loads and stamps %globaltimer:
#   t0 start | L1: own region, page P | L2: same page +64 KB | L3: next page (+2 MB) | L4: same line as L1 (L2 hit)
import torch, sys
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cstdint>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ long long gt(uint32_t dep) { long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) : "r"(dep) : "memory"); return t; }
__device__ __forceinline__ long long gtn(uint32_t dep) { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : "r"(dep) : "memory"); return t; }
__device__ __forceinline__ uint32_t ldcg(const uint32_t* p) { uint32_t v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__global__ void ttfb(const uint32_t* w, long long stride_words, long long* out, uint32_t* sink) {
  if (threadIdx.x) return;
  const uint32_t* base = w + (long long)blockIdx.x * stride_words;
  long long t[6]; uint32_t acc = 0;
  long long n0 = gtn(0); t[0] = gt(0);
  acc += ldcg(base + (acc & 1)); t[1] = gt(acc);
  acc += ldcg(base + 16384 + (acc & 1)); t[2] = gt(acc);            // +64 KB same 2 MB page (mostly)
  acc += ldcg(base + 524288 + (acc & 1)); t[3] = gt(acc);           // +2 MB: next page
  acc += ldcg(base + (acc & 1)); t[4] = gt(acc);                    // same line again: L2 hit
  acc += ldcg(base + 524288 + 16384 + (acc & 1)); t[5] = gt(acc);
  long long n1 = gtn(acc);   // next page +64 KB (TLB now warm)
  for (int i = 0; i < 6; i++) out[blockIdx.x * 8 + i] = t[i];
  out[blockIdx.x * 8 + 6] = n1 - n0;
  if (acc == 0x12345678u) sink[0] = acc;
}
void run(torch::Tensor w, long long stride_words, torch::Tensor out, torch::Tensor sink, int grid) {
  ttfb<<<grid, 32, 0, at::cuda::getCurrentCUDAStream()>>>((const uint32_t*)w.data_ptr(), stride_words, (long long*)out.data_ptr(), (uint32_t*)sink.data_ptr());
}
'''
m = load_inline("tlb_ttfb", cpp_sources="void run(torch::Tensor w, long long stride_words, torch::Tensor out, torch::Tensor sink, int grid);",
                cuda_sources=src, functions=["run"], verbose=False, extra_cuda_cflags=["-O3", "-arch=sm_90a"])
G = 132
NB = 64 << 20
w = torch.randint(0, 255, (NB,), dtype=torch.uint8, device='cuda')
out = torch.zeros(G * 8, dtype=torch.int64, device='cuda'); sink = torch.zeros(4, dtype=torch.int32, device='cuda')
_F = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
import sys
SW = {'default': (NB // 4 - 600000) // G, 'onepage': 1024, 'pages': (NB // 4 - 600000) // 64 if False else 0}
mode = sys.argv[1] if len(sys.argv) > 1 else 'default'
NB2 = NB
if mode == 'pages':   # every CTA in its own 2 MB page: need G * 2 MB + 4 MB
    NB2 = (G + 3) * (2 << 20); w = torch.randint(0, 255, (NB2,), dtype=torch.uint8, device='cuda')
    stride_words = (2 << 20) // 4 + 1024
else:
    stride_words = SW[mode]
print("mode", mode, "stride bytes", stride_words * 4)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    m.run(w, stride_words, out, sink, G)
res = []; mx = []
for rep in range(40):
    _F.sum()
    g.replay(); torch.cuda.synchronize()
    t = out.view(G, 8)[:, :6].double()
    T = out.view(G, 8).double(); ghz = ((T[:, 5] - T[:, 0]) / T[:, 6]).median()
    d = (t[:, 1:] - t[:, :-1]) / ghz / 1e3
    res.append(d.median(dim=0).values); mx.append(d.max(dim=0).values)
r = torch.stack(res).median(dim=0).values
print("max over CTAs, median over reps:   first load %.2f | same page +64K %.2f | next page %.2f | L2 hit %.2f | next page +64K %.2f" % tuple(torch.stack(mx).median(dim=0).values.tolist()))
print("median over CTAs/reps (us): first load %.2f | same page +64K %.2f | next page %.2f | L2 hit %.2f | next page +64K %.2f" % tuple(r.tolist()))
# variant: no flush between replays (TLB + L2 warm)
res = []
for rep in range(20):
    g.replay(); torch.cuda.synchronize()
    t = out.view(G, 8)[:, :6].double(); T = out.view(G, 8).double(); ghz = ((T[:, 5] - T[:, 0]) / T[:, 6]).median(); res.append(((t[:, 1:] - t[:, :-1]) / ghz / 1e3).median(dim=0).values)
r = torch.stack(res).median(dim=0).values
print("no flush (warm):                    first load %.2f | same page +64K %.2f | next page %.2f | L2 hit %.2f | next page +64K %.2f" % tuple(r.tolist()))
