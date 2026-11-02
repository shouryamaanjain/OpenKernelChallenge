# Cold instruction fetch cost after the judge's read flush (H100 local). Kernels: thread 0 of each of 132 CTAs runs N
# straight-line ALU instructions (asm volatile chain on 4 independent registers, so ~N/4 issue-bound cycles warm), then
# one global load + store. t = graph replay - trivial graph, cold (256 MB read flush before each replay) vs warm.
# Double difference (cold - warm)[N] - (cold - warm)[0] = extra cost of fetching N instructions' code from DRAM.
import torch, statistics, os
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
NS = [0, 256, 1024, 4096]
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
template <int N>
__global__ void kern(const float* __restrict__ in, float* __restrict__ out) {
  const unsigned m1 = __float_as_uint(in[1]) | 1u, m2 = __float_as_uint(in[2]) | 3u;   // runtime operands: no folding
  unsigned a = threadIdx.x, b = blockIdx.x, c = a ^ 7, d = b ^ 3;
#pragma unroll
  for (int i = 0; i < N / 4; i++) {
    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(a) : "r"(m1), "r"(m2));
    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(b) : "r"(m2), "r"(m1));
    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(c) : "r"(m1), "r"(a));
    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(d) : "r"(m2), "r"(b));
  }
  if (threadIdx.x == 0) out[blockIdx.x] = in[blockIdx.x * 64] + (float)((a + b + c + d) & 1);
}
void run(torch::Tensor in, torch::Tensor out, int64_t n) {
  auto st = at::cuda::getCurrentCUDAStream();
  switch (n) {
    case 0: kern<0><<<132, 32, 0, st>>>(in.data_ptr<float>(), out.data_ptr<float>()); break;
    case 256: kern<256><<<132, 32, 0, st>>>(in.data_ptr<float>(), out.data_ptr<float>()); break;
    case 1024: kern<1024><<<132, 32, 0, st>>>(in.data_ptr<float>(), out.data_ptr<float>()); break;
    default: kern<4096><<<132, 32, 0, st>>>(in.data_ptr<float>(), out.data_ptr<float>()); break;
  }
}
'''
ext = load_inline("icache2", cpp_sources="void run(torch::Tensor in, torch::Tensor out, int64_t n);", cuda_sources=src,
                  functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
inp = torch.ones(132 * 64, device='cuda'); out = torch.zeros(132, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
gs = [graph(lambda n=n: ext.run(inp, out, n)) for n in NS] + [gfix]
def tg(cold, reps=301):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            if cold: FL.sum()
            else: torch.cuda._sleep(20000)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
import fcntl
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    tc = tg(True); tw = tg(False)
for n, c, w in zip(NS, tc[:-1], tw[:-1]):
    print(f"N={n:5d} code ~{n * 16 // 1024:3d} KB: cold {c - tc[-1]:6.2f} warm {w - tw[-1]:6.2f} us (minus trivial) | cold-warm {c - w:+.2f}")
print(f"trivial graph cold {tc[-1]:.2f} warm {tw[-1]:.2f}")
