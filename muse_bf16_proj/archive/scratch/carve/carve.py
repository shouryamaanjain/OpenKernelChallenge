# Does a large dynamic-smem kernel pay a carveout reconfiguration after the judge's L2 flush (torch sum)?
# Times (CUDA events around a 1-kernel graph, flush before every replay, as the judge) a no-op 1-CTA/SM kernel with
# dynamic smem S in {0, 32, 100, 160, 200, 227} KB; also a kernel that touches DRAM (one 16 KB read per CTA).
import os, statistics, torch
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void noop(float* o, const float* in, int rd) {
  extern __shared__ float sm[];
  float v = 0.f;
  if (rd) { for (int i = threadIdx.x; i < 4096; i += blockDim.x) v += in[(size_t)blockIdx.x * 4096 + i]; }
  if (threadIdx.x == 0 && v == 12345.f) o[0] = v + sm[0];
}
void run(torch::Tensor o, torch::Tensor in, int64_t smem, int64_t rd) {
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(noop, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024); init = true; }
  noop<<<132, 256, (size_t)smem, at::cuda::getCurrentCUDAStream()>>>((float*)o.data_ptr(), (const float*)in.data_ptr(), (int)rd);
}
'''
ext = load_inline("carve_x1", cpp_sources="void run(torch::Tensor o, torch::Tensor in, int64_t smem, int64_t rd);", cuda_sources=src,
                  functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
o = torch.zeros(1, device="cuda"); inp = torch.ones(132 * 4096, device="cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
cfgs = [(sm, rd) for rd in (0, 1) for sm in (0, 32 << 10, 100 << 10, 160 << 10, 200 << 10, 227 << 10)]
gs = [graph(lambda sm=sm, rd=rd: ext.run(o, inp, sm, rd)) for (sm, rd) in cfgs]
z = torch.zeros(1, device="cuda"); gfix = graph(lambda: z.add_(1))
allg = gs + [gfix]
res = [[] for _ in allg]
for rnd in range(5):
    ev = [[] for _ in allg]
    for r in range(61):
        order = range(len(allg)) if r % 2 == 0 else reversed(range(len(allg)))
        for i in order:
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); allg[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    for i in range(len(allg)): res[i].append(statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev[i]))
fix = statistics.median(res[-1])
print(f"gfix (trivial add kernel) {fix:.2f} us")
for (sm, rd), r in zip(cfgs, res):
    print(f"smem {sm >> 10:4d} KB  dram-read {rd}: {statistics.median(r):6.2f} us  (minus gfix {statistics.median(r) - fix:5.2f})")
