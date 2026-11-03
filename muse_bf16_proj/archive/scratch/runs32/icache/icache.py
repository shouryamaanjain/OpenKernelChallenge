# I-fetch probe: does a kernel's cold code (after the judge's 256 MB L2 flush) cost start-up time beyond its issue time?
# Kn = n straight-line FADDs (8 independent chains) + 1 store, grid G x B threads. Judge-style: flush, event, replay, event.
#   cold(n) = median[graph(Kn)] - median[graph(K0)]     (both after a flush)
#   warm(n) = (graph(Kn,Kn) - graph(Kn)) - (graph(K0,K0) - graph(K0))   (second launch: code in L2 / I-cache)
import os, sys, statistics, torch
from torch.utils.cpp_extension import load_inline
NS = [0, 256, 1024, 4096, 8192]
G = int(os.environ.get("G", "132")); B = int(os.environ.get("B", "512"))
src = ['#include <cuda_runtime.h>', '#include <torch/extension.h>', '#include <ATen/cuda/CUDAContext.h>']
for n in NS:
    body = []
    for i in range(n):
        r = i % 8
        body.append(f'  asm volatile("add.f32 %0, %0, %1;" : "+f"(a{r}) : "f"(c));')
    src.append(f'''__global__ void k{n}(float* out, float c) {{
  float a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
{chr(10).join(body)}
  if (threadIdx.x == 0) out[blockIdx.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}}
void r{n}(torch::Tensor o, int64_t g, int64_t b) {{ k{n}<<<(unsigned)g, (unsigned)b, 0, at::cuda::getCurrentCUDAStream()>>>(o.data_ptr<float>(), 1e-7f); }}''')
cpp = "\n".join(f"void r{n}(torch::Tensor o, int64_t g, int64_t b);" for n in NS)
ext = load_inline("icache_probe", cpp_sources=cpp, cuda_sources="\n".join(src), functions=[f"r{n}" for n in NS],
                  extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
out = torch.zeros(4096, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fns):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in fns: f()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns: f()
    return g
gs = {}
for n in NS:
    f = lambda n=n: getattr(ext, f"r{n}")(out, G, B)
    gs[(n, 1)] = graph([f]); gs[(n, 2)] = graph([f, f])
keys = list(gs)
reps = int(os.environ.get("REPS", "201"))
ts = {k: [] for k in keys}
for r in range(reps):
    for k in (keys if r % 2 == 0 else keys[::-1]):
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); gs[k].replay(); b.record()
        ts[k].append((a, b))
torch.cuda.synchronize()
med = {k: statistics.median(a.elapsed_time(b) * 1e3 for a, b in v) for k, v in ts.items()}
print(f"G {G} B {B} reps {reps}: graph(K0) {med[(0, 1)]:.2f} us, graph(K0,K0) {med[(0, 2)]:.2f}")
for n in NS:
    cold = med[(n, 1)] - med[(0, 1)]
    warm = (med[(n, 2)] - med[(n, 1)]) - (med[(0, 2)] - med[(0, 1)])
    print(f"n {n:5d} ({n * 16 // 1024:4d} KB code): cold {cold:6.2f} us  warm {warm:6.2f} us  cold-warm {cold - warm:+.2f}")
