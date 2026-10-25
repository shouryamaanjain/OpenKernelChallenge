# Cost of cold instruction fetch: straight-line kernels of N instructions, graph-replayed with and
# without an L2 flush before each replay.
import torch, statistics
from torch.utils.cpp_extension import load_inline
def body(n):
    lines = []
    for i in range(n):
        lines.append(f"    x{i%8} = fmaf(x{i%8}, y, {float(i%7+1)}f);")
    return "\n".join(lines)
src = r'''
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
'''
for n in (256, 1024, 4096, 8192):
    src += f'''
__global__ void k{n}(float* out, float y) {{
    float x0=threadIdx.x, x1=1, x2=2, x3=3, x4=4, x5=5, x6=6, x7=7;
{body(n)}
    if (x0+x1+x2+x3+x4+x5+x6+x7 == 1234.5f) out[0] = 1;
}}
'''
src += '''
void run(int n, int blocks, torch::Tensor out) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  float* o = out.data_ptr<float>();
  if (n == 256) k256<<<blocks, 128, 0, st>>>(o, 1.0001f);
  if (n == 1024) k1024<<<blocks, 128, 0, st>>>(o, 1.0001f);
  if (n == 4096) k4096<<<blocks, 128, 0, st>>>(o, 1.0001f);
  if (n == 8192) k8192<<<blocks, 128, 0, st>>>(o, 1.0001f);
}
'''
mod = load_inline("icache_bench", cpp_sources="void run(int n, int blocks, torch::Tensor out);", cuda_sources=src,
                  functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
out = torch.zeros(4, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
small = torch.ones(1 << 10, dtype=torch.float32, device="cuda")
def gt(fn, fl, reps=100):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        (flush if fl else small).sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize(); return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ts)
for n in (256, 1024, 4096, 8192):
    for blocks in (16, 132):
        cold = gt(lambda: mod.run(n, blocks, out), True); warm = gt(lambda: mod.run(n, blocks, out), False)
        print(f"{n:5d} FMAs (~{n*16//1024} KB code) blocks {blocks:3d}: cold-L2 {cold:6.2f} us  warm {warm:6.2f} us  diff {cold-warm:5.2f}")
