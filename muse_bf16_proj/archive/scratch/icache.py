import statistics, fcntl, torch
from torch.utils.cpp_extension import load_inline
# kernel: optional straight-line prologue of NOPS dependent FMAs (code size ~ NOPS*16 B), then streaming
def src(nops):
    if nops < 0:  # compact loop with the same dependent FMA chain
        n = -nops
        body = f"#pragma unroll 1\n    for (int it = 0; it < {n // 40}; it++) {{\n" + "\n".join(f"      v = fmaf(v, 1.0001f, {i % 7}.0f);" for i in range(40)) + "\n    }"
    else:
        body = "\n".join(f"    v = fmaf(v, 1.0001f, {i % 7}.0f);" for i in range(nops))
    return r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ uint4 ldg(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__global__ void __launch_bounds__(512) k(const uint8_t* __restrict__ src, int nunits, uint32_t* out, float seed) {
  float v = seed + threadIdx.x;
""" + body + r"""
  int G = gridDim.x, c = blockIdx.x, NW = blockDim.x / 32, w = threadIdx.x / 32, lane = threadIdx.x % 32;
  int base = nunits / G, rem = nunits % G;
  int cnt = base + (c < rem ? 1 : 0);
  int beg = c * base + min(c, rem);
  uint32_t acc = __float_as_uint(v);
  for (int i0 = w; i0 < cnt; i0 += NW * 2) {
    uint4 a[2][3];
#pragma unroll
    for (int u = 0; u < 2; u++) {
      int i = i0 + u * NW;
      if (i < cnt) { const uint8_t* p = src + (long)(beg + i) * 1536 + lane * 16; a[u][0] = ldg(p); a[u][1] = ldg(p + 512); a[u][2] = ldg(p + 1024); }
      else a[u][0] = a[u][1] = a[u][2] = make_uint4(0,0,0,0);
    }
#pragma unroll
    for (int u = 0; u < 2; u++) for (int j = 0; j < 3; j++) acc ^= a[u][j].x ^ a[u][j].y ^ a[u][j].z ^ a[u][j].w;
  }
  if (acc == 0x12345678u) out[0] = acc;
}
void run(torch::Tensor s, int64_t nunits, torch::Tensor out) {
  k<<<132, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)s.data_ptr(), nunits, (uint32_t*)out.data_ptr(), 1.0f);
}
"""
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
buf = torch.randint(0, 255, (80 << 20,), dtype=torch.uint8, device="cuda")
out = torch.zeros(4, dtype=torch.int32, device="cuda")
exts = {n: load_inline(f"icache2_{n}".replace("-", "m"), cpp_sources="void run(torch::Tensor s, int64_t nunits, torch::Tensor out);", cuda_sources=src(n), functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"]) for n in [0, 2000, -2000, 4000, -4000]}
def graph(fn):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x0 = torch.zeros(1, device='cuda')
gs = {n: graph(lambda e=e: e.run(buf, 8192, out)) for n, e in exts.items()}
gs['fixed'] = graph(lambda: x0.add_(1))
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
ev = {n: [] for n in gs}
for r in range(60):
    for n, g in gs.items():
        FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ev[n].append((a, b))
torch.cuda.synchronize()
med = {n: statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for n, e in ev.items()}
for n in [0, 2000, -2000, 4000, -4000]:
    print(f"prologue {abs(n):5d} FMAs {'unrolled' if n > 0 else 'loop    '} (~{max(n,0)*16//1024} KB code): {med[n] - med['fixed']:.2f} us")
# warm-code variant: no L2 flush between (data in L2 too, so just a reference)
