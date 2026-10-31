# Does the cold TLB after the judge's 256 MB flush cost time in a streaming kernel?
# Stream S MB (all loads at t=0, 132 x 512 threads) after the flush; variants:
#   plain: flush -> [timed] stream
#   touch: flush -> touch kernel (1 load per 64 KB of the weight buffer: TLB entries, ~0 L2 data) -> [timed] stream
#   touch_other: flush -> touch a DIFFERENT buffer of the same size (control: same extra launch, no TLB benefit)
# Also reports first-load latency via globaltimer from the stream kernel.
import sys, statistics, fcntl, torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>
__device__ __forceinline__ uint4 ldg(const void* p) { uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
// stream order: chunk i (16 B per thread per step) of step s at (s * G * T + c * T + t) * 16
template <int U>
__global__ void __launch_bounds__(512) stream(const uint8_t* __restrict__ w, long long nbytes, uint32_t* out, long long* tl) {
  const int T = blockDim.x, G = gridDim.x, c = blockIdx.x, t = threadIdx.x;
  const long long step = (long long)G * T * 16;
  const long long nsteps = nbytes / step;
  long long t0 = gt();
  uint32_t acc = 0;
  long long s = 0;
  long long tf = 0;
  for (; s + U <= nsteps; s += U) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; u++) v[u] = ldg(w + (s + u) * step + ((long long)c * T + t) * 16);
#pragma unroll
    for (int u = 0; u < U; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    if (s == 0) tf = gt() + (acc == 0x9u);
  }
  for (; s < nsteps; s++) { uint4 v = ldg(w + s * step + ((long long)c * T + t) * 16); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x12345678u) out[0] = acc;
  if (t == 0 && tl) { tl[c * 3] = t0; tl[c * 3 + 1] = tf; tl[c * 3 + 2] = gt(); }
}
__global__ void touch(const uint8_t* __restrict__ w, long long nbytes, long long stride, uint32_t* out) {
  long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * stride;
  if (i < nbytes) { uint32_t v = *(const volatile uint32_t*)(w + i); if (v == 0x12345678u) out[1] = v; }
}
template <int U>
__global__ void __launch_bounds__(512) streamc(const uint8_t* __restrict__ w, long long nbytes, uint32_t* out, long long* tl) {
  const int T = blockDim.x, G = gridDim.x, c = blockIdx.x, t = threadIdx.x;
  const long long per = nbytes / G;              // CTA-major: CTA c owns [c * per, (c + 1) * per)
  const long long nsteps = per / (T * 16);
  const uint8_t* base = w + (long long)c * per + (long long)t * 16;
  long long t0 = gt();
  uint32_t acc = 0;
  long long s = 0;
  long long tf = 0;
  for (; s + U <= nsteps; s += U) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; u++) v[u] = ldg(base + (s + u) * T * 16);
#pragma unroll
    for (int u = 0; u < U; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    if (s == 0) tf = gt() + (acc == 0x9u);
  }
  for (; s < nsteps; s++) { uint4 v = ldg(base + s * T * 16); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x12345678u) out[0] = acc;
  if (t == 0 && tl) { tl[c * 3] = t0; tl[c * 3 + 1] = tf; tl[c * 3 + 2] = gt(); }
}
void run_stream(torch::Tensor w, int64_t nbytes, torch::Tensor out, torch::Tensor tl, int64_t U) {
  auto st = c10::cuda::getCurrentCUDAStream();
  long long* tp = tl.numel() ? (long long*)tl.data_ptr() : nullptr;
  if (U == 108) { streamc<8><<<132, 512, 0, st>>>((const uint8_t*)w.data_ptr(), nbytes, (uint32_t*)out.data_ptr(), tp); return; }
  if (U == 8) stream<8><<<132, 512, 0, st>>>((const uint8_t*)w.data_ptr(), nbytes, (uint32_t*)out.data_ptr(), tp);
  else stream<4><<<132, 512, 0, st>>>((const uint8_t*)w.data_ptr(), nbytes, (uint32_t*)out.data_ptr(), tp);
}
void run_touch(torch::Tensor w, int64_t nbytes, int64_t stride, torch::Tensor out) {
  long long n = nbytes / stride;
  touch<<<(unsigned)((n + 255) / 256), 256, 0, c10::cuda::getCurrentCUDAStream()>>>((const uint8_t*)w.data_ptr(), nbytes, stride, (uint32_t*)out.data_ptr());
}
"""
CPP = "void run_stream(torch::Tensor w, int64_t nbytes, torch::Tensor out, torch::Tensor tl, int64_t U);\nvoid run_touch(torch::Tensor w, int64_t nbytes, int64_t stride, torch::Tensor out);"
ext = load_inline("tlb_probe2", cpp_sources=CPP, cuda_sources=SRC, functions=["run_stream", "run_touch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
out = torch.zeros(4, dtype=torch.int32, device="cuda")
empty = torch.zeros(0, dtype=torch.int64, device="cuda")
tl = torch.zeros(132 * 3, dtype=torch.int64, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
x0 = torch.zeros(1, device="cuda")
gfix = graph(lambda: x0.add_(1))
res = {}
lk = open('/work/.gpu.lock', 'w')
import os
UMODE = int(os.environ.get("UMODE", "108"))
for MB in (6, 28, 50):
    nb = MB << 20
    nb -= nb % (132 * 512 * 16)
    w = torch.randint(0, 255, (nb,), dtype=torch.uint8, device="cuda")
    other = torch.randint(0, 255, (nb,), dtype=torch.uint8, device="cuda")
    gs = graph(lambda: ext.run_stream(w, nb, out, empty, UMODE))
    gt_ = graph(lambda: ext.run_touch(w, nb, 65536, out))
    go = graph(lambda: ext.run_touch(other, nb, 65536, out))
    fcntl.flock(lk, fcntl.LOCK_EX)
    ev = {"plain": [], "touch": [], "touch_other": [], "fixed": []}
    for r in range(41):
        for name in (("plain", "touch", "touch_other", "fixed") if r % 2 == 0 else ("fixed", "touch_other", "touch", "plain")):
            FL.sum()
            if name == "touch": gt_.replay()
            if name == "touch_other": go.replay()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); (gfix if name == "fixed" else gs).replay(); b.record()
            ev[name].append((a, b))
    torch.cuda.synchronize()
    med = {k: statistics.median(a.elapsed_time(b) * 1e3 for a, b in v) for k, v in ev.items()}
    # first-load latency (one cold run each way)
    lat = {}
    for name in ("plain", "touch"):
        vals = []
        for r in range(5):
            FL.sum()
            if name == "touch": gt_.replay()
            tl.zero_(); ext.run_stream(w, nb, out, tl, UMODE); torch.cuda.synchronize()
            t = tl.view(132, 3).cpu().double()
            t0 = t[:, 0].min()
            vals.append(((t[:, 1] - t0).median().item() / 1e3, (t[:, 2] - t0).max().item() / 1e3))
        lat[name] = (statistics.median(v[0] for v in vals), statistics.median(v[1] for v in vals))
    fcntl.flock(lk, fcntl.LOCK_UN)
    print(f"U{UMODE} {MB:3d} MB: plain {med['plain'] - med['fixed']:.2f}  touch {med['touch'] - med['fixed']:.2f}  touch_other {med['touch_other'] - med['fixed']:.2f} us"
          f" | first-load median plain {lat['plain'][0]:.2f} touch {lat['touch'][0]:.2f} | end plain {lat['plain'][1]:.2f} touch {lat['touch'][1]:.2f}", flush=True)
    del w, other
