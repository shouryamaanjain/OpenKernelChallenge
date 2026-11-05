"""Does the judge's cold-L2 read (a buffer larger than L2 just before each replay) also leave the weights' address
translations cold? Dependent-load chain over far-apart weight pages (1 thread) and one concurrent first load per CTA
(132 CTAs, the start of a streaming kernel), timed with globaltimer, after flush reads of 64 MB / 256 MB / 1 GB
(and with no flush). If the 256 MB / 1 GB rows are much slower than 64 MB, translations are part of every kernel's
start-up and touching the pages early could hide it."""
import torch, statistics, fcntl
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__global__ void chain_k(const unsigned char* w, long long stride, int k, long long* out) {
  unsigned long long t0 = gtime();
  long long off = 0;
  for (int i = 0; i < k; ++i) {
    unsigned v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(w + off + (long long)i * stride));
    off += v;  // (the buffer is zero: a true dependency, no address change)
  }
  unsigned long long t1 = gtime();
  out[0] = (long long)(t1 - t0); out[1] = off;
}
__global__ void par_k(const unsigned char* w, long long stride, long long* out) {
  unsigned long long t0 = gtime();
  unsigned v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(w + (long long)blockIdx.x * stride));
  unsigned long long t1 = gtime();
  out[blockIdx.x] = (long long)(t1 - t0) + v;
}
__global__ void flush_k(const float4* a, size_t n, float* out) {
  float s = 0.f; for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { float4 v = a[i]; s += v.x + v.w; }
  if (s == 1234.5f) out[0] = s; }
void chain(torch::Tensor w, int64_t stride, int64_t k, torch::Tensor out) {
  chain_k<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>((const unsigned char*)w.data_ptr(), stride, (int)k, (long long*)out.data_ptr()); }
void par(torch::Tensor w, int64_t stride, int64_t g, torch::Tensor out) {
  par_k<<<(int)g, 1, 0, at::cuda::getCurrentCUDAStream()>>>((const unsigned char*)w.data_ptr(), stride, (long long*)out.data_ptr()); }
void flush(torch::Tensor a, torch::Tensor out) {
  flush_k<<<264, 1024, 0, at::cuda::getCurrentCUDAStream()>>>((const float4*)a.data_ptr(), a.numel() / 4, (float*)out.data_ptr()); }
"""
CPP = ("void chain(torch::Tensor w, int64_t stride, int64_t k, torch::Tensor out);"
       "void par(torch::Tensor w, int64_t stride, int64_t g, torch::Tensor out);"
       "void flush(torch::Tensor a, torch::Tensor out);")
m = load_inline("tlbprobe_c", cpp_sources=CPP, cuda_sources=SRC, functions=["chain", "par", "flush"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
W = torch.zeros(1 << 30, dtype=torch.uint8, device="cuda")  # 1 GB of "weights"
fl = {s: torch.ones(s << 18, dtype=torch.float32, device="cuda") for s in (64, 256, 1024)}  # MB
fo = torch.zeros(4, device="cuda")
out = torch.zeros(256, dtype=torch.int64, device="cuda")
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
K, STR = 48, 7 * (2 << 20) + 4096  # 48 loads 14 MB apart (~670 MB span), off page starts
PSTR = 7 * (2 << 20) + 8192        # par: CTA c reads page c * 14 MB (132 pages over ~1.8 GB? capped below)
PSTR = (1 << 30) // 140
for mode in ("noflush", 64, 256, 1024):
    ch, pa_med, pa_max = [], [], []
    for rep in range(25):
        m.chain(W, STR, K, out); m.par(W, PSTR, 132, out); torch.cuda.synchronize()  # translations + lines warm
        if mode != "noflush":
            m.flush(fl[mode], fo)
        m.chain(W, STR, K, out); torch.cuda.synchronize()
        ch.append(out[0].item() / K)
        m.chain(W, STR, K, out); m.par(W, PSTR, 132, out); torch.cuda.synchronize()
        if mode != "noflush":
            m.flush(fl[mode], fo)
        m.par(W, PSTR, 132, out); torch.cuda.synchronize()
        v = sorted(out[:132].tolist())
        pa_med.append(v[66]); pa_max.append(v[-1])
    print(f"{str(mode):>8}: chain {statistics.median(ch):7.1f} ns/load | 132 concurrent first loads med {statistics.median(pa_med):7.1f} max {statistics.median(pa_max):7.1f} ns", flush=True)
# fresh pages never touched since the flush: chain over pages the warm-up did not touch (offset by 1 MB)
ch = []
for rep in range(25):
    m.flush(fl[1024], fo)
    m.chain(W[(1 << 20):], STR, K, out); torch.cuda.synchronize()
    ch.append(out[0].item() / K)
print(f"after 1 GB flush, other lines of the same pages: chain {statistics.median(ch):7.1f} ns/load", flush=True)
