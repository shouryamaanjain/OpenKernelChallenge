"""Why are W2 (inter) rows slow to read? Rows written DURING a kernel in 16-B pieces (each 32-B sector by two
different SMs, like the W13 epilogue) vs whole sectors by one SM vs rows written by a previous kernel (like x), then
read by OTHER SMs the way load_b does (each warp 16 x 16 B per lane = a 1 KB slice of 3 rows), all SMs busy.
Cold L2 before every run (the rows' old contents are in DRAM, like the judge's flush).
  mode 0: rows written by the previous kernel (fill), cold L2      -> reader time (DRAM)
  mode 1: rows written by the previous kernel, read once already    -> (L2 hit)
  mode 2: written in-kernel, 16-B halves of each sector by different CTAs (epilogue pattern)
  mode 3: written in-kernel, whole 32-B sectors by one CTA
Writers: CTAs 0..63; readers: CTAs 64..127 (wait for the writers' counter). usage: python bench/l2rw.py"""
import os, fcntl, statistics
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
constexpr int NR = 192, HD = 4096;   // rows of 8 KB (bf16 x 4096)
template <int NC>
__device__ __forceinline__ uint4 ldx(const uint4* p) { return NC ? __ldg(p) : __ldca(p); }
template <int NC>
__device__ __forceinline__ unsigned long long timed_slice(const uint16_t* src) {
  const unsigned long long t0 = gt();
  uint4 q[16];
  for (;;) {
    bool bad = false;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      q[2 * j] = ldx<NC>(reinterpret_cast<const uint4*>(src + j * 64));
      q[2 * j + 1] = ldx<NC>(reinterpret_cast<const uint4*>(src + j * 64 + 8));
    }
#pragma unroll
    for (int j = 0; j < 16; j++) bad |= q[j].x == 0xdeadbeefu;
    if (!__any_sync(0xffffffffu, bad)) break;
  }
  return gt() - t0;
}
__global__ void __launch_bounds__(256, 1) k(int mode, uint16_t* rows, int* ctr, unsigned long long* out, int pre, int nc) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, b = blockIdx.x;
  if (b < 64) {
    if (mode >= 2) {
      // 512 units of 8 features (16 B) per row; unit u -> writer CTA (u * 7 + 3) % 64: sector halves from different CTAs
      for (int u = 0; u < 512; u++) {
        int wcta = (mode == 2 || mode == 5) ? (u * 7 + 3) % 64 : mode == 4 ? ((u & 1) ? (u * 7 + 3) % 64 : -1) : ((u >> 1) * 7 + 3) % 64;
        if (wcta != b) continue;
        // this CTA writes unit u of every row: lanes = rows (6 per warp-iteration), 8 consecutive bf16 per row
        if (mode == 5) {  // lane (row, feature): 2-byte stores, 8 lanes per 16-B piece
          for (int i = threadIdx.x; i < NR * 8; i += blockDim.x) {
            const int r = i >> 3, f = i & 7;
            rows[(size_t)r * HD + 8 * u + f] = (uint16_t)(0x3f80 + f);
          }
        } else {
          for (int r = threadIdx.x; r < NR; r += blockDim.x) {
            uint4 v = make_uint4(0x3f803f80u + r, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u);
            *reinterpret_cast<uint4*>(rows + (size_t)r * HD + 8 * u) = v;
          }
        }
      }
      __syncthreads();
      if (threadIdx.x == 0) { __threadfence(); atomicAdd(ctr, 1); }
    }
    return;
  }
  const int rb0 = ((b - 64) * 3) % NR;
  if (mode == 4) {  // this reader CTA writes the even 16-B halves of its own 3 rows (other CTAs wrote the odd ones)
    for (int i = threadIdx.x; i < 3 * 256; i += blockDim.x) {
      const int r = rb0 + i / 256, u = 2 * (i % 256);
      *reinterpret_cast<uint4*>(rows + (size_t)r * HD + 8 * u) = make_uint4(0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u);
    }
    __syncthreads();
  }
  // readers: wait for the writers (mode >= 2), then load like load_b: rows r0..r0+2, this warp's 512-feature slice
  if (mode >= 2 && threadIdx.x == 0) {
    while (atomicAdd(ctr, 0) < 64) __nanosleep(64);
  }
  __syncthreads();
  // stagger: start after a fixed delay so all readers start together after the writes are long done
  const unsigned long long ts = gt();
  while (gt() - ts < (unsigned long long)pre) { }
  const int rb = ((b - 64) * 3) % NR;
  const int g = lane >> 2, c = lane & 3;
  const uint16_t* src = rows + (size_t)(rb + (g % 3)) * HD + warp * 512 + 16 * c;
  const unsigned long long d1 = nc ? timed_slice<1>(src) : timed_slice<0>(src);
  const unsigned long long d2 = nc ? timed_slice<1>(src) : timed_slice<0>(src);  // the same slice again (L1?)
  if (lane == 0) { out[b * 8 + warp] = d1; out[132 * 8 + b * 8 + warp] = d2; }
}
__global__ void fillk(uint16_t* rows) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)NR * HD / 8; i += (size_t)gridDim.x * blockDim.x)
    reinterpret_cast<uint4*>(rows)[i] = make_uint4(0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u);
}
torch::Tensor run(int mode, torch::Tensor rows, torch::Tensor ctr, int pre, int nc, int smem) {
  auto out = torch::zeros({2 * 132 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
  k<<<128, 256, smem>>>(mode, (uint16_t*)rows.data_ptr(), (int*)ctr.data_ptr(), (unsigned long long*)out.data_ptr(), pre, nc);
  return out;
}
void fill(torch::Tensor rows) { fillk<<<264, 256>>>((uint16_t*)rows.data_ptr()); }
'''
m = load_inline('l2rw5', 'torch::Tensor run(int mode, torch::Tensor rows, torch::Tensor ctr, int pre, int nc, int smem);\nvoid fill(torch::Tensor rows);',
                cuda_sources=[CU], functions=['run', 'fill'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')  # 256 MB, read-only flush (like the judge)
sink = torch.zeros(1, device='cuda')
import sys as _sys
BIG = len(_sys.argv) > 1 and _sys.argv[1] == 'big'
# 'big': the rows sit at the start of a 64 MB buffer allocated like the kernel's inter rows (torch.full(-1))
rows = (torch.full((2 * (512 * 8 + 1), 4096), -1, dtype=torch.int16, device='cuda').view(-1)[:192 * 4096] if BIG
        else torch.zeros(192 * 4096, dtype=torch.int16, device='cuda'))
ctr = torch.zeros(1, dtype=torch.int32, device='cuda')
SM = [0]
def go(mode, pre, nc):
    if mode in (0, 1):
        m.fill(rows)
    torch.cuda.synchronize()
    sink.add_(flush.sum()); torch.cuda.synchronize()     # read-only L2 flush
    if mode == 1:
        o = m.run(0, rows, ctr, 0, nc, SM[0]); torch.cuda.synchronize()  # warm the rows into L2 once
    ctr.zero_(); torch.cuda.synchronize()
    o = m.run(mode, rows, ctr, pre, nc, SM[0]); torch.cuda.synchronize()
    v = o.view(2, 132, 8)[:, 64:128].double() / 1000.0
    return v[0].median().item(), v[1].median().item()
for smem in (198920,):
 SM[0] = smem
 print('== dynamic smem', smem, flush=True)
 for nc in (0, 1):
  for mode, nm in ((0, 'written by a previous kernel, cold'), (1, 'previous kernel, L2-warm'),
                   (2, 'in-kernel 16-B halves (2 CTAs/sector)'), (5, 'in-kernel halves as 2-byte stores'), (4, 'halves, one by the reader SM itself')):
    rs = [go(mode, 3000, nc) for _ in range(7)]
    print(f'{"ldg.nc" if nc else "ld.ca "} {nm:40s}: first load {statistics.median(r[0] for r in rs):5.2f} us | same slice again '
          f'{statistics.median(r[1] for r in rs):5.2f} us', flush=True)
