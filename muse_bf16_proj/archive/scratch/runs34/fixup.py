# Stream-K fixup cost microbenchmark: 132 CTAs, each "works" for a fixed spin, then (mode 1) adds an 8 KB FP32 partial
# into its tile's zeroed buffer with red.global.add, fences, bumps the tile counter; the last arrival of each tile reads
# the 8 KB, writes 4 KB of BF16, re-zeroes the buffer and the counter. Mode 0: every CTA just stores 4 KB (no fixup).
# Mode 2: like 1 but each CTA contributes to TWO tiles (head + tail segments, the qkv m=32 stream-K pattern).
#   python scratch/runs34/fixup.py      (container; takes the GPU lock)
import fcntl, statistics, torch
from torch.utils.cpp_extension import load_inline
CUDA = r'''
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void __launch_bounds__(256) fx(float* ws, int* cnt, __nv_bfloat16* out, int mode, long long spin, int ntile, const int* tinfo, float* sl0) {
  const int c = blockIdx.x, tid = threadIdx.x;
  long long t0 = clock64();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; i++) acc[i] = (float)(c * 8 + i) * 1e-3f;
  while (clock64() - t0 < spin) { }
  const int nseg = mode == 2 ? 2 : 1;
  for (int sgi = 0; sgi < nseg; sgi++) {
    const int tile = mode == 2 ? (c * 2 + sgi) * ntile / (2 * gridDim.x) : c * ntile / gridDim.x;
    const int contrib = tinfo[2 * tile], first = tinfo[2 * tile + 1];   // host tables (1 segment per CTA)
    if (mode == 0) {
      for (int i = 0; i < 8; i += 2) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[i], acc[i + 1]);
        *(__nv_bfloat162*)(out + ((size_t)c * nseg + sgi) * 2048 + tid * 8 + i) = v;
      }
      continue;
    }
    if (mode == 3) {
      // slot = index of (c) among this tile's contributors: c - first contributor of the tile
      float* sl = sl0 + ((size_t)tile * 8 + (c - first)) * 2048 + tid * 8;
#pragma unroll
      for (int i = 0; i < 8; i += 4) *(float4*)(sl + i) = make_float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
      __threadfence();
      __syncthreads();
      __shared__ int last3;
      if (tid == 0) last3 = atomicAdd(&cnt[tile], 1) == contrib - 1;
      __syncthreads();
      if (last3) {
        __threadfence();
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < contrib; k++) {
          const float* q = sl0 + ((size_t)tile * 8 + k) * 2048 + tid * 8;
#pragma unroll
          for (int i = 0; i < 8; i++) v[i] += __ldcg(q + i);
        }
        for (int i = 0; i < 8; i += 2) {
          __nv_bfloat162 b = __floats2bfloat162_rn(v[i], v[i + 1]);
          *(__nv_bfloat162*)(out + (size_t)tile * 2048 + tid * 8 + i) = b;
        }
        if (tid == 0) cnt[tile] = 0;
      }
      continue;
    }
    float* w = ws + (size_t)tile * 2048 + tid * 8;
#pragma unroll
    for (int i = 0; i < 8; i += 4)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(w + i), "f"(acc[i]), "f"(acc[i + 1]), "f"(acc[i + 2]), "f"(acc[i + 3]) : "memory");
    __threadfence();
    __syncthreads();
    __shared__ int last;
    if (tid == 0) last = atomicAdd(&cnt[tile], 1) == contrib - 1;
    __syncthreads();
    if (last) {
      __threadfence();
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = __ldcg(w + i);
      for (int i = 0; i < 8; i += 2) {
        __nv_bfloat162 b = __floats2bfloat162_rn(v[i], v[i + 1]);
        *(__nv_bfloat162*)(out + (size_t)tile * 2048 + tid * 8 + i) = b;
      }
#pragma unroll
      for (int i = 0; i < 8; i++) w[i] = 0.f;
      if (tid == 0) cnt[tile] = 0;
    }
  }
}
void fx_run(torch::Tensor ws, torch::Tensor cnt, torch::Tensor out, int64_t mode, int64_t spin, int64_t ntile, int64_t grid, torch::Tensor tinfo, torch::Tensor sl) {
  fx<<<(unsigned)grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(ws.data_ptr<float>(), cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr(), (int)mode, (long long)spin, (int)ntile, tinfo.data_ptr<int>(), sl.data_ptr<float>());
}
'''
ext = load_inline("fixup_bench4", cpp_sources="void fx_run(torch::Tensor ws, torch::Tensor cnt, torch::Tensor out, int64_t mode, int64_t spin, int64_t ntile, int64_t grid, torch::Tensor tinfo, torch::Tensor sl);",
                  cuda_sources=CUDA, functions=["fx_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    ws = torch.zeros(64 * 8 * 2048, dtype=torch.float32, device='cuda'); cnt = torch.zeros(64, dtype=torch.int32, device='cuda')
    out = torch.zeros(132 * 2 * 2048, dtype=torch.bfloat16, device='cuda')
    tl = [c * 36 // 132 for c in range(132)]
    tinfo = torch.tensor(sum([[tl.count(t), tl.index(t)] for t in range(36)], []), dtype=torch.int32, device='cuda')
    sl = torch.zeros(36 * 8 * 2048, dtype=torch.float32, device='cuda')
    fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
    z = torch.zeros(1, device='cuda'); gz = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gz): z.add_(1)
    for spin in (0, 8000):
        res = {}
        for mode in (0, 1, 3):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): ext.fx_run(ws, cnt, out, mode, spin, 36, 132, tinfo, sl)
            tt, tz = [], []
            for r in range(201):
                for gg, acc in ((g, tt), (gz, tz)):
                    fl.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(); gg.replay(); b.record(); torch.cuda.synchronize(); acc.append(a.elapsed_time(b) * 1e3)
            res[mode] = statistics.median(tt) - statistics.median(tz)
            assert int(cnt.sum()) == 0, "fixup left a counter behind"
            if mode != 3: assert float(ws.abs().sum()) == 0.0, "fixup left state behind"
        print(f"spin {spin} clk: no fixup {res[0]:.2f} us | red.add fixup {res[1]:.2f} ({res[1] - res[0]:+.2f}) | per-slot fixup {res[3]:.2f} ({res[3] - res[0]:+.2f})", flush=True)
