# mma.sync m16n8k16 bf16 peak on this GPU: W warps per CTA, 1 CTA per SM (grid = #SMs), each warp NACC independent
# accumulator chains, ITERS iterations. Prints TFLOP/s and FLOP/clk/SM (clock from clock64 deltas).
import torch, sys
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_bf16.h>
template <int NACC>
__global__ void __launch_bounds__(512) mk(float* out, long long* clk, int iters) {
  uint32_t a0 = threadIdx.x, a1 = a0 * 3u, a2 = a0 * 5u, a3 = a0 * 7u, b0 = a0 ^ 0x3c003c00u, b1 = a0 ^ 0x40004000u;
  float acc[NACC][4];
#pragma unroll
  for (int j = 0; j < NACC; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < NACC; j++)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  long long t1 = clock64();
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < NACC; j++) s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
  if (threadIdx.x == 0) clk[blockIdx.x] = t1 - t0;
}
void run(torch::Tensor out, torch::Tensor clk, int64_t nacc, int64_t warps, int64_t iters) {
  int g = clk.size(0);
  if (nacc == 4) mk<4><<<g, warps * 32>>>(out.data_ptr<float>(), (long long*)clk.data_ptr<int64_t>(), (int)iters);
  if (nacc == 8) mk<8><<<g, warps * 32>>>(out.data_ptr<float>(), (long long*)clk.data_ptr<int64_t>(), (int)iters);
  if (nacc == 16) mk<16><<<g, warps * 32>>>(out.data_ptr<float>(), (long long*)clk.data_ptr<int64_t>(), (int)iters);
}
'''
m = load_inline("mmapeak1", cpp_sources="void run(torch::Tensor out, torch::Tensor clk, int64_t nacc, int64_t warps, int64_t iters);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode", "arch=compute_90a,code=sm_90a"], verbose=False)
nsm = torch.cuda.get_device_properties(0).multi_processor_count
for nacc in (4, 8, 16):
    for warps in (4, 8, 16):
        iters = 4000
        out = torch.empty(nsm * warps * 32, device='cuda'); clk = torch.zeros(nsm, dtype=torch.int64, device='cuda')
        m.run(out, clk, nacc, warps, 50); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); m.run(out, clk, nacc, warps, iters); e1.record(); torch.cuda.synchronize()
        ms = e0.elapsed_time(e1)
        flop = 2 * 16 * 8 * 16 * nacc * iters * warps * nsm
        cyc = clk.float().mean().item()
        print(f"nacc {nacc:2d} warps {warps:2d}: {flop / ms / 1e9:7.1f} TFLOP/s  {flop / nsm / cyc:7.1f} FLOP/clk/SM  ({cyc / (ms * 1e-3) / 1e9:.2f} GHz)", flush=True)
