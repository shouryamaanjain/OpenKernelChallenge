"""Compute-only microbenchmark of the per-warp stage (one 512-K piece: 8 chunks x 4 k-steps, NT=1), looped on
fixed shared-memory data. Reports cycles per stage per warp for W warps per SM."""
import torch, sys, re, fcntl
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, '/work/muse_moe_w4a16')
src_path = sys.argv[1] if len(sys.argv) > 1 else '/work/muse_moe_w4a16/sub_v11.py'
code = open(src_path).read()
i = code.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'); j = code.index('"""', i)
cu = code[i:j]
# keep helpers up to (not including) grid/routing code: take everything before "__device__ void build_order"
cu = cu[:cu.index('// warp 0: expert order')]
# stage_mma is defined later in the file: pull it in too
i2 = code.index('// this warp\'s K slice (piece `warp`) of one stage')
j2 = code.index('__device__ __forceinline__ void epilogue(')
cu += code[i2:j2] + '\n}  // namespace\n'
cu += r'''
__global__ void bench_stage(int iters, float* out, long long* cyc, int nwarps) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int i = threadIdx.x; i < 8 * PIECE / 4; i += blockDim.x) reinterpret_cast<uint32_t*>(sm)[i] = i * 2654435761u;
  __syncthreads();
  uint4 bq[8][2];
  for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(lane, j, 3, 4); bq[j][1] = make_uint4(5, lane, 7, j); }
  float acc[4] = {0, 0, 0, 0};
  const long long t0 = clock64();
  volatile int* zero = reinterpret_cast<volatile int*>(sm + 8 * PIECE);
  if (threadIdx.x == 0) *zero = 0;
  __syncthreads();
  for (int it = 0; it < iters; it++) { const int off = *zero; stage_mma(sm + off, warp & 7, lane, bq, acc); }
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 32 + warp] = t1 - t0;
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc[0] + acc[1] + acc[2] + acc[3];
}
void run(int64_t iters, torch::Tensor out, torch::Tensor cyc, int64_t nwarps) {
  cudaFuncSetAttribute(bench_stage, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * PIECE + 16);
  bench_stage<<<132, nwarps * 32, 8 * PIECE + 16>>>(iters, out.data_ptr<float>(), (long long*)cyc.data_ptr(), nwarps);
}
'''
m = load_inline('stage_bench_' + str(abs(hash(cu)) % 10**6), cpp_sources='void run(int64_t iters, torch::Tensor out, torch::Tensor cyc, int64_t nwarps);',
                cuda_sources=cu, functions=['run'], extra_cuda_cflags=['-O3', '-arch=sm_90a', '--use_fast_math'])
out = torch.zeros(132 * 1024, device='cuda'); cyc = torch.zeros(132 * 32, dtype=torch.int64, device='cuda')
NWS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [4, 8, 12]
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for nw in NWS:
    m.run(10, out, cyc, nw); torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); m.run(200, out, cyc, nw); b.record(); torch.cuda.synchronize()
    print(f'  kernel time {a.elapsed_time(b)*1e3:.1f} us for 200 stages per warp')
    c = cyc.view(132, 32)[:, :nw].float().mean().item() / 200
    print(f'warps/SM {nw:2d}: {c:7.0f} cycles per stage per warp -> per-SM stage throughput {c / nw:6.0f} cycles per (8-warp-equivalent unit = {8 * c / nw:6.0f} cyc)')
