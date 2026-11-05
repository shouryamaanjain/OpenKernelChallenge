"""Compute-only microbenchmark: regime A stage (stage_mma) vs regime B stage (stage_mma_b<2>) of a submission,
looped on fixed shared-memory data; B rows for regime B come from a small (L1/L2-resident) global buffer."""
import torch, sys, fcntl
from torch.utils.cpp_extension import load_inline
src_path = sys.argv[1]
code = open(src_path).read()
i = code.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'); j = code.index('"""', i)
cu = code[i:j]
cu = cu[:cu.index('__global__ void __launch_bounds__')]
cu += r'''
__global__ void bench_a(int iters, float* out, long long* cyc) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int i = threadIdx.x; i < STAGE / 4; i += blockDim.x) reinterpret_cast<uint32_t*>(sm)[i] = i * 2654435761u;
  volatile int* zero = reinterpret_cast<volatile int*>(sm + STAGE);
  if (threadIdx.x == 0) *zero = 0;
  __syncthreads();
  uint4 bq[8][2];
  for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(lane, j, 3, 4); bq[j][1] = make_uint4(5, lane, 7, j); }
  float acc[4] = {0, 0, 0, 0};
  const long long t0 = clock64();
  for (int it = 0; it < iters; it++) { const int off = *zero; stage_mma(sm + off, warp, lane, bq, acc); }
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 32 + warp] = t1 - t0;
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc[0] + acc[1] + acc[2] + acc[3];
}
__global__ void bench_b(int iters, float* out, long long* cyc, const __nv_bfloat16* rows) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int i = threadIdx.x; i < STAGE / 4; i += blockDim.x) reinterpret_cast<uint32_t*>(sm)[i] = i * 2654435761u;
  volatile int* zero = reinterpret_cast<volatile int*>(sm + STAGE);
  if (threadIdx.x == 0) *zero = 0;
  __syncthreads();
  const int g = lane >> 2;
  const __nv_bfloat16* brow[2] = {rows + (size_t)g * HD, rows + (size_t)(8 + g) * HD};
  const bool valid[2] = {true, true};
  float acc[2][2][4] = {};
  const long long t0 = clock64();
  for (int it = 0; it < iters; it++) { const int off = *zero; stage_mma_b<2>(sm + off, warp, lane, brow, valid, 256 * (it & 15) + off, acc); }
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 32 + warp] = t1 - t0;
  float s = 0; for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) for (int k = 0; k < 4; k++) s += acc[a][b][k];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
}  // namespace
void run(int64_t which, int64_t iters, torch::Tensor out, torch::Tensor cyc, torch::Tensor rows) {
  if (which == 0) {
    cudaFuncSetAttribute(bench_a, cudaFuncAttributeMaxDynamicSharedMemorySize, STAGE + 16);
    bench_a<<<132, 256, STAGE + 16>>>(iters, out.data_ptr<float>(), (long long*)cyc.data_ptr());
  } else {
    cudaFuncSetAttribute(bench_b, cudaFuncAttributeMaxDynamicSharedMemorySize, STAGE + 16);
    bench_b<<<132, 256, STAGE + 16>>>(iters, out.data_ptr<float>(), (long long*)cyc.data_ptr(),
                                      reinterpret_cast<const __nv_bfloat16*>(rows.data_ptr()));
  }
}
'''
m = load_inline('stage_bench2_' + str(abs(hash(cu)) % 10**6), cpp_sources='void run(int64_t which, int64_t iters, torch::Tensor out, torch::Tensor cyc, torch::Tensor rows);',
                cuda_sources=cu, functions=['run'], extra_cuda_cflags=['-O3', '-arch=sm_90a', '--use_fast_math'])
out = torch.zeros(132 * 1024, device='cuda'); cyc = torch.zeros(132 * 32, dtype=torch.int64, device='cuda')
rows = torch.randn(16, 4096, device='cuda').to(torch.bfloat16)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for which, name in ((0, 'regime A stage (1 m-tile, 8 chunks, NT=1)'), (1, 'regime B stage (2 m-tiles x 4 chunks, NT=2)')):
    m.run(which, 10, out, cyc, rows); torch.cuda.synchronize()
    m.run(which, 200, out, cyc, rows); torch.cuda.synchronize()
    c = cyc.view(132, 32)[:, :8].float().mean().item() / 200
    print(f'{name}: {c:7.0f} cycles per stage (8 warps)')
