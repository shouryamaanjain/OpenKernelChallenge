// Does a big dynamic-smem request after a no-smem kernel (the judge's L2 flush) cost extra time?
// T = graph[flush; stream(S)] - graph[flush]; S = dynamic smem bytes requested by the stream kernel.
#include <cstdio>
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1);} } while (0)

__global__ void flush_k(const int4* __restrict__ p, size_t n, int* out) {
  int acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int4 v = __ldcs(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x12345678) out[0] = acc;
}

// each CTA streams its contiguous chunk with 8 loads in flight per thread
__global__ void __launch_bounds__(256) stream_k(const int4* __restrict__ p, size_t per_cta, int* out) {
  __shared__ int sm[1];
  const int4* q = p + blockIdx.x * per_cta;
  int acc = 0;
  for (size_t i = threadIdx.x; i < per_cta; i += 256 * 8) {
    int4 v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = (i + j * 256 < per_cta) ? __ldcs(q + i + j * 256) : make_int4(0, 0, 0, 0);
#pragma unroll
    for (int j = 0; j < 8; j++) acc ^= v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
  }
  if (threadIdx.x == 0) sm[0] = acc;
  __syncthreads();
  if (sm[0] == 0x12345678 && threadIdx.x == 1) out[1] = acc;
}

int main(int argc, char** argv) {
  size_t flush_bytes = 256ull << 20, data_bytes = argc > 1 ? atoll(argv[1]) : (28ull << 20);
  int grid = 132;
  int4 *fb, *db; int* out;
  CK(cudaMalloc(&fb, flush_bytes)); CK(cudaMalloc(&db, data_bytes)); CK(cudaMalloc(&out, 64));
  CK(cudaMemset(fb, 1, flush_bytes)); CK(cudaMemset(db, 2, data_bytes));
  CK(cudaFuncSetAttribute(stream_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 226 * 1024));
  size_t per_cta = data_bytes / 16 / grid;
  cudaStream_t s; CK(cudaStreamCreate(&s));
  int sizes[] = {0, 16 << 10, 48 << 10, 100 << 10, 160 << 10, 200 << 10, 226 << 10};
  auto mk = [&](int S, int with_stream) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    flush_k<<<264, 512, 0, s>>>(fb, flush_bytes / 16, out);
    if (with_stream) stream_k<<<grid, 256, S, s>>>(db, per_cta, out);
    CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0)); return ge;
  };
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  auto timeit = [&](cudaGraphExec_t ge) {
    std::vector<float> v;
    for (int r = 0; r < 300; r++) {
      CK(cudaEventRecord(e0, s)); CK(cudaGraphLaunch(ge, s)); CK(cudaEventRecord(e1, s));
      CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); v.push_back(ms * 1000);
    }
    std::sort(v.begin(), v.end()); return v[v.size() / 2];
  };
  cudaGraphExec_t g0 = mk(0, 0);
  for (int rep = 0; rep < 2; rep++) {
    float t0 = timeit(g0);
    printf("flush only %.2f us\n", t0);
    for (int S : sizes) { cudaGraphExec_t g = mk(S, 1); float t = timeit(g); printf("  S=%3d KB  T = %.2f us\n", S >> 10, t - t0); }
  }
  // carveout preference set to max shared on the stream kernel
  CK(cudaFuncSetAttribute(stream_k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  float t0 = timeit(g0);
  for (int S : sizes) { cudaGraphExec_t g = mk(S, 1); float t = timeit(g); printf("  carve100 S=%3d KB  T = %.2f us\n", S >> 10, t - t0); }
  return 0;
}
