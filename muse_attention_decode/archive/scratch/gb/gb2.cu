// Per-SM random-row gather throughput: each CTA (128 threads) gathers NT tiles of 64 keys x (K 128 B + V 128 B)
// with cp.async 16 B (thread: chunk l&7 of rows 4w + (l>>3) + 16k, k<4, for K and V), PD tiles in flight.
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>
#define DEVI __device__ __forceinline__
DEVI unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void cpa(uint32_t d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(s) : "memory"); }
DEVI void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEVI void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
template <int PD>
__global__ void __launch_bounds__(128) k(const int* __restrict__ idx, const uint8_t* __restrict__ K, const uint8_t* __restrict__ V, int NT, unsigned long long* out) {
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, fc = lane & 7, ftk = 4 * warp + (lane >> 3);
  const int* myidx = idx + (size_t)blockIdx.x * NT * 64;
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  int* sidx = reinterpret_cast<int*>(sm + (PD + 1) * 16384);
  for (int i = tid; i < NT * 64; i += 128) sidx[i] = myidx[i];
  __syncthreads();
  unsigned long long t0 = gt();
  auto issue = [&](int tl) {
    if (tl < NT) {
      const uint32_t st = base + (tl % (PD + 1)) * 16384;
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const int tk = ftk + 16 * kk;
        const uint32_t r = sidx[tl * 64 + tk];
        cpa(st + tk * 256 + fc * 16, K + (size_t)r * 128 + fc * 16);
        cpa(st + tk * 256 + 128 + fc * 16, V + (size_t)r * 128 + fc * 16);
      }
    }
    commit();
  };
  for (int tl = 0; tl < PD; tl++) issue(tl);
  unsigned acc = 0;
  for (int it = 0; it < NT; it++) {
    waitg<PD - 1>();
    __syncthreads();
    acc += sm[(it % (PD + 1)) * 16384 + tid * 128];
    issue(it + PD);
  }
  unsigned long long t1 = gt();
  if (tid == 0) { out[blockIdx.x * 2] = t1 - t0; out[blockIdx.x * 2 + 1] = acc; }
}
int main() {
  const size_t rows = 2600000;   // ~333 MB per tensor
  uint8_t *K, *V; cudaMalloc(&K, rows * 128); cudaMalloc(&V, rows * 128);
  cudaMemset(K, 1, rows * 128); cudaMemset(V, 2, rows * 128);
  const int NT = 40, maxcta = 264;
  std::vector<int> hidx((size_t)maxcta * NT * 64);
  std::mt19937 rng(1); for (auto& x : hidx) x = rng() % rows;
  int* idx; cudaMalloc(&idx, hidx.size() * 4); cudaMemcpy(idx, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice);
  unsigned long long* out; cudaMalloc(&out, maxcta * 16);
  float* flush; cudaMalloc(&flush, 256 << 20);
  for (int ncta : {16, 64, 132, 264}) {
    for (int pd : {2, 4, 8, 12}) {
      auto fn = pd == 2 ? k<2> : pd == 4 ? k<4> : pd == 8 ? k<8> : k<12>;
      const int smem = (pd + 1) * 16384 + NT * 64 * 4;
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      double tsum = 0; int nrep = 0;
      for (int rep = 0; rep < 6; rep++) {
        cudaMemset(flush, rep, 256 << 20);
        fn<<<ncta, 128, smem>>>(idx, K, V, NT, out);
        cudaDeviceSynchronize();
        std::vector<unsigned long long> h(ncta * 2); cudaMemcpy(h.data(), out, ncta * 16, cudaMemcpyDeviceToHost);
        if (rep == 0) continue;
        double m = 0; for (int c = 0; c < ncta; c++) m += h[c * 2]; m /= ncta;
        tsum += m; nrep++;
      }
      const double t = tsum / nrep;   // ns
      const double bytes = (double)NT * 64 * 256;
      printf("ctas %3d PD %2d: per-CTA %6.1f GB/s (%.2f us for %d tiles), total %.2f TB/s\n", ncta, pd, bytes / t, t / 1000, NT, bytes * ncta / t / 1000);
    }
  }
  return 0;
}
