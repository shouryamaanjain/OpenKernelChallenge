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
int main(int argc, char** argv) {
  // pool of rows (K and V tensors, 128 B rows); a random permutation split into per-CTA lists, each row once
  const size_t rows = 2600000;
  uint8_t *K, *V; cudaMalloc(&K, rows * 128); cudaMalloc(&V, rows * 128);
  cudaMemset(K, 1, rows * 128); cudaMemset(V, 2, rows * 128);
  float* flush; cudaMalloc(&flush, 256 << 20);
  unsigned long long* out; cudaMalloc(&out, 1024 * 16);
  for (int ncta : {128, 256}) {
    const int NT = (int)(rows / ((size_t)ncta * 64));
    std::vector<int> perm(rows); for (size_t i = 0; i < rows; i++) perm[i] = (int)i;
    std::mt19937 rng(7); std::shuffle(perm.begin(), perm.end(), rng);
    for (int mode = 0; mode < 3; mode++) {   // 0 random order, 1 each CTA's list sorted, 2 bucketed (32 buckets)
      std::vector<int> hidx((size_t)ncta * NT * 64);
      for (int c = 0; c < ncta; c++) {
        std::vector<int> l(perm.begin() + (size_t)c * NT * 64, perm.begin() + (size_t)(c + 1) * NT * 64);
        if (mode == 1) std::sort(l.begin(), l.end());
        if (mode == 2) std::stable_sort(l.begin(), l.end(), [&](int a, int b) { return (a / (rows / 32 + 1)) < (b / (rows / 32 + 1)); });
        std::copy(l.begin(), l.end(), hidx.begin() + (size_t)c * NT * 64);
      }
      int* idx; cudaMalloc(&idx, hidx.size() * 4); cudaMemcpy(idx, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice);
      for (int pd : {2, 4, 8}) {
        auto fn = pd == 2 ? k<2> : pd == 4 ? k<4> : k<8>;
        const int smem = (pd + 1) * 16384 + NT * 64 * 4;
        if (smem > 227 * 1024) continue;
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        float best = 1e9, sum = 0; int n = 0;
        for (int rep = 0; rep < 6; rep++) {
          cudaMemset(flush, rep, 256 << 20);
          cudaEventRecord(a);
          fn<<<ncta, 128, smem>>>(idx, K, V, NT, out);
          cudaEventRecord(b); cudaEventSynchronize(b);
          float ms; cudaEventElapsedTime(&ms, a, b);
          if (rep == 0) continue;
          best = std::min(best, ms); sum += ms; n++;
        }
        const double bytes = (double)ncta * NT * 64 * 256;
        printf("ctas %3d mode %d PD %d: %.1f us, %.2f TB/s (best %.2f)\n", ncta, mode, pd, sum / n * 1000, bytes / (sum / n) / 1e9, bytes / best / 1e9);
      }
      cudaFree(idx);
    }
  }
  return 0;
}
