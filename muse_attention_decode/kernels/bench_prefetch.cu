// Does an L2 prefetch of the K/V rows raise per-SM memory-level parallelism for short random gathers?
// Each CTA (128 threads) gathers NT tiles of 64 keys x (K 128 B + V 128 B) with cp.async 16 B, PD tiles in flight
// (ring of PD + 1 slots). MODE 0: plain. MODE 1: first prefetch.global.L2 every row of the CTA's list (K and V), then
// the ring. MODE 2: prefetch only the rows of tiles >= PD (the first PD tiles go straight to cp.async). MODE 3: like 1
// with cp.async.bulk.prefetch.L2 (128 B). MODE 4: all NT tiles issued as cp.async up front (NT <= slots).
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
DEVI void pf(const void* a) { asm volatile("prefetch.global.L2 [%0];" :: "l"(a)); }
DEVI void pfb(const void* a) { asm volatile("cp.async.bulk.prefetch.L2.global [%0], 128;" :: "l"(a) : "memory"); }
template <int N> DEVI void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
template <int PD, int MODE>
__global__ void __launch_bounds__(128) k(const int* __restrict__ idx, const uint8_t* __restrict__ K, const uint8_t* __restrict__ V, int NT, unsigned long long* out) {
  extern __shared__ __align__(128) uint8_t sm[];
  constexpr int SL = (MODE == 4) ? 8 : PD + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, fc = lane & 7, ftk = 4 * warp + (lane >> 3);
  const int* myidx = idx + (size_t)blockIdx.x * NT * 64;
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  int* sidx = reinterpret_cast<int*>(sm + SL * 16384);
  for (int i = tid; i < NT * 64; i += 128) sidx[i] = myidx[i];
  __syncthreads();
  unsigned long long t0 = gt();
  if (MODE == 1 || MODE == 2 || MODE == 3) {
    const int first = MODE == 2 ? PD * 64 : 0;
    for (int i = first + tid; i < NT * 64; i += 128) {
      const size_t r = (size_t)(uint32_t)sidx[i] * 128;
      if (MODE == 3) { pfb(K + r); pfb(V + r); } else { pf(K + r); pf(V + r); }
    }
  }
  auto issue = [&](int tl) {
    if (tl < NT) {
      const uint32_t st = base + (tl % SL) * 16384;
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
  unsigned acc = 0;
  if (MODE == 4) {
    for (int tl = 0; tl < NT; tl++) issue(tl);
    waitg<0>();
    __syncthreads();
    for (int it = 0; it < NT; it++) acc += sm[(it % SL) * 16384 + tid * 128];
  } else {
    for (int tl = 0; tl < PD; tl++) issue(tl);
    for (int it = 0; it < NT; it++) {
      waitg<PD - 1>();
      __syncthreads();
      acc += sm[(it % SL) * 16384 + tid * 128];
      issue(it + PD);
    }
  }
  unsigned long long t1 = gt();
  if (tid == 0) { out[blockIdx.x * 3] = t0; out[blockIdx.x * 3 + 1] = t1; out[blockIdx.x * 3 + 2] = acc; }
}
__global__ void rdflush(const float4* __restrict__ f, size_t n, float* sink) {
  float4 a = make_float4(0, 0, 0, 0);
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { float4 v = f[i]; a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w; }
  if (a.x + a.y + a.z + a.w == 123.456f) *sink = a.x;
}
typedef void (*KF)(const int*, const uint8_t*, const uint8_t*, int, unsigned long long*);
template <int PD> KF pick(int mode) {
  switch (mode) { case 0: return k<PD, 0>; case 1: return k<PD, 1>; case 2: return k<PD, 2>; case 3: return k<PD, 3>; default: return k<PD, 4>; }
}
int main(int argc, char** argv) {
  const size_t rows = 2600000;   // 333 MB of K + V rows (cold after the flush)
  uint8_t *K, *V; cudaMalloc(&K, rows * 128); cudaMalloc(&V, rows * 128);
  cudaMemset(K, 1, rows * 128); cudaMemset(V, 2, rows * 128);
  float* flush; cudaMalloc(&flush, 256 << 20);
  unsigned long long* out; cudaMalloc(&out, 4096 * 24);
  int* idx; cudaMalloc(&idx, rows * 4);
  struct Cfg { int ncta, NT; } cfgs[] = {{192, 3}, {264, 4}, {264, 16}};
  for (size_t pool : {(size_t)2600000, (size_t)1300000, (size_t)260000, (size_t)65536}) {
    std::vector<int> perm(pool); for (size_t i = 0; i < pool; i++) perm[i] = (int)i;
    std::mt19937 rng(7); std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int> big(rows); for (size_t i = 0; i < rows; i++) big[i] = perm[i % pool];
    cudaMemcpy(idx, big.data(), rows * 4, cudaMemcpyHostToDevice);
    for (auto c : cfgs) {
      if ((size_t)c.ncta * c.NT * 64 > pool) continue;
      for (int mode : {0, 1}) {
        const int pd = 2;
        KF fn = pick<2>(mode);
        const int SL = pd + 1;
        const int smem = SL * 16384 + c.NT * 64 * 4;
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        std::vector<double> ev, span;
        for (int rep = 0; rep < 12; rep++) {
          rdflush<<<528, 512>>>(reinterpret_cast<const float4*>(flush), (256u << 20) / 16, reinterpret_cast<float*>(out) + 20000);
          cudaEventRecord(a);
          fn<<<c.ncta, 128, smem>>>(idx + (size_t)(rep % 4) * 300000, K, V, c.NT, out);
          cudaEventRecord(b); cudaEventSynchronize(b);
          float ms; cudaEventElapsedTime(&ms, a, b);
          std::vector<unsigned long long> h(c.ncta * 3);
          cudaMemcpy(h.data(), out, c.ncta * 24, cudaMemcpyDeviceToHost);
          unsigned long long t0m = ~0ull, t1m = 0;
          for (int i = 0; i < c.ncta; i++) { t0m = std::min(t0m, h[3 * i]); t1m = std::max(t1m, h[3 * i + 1]); }
          if (rep < 2) continue;
          ev.push_back(ms * 1000); span.push_back((t1m - t0m) / 1000.0);
        }
        std::sort(ev.begin(), ev.end()); std::sort(span.begin(), span.end());
        const double bytes = (double)c.ncta * c.NT * 64 * 256;
        printf("pool %7zu (%4zu MB) ctas %3d NT %2d mode %d: event %.2f us, gather span %.2f us (%.2f TB/s)\n", pool, pool * 128 >> 20, c.ncta, c.NT, mode,
               ev[ev.size() / 2], span[span.size() / 2], bytes / span[span.size() / 2] / 1e6);
      }
    }
  }
  cudaError_t e = cudaGetLastError();
  printf("err %s\n", cudaGetErrorString(e));
  return 0;
}
