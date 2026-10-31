// L2 partition probe v2: first-touch latency (after a fresh write, so lines live only in their home slice) from one SM
// to every chunk -> home partition relative to that SM; then distinct-data read bandwidth (each chunk read once, after a
// fresh write) with chunks near to / far from the reading SM.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <stdint.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
__device__ __forceinline__ uint32_t smid() { uint32_t r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }

__global__ void fill(uint4* b, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    b[i] = make_uint4((uint32_t)i ^ seed, seed, 0, 0);
}
// the CTA on SM `target` (1 thread) times a first-touch load to every chunk
__global__ void lat1(const uint32_t* __restrict__ buf, int nchunk, int chunk_words, uint16_t* lat, int target, int* hit) {
  if (threadIdx.x != 0 || smid() != (uint32_t)target) return;
  atomicAdd(hit, 1);
  uint32_t dep = 0;
  for (int c = 0; c < nchunk; c++) {
    const uint32_t* p = buf + (size_t)c * chunk_words + (dep & 1);
    long long t0, t1; uint32_t v;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");
    asm volatile("{ .reg .u32 t; ld.global.cg.u32 t, [%2]; add.u32 %0, t, 1; mov.u64 %1, %%clock64; }" : "=r"(v), "=l"(t1) : "l"(p) : "memory");
    dep = v & 0x10000000;
    lat[c] = (uint16_t)min((long long)65535, t1 - t0 + dep);
  }
}
// distinct-data read: SM s reads chunks list[s][0..per), each once; 8 independent 16 B loads per thread in flight
__global__ void __launch_bounds__(1024) bw1(const uint4* __restrict__ buf, const int* __restrict__ list, int per, int cvec,
                                           unsigned long long* sink, unsigned long long* t_sm) {
  const int s = smid();
  const int* L = list + (size_t)s * per;
  const int total = per * cvec;   // uint4 count
  uint4 acc = make_uint4(0, 0, 0, 0);
  long long t0 = clock64();
  for (int base = threadIdx.x; base < total; base += 1024 * 8) {
    uint4 v[8];
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const int i = base + u * 1024;
      if (i < total) {
        const uint4* p = buf + (size_t)L[i / cvec] * cvec + (i % cvec);
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p));
      } else v[u] = make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < 8; u++) { acc.x ^= v[u].x; acc.y ^= v[u].y; acc.z ^= v[u].z; acc.w ^= v[u].w; }
  }
  __syncthreads();
  if (threadIdx.x == 0) t_sm[s] = clock64() - t0;
  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) atomicAdd(sink, 1ull);
}

__global__ void __launch_bounds__(1024) bwr(const uint4* __restrict__ buf, const int* __restrict__ list, int per, int cvec, int rep,
                                            unsigned long long* sink) {
  const int s = smid();
  const int* L = list + (size_t)s * per;
  const int total = per * cvec;
  uint4 acc = make_uint4(0, 0, 0, 0);
  for (int r = 0; r < rep; r++)
    for (int base = threadIdx.x; base < total; base += 1024 * 8) {
      uint4 v[8];
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const int i = base + u * 1024;
        if (i < total) {
          const uint4* p = buf + (size_t)L[i / cvec] * cvec + (i % cvec);
          asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p));
        } else v[u] = make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int u = 0; u < 8; u++) { acc.x ^= v[u].x; acc.y ^= v[u].y; acc.z ^= v[u].z; acc.w ^= v[u].w; }
    }
  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) atomicAdd(sink, 1ull);
}

int main(int argc, char** argv) {
  setvbuf(stdout, NULL, _IONBF, 0);
  const int CHUNK = argc > 1 ? atoi(argv[1]) : 1024;
  const size_t BYTES = (size_t)(argc > 2 ? atoi(argv[2]) : 24) << 20;
  const int nchunk = (int)(BYTES / CHUNK);
  int nsm; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
  uint4* buf; CK(cudaMalloc(&buf, BYTES));
  unsigned long long *sink, *tsm; CK(cudaMalloc(&sink, 8)); CK(cudaMalloc(&tsm, nsm * 8));
  uint16_t* lat; CK(cudaMalloc(&lat, nchunk * 2)); int* hit; CK(cudaMalloc(&hit, 4));
  std::vector<std::vector<uint16_t>> L(nsm, std::vector<uint16_t>(nchunk));
  std::vector<int> probe_sms;
  for (int s = 0; s < nsm; s++) probe_sms.push_back(s);
  for (int s : probe_sms) {
    fill<<<264, 512>>>(buf, BYTES / 16, 1234 + s); CK(cudaDeviceSynchronize());
    CK(cudaMemset(hit, 0, 4));
    lat1<<<nsm * 2, 32>>>((const uint32_t*)buf, nchunk, CHUNK / 4, lat, s, hit); CK(cudaDeviceSynchronize());
    int h; CK(cudaMemcpy(&h, hit, 4, cudaMemcpyDeviceToHost));
    if (h < 1) { printf("SM %d not hit\n", s); continue; }
    CK(cudaMemcpy(L[s].data(), lat, nchunk * 2, cudaMemcpyDeviceToHost));
  }
  for (int s : {0, 1, 66, 131}) {
    std::vector<int> hh(64, 0);
    for (int c = 0; c < nchunk; c++) hh[std::min(63, L[s][c] / 50)]++;
    printf("SM %3d first-touch latency (50-clk bins):", s);
    for (int i = 0; i < 64; i++) if (hh[i]) printf(" %d:%d", i * 50, hh[i]);
    printf("\n");
  }
  // threshold per SM = valley between the two modes: use the median split of the sorted latencies, check bimodality
  std::vector<std::vector<uint8_t>> nearv(nsm, std::vector<uint8_t>(nchunk));
  for (int s = 0; s < nsm; s++) {
    std::vector<uint16_t> v = L[s]; std::sort(v.begin(), v.end());
    const int lo = v[nchunk / 5], hi = v[nchunk * 4 / 5];
    const int thr = (lo + hi) / 2;
    for (int c = 0; c < nchunk; c++) nearv[s][c] = L[s][c] < thr;
    if (s < 3) printf("SM %d: p20 %d p80 %d thr %d\n", s, lo, hi, thr);
  }
  std::vector<int> grp(nsm, -1);
  int g0 = 0, g1 = 0, gu = 0;
  for (int s = 0; s < nsm; s++) {
    int agree = 0; for (int c = 0; c < nchunk; c++) agree += nearv[s][c] == nearv[0][c];
    const double f = agree / (double)nchunk;
    if (f > 0.85) { grp[s] = 0; g0++; } else if (f < 0.15) { grp[s] = 1; g1++; } else { gu++; printf("SM %d agreement with SM 0: %.2f\n", s, f); }
  }
  int n0 = 0; for (int c = 0; c < nchunk; c++) n0 += nearv[0][c];
  printf("near fraction (SM 0) %.3f; group of SM 0: %d SMs, opposite group: %d, unclear %d\n", n0 / (double)nchunk, g0, g1, gu);
  printf("SM -> group: "); for (int s = 0; s < nsm; s++) printf("%d", grp[s] < 0 ? 9 : grp[s]); printf("\n");
  printf("SM 0 near pattern, first 256 chunks: "); for (int c = 0; c < 256; c++) printf("%d", nearv[0][c]); printf("\n");
  // hot repeated reads: SM s reads its own list of PER chunks (near / far / random for s) REP times; chunk lists are
  // disjoint across SMs; steady-state rate from REP 22 - REP 2
  const int PER = argc > 3 ? atoi(argv[3]) : 128;
  int* dl; CK(cudaMalloc(&dl, (size_t)nsm * PER * 4));
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  const char* names[3] = {"near", "far", "random"};
  for (int mode = 0; mode < 3; mode++) {
    std::vector<uint8_t> used(nchunk, 0);
    std::vector<std::vector<int>> per_sm(nsm);
    std::vector<size_t> cur(nsm, 0);
    bool ok = true;
    for (int k = 0; k < PER && ok; k++)
      for (int s2 = 0; s2 < nsm && ok; s2++) {
        const int s = (s2 * 37 + k) % nsm;
        size_t& c = cur[s];
        while (c < (size_t)nchunk) {
          const int cc = (int)((c * 7919 + s * 131) % nchunk);
          c++;
          if (used[cc]) continue;
          const bool nr = nearv[s][cc];
          if (mode == 0 && !nr) continue;
          if (mode == 1 && nr) continue;
          used[cc] = 1; per_sm[s].push_back(cc); break;
        }
        if ((int)per_sm[s].size() < k + 1) ok = false;
      }
    if (!ok) { printf("mode %s: pool exhausted\n", names[mode]); continue; }
    std::vector<int> lst((size_t)nsm * PER);
    for (int s = 0; s < nsm; s++) for (int k = 0; k < PER; k++) lst[(size_t)s * PER + k] = per_sm[s][k];
    CK(cudaMemcpy(dl, lst.data(), lst.size() * 4, cudaMemcpyHostToDevice));
    for (int it = 0; it < 3; it++) {
      float t[2]; const int reps[2] = {2, 22};
      for (int k = 0; k < 2; k++) {
        fill<<<264, 512>>>(buf, BYTES / 16, 7 + it); CK(cudaDeviceSynchronize());
        cudaEventRecord(a); bwr<<<nsm, 1024>>>(buf, dl, PER, CHUNK / 16, reps[k], sink); cudaEventRecord(b);
        CK(cudaEventSynchronize(b)); cudaEventElapsedTime(&t[k], a, b);
      }
      const double per = (t[1] - t[0]) * 1e-3 / 20;
      printf("hot %-6s: %d KB/SM, %.2f us per rep -> %.2f TB/s, %.1f GB/s per SM (REP2 %.2f us)\n", names[mode], PER * CHUNK / 1024,
             per * 1e6, (double)nsm * PER * CHUNK / per / 1e12, (double)PER * CHUNK / per / 1e9, t[0] * 1e3);
    }
  }
  return 0;
}
