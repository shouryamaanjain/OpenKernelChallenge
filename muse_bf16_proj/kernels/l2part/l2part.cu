// L2 partition probe (H100/H200): per-SM load latency to each 1 KB chunk of an L2-resident buffer (near / far
// partition?), then read bandwidth with near-only, far-only and mixed chunk assignments.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <stdint.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

__device__ __forceinline__ uint32_t smid() { uint32_t r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }

// one thread per CTA; CTA records its smid; then times a dependent L2 load (ld.global.cg) to each chunk
__global__ void lat_probe(const uint32_t* __restrict__ buf, int nchunk, int chunk_words, uint16_t* lat, int* sm_of_cta) {
  if (threadIdx.x != 0) return;
  const int s = smid();
  sm_of_cta[blockIdx.x] = s;
  uint32_t dep = 0;
  for (int c = 0; c < nchunk; c++) {
    const uint32_t* p = buf + (size_t)c * chunk_words + (dep & 1);
    long long t0, t1;
    uint32_t v;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");
    asm volatile("{ .reg .u32 t; ld.global.cg.u32 t, [%2]; add.u32 %0, t, 1; mov.u64 %1, %%clock64; }"
                 : "=r"(v), "=l"(t1) : "l"(p) : "memory");
    dep = v;
    lat[(size_t)blockIdx.x * nchunk + c] = (uint16_t)min((long long)65535, t1 - t0 + (dep & 0x10000000));
  }
}

__global__ void warm(const uint4* __restrict__ b, size_t n, unsigned long long* sink) {
  uint4 acc = make_uint4(0, 0, 0, 0);
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(b + i));
    acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
  }
  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) atomicAdd(sink, 1ull);
}

// bandwidth: CTA b reads the chunks list[b * per .. (b + 1) * per) (chunk ids), REP times, 1 KB chunks, 16 B per thread
// per chunk row; chunk assignment is decided by the host per SM (the CTA looks up its list by its smid)
__global__ void bw_read(const uint4* __restrict__ buf, const int* __restrict__ list, int per, int rep, unsigned long long* sink,
                        int chunk_vec) {
  const int s = smid();
  const int* L = list + (size_t)s * per;
  uint4 acc = make_uint4(0, 0, 0, 0);
  for (int r = 0; r < rep; r++)
    for (int i = threadIdx.x; i < per * chunk_vec; i += blockDim.x) {
      const int c = L[i / chunk_vec], o = i % chunk_vec;
      uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(buf + (size_t)c * chunk_vec + o));
      acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) atomicAdd(sink, 1ull);
}

int main(int argc, char** argv) {
  setvbuf(stdout, NULL, _IONBF, 0);
  const int CHUNK = argc > 1 ? atoi(argv[1]) : 1024;       // bytes per chunk
  const size_t BYTES = (argc > 2 ? atoi(argv[2]) : 24) << 20; // buffer (L2 resident)
  const int nchunk = (int)(BYTES / CHUNK);
  int nsm; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
  uint32_t* buf; CK(cudaMalloc(&buf, BYTES)); CK(cudaMemset(buf, 0, BYTES));
  unsigned long long* sink; CK(cudaMalloc(&sink, 8));
  // latency probe: nsm CTAs, hopefully one per SM (1 thread each, launched together)
  const int NC = nsm * 2;
  uint16_t* lat; CK(cudaMalloc(&lat, (size_t)NC * nchunk * 2));
  int* smo; CK(cudaMalloc(&smo, NC * 4));
  warm<<<264, 512>>>((const uint4*)buf, BYTES / 16, sink); CK(cudaDeviceSynchronize());
  lat_probe<<<NC, 32>>>(buf, nchunk, CHUNK / 4, lat, smo); CK(cudaDeviceSynchronize());
  std::vector<uint16_t> L((size_t)NC * nchunk); std::vector<int> S(NC);
  CK(cudaMemcpy(L.data(), lat, L.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(S.data(), smo, NC * 4, cudaMemcpyDeviceToHost));
  // per SM (first CTA seen on it): latency per chunk
  std::vector<int> cta_of_sm(nsm, -1);
  for (int b = 0; b < NC; b++) if (cta_of_sm[S[b]] < 0) cta_of_sm[S[b]] = b;
  int missing = 0; for (int s = 0; s < nsm; s++) missing += cta_of_sm[s] < 0;
  printf("chunk %d B, buffer %zu MB, %d chunks, SMs without a probe CTA: %d\n", CHUNK, BYTES >> 20, nchunk, missing);
  // histogram of latencies for SM 0
  for (int s : {0, 1, 2, 16, 17, 66, 100, 131}) {
    if (s >= nsm || cta_of_sm[s] < 0) continue;
    const uint16_t* l = &L[(size_t)cta_of_sm[s] * nchunk];
    std::vector<int> h(64, 0);
    for (int c = 0; c < nchunk; c++) h[std::min(63, l[c] / 50)]++;
    printf("SM %3d latency histogram (50-clk bins, count):", s);
    for (int i = 0; i < 64; i++) if (h[i]) printf(" %d:%d", i * 50, h[i]);
    printf("\n");
  }
  // classify chunks near/far for each SM with a per-SM threshold = midpoint of the two modes (median split)
  std::vector<std::vector<uint8_t>> nearv(nsm, std::vector<uint8_t>(nchunk, 0));
  std::vector<int> thr(nsm, 0);
  for (int s = 0; s < nsm; s++) {
    if (cta_of_sm[s] < 0) continue;
    const uint16_t* l = &L[(size_t)cta_of_sm[s] * nchunk];
    std::vector<uint16_t> v(l, l + nchunk); std::sort(v.begin(), v.end());
    const int lo = v[nchunk / 10], hi = v[nchunk * 9 / 10];
    thr[s] = (lo + hi) / 2;
    for (int c = 0; c < nchunk; c++) nearv[s][c] = l[c] < thr[s];
  }
  // SM groups: compare near sets with SM 0
  int same = 0, opp = 0, other = 0;
  std::vector<int> grp(nsm, -1);
  for (int s = 0; s < nsm; s++) {
    if (cta_of_sm[s] < 0) continue;
    int agree = 0; for (int c = 0; c < nchunk; c++) agree += nearv[s][c] == nearv[0][c];
    double f = agree / (double)nchunk;
    if (f > 0.9) { same++; grp[s] = 0; } else if (f < 0.1) { opp++; grp[s] = 1; } else other++;
  }
  int n0 = 0; for (int c = 0; c < nchunk; c++) n0 += nearv[0][c];
  printf("SM 0 thr %d clk, near fraction %.3f; SMs agreeing with SM 0: %d, opposite: %d, unclear: %d\n", thr[0], n0 / (double)nchunk, same, opp, other);
  printf("near pattern of SM 0, first 128 chunks: ");
  for (int c = 0; c < 128 && c < nchunk; c++) printf("%d", nearv[0][c]);
  printf("\n");
  // bandwidth: each SM reads PER chunks: near-only, far-only, mixed (alternate), all distinct across SMs where possible
  const int PER = std::min(nchunk / nsm / 2 * 1, 96);
  std::vector<int> lists[3];
  for (int mode = 0; mode < 3; mode++) {
    lists[mode].assign((size_t)nsm * PER, 0);
    // pools of chunks near to group 0 / group 1
    std::vector<int> p0, p1;
    for (int c = 0; c < nchunk; c++) (nearv[0][c] ? p0 : p1).push_back(c);
    if (p0.empty() || p1.empty()) { printf("one pool empty (p0 %zu p1 %zu): no partition split visible\n", p0.size(), p1.size()); fflush(stdout); return 0; }
    size_t i0 = 0, i1 = 0;
    for (int s = 0; s < nsm; s++) {
      const int gs = grp[s] < 0 ? 0 : grp[s];
      for (int k = 0; k < PER; k++) {
        bool want_g0;   // chunk near to group 0?
        if (mode == 0) want_g0 = gs == 0;            // near
        else if (mode == 1) want_g0 = gs != 0;       // far
        else want_g0 = (k & 1);                       // mixed
        int c = want_g0 ? p0[i0++ % p0.size()] : p1[i1++ % p1.size()];
        lists[mode][(size_t)s * PER + k] = c;
      }
    }
  }
  int* dl; CK(cudaMalloc(&dl, (size_t)nsm * PER * 4));
  const char* names[3] = {"near", "far", "mixed"};
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  const int REP = 20;
  for (int it = 0; it < 2; it++)
    for (int mode = 0; mode < 3; mode++) {
      CK(cudaMemcpy(dl, lists[mode].data(), lists[mode].size() * 4, cudaMemcpyHostToDevice));
      warm<<<264, 512>>>((const uint4*)buf, BYTES / 16, sink);
      bw_read<<<nsm, 1024>>>((const uint4*)buf, dl, PER, 1, sink, CHUNK / 16);
      cudaEventRecord(a);
      bw_read<<<nsm, 1024>>>((const uint4*)buf, dl, PER, REP, sink, CHUNK / 16);
      cudaEventRecord(b); CK(cudaEventSynchronize(b));
      float ms; cudaEventElapsedTime(&ms, a, b);
      const double bytes = (double)nsm * PER * CHUNK * REP;
      printf("bw %-5s: %.2f TB/s (%.1f GB/s per SM), %.1f us\n", names[mode], bytes / (ms * 1e-3) / 1e12, bytes / nsm / (ms * 1e-3) / 1e9, ms * 1e3);
    }
  return 0;
}
