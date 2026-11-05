// Consumer-throughput microbenchmark for the small-m RS wgmma loops (m = 16 / 32 tokens as wgmma N): does the d9
// decode slow down while the tensor pipe runs, and does separating decode and MMA phases pay?
// Every consumer warpgroup runs `iters` k-blocks (64 k x 64 W rows): 3 LDS.128 of 12-bit words + 4 x dec8 -> 16 A regs,
// then 4 x wgmma m64nNk16 RS (B = an N x 64 x-tile resident in shared memory).
//   MODE 0 interleaved: double-buffered A, decode of k-block j+1 runs while the wgmma group of j is in flight
//   MODE 1 decode only (no wgmma; the decoded A is folded into a sink)
//   MODE 2 wgmma only (static A registers)
//   MODE 3 phased: decode P k-blocks into P A buffers (no wgmma in flight on this warpgroup), then 4P wgmma, wait 0
//   MODE 4 phased + CTA-wide alignment: named barrier over all consumer warpgroups before each decode phase and each
//          MMA phase, so no warpgroup decodes while another one's wgmma group runs
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
template <int N> DEV void wg_rs(float* d, const uint32_t* a, uint64_t db);
template <> DEV void wg_rs<16>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
template <> DEV void wg_rs<32>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
template <> DEV void wg_rs<64>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
DEV uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO = 1024 B
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void dec8(uint32_t lo0, uint32_t lo1, uint32_t cw, uint32_t base4, uint32_t* a) {
  uint32_t hg = (cw & 0x87878787u) + base4;
  uint32_t r = __funnelshift_r(cw, cw, 4);
  uint32_t hg8 = (r & 0x87878787u) + base4;
  a[0] = prmt(lo0, hg, 0x5140); a[1] = prmt(lo0, hg, 0x7362);
  a[2] = prmt(lo1, hg8, 0x5140); a[3] = prmt(lo1, hg8, 0x7362);
}
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <int N, int MODE, int NWG, int P>
__global__ void __launch_bounds__(NWG * 128, 1) bench3(long long* out, int iters) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t sb = smem_u32(sm);
  const uint32_t sa = (sb + 1023) & ~1023u;
  unsigned char* gsa = sm + (sa - sb);
  const int wg = threadIdx.x >> 7, t = threadIdx.x & 127;
  // [A words: NWG x 8 k-blocks x 6 KB][B: N x 128 B]
  constexpr int AW = 8 * 6144;
  const uint32_t a_t = sa + wg * AW, b_t = sa + NWG * AW;
  for (int i = threadIdx.x; i < (NWG * AW + N * 128) / 4; i += blockDim.x) ((uint32_t*)gsa)[i] = (i * 2654435761u) & 0x3f3f3f3f;
  __syncthreads();
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; i++) acc[i] = 0.f;
  uint32_t sink = 0;
  const uint32_t base4 = 0x38383838u;
  auto load_dec = [&](int j, uint32_t (&af)[4][4]) {
    uint32_t w[3][4];
#pragma unroll
    for (int q = 0; q < 3; q++) {
      uint32_t ad = a_t + (j & 7) * 6144 + (q * 128 + t) * 16;
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(w[q][0]), "=r"(w[q][1]), "=r"(w[q][2]), "=r"(w[q][3]) : "r"(ad));
    }
#pragma unroll
    for (int s = 0; s < 4; s++) dec8(w[0][s], w[1][s], w[2][s], base4, af[s]);
  };
  auto issue = [&](uint32_t (&af)[4][4]) {
#pragma unroll
    for (int k = 0; k < 4; k++) wg_rs<N>(acc, af[k], make_desc(b_t + k * 32));
  };
  __syncthreads();
  long long t0 = clock64();
  if (MODE == 0) {
    uint32_t af0[4][4], af1[4][4];
    load_dec(0, af0);
    for (int it = 0; it < iters; it += 2) {
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      issue(af0);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      load_dec(it + 1, af1);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      issue(af1);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      load_dec(it + 2, af0);
    }
  } else if (MODE == 1) {
    uint32_t af[4][4];
    for (int it = 0; it < iters; it++) {
      load_dec(it, af);
#pragma unroll
      for (int k = 0; k < 4; k++)
#pragma unroll
        for (int j = 0; j < 4; j++) sink ^= af[k][j];
    }
  } else if (MODE == 2) {
    uint32_t af[4][4];
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
      for (int j = 0; j < 4; j++) af[k][j] = 0x3f803f80u;
    for (int it = 0; it < iters; it += 2) {
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      issue(af);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      issue(af);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    }
  } else {
    uint32_t af[P][4][4];
    for (int it = 0; it < iters; it += P) {
      if (MODE == 4) named_sync(1, NWG * 128);
#pragma unroll
      for (int p = 0; p < P; p++) load_dec(it + p, af[p]);
      if (MODE == 4) named_sync(2, NWG * 128);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int p = 0; p < P; p++) issue(af[p]);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  long long t1 = clock64();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < N / 2; i++) s += acc[i];
  if (t == 0) out[blockIdx.x * 8 + wg] = t1 - t0;
  if (s == 12345.f || sink == 0x12345678u) out[0] = 0;
}
void run3(torch::Tensor out, int64_t N, int64_t mode, int64_t nwg, int64_t p, int64_t iters, int64_t blocks) {
  auto st = at::cuda::getCurrentCUDAStream();
#define B3(n, md, w, pp) if (N == n && mode == md && nwg == w && p == pp) { auto kf = bench3<n, md, w, pp>; int sm_ = w * 8 * 6144 + n * 128 + 1024; \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_); \
    kf<<<blocks, w * 128, sm_, st>>>((long long*)out.data_ptr(), (int)iters); return; }
#define B3N(n, w) B3(n, 0, w, 1) B3(n, 1, w, 1) B3(n, 2, w, 1) B3(n, 3, w, 2) B3(n, 3, w, 4) B3(n, 4, w, 2) B3(n, 4, w, 4)
  B3N(16, 1) B3N(16, 2) B3N(16, 3) B3N(16, 4) B3N(32, 1) B3N(32, 2) B3N(32, 3) B3N(32, 4) B3N(64, 2) B3N(64, 3)
  TORCH_CHECK(false, "no config");
}
