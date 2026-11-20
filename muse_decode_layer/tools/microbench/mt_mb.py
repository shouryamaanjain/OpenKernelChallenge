"""Multi-tile MMA microbenchmark for a large-batch MoE design: per k16 step each warp decodes one E2M1 word per m16 row
tile (moe8's decode), loads the token tile's B fragments with ldmatrix from shared memory (K n8 tiles, shared by the
warp's M row tiles) and issues M x K mma.sync m16n8k16. Prints cycles per warp-word per SMSP (H200 memory budget:
~31 cycles per warp-word = 144 B at 32.6 GB/s per SM). python mt_mb.py  (inside the okc container; takes the GPU lock)"""
import fcntl, torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}
constexpr int KS = 16;   // k16 steps per buffered chunk
// per warp: M row tiles x KS steps x 32 lanes words; B: KS steps x 2 k-halves x (K * 8) tokens x 16 B
template <int M, int K, int NW>
__global__ void __launch_bounds__(NW * 32, 1) mt_kernel(const uint32_t* wsrc, int iters, float* out, long long* cyc) {
  extern __shared__ __align__(128) unsigned char sm[];
  uint32_t* wsm = reinterpret_cast<uint32_t*>(sm);                              // [NW][M][KS][32]
  unsigned char* bsm = sm + NW * M * KS * 32 * 4;                               // [KS][2][K*8][16 B]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < NW * M * KS * 32; i += NW * 32) wsm[i] = wsrc[i & 4095];
  for (int i = tid; i < KS * 2 * K * 8 * 4; i += NW * 32) reinterpret_cast<uint32_t*>(bsm)[i] = 0x3f803f80u ^ (i & 7);
  __syncthreads();
  float acc[M][K][4];
#pragma unroll
  for (int m = 0; m < M; m++)
#pragma unroll
    for (int j = 0; j < K; j++) acc[m][j][0] = acc[m][j][1] = acc[m][j][2] = acc[m][j][3] = 0.f;
  const uint32_t Sg = 0x3f803f80u, Sh = 0x3f803f80u;
  const uint32_t bbase = (uint32_t)__cvta_generic_to_shared(bsm);
  // ldmatrix x4 lane address: matrix mi = lane >> 3 (0: tile 2p half 0, 1: tile 2p half 1, 2: tile 2p+1 half 0, 3: tile 2p+1 half 1)
  const int mi = lane >> 3, rr = lane & 7;
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
#pragma unroll 4
    for (int ks = 0; ks < KS; ks++) {
      uint32_t b[K][2];
#pragma unroll
      for (int p = 0; p < K / 2; p++) {
        const int tile = 2 * p + (mi >> 1), half = mi & 1;
        const uint32_t addr = bbase + (uint32_t)(((ks * 2 + half) * (K * 8) + tile * 8 + rr) * 16);
        ldsm_x4(addr, b[2 * p][0], b[2 * p][1], b[2 * p + 1][0], b[2 * p + 1][1]);
      }
      if (K & 1) {
        const int half = (lane >> 3) & 1;
        const uint32_t addr = bbase + (uint32_t)(((ks * 2 + half) * (K * 8) + (K - 1) * 8 + rr) * 16);
        ldsm_x2(addr, b[K - 1][0], b[K - 1][1]);
      }
#pragma unroll
      for (int m = 0; m < M; m++) {
        const uint32_t q = wsm[((warp * M + m) * KS + ks) * 32 + lane];
        uint32_t a0, a1, a2, a3;
        dequant(q, Sg, Sh, a0, a1, a2, a3);
#pragma unroll
        for (int j = 0; j < K; j++) mma16816(acc[m][j], a0, a1, a2, a3, b[j][0], b[j][1]);
      }
    }
  }
  long long t1 = clock64();
  if (tid == 0) cyc[blockIdx.x] = t1 - t0;
  float s = 0.f;
#pragma unroll
  for (int m = 0; m < M; m++)
#pragma unroll
    for (int j = 0; j < K; j++) s += acc[m][j][0] + acc[m][j][1] + acc[m][j][2] + acc[m][j][3];
  out[blockIdx.x * blockDim.x + tid] = s;
}
torch::Tensor run(int64_t m, int64_t k, int64_t nw, int64_t iters) {
  auto src = torch::randint(0, 1 << 30, {4096}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  const int G = 132;
  auto out = torch::empty({G * (int)nw * 32}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  auto cyc = torch::zeros({G}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  const uint32_t* s = (const uint32_t*)src.data_ptr<int>();
#define L(MM, KK, WW) if (m == MM && k == KK && nw == WW) { \
    const int smem = WW * MM * KS * 32 * 4 + KS * 2 * KK * 8 * 16; \
    cudaFuncSetAttribute(mt_kernel<MM, KK, WW>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
    mt_kernel<MM, KK, WW><<<G, WW * 32, smem>>>(s, (int)iters, out.data_ptr<float>(), (long long*)cyc.data_ptr<int64_t>()); }
  L(1, 1, 8) L(1, 2, 8) L(1, 3, 8) L(1, 4, 8) L(2, 1, 8) L(2, 2, 8) L(2, 3, 8) L(2, 4, 8)
  L(1, 1, 16) L(1, 2, 16) L(1, 3, 16) L(1, 4, 16) L(2, 1, 16) L(2, 2, 16) L(2, 3, 16) L(2, 4, 16)
  return cyc;
}
"""
m = load_inline("mt_mb", cpp_sources="torch::Tensor run(int64_t m, int64_t k, int64_t nw, int64_t iters);", cuda_sources=SRC,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
iters = 512
for nw in (8, 16):
    for mm in (1, 2):
        for kk in (1, 2, 3, 4):
            m.run(mm, kk, nw, 16); torch.cuda.synchronize()
            cyc = m.run(mm, kk, nw, iters).float()
            torch.cuda.synchronize()
            per = cyc.median().item() / (iters * 16 * mm * nw / 4)   # per warp-word (one m16 x k16 A tile) per SMSP
            print(f"warps {nw:2d} M {mm} K {kk}: {per:6.2f} cycles per warp-word per SMSP ({per / kk:5.2f} per n8 tile)", flush=True)
