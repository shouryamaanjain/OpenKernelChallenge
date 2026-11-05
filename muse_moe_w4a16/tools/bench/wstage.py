"""W-stage microbenchmark + correctness test: wgmma m64nNk16 RS (A = decoded NVFP4 weights from registers,
B = tokens from shared memory, K-major no-swizzle core matrices), 8 consumer warps = 2 warpgroups, each warp
2 m-tiles (rows 16i and 64+16i of its warpgroup's 128 rows), stage = 256 rows x 128 K (16 granules of 1152 B)."""
import os
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch, sys, fcntl
from torch.utils.cpp_extension import load_inline


def wgmma_fn(N):
    nacc = N // 2
    dl = ",".join(f"%{i}" for i in range(nacc))
    a0 = nacc
    s = f'''
__device__ __forceinline__ void wgmma_n{N}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{
  asm volatile("{{\\n"
    "wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16 {{{dl}}}, {{%{a0},%{a0+1},%{a0+2},%{a0+3}}}, %{a0+4}, 1, 1, 1, 0;\\n"
    "}}\\n"
    : {", ".join(f'"+f"(d[{i}])' for i in range(nacc))}
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}}
'''
    return s


CU = r'''
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1,
                                        uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2((q << 3) & 0x81C081C0u, Sh);
  a2 = hmul2((q << 6) & 0x81C081C0u, Sg);
  a3 = hmul2(((q >> 3) & 0x01800180u) | ((q >> 7) & 0x00400040u) | ((q << 1) & 0x80008000u), Sh);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
''' + "".join(wgmma_fn(n) for n in (16, 32, 48, 64)) + r'''
template <int N> __device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
  else wgmma_n64(d, a0, a1, a2, a3, desc);
}
constexpr int GR = 1152, WST = 16 * GR;
// B area: [kstep 8][group N/8][h 2][8 rows][16 B]; LBO (K halves) = 128 B, SBO (8-row groups) = 256 B
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}
template <int N, int WAITN, int GROUP>
__device__ __forceinline__ void w_stage(const unsigned char* st, uint32_t st_s, int wg, int wi, int lane, float* acc0, float* acc1) {
  const unsigned char* ga = st + (8 * wg + wi) * GR;
  const unsigned char* gb = st + (8 * wg + 4 + wi) * GR;
  const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
  const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
  const uint64_t d0 = bdesc(st_s + WST);
  uint4 qa[2], qb[2];
#pragma unroll
  for (int jj = 0; jj < 2; jj++) {
    qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
    qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
  }
#pragma unroll
  for (int k0 = 0; k0 < 8; k0 += GROUP) {
    uint32_t A[GROUP][8];
#pragma unroll
    for (int u = 0; u < GROUP; u++) {
      const int k = k0 + u, jj = k >> 2, s = k & 3;
      const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
      const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
      dequant(sel4(qa[jj], s), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
      dequant(sel4(qb[jj], s), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
    }
    wg_fence();
#pragma unroll
    for (int u = 0; u < GROUP; u++) {
      const uint64_t desc = d0 + (uint64_t)((((k0 + u) * (N / 8) * 256) >> 4));
      wgmma<N>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
      wgmma<N>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
    }
    wg_commit();
    wg_wait<WAITN>();
  }
}
template <int N, int WAITN, int GROUP>
__global__ void bench(const unsigned char* gsrc, int iters, float* out, long long* cyc) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wg = warp >> 2, wi = warp & 3;
  const int bytes = WST + N * 256;
  for (int i = threadIdx.x; i < bytes / 16; i += blockDim.x)
    reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(gsrc)[i];
  volatile int* zero = reinterpret_cast<volatile int*>(sm + bytes);
  if (threadIdx.x == 0) *zero = 0;
  __syncthreads();
  float acc0[N / 2], acc1[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
  const uint32_t st_s = (uint32_t)__cvta_generic_to_shared(sm);
  const long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    const int off = *zero;
    w_stage<N, WAITN, GROUP>(sm + off, st_s + off, wg, wi, lane, acc0, acc1);
  }
  wg_wait<0>();
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 8 + warp] = t1 - t0;
  if (blockIdx.x == 0) {
    // D fragment: acc[4j + 0/1] = (row g, col 8j + 2c + 0/1), acc[4j + 2/3] = (row g + 8, ...)
    const int g = lane >> 2, c = lane & 3;
#pragma unroll
    for (int j = 0; j < N / 8; j++) {
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int r = g + (q >> 1) * 8, col = 8 * j + 2 * c + (q & 1);
        out[(size_t)(128 * wg + 16 * wi + r) * N + col] = acc0[4 * j + q];
        out[(size_t)(128 * wg + 64 + 16 * wi + r) * N + col] = acc1[4 * j + q];
      }
    }
  }
}

template <int N>
__device__ __forceinline__ void w_stage16(const unsigned char* st, uint32_t st_s, int wg, int wi, int lane, float* acc0) {
  const unsigned char* ga = st + (4 * wg + wi) * GR;
  const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
  const uint64_t d0 = bdesc(st_s + WST);
  uint4 qa[2];
#pragma unroll
  for (int jj = 0; jj < 2; jj++) qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
#pragma unroll
  for (int k0 = 0; k0 < 8; k0 += 4) {
    uint32_t A[4][4];
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int k = k0 + u, jj = k >> 2, s = k & 3;
      const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
      dequant(sel4(qa[jj], s), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
    }
    wg_fence();
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const uint64_t desc = d0 + (uint64_t)((((k0 + u) * (N / 8) * 256) >> 4));
      wgmma<N>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
    }
    wg_commit();
    wg_wait<1>();
  }
}
template <int N>
__global__ void bench16(const unsigned char* gsrc, int iters, float* out, long long* cyc) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wg = warp >> 2, wi = warp & 3;
  const int bytes = WST + N * 256;
  for (int i = threadIdx.x; i < bytes / 16; i += blockDim.x)
    reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(gsrc)[i];
  volatile int* zero = reinterpret_cast<volatile int*>(sm + bytes);
  if (threadIdx.x == 0) *zero = 0;
  __syncthreads();
  float acc0[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; i++) acc0[i] = 0.f;
  const uint32_t st_s = (uint32_t)__cvta_generic_to_shared(sm);
  const long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    const int off = *zero;
    w_stage16<N>(sm + off, st_s + off, wg, wi, lane, acc0);
  }
  wg_wait<0>();
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 16 + warp] = t1 - t0;
  if (blockIdx.x == 0) {
    const int g = lane >> 2, c = lane & 3;
#pragma unroll
    for (int j = 0; j < N / 8; j++) {
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int r = g + (q >> 1) * 8, col = 8 * j + 2 * c + (q & 1);
        out[(size_t)(64 * wg + 16 * wi + r) * N + col] = acc0[4 * j + q];
      }
    }
  }
}
template <int N> void launch16(const unsigned char* s, int iters, float* out, long long* cyc, int grid, int nthr = 512) {
  const int smem = WST + N * 256 + 16;
  cudaFuncSetAttribute(bench16<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  bench16<N><<<grid, nthr, smem>>>(s, iters, out, cyc);
}
template <int N, int W, int G> void launch(const unsigned char* s, int iters, float* out, long long* cyc, int grid) {
  const int smem = WST + N * 256 + 16;
  cudaFuncSetAttribute(bench<N, W, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  bench<N, W, G><<<grid, 256, smem>>>(s, iters, out, cyc);
}
template <int N> void launchN(int v, const unsigned char* s, int iters, float* out, long long* cyc, int grid) {
  switch (v) {
    case 0: launch<N, 1, 1>(s, iters, out, cyc, grid); break;
    case 1: launch<N, 2, 1>(s, iters, out, cyc, grid); break;
    case 2: launch<N, 3, 1>(s, iters, out, cyc, grid); break;
    case 3: launch<N, 1, 2>(s, iters, out, cyc, grid); break;
    case 4: launch<N, 0, 2>(s, iters, out, cyc, grid); break;
    case 5: launch<N, 1, 4>(s, iters, out, cyc, grid); break;
    case 6: launch16<N>(s, iters, out, cyc, grid); break;
    case 7: launch16<N>(s, iters, out, cyc, grid, 256); break;
  }
}
void run(torch::Tensor src, int64_t N, int64_t v, int64_t iters, torch::Tensor out, torch::Tensor cyc, int64_t grid) {
  auto s = (const unsigned char*)src.data_ptr();
  float* o = out.data_ptr<float>(); long long* c = (long long*)cyc.data_ptr();
  if (N == 16) launchN<16>(v, s, iters, o, c, grid);
  if (N == 32) launchN<32>(v, s, iters, o, c, grid);
  if (N == 48) launchN<48>(v, s, iters, o, c, grid);
  if (N == 64) launchN<64>(v, s, iters, o, c, grid);
}
'''
m = load_inline('wstage_bench_v4', cpp_sources='void run(torch::Tensor src, int64_t N, int64_t v, int64_t iters, torch::Tensor out, torch::Tensor cyc, int64_t grid);',
                cuda_sources=CU, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math', '-Xptxas', '-v'], verbose=False)

# ---- build test data: 256 rows x 128 K codes/scales, granule layout, and B for N tokens ----
def place(cv, mpos, e0, e1, s):
    return ((cv & 1) << mpos) | (((cv >> 1) & 1) << e0) | (((cv >> 2) & 1) << e1) | (((cv >> 3) & 1) << s)

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
dev = 'cuda'
torch.manual_seed(0)
R, K = 256, 128
codes = torch.randint(0, 16, (R, K), device=dev)
sexp = torch.randint(-3, 3, (R, K // 16), device=dev)   # scale bytes: E5M3 of sf*2^7 -> choose sf = 2^e * (1 + m/8)
smant = torch.randint(0, 8, (R, K // 16), device=dev)
sf = torch.exp2(sexp.float()) * (1 + smant.float() / 8)          # true block scale
v = sf * 128.0
sbyte = (((torch.log2(torch.exp2(sexp.float()) * 128)).round().long() + 15) << 3) | smant
W = E2M1.to(dev)[codes] * sf.repeat_interleave(16, dim=1) / 128.0   # kernel computes value * 2^-7

lane = torch.arange(32, device=dev); g, c = lane // 4, lane % 4
words = torch.zeros(16, 2, 32, 4, dtype=torch.int64, device=dev)
scl = torch.zeros(16, 32, 2, 2, dtype=torch.int64, device=dev)
for mt in range(16):
    rg = 16 * mt + g; rh = rg + 8
    for jj in range(2):
        for s in range(4):
            k0 = 64 * jj + 16 * c + 4 * s
            w = (place(codes[rg, k0], 6, 7, 8, 15) | place(codes[rg, k0 + 1], 22, 23, 24, 31)
                 | place(codes[rh, k0], 3, 4, 5, 12) | place(codes[rh, k0 + 1], 19, 20, 21, 28)
                 | place(codes[rg, k0 + 2], 0, 1, 2, 9) | place(codes[rg, k0 + 3], 16, 17, 18, 25)
                 | place(codes[rh, k0 + 2], 13, 10, 11, 14) | place(codes[rh, k0 + 3], 29, 26, 27, 30))
            words[mt, jj, :, s] = w
        blk = 4 * jj + c
        scl[mt, :, jj, 0] = sbyte[rg, blk]
        scl[mt, :, jj, 1] = sbyte[rh, blk]
words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
code_bytes = words.contiguous().view(torch.uint8).view(16, 1024)
scale_bytes = scl.to(torch.uint8).view(16, 128)
wst = torch.cat([code_bytes, scale_bytes], dim=1).contiguous().view(-1)
assert wst.numel() == 16 * 1152

lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for N in (16, 32, 48, 64):
    X = torch.randn(N, K, device=dev).to(torch.bfloat16)
    # B layout: byte offset for (n, k): ks = 4*(k//64) + (k%16)//4; c = (k%64)//16; i = k%4; h = i//2
    bl = torch.zeros(8 * (N // 8) * 2 * 8 * 8, dtype=torch.bfloat16, device=dev)  # in bf16 units
    n = torch.arange(N, device=dev).view(N, 1); k = torch.arange(K, device=dev).view(1, K)
    ks = 4 * (k // 64) + (k % 16) // 4; cc = (k % 64) // 16; i = k % 4; h = i // 2
    off = ((((ks * (N // 8) + n // 8) * 2 + h) * 128 + (n % 8) * 16 + cc * 4 + (i % 2) * 2) // 2)
    bl[off.reshape(-1)] = X.reshape(-1)
    src = torch.cat([wst, bl.view(torch.uint8)]).contiguous()
    out = torch.zeros(256 * N, device=dev); cyc = torch.zeros(132 * 16, dtype=torch.int64, device=dev)
    for v, name in [(5, '8w x 2mt g4'), (6, '16w x 1mt g4'), (7, '8w x 1mt g4')]:
        out.zero_()
        m.run(src, N, v, 1, out, cyc, 1); torch.cuda.synchronize()
        ref = (W.float() @ X.float().T)
        err = (out.view(256, N) - ref).norm() / ref.norm()
        m.run(src, N, v, 10, out, cyc, 132); torch.cuda.synchronize()
        m.run(src, N, v, 400, out, cyc, 132); torch.cuda.synchronize()
        nw = 16 if v == 6 else 8
        cy = cyc.view(132, 16)[:, :nw].float().mean().item() / 400 if v in (6, 7) else cyc[:132 * 8].view(132, 8).float().mean().item() / 400
        if v == 7: cy = cy * 2  # 8 m-tiles per stage instead of 16
        print(f'N={N:3d} {name}: rel err {err.item():.2e}  cycles per W stage: {cy:7.1f}  -> per 36 KB-equivalent {2 * cy:7.1f}')
