"""Decode + WGMMA RS-mode microbenchmark: per k16 step each warp decodes one E2M1 word (moe8's decode) straight into
the m64nNk16 A registers (its 16 rows of the warpgroup's 64), B = N tokens x 16 K bf16 from shared memory (K-major,
128B swizzle descriptors), async wgmma with double-buffered A batches (G k16 steps per fence / commit / wait<1>).
Compare with dev/dq_mb.py (decode + mma.sync m16n8k16: ~20.6 cycles per warp-word per SMSP, the HMMA does not
overlap the ALU work). Prints cycles per warp-word per SMSP.  python wg_mb.py  (inside the okc container; GPU lock)"""
import fcntl, torch
from torch.utils.cpp_extension import load_inline


def wgmma_asm(n):
    nreg = n // 2
    outs = ", ".join(f"%{i}" for i in range(nreg))
    a0 = nreg
    s = f'''__device__ __forceinline__ void wgmma_n{n}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{
    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{%{a0},%{a0+1},%{a0+2},%{a0+3}}}, %{a0+4}, p, 1, 1, 0;\\n}}\\n"
        : '''
    s += ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    s += ''' : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
'''
    return s


NS = (8, 16, 32, 64, 96)
SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
template <int MUL>
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = q & 0x81C081C0u;
  a1 = __funnelshift_l(q, q, 10) & 0x81C081C0u;
  a2 = __funnelshift_l(q, q, 13) & 0x81C081C0u;
  a3 = ((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
  if (MUL) { a0 = hmul2(a0, Sg); a1 = hmul2(a1, Sh); a2 = hmul2(a2, Sg); a3 = hmul2(a3, Sh); }
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO 1024 B
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
@@WGMMA@@
template <int N> __device__ __forceinline__ void wgmma_n(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);
@@DISPATCH@@
constexpr int KS = 16;   // k16 steps per word buffer (a warp cycles through KS words)
// per warp: KS x 32 lanes words; B: N tokens x 64 K bf16 (one 128B-swizzled quad, k16 step j at desc + 2 j)
template <int N, int G, int MUL>
__global__ void __launch_bounds__(512, 1) wg_kernel(const uint32_t* wsrc, int iters, float* out, long long* cyc) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int nw = blockDim.x >> 5;
  uint32_t* bsm = reinterpret_cast<uint32_t*>(sm);                          // N x 128 B
  uint32_t* wsm = reinterpret_cast<uint32_t*>(sm + ((N * 128 + 1023) & ~1023));   // [nw][KS][32]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < nw * KS * 32; i += blockDim.x) wsm[i] = wsrc[i & 4095];
  for (int i = tid; i < N * 32; i += blockDim.x) bsm[i] = 0x3f803f80u ^ (i & 7);
  __syncthreads();
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; i++) acc[i] = 0.f;
  const uint32_t Sg = 0x3f803f80u ^ (tid & 1), Sh = 0x3f803f80u;
  const uint64_t d0 = make_desc((uint32_t)__cvta_generic_to_shared(bsm));
  uint32_t A[2][G][4];
  long long t0 = clock64();
  int b = 0;
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int ks = 0; ks < KS; ks += G) {
#pragma unroll
      for (int g = 0; g < G; g++) {
        if (MUL == 2) {   // no decode: the A registers straight from one LDS.128
          const uint4 v = reinterpret_cast<const uint4*>(wsm)[((warp * KS + ks + g) * 32 + lane) & (nw * KS * 8 - 1)];
          A[b][g][0] = v.x; A[b][g][1] = v.y; A[b][g][2] = v.z; A[b][g][3] = v.w;
        } else {
          const uint32_t q = wsm[(warp * KS + ks + g) * 32 + lane];
          dequant<MUL>(q, Sg, Sh, A[b][g][0], A[b][g][1], A[b][g][2], A[b][g][3]);
        }
      }
      if (MUL == 3) {
#pragma unroll
        for (int g = 0; g < G; g++)
          *reinterpret_cast<uint4*>(bsm + 4 * ((tid + 32 * g) & 255)) = make_uint4(A[b][g][0], A[b][g][1], A[b][g][2], A[b][g][3]);
      } else {
        wg_fence();
#pragma unroll
        for (int g = 0; g < G; g++) wgmma_n<N>(acc, A[b][g][0], A[b][g][1], A[b][g][2], A[b][g][3], d0 + 2 * ((ks + g) & 3));
        wg_commit();
        wg_wait<1>();
      }
      b ^= 1;
    }
  }
  wg_wait<0>();
  long long t1 = clock64();
  if (tid == 0) cyc[blockIdx.x] = t1 - t0;
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < N / 2; i++) s += acc[i];
  out[blockIdx.x * blockDim.x + tid] = s;
}
torch::Tensor run(int64_t n, int64_t g, int64_t mul, int64_t nw, int64_t iters) {
  auto src = torch::randint(0, 1 << 30, {4096}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  const int G0 = 132;
  auto out = torch::empty({G0 * (int)nw * 32}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  auto cyc = torch::zeros({G0}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  const uint32_t* s = (const uint32_t*)src.data_ptr<int>();
#define L(NN, GG, MM) if (n == NN && g == GG && mul == MM) { \
    const int smem = ((NN * 128 + 1023) & ~1023) + (int)nw * KS * 32 * 4; \
    cudaFuncSetAttribute(wg_kernel<NN, GG, MM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
    wg_kernel<NN, GG, MM><<<G0, (int)nw * 32, smem>>>(s, (int)iters, out.data_ptr<float>(), (long long*)cyc.data_ptr<int64_t>()); }
  L(8, 4, 1) L(8, 4, 0) L(8, 4, 2) L(8, 4, 3) L(16, 4, 1) L(16, 4, 2) L(32, 4, 1) L(32, 4, 2) L(64, 4, 1) L(64, 4, 2)
  L(96, 4, 1) L(96, 4, 2)
  return cyc;
}
"""
SRC = SRC.replace("@@WGMMA@@", "".join(wgmma_asm(n) for n in NS))
SRC = SRC.replace("@@DISPATCH@@", "".join(
    f"template <> __device__ __forceinline__ void wgmma_n<{n}>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{ wgmma_n{n}(d, a0, a1, a2, a3, desc); }}\n"
    for n in NS))
m = load_inline("wg_mb", cpp_sources="torch::Tensor run(int64_t n, int64_t g, int64_t mul, int64_t nw, int64_t iters);",
                cuda_sources=SRC, functions=["run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
iters = 1024
for nw in (16, 8):
    for n, g, mul in ((8, 4, 1), (8, 4, 0), (8, 4, 2), (8, 4, 3), (16, 4, 1), (16, 4, 2), (32, 4, 1), (32, 4, 2), (64, 4, 1),
                      (64, 4, 2), (96, 4, 1), (96, 4, 2)):
            m.run(n, g, mul, nw, 16); torch.cuda.synchronize()
            cyc = m.run(n, g, mul, nw, iters).float()
            torch.cuda.synchronize()
            per = cyc.median().item() / (iters * 16 * nw / 4)   # per warp-word (one m16 x k16 A tile) per SMSP
            print(f"warps {nw:2d} N {n:2d} G {g} {('nomul', 'mul  ', 'nodec', 'nowg ')[mul]}: {per:6.2f} cycles per warp-word per SMSP"
                  f"  (tensor floor {n / 2:5.1f} at 512 MAC/clk/SMSP)", flush=True)
