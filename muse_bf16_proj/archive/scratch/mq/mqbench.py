# mqbench: compute-only consumer ceiling for skinny GEMMs on 12-bit (d9) weights, mma.sync m16n8k16.
# Each warp owns RT 16-row tiles x MT 8-token tiles and walks NB k-blocks (64 k) of smem-resident data:
# LDS W units (RT x 1536 B), d9 decode into A fragments, ldmatrix x fragments from a 128B-swizzled tile, RT*MT*4 mma.
# Reports weights / clk / SM (the H200 stream needs ~14 at 12 bits; wq's consumer measured ~10.8).
import sys, torch
from torch.utils.cpp_extension import load_inline

SRC = r'''
#include <torch/extension.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
template <int RT, int MT, int NS, int MODE>
__global__ void __launch_bounds__(512, 1) kern(float* out, long long* cyc, int NB, uint32_t base4) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nw = blockDim.x >> 5;
  // layout: x tiles [4][32 tok][128 B] (swizzled), then W rings [warp][NS][RT][1536]
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t xb = sbase, wb = sbase + 4 * 4096 + warp * NS * RT * 1536;
  // fill smem with pseudo-random bytes (each warp its own ring, warp 0 the x tiles)
  for (int i = threadIdx.x; i < (4 * 4096 + nw * NS * RT * 1536) / 4; i += blockDim.x) {
    uint32_t v = (uint32_t)i * 2654435761u ^ 0x5bd1e995u; v ^= v >> 13; v *= 0x85ebca6bu;
    // keep exponents sane-ish: low bytes random, code words random
    ((uint32_t*)sm)[i] = v & 0x7f7f7f7fu;
  }
  __syncthreads();
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
  const int mi = lane >> 3;
  long long t0 = clock64();
  for (int kb = 0; kb < NB; kb++) {
    const uint32_t ws = wb + (kb % NS) * RT * 1536;
    const uint32_t xs = xb + ((kb + warp) & 3) * 4096;
    uint4 u[RT][3];
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int q = 0; q < 3; q++)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u[r][q].x), "=r"(u[r][q].y), "=r"(u[r][q].z), "=r"(u[r][q].w) : "r"(ws + r * 1536 + q * 512 + lane * 16));
#pragma unroll
    for (int st = 0; st < 4; st++) {
      uint32_t b[MT][2];
#pragma unroll
      for (int p = 0; p < MT / 2; p++) {
        const int tk = 16 * p + 8 * (mi >> 1) + (lane & 7), kc = 2 * st + (mi & 1);
        ldsm4(b[2 * p][0], b[2 * p][1], b[2 * p + 1][0], b[2 * p + 1][1], xs + tk * 128 + ((kc ^ (tk & 7)) << 4));
      }
      if (MT == 1) { b[0][0] = b[0][1] = 0; }
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint32_t lg = (&u[r][0].x)[st], lg8 = (&u[r][1].x)[st], cw = (&u[r][2].x)[st];
        const uint32_t hg = (cw & 0x87878787u) + base4;
        const uint32_t hg8 = (__funnelshift_r(cw, cw, 4) & 0x87878787u) + base4;
        uint32_t a[4];
        a[0] = prmt(lg, hg, 0x5140); a[1] = prmt(lg8, hg8, 0x5140);
        a[2] = prmt(lg, hg, 0x7362); a[3] = prmt(lg8, hg8, 0x7362);
#pragma unroll
        for (int i = 0; i < MT; i++) {
          if (MODE == 1) {   // no mma: fold into acc with ALU
            acc[r][i][0] += __int_as_float((a[0] ^ a[1] ^ b[i][0]) & 0x3f00ffffu);
          } else {
            mma16816(acc[r][i], a, b[i][0], b[i][1]);
          }
        }
      }
    }
  }
  long long t1 = clock64();
  float s = 0.f;
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) s += acc[r][i][0] + acc[r][i][1] + acc[r][i][2] + acc[r][i][3];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
  if (lane == 0) cyc[blockIdx.x * 16 + warp] = t1 - t0;
}
template <int RT, int MT, int NS, int MODE>
void run_t(torch::Tensor out, torch::Tensor cyc, int nw, int NB, int grid) {
  const int smem = 4 * 4096 + nw * NS * RT * 1536;
  auto k = kern<RT, MT, NS, MODE>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k<<<grid, nw * 32, smem>>>(out.data_ptr<float>(), (long long*)cyc.data_ptr<int64_t>(), NB, 0x38383838u);
}
void run(torch::Tensor out, torch::Tensor cyc, int RT, int MT, int nw, int NB, int grid, int mode) {
#define C(R, M, MO) if (RT == R && MT == M && mode == MO) { run_t<R, M, 4, MO>(out, cyc, nw, NB, grid); return; }
  C(1, 4, 0) C(2, 4, 0) C(4, 4, 0) C(2, 2, 0) C(4, 2, 0) C(1, 2, 0) C(4, 4, 1) C(2, 4, 1) C(8, 2, 0) C(8, 4, 0)
  TORCH_CHECK(false, "no instantiation");
}
'''
CPP = "void run(torch::Tensor out, torch::Tensor cyc, int RT, int MT, int nw, int NB, int grid, int mode);"
mod = load_inline("mqbench", CPP, cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a", "-lineinfo"], verbose=False)

grid = 132
out = torch.zeros(grid * 512, device="cuda")
cyc = torch.zeros(grid * 16, dtype=torch.int64, device="cuda")
NB = 512
print(f"{'RT':>3} {'MT':>3} {'warps':>5} {'mode':>4} {'cyc/warp':>9} {'w/clk/SM':>9}")
for (RT, MT, mode) in [(1, 4, 0), (2, 4, 0), (4, 4, 0), (8, 4, 0), (2, 2, 0), (4, 2, 0), (8, 2, 0), (1, 2, 0), (4, 4, 1), (2, 4, 1)]:
    for nw in [4, 8, 12, 16]:
        smem = 4 * 4096 + nw * 4 * RT * 1536
        if smem > 227 * 1024: continue
        try:
            for _ in range(2):
                mod.run(out, cyc, RT, MT, nw, NB, grid, mode)
            torch.cuda.synchronize()
        except Exception as e:
            print(RT, MT, nw, "fail", str(e)[:80]); continue
        c = cyc.view(grid, 16)[:, :nw].float()
        cmax = c.max(dim=1).values.median().item()
        w = nw * NB * RT * 1024 / cmax
        print(f"{RT:>3} {MT:>3} {nw:>5} {mode:>4} {cmax:>9.0f} {w:>9.2f}")
