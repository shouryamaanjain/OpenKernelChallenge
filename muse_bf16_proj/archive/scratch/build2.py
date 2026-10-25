"""Incremental build-up from the pure streaming kernel to the full skinny kernel (MT=1, m=1).
usage: python scratch/build.py layer"""
import importlib.util, statistics, sys, fcntl, torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ uint4 ldg_w(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ uint4 ldg_x(const void* p) {
  uint4 r; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); }
template <int STEP>
__global__ void __launch_bounds__(512, 1) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* out,
                                              int S, int KB, int kbs, int K, int N, uint32_t base4) {
  __shared__ float accs[8][8 * 20];
  __shared__ float wsl[16][8][16];   // per-warp per-segment partial (MT=1, m=1: token 0 only, 16 rows)
  const int G = gridDim.x, c = blockIdx.x, NW = (STEP == 5 ? 15 : 16), warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (warp >= NW) { __syncthreads(); return; }
  int beg, cnt;
  if (STEP == 0) { int T = S * KB; int base = T / G, rem = T % G; cnt = base + (c < rem); beg = c * base + min(c, rem); }
  else { int q = S / G, R = S % G; int s0 = c * q + min(c, R), n = q + (c < R); beg = s0 << kbs; cnt = n << kbs; }
  const int g = lane >> 2, cc = lane & 3;
  const __nv_bfloat16* xrow = x + cc * 16;
  if (STEP == 3) { for (int i = threadIdx.x; i < 8 * 8 * 20; i += 512) (&accs[0][0])[i] = 0.f; __syncthreads(); }
  uint32_t xx = 0;
  float acc[4] = {0, 0, 0, 0};
  int cur = -1;
  uint4 wb[2][3], xb[2][2];
#pragma unroll
  for (int u = 0; u < 2; u++) {
    int i = warp + u * NW;
    if (i < cnt) {
      const uint8_t* p = w + (size_t)(beg + i) * 1536 + lane * 16;
      wb[u][0] = ldg_w(p); wb[u][1] = ldg_w(p + 512); wb[u][2] = ldg_w(p + 1024);
      if (STEP >= 1) { int kb = (beg + i) & (KB - 1); xb[u][0] = ldg_x(xrow + kb * 64); xb[u][1] = ldg_x(xrow + kb * 64 + 8); }
    }
  }
  for (int i0 = warp; i0 < cnt; i0 += 2 * NW) {
#pragma unroll
    for (int u = 0; u < 2; u++) {
      int i = i0 + u * NW;
      if (i < cnt) {
        uint4 w0[3] = {wb[u][0], wb[u][1], wb[u][2]};
        uint4 x0 = xb[u][0], x1 = xb[u][1];
        int in = i + 2 * NW;
        if (in < cnt) {
          const uint8_t* p = w + (size_t)(beg + in) * 1536 + lane * 16;
          wb[u][0] = ldg_w(p); wb[u][1] = ldg_w(p + 512); wb[u][2] = ldg_w(p + 1024);
          if (STEP >= 1) { int kb = (beg + in) & (KB - 1); xb[u][0] = ldg_x(xrow + kb * 64); xb[u][1] = ldg_x(xrow + kb * 64 + 8); }
        }
        if (STEP >= 4) {
          int seg = i >> kbs;
          if (seg != cur) {
            if (cur >= 0) {
              // token 0 lives in lanes with cc == 0: acc[0] row g, acc[2] row g+8
              if (cc == 0) { wsl[warp][cur][g] = acc[0]; wsl[warp][cur][g + 8] = acc[2]; }
              acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
            }
            for (int sgz = cur + 1; sgz < seg; sgz++) if (cc == 0) { wsl[warp][sgz][g] = 0.f; wsl[warp][sgz][g + 8] = 0.f; }
            cur = seg;
          }
        }
        if (STEP == 3) {
          int seg = i >> kbs;
          if (seg != cur) {
            if (cur >= 0) { int tk = cc * 2; atomicAdd(&accs[cur][tk * 20 + g], acc[0]); atomicAdd(&accs[cur][(tk + 1) * 20 + g], acc[1]);
                            atomicAdd(&accs[cur][tk * 20 + g + 8], acc[2]); atomicAdd(&accs[cur][(tk + 1) * 20 + g + 8], acc[3]);
                            acc[0] = acc[1] = acc[2] = acc[3] = 0.f; }
            cur = seg;
          }
        }
        if (STEP >= 2) {
          const uint32_t lg[4] = {w0[0].x, w0[0].y, w0[0].z, w0[0].w}, lg8[4] = {w0[1].x, w0[1].y, w0[1].z, w0[1].w}, cw[4] = {w0[2].x, w0[2].y, w0[2].z, w0[2].w};
          const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
          for (int s = 0; s < 4; s++) {
            const uint32_t hg = (cw[s] & 0x07070707u) + base4 + ((cw[s] & 0x08080808u) << 4);
            const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + base4 + (cw[s] & 0x80808080u);
            uint32_t a[4] = {prmt(lg[s], hg, 0x5140), prmt(lg8[s], hg8, 0x5140), prmt(lg[s], hg, 0x7362), prmt(lg8[s], hg8, 0x7362)};
            mma16816(acc, a, xw[2 * s], xw[2 * s + 1]);
          }
        } else {
          for (int j = 0; j < 3; j++) xx ^= w0[j].x ^ w0[j].y ^ w0[j].z ^ w0[j].w;
          if (STEP >= 1) xx ^= x0.x ^ x1.w;
        }
      }
    }
  }
  if (STEP >= 4) {
    int nseg = cnt >> kbs;
    if (cur >= 0 && cc == 0) { wsl[warp][cur][g] = acc[0]; wsl[warp][cur][g + 8] = acc[2]; }
    for (int sgz = cur + 1; sgz < nseg; sgz++) if (cc == 0) { wsl[warp][sgz][g] = 0.f; wsl[warp][sgz][g + 8] = 0.f; }
    __syncthreads();
    // thread t < nseg*16: sum over warps
    if (threadIdx.x < nseg * 16) {
      int sg = threadIdx.x >> 4, r = threadIdx.x & 15;
      float v = 0.f;
      for (int ww = 0; ww < NW; ww++) v += wsl[ww][sg][r];
      out[((beg >> kbs) + sg) * 16 + r] = __float2bfloat16(v);
    }
  } else if (STEP >= 3) {
    if (cur >= 0) { int tk = cc * 2; atomicAdd(&accs[cur][tk * 20 + g], acc[0]); atomicAdd(&accs[cur][(tk + 1) * 20 + g], acc[1]);
                    atomicAdd(&accs[cur][tk * 20 + g + 8], acc[2]); atomicAdd(&accs[cur][(tk + 1) * 20 + g + 8], acc[3]); }
    __syncthreads();
    int nseg = cnt >> kbs;
    for (int sg = warp; sg < nseg; sg += NW) {
      if (lane == 0) {
        int strip = (beg >> kbs) + sg;
        __nv_bfloat16* op = out + strip * 16;
        for (int r = 0; r < 16; r++) op[r] = __float2bfloat16(accs[sg][r]);
      }
    }
  } else {
    if (STEP == 2) xx = __float_as_uint(acc[0] + acc[1] + acc[2] + acc[3]);
    if (xx == 0x12345678u) out[0] = __float2bfloat16(1.f);
  }
}
void run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t S, int64_t KB, int64_t base, int64_t step) {
  auto st = at::cuda::getCurrentCUDAStream();
  int kbs = 31 - __builtin_clz((int)KB);
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
  uint32_t b4 = (uint32_t)base * 0x01010101u;
  int K = KB * 64, N = S * 16;
  switch (step) {
    case 0: kern<0><<<132, 512, 0, st>>>(wp, xp, op, S, KB, kbs, K, N, b4); break;
    case 10: kern<10><<<132, 512, 0, st>>>(wp, xp, op, S, KB, kbs, K, N, b4); break;
    case 1: kern<1><<<132, 512, 0, st>>>(wp, xp, op, S, KB, kbs, K, N, b4); break;
    case 2: kern<2><<<132, 512, 0, st>>>(wp, xp, op, S, KB, kbs, K, N, b4); break;
    case 3: kern<3><<<132, 512, 0, st>>>(wp, xp, op, S, KB, kbs, K, N, b4); break;
    case 4: kern<4><<<132, 512, 0, st>>>(wp, xp, op, S, KB, kbs, K, N, b4); break;
    case 5: kern<5><<<132, 512, 0, st>>>(wp, xp, op, S, KB, kbs, K, N, b4); break;
  }
}
"""
SRC = SRC.replace("if (STEP == 0) {", "if (STEP == 0) {").replace("else { int q = S / G", "else { int q = S / G")
ext = load_inline("build_inc3", cpp_sources="void run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t S, int64_t KB, int64_t base, int64_t step);",
                  cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
spec = importlib.util.spec_from_file_location('v7', '/work/muse_bf16_proj/sub_v7.py'); v7 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v7)
layer = sys.argv[1]
W = ref.generate_weights(ref.WEIGHTS_SEED)
comp = v7.compress_bf16(W[layer])
S, KB = comp["S"], comp["KB"]
x = torch.randn(1, KB * 64, device='cuda').to(torch.bfloat16)
out = torch.zeros(1, S * 16, dtype=torch.bfloat16, device='cuda')
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    fn(); torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
steps = [0, 2, 4]
names = {0: 'A benchmark (balanced units, xor)', 1: 'C strip-aligned + x loads', 2: 'D + decode/mma', 3: 'E + smem atomics flush, syncs, stores', 4: 'F per-warp slots, 1 sync, stores', 5: 'F with 15 compute warps'}
# STEP 10 = step 0 code path but with strip-aligned assignment: emulate by passing step 10 (>=1 branch for assignment, no x)
gs = {s: graph(lambda s=s: ext.run(comp["units"], x, out, S, KB, comp["base"], s)) for s in steps}
x0 = torch.zeros(1, device='cuda'); gs['fixed'] = graph(lambda: x0.add_(1))
import os
for flags in ['', 'NOESC']:
    os.environ['SKFLAGS'] = flags
    os.environ['U6'] = '2'
    spec8 = importlib.util.spec_from_file_location('v8' + flags, '/work/muse_bf16_proj/sub_v8.py'); v8 = importlib.util.module_from_spec(spec8); spec8.loader.exec_module(v8)
    st8 = v8.prepare(W)
    data8 = ref.generate_input(1, layer, seed=5)
    gs['v8' + flags] = graph(lambda v8=v8, st8=st8, data8=data8: v8.kernel_fn(data8, st8))
    names['v8' + flags] = 'v8 ' + flags
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
ev = {k: [] for k in gs}
for r in range(60):
    ks = list(gs) if r % 2 == 0 else list(reversed(list(gs)))
    for k in ks:
        FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); gs[k].replay(); b.record(); ev[k].append((a, b))
torch.cuda.synchronize()
med = {k: statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for k, e in ev.items()}
names0 = {0: 'A benchmark (balanced units, xor)', 1: 'C strip-aligned + x loads', 2: 'D + decode/mma', 3: 'E + smem atomics flush, syncs, stores', 4: 'F per-warp slots, 1 sync, stores', 5: 'F with 15 compute warps'}
for s in steps + [k for k in gs if str(k).startswith('v8')]:
    print(f"{layer} {names[s]:40s} {med[s] - med['fixed']:6.2f} us")
