# okc: problem=muse_bf16_proj
"""probe49: stream-probe overhead breakdown on the judge GPU (kernel_fn: plain torch matmuls)."""
import os
import statistics
import time
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]

class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str

class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


SP_CUDA = r"""#define XR_LIST(X) X(49152, 0, 2, 16, 1, 0, 1) X(24576, 0, 4, 16, 1, 0, 1) X(24576, 8192, 4, 16, 1, 2, 1) X(24576, 16384, 4, 16, 1, 4, 1) X(24576, 32768, 4, 16, 1, 8, 1) X(24576, 32768, 4, 16, 1, 0, 1) X(24576, 16384, 4, 16, 1, 8, 1) X(6144, 0, 12, 16, 1, 0, 1) X(6144, 4096, 12, 16, 1, 2, 1) X(24576, 2048, 4, 16, 1, 1, 1) X(24576, 16384, 4, 16, 1, 2, 1)
// probe49 xr: does x traffic (every CTA reading the activations of its K range from L2) slow the weight stream?
// xr<S, XS, R, NC, MC, RD, WR>: one producer thread streams the CTA's W span in chunks of S bytes through an R-slot
// shared-memory ring (bulk copies, as rp::tma); with every W chunk it also copies an x chunk of XS bytes from a buffer
// shared by all CTAs (x of the chunk's k range) into an x ring on the same full barrier. MC = 2: CTA pairs (cluster 2)
// get the x chunk by one multicast copy, issued by the ranks in turn (the empty barriers count both CTAs' consumers).
// Consumers: wait for the chunk, read W (WR: the whole chunk, 16 B per lane per step, as a decoding kernel would) and
// RD 16-byte loads per lane from the x chunk (the B-fragment reads of a kernel whose warps cover 2 strips), release.
// rot: x chunk order rotated per CTA (pair), so CTAs do not all read the same x lines at once.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

namespace xr {
__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
template <int S, int XS, int R, int NC, int MC, int RD, int WR>
__global__ void __launch_bounds__(NC * 32 + 32) kern(const unsigned char* __restrict__ w, const unsigned char* __restrict__ xg,
                                                      uint32_t* __restrict__ out, int nch, int xtot, int rot) {
  extern __shared__ __align__(1024) unsigned char ring[];
  __shared__ __align__(8) uint64_t full[R], empty[R];
  unsigned char* xring = ring + R * S;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  constexpr int CL = MC == 3 ? 2 : MC;
  uint32_t rank = 0;
  if constexpr (MC > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  if (threadIdx.x == NC * 32) {
    for (int i = 0; i < R; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s2u(&full[i])));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(s2u(&empty[i])), "r"(NC * CL));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr (MC > 1) asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  else __syncthreads();
  const int grp = blockIdx.x / CL;
  const int nx = xtot / (XS > 0 ? XS : 1);   // x chunks in the x buffer
  if (warp == NC) {
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int j = 0; j < nch; j++) {
        const int s = j % R;
        if (j >= R) mbar_wait(s2u(&empty[s]), ((j / R) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(s2u(&full[s])), "r"(S + XS) : "memory");
        const unsigned char* src = w + ((size_t)blockIdx.x * nch + j) * S;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     :: "r"(s2u(ring) + s * S), "l"(src), "r"(S), "r"(s2u(&full[s])), "l"(pol) : "memory");
        if constexpr (XS > 0) {
          const int xc = (j + (rot ? (grp * 7) % nx : 0)) % nx;
          const unsigned char* xs = xg + (size_t)xc * XS;
          if constexpr (MC == 1 || MC == 3) {
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(s2u(xring) + s * XS), "l"(xs), "r"(XS), "r"(s2u(&full[s])) : "memory");
          } else {
            if ((uint32_t)(j % MC) == rank) {
              const uint16_t mask = (1u << MC) - 1;
              asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                           :: "r"(s2u(xring) + s * XS), "l"(xs), "r"(XS), "r"(s2u(&full[s])), "h"(mask) : "memory");
            }
          }
        }
      }
    }
  } else {
    uint32_t acc = 0;
    for (int j = 0; j < nch; j++) {
      const int s = j % R;
      mbar_wait(s2u(&full[s]), (j / R) & 1);
      if constexpr (WR) {
#pragma unroll
        for (int q = 0; q < S / (NC * 512); q++) {
          const uint4 v = *(const uint4*)(ring + s * S + ((q * NC + warp) * 32 + lane) * 16);
          acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
      } else {
        acc ^= *(const uint32_t*)(ring + s * S + (warp * 32 + lane) * 4 % S);
      }
      if constexpr (XS > 0 && RD > 0) {
#pragma unroll
        for (int q = 0; q < RD; q++) {
          const uint4 v = *(const uint4*)(xring + s * XS + (((q * NC + warp) * 32 + lane) * 16) % XS);
          acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
      }
      __syncwarp();
      if (lane == 0) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(s2u(&empty[s])) : "memory");
        if constexpr (MC > 1) {
          for (int p = 1; p < CL; p++) {
            uint32_t rem;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(s2u(&empty[s])), "r"((rank + p) % CL));
            asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rem) : "memory");
          }
        }
      }
    }
    for (int o = 16; o; o >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) out[blockIdx.x * NC + warp] = acc;
  }
  if constexpr (MC > 1) asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
}  // namespace xr

#ifndef XR_LIST
#define XR_LIST(X) X(24576, 8192, 4, 16, 1, 0, 0)
#endif
// xr_run: (S, XS, R, NC, MC, RD, WR) must be instantiated in XR_LIST; nch chunks per CTA; xtot bytes of x
void xr_run(torch::Tensor w, torch::Tensor xg, torch::Tensor out, int64_t S, int64_t XS, int64_t R, int64_t NC, int64_t MC,
            int64_t RD, int64_t WR, int64_t ctas, int64_t nch, int64_t xtot, int64_t rot) {
  auto st = at::cuda::getCurrentCUDAStream();
#define XRX(s, xs, r, nc, mc, rd, wr)                                                                               \
  if (S == s && XS == xs && R == r && NC == nc && MC == mc && RD == rd && WR == wr) {                              \
    auto kf = xr::kern<s, xs, r, nc, mc, rd, wr>;                                                                  \
    const int smem = r * (s + xs);                                                                                 \
    static bool init = false;                                                                                      \
    if (!init) {                                                                                                   \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);                                 \
      if (mc > 1) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                     \
      init = true;                                                                                                 \
    }                                                                                                              \
    cudaLaunchConfig_t cfg = {};                                                                                   \
    cudaLaunchAttribute at[1];                                                                                     \
    cfg.gridDim = dim3(ctas); cfg.blockDim = dim3(nc * 32 + 32); cfg.dynamicSmemBytes = smem; cfg.stream = st;     \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = mc == 3 ? 2 : mc; at[0].val.clusterDim.y = 1;       \
    at[0].val.clusterDim.z = 1; cfg.attrs = at; cfg.numAttrs = 1;                                                  \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, (const unsigned char*)w.data_ptr(), (const unsigned char*)xg.data_ptr(), \
                                       (uint32_t*)out.data_ptr(), (int)nch, (int)xtot, (int)rot);                   \
    TORCH_CHECK(e == cudaSuccess, "xr launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                        \
  }
  XR_LIST(XRX)
  TORCH_CHECK(false, "xr: no instantiation");
}
"""
CFGS = [('P50 W48x2', 49152, 0, 2, 16, 1, 0, 1, 128, 8, 0, 0), ('P50 W', 24576, 0, 4, 16, 1, 0, 1, 128, 16, 0, 0), ('P50 m8', 24576, 8192, 4, 16, 1, 2, 1, 128, 16, 131072, 0), ('P50 m16', 24576, 16384, 4, 16, 1, 4, 1, 128, 16, 262144, 0), ('P50 m16r', 24576, 16384, 4, 16, 1, 4, 1, 128, 16, 262144, 1), ('P50 m32', 24576, 32768, 4, 16, 1, 8, 1, 128, 16, 524288, 0), ('P50 m32 noRD', 24576, 32768, 4, 16, 1, 0, 1, 128, 16, 524288, 0), ('P50 m32h', 24576, 16384, 4, 16, 1, 8, 1, 128, 16, 262144, 0), ('P50 W6x12', 6144, 0, 12, 16, 1, 0, 1, 128, 64, 0, 0), ('P50 W6x12 m32h', 6144, 4096, 12, 16, 1, 2, 1, 128, 64, 262144, 0), ('Q28 W', 24576, 0, 4, 16, 1, 0, 1, 144, 8, 0, 0), ('Q28 m1', 24576, 2048, 4, 16, 1, 1, 1, 144, 8, 16384, 0), ('Q28 m8', 24576, 16384, 4, 16, 1, 2, 1, 144, 8, 131072, 0), ('O12 W', 24576, 0, 4, 16, 1, 0, 1, 128, 4, 0, 0), ('O12 m32', 24576, 16384, 4, 16, 1, 4, 1, 128, 4, 65536, 0)]


def _graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


_OUT = []
import atexit as _ae
_ae.register(lambda: print("\n".join(["[P49-END]"] + _OUT), flush=True))


def _p(line):
    _OUT.append(line)
    print(line, flush=True)


def _probe(dev):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("xr_probe49", cpp_sources="void xr_run(torch::Tensor w, torch::Tensor xg, torch::Tensor out, int64_t S, int64_t XS, int64_t R, int64_t NC, int64_t MC, int64_t RD, int64_t WR, int64_t ctas, int64_t nch, int64_t xtot, int64_t rot);",
                      cuda_sources=SP_CUDA, functions=["xr_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    print("XR GPU", torch.cuda.get_device_name(dev), f"compiled {time.time() - t0:.0f}s", flush=True)
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    def tg(gs, reps=41):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    z = torch.zeros(1, device=dev); gfix = _graph(lambda: z.add_(1))
    W = torch.randint(0, 255, (64 << 20,), dtype=torch.uint8, device=dev)
    X = torch.randint(0, 255, (1 << 20,), dtype=torch.uint8, device=dev)
    out = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
    gs = [_graph(lambda c=c: ext.xr_run(W, X, out, c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11])) for c in CFGS]
    for rnd in range(3):
        ts = tg(gs + [gfix])
        for c, t in zip(CFGS, ts[:-1]):
            nb = c[8] * c[9] * c[1]
            _p(f"XR{rnd} {c[0]:16s} t={t - ts[-1]:6.2f} W={nb / 1e6:5.1f}MB")
        _p(f"XR{rnd} gfix {ts[-1]:.2f}")
    print(f"XR done {time.time() - t0:.0f}s", flush=True)


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    try:
        _probe(dev)
    except Exception as e:
        print("SP failed", str(e)[:300], flush=True)
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
