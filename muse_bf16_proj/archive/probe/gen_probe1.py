# Generates probe1.py: a check-run submission whose prepare() measures streaming patterns on the judge GPU.
import re
v8 = open('/home/ubuntu/okc-work/muse_bf16_proj/sub_v8.py').read()
cuda_v8 = v8[v8.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
cuda_v8 = cuda_v8[:cuda_v8.index('"""')]
cuda_v8 = cuda_v8.replace("  S6_LAUNCH(2) S6_LAUNCH(3) S6_LAUNCH(4)", "  S6_LAUNCH(2) S6_LAUNCH(3) S6_LAUNCH(4)")
py_v8 = v8[v8.index("# ----------------------------------------------------------------------------------------------\n# Compression"):v8.index("def prepare(")]
BW = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace bw {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint4 ldg(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
// LDG: units of 1536 B; mode 0 contiguous per CTA (warp strided), mode 1 interleaved across CTAs
template <int U>
__global__ void __launch_bounds__(512) ldg_units(const uint8_t* __restrict__ src, int nunits, int mode, uint32_t* out) {
  int G = gridDim.x, c = blockIdx.x, NW = blockDim.x / 32, w = threadIdx.x / 32, lane = threadIdx.x % 32;
  int base = nunits / G, rem = nunits % G, cnt = base + (c < rem ? 1 : 0), beg = c * base + min(c, rem);
  uint32_t acc = 0;
  for (int i0 = w; i0 < cnt; i0 += NW * U) {
    uint4 v[U][3];
#pragma unroll
    for (int u = 0; u < U; u++) {
      int i = i0 + u * NW;
      if (i < cnt) { long idx = mode == 0 ? (long)(beg + i) : (long)i * G + c; const uint8_t* p = src + idx * 1536 + lane * 16;
        v[u][0] = ldg(p); v[u][1] = ldg(p + 512); v[u][2] = ldg(p + 1024); }
      else v[u][0] = v[u][1] = v[u][2] = make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < U; u++) for (int j = 0; j < 3; j++) acc ^= v[u][j].x ^ v[u][j].y ^ v[u][j].z ^ v[u][j].w;
  }
  if (acc == 0x12345678u) out[0] = acc;
}
// TMA: each CTA streams its contiguous range in chunks through a ring; consumer warps read each chunk
__global__ void tma_stream(const uint8_t* __restrict__ src, long nbytes, int chunk, int stages, uint32_t* out) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = (uint64_t*)smem;
  uint64_t* empty = full + 32;
  uint8_t* ring = smem + 1024;
  long per = (nbytes + gridDim.x - 1) / gridDim.x; per = (per + 15) & ~(long)15;
  long beg = blockIdx.x * per, end = min(nbytes, beg + per);
  int nchunks = end > beg ? (int)((end - beg + chunk - 1) / chunk) : 0;
  int ncw = blockDim.x / 32 - 1;
  if (threadIdx.x == 0) {
    for (int s = 0; s < stages; s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(&full[s])), "r"(1));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(&empty[s])), "r"(ncw));
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (warp == ncw) {
    if (lane == 0) {
      for (int c = 0; c < nchunks; c++) {
        int s = c % stages; uint32_t ph = (c / stages) & 1;
        if (c >= stages) { uint32_t done = 0; while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(smem_u32(&empty[s])), "r"(ph ^ 1)); }
        long off = beg + (long)c * chunk; uint32_t bytes = (uint32_t)min((long)chunk, end - off);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&full[s])), "r"(bytes));
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(smem_u32(ring + (long)s * chunk)), "l"(src + off), "r"(bytes), "r"(smem_u32(&full[s])) : "memory");
      }
    }
  } else {
    uint32_t acc = 0;
    for (int c = 0; c < nchunks; c++) {
      int s = c % stages; uint32_t ph = (c / stages) & 1; uint32_t done = 0;
      while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(smem_u32(&full[s])), "r"(ph));
      const uint4* p = (const uint4*)(ring + (long)s * chunk);
      for (int i = warp * 32 + lane; i < chunk / 16; i += ncw * 32) { uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[s])));
    }
    if (acc == 0x12345678u) out[0] = acc;
  }
}
}  // namespace bw
void bw_ldg(torch::Tensor src, int64_t nunits, int64_t mode, int64_t u, torch::Tensor out) {
  auto st = at::cuda::getCurrentCUDAStream(); const uint8_t* p = src.data_ptr<uint8_t>(); uint32_t* o = (uint32_t*)out.data_ptr();
  if (u == 2) bw::ldg_units<2><<<132, 512, 0, st>>>(p, nunits, mode, o);
  else if (u == 4) bw::ldg_units<4><<<132, 512, 0, st>>>(p, nunits, mode, o);
  else bw::ldg_units<8><<<132, 512, 0, st>>>(p, nunits, mode, o);
}
void bw_tma(torch::Tensor src, int64_t nbytes, int64_t chunk, int64_t stages, int64_t threads, torch::Tensor out) {
  auto st = at::cuda::getCurrentCUDAStream();
  int smem = 1024 + chunk * stages;
  cudaFuncSetAttribute(bw::tma_stream, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  bw::tma_stream<<<132, threads, smem, st>>>(src.data_ptr<uint8_t>(), nbytes, chunk, stages, (uint32_t*)out.data_ptr());
}
'''
src = f'''# okc: problem=muse_bf16_proj
"""Probe run (check only): measures memory streaming variants on the judge GPU inside prepare().
kernel_fn is the plain cuBLAS computation (correct, unoptimized)."""

import os
import statistics
import time
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


CUDA_SRC = r"""{cuda_v8}"""

BW_SRC = r"""{BW}"""

CPP_SRC = """
void skinny6(torch::Tensor w, torch::Tensor w2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
             torch::Tensor nparts, torch::Tensor esc, int64_t emax, torch::Tensor dbg, int64_t N, int64_t base,
             int64_t base2, int64_t S, int64_t scheme, int64_t G, int64_t U);
"""
BW_CPP = """
void bw_ldg(torch::Tensor src, int64_t nunits, int64_t mode, int64_t u, torch::Tensor out);
void bw_tma(torch::Tensor src, int64_t nbytes, int64_t chunk, int64_t stages, int64_t threads, torch::Tensor out);
"""

{py_v8}

_FL = None


def _flush():
    global _FL
    if _FL is None:
        _FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    _FL.sum()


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


def _time(graphs, reps=30):
    ev = [[] for _ in graphs]
    for r in range(reps):
        order = range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))
        for i in order:
            _flush()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); graphs[i].replay(); b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def prepare(weights: Weights):
    t0 = time.time()
    dev = weights["qkv_gate"].device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    print("GPU", torch.cuda.get_device_name(dev), "SMs", G, flush=True)
    bwx = load_inline("probe1_bw", cpp_sources=BW_CPP, cuda_sources=BW_SRC, functions=["bw_ldg", "bw_tma"],
                      extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
    ext = load_inline("probe1_v8", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["skinny6"],
                      extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
    print(f"compiled {{time.time() - t0:.0f}}s", flush=True)
    buf = torch.randint(0, 255, (80 << 20,), dtype=torch.uint8, device=dev)
    out = torch.zeros(4, dtype=torch.int32, device=dev)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    for mb, name in [(6.29, "6.3MB"), (12.58, "12.6MB"), (28.31, "28.3MB"), (50.33, "50.3MB")]:
        nunits = int(mb * 1e6) // 1536
        nbytes = nunits * 1536
        cfgs = []
        for mode in (0, 1):
            for u in (2, 4, 8):
                cfgs.append((f"ldg m{{mode}} u{{u}}", lambda mode=mode, u=u: bwx.bw_ldg(buf, nunits, mode, u, out)))
        for chunk, stages, thr in [(16384, 8, 160), (32768, 6, 160), (16384, 12, 288), (32768, 4, 288), (8192, 16, 288)]:
            cfgs.append((f"tma c{{chunk//1024}}k s{{stages}} t{{thr}}", lambda chunk=chunk, stages=stages, thr=thr: bwx.bw_tma(buf, nbytes, chunk, stages, thr, out)))
        gs = [_graph(f) for _, f in cfgs] + [gfix]
        ts = _time(gs)
        fixed = ts[-1]
        print(name + " | " + " | ".join(f"{{n}} {{t - fixed:.2f}}" for (n, _), t in zip(cfgs, ts[:-1])), flush=True)
    # v8 skinny kernel with U = 2, 3, 4 on all layers at m = 1 and 8
    st = {{"G": G, "plans": {{}}, "comp": {{}}}}
    for name in ["qkv_gate", "o", "pooler", "unpooler"]:
        st["comp"][name] = [compress_bf16(weights[name])]
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["comp"]["router"] = [compress_bf16(hi), compress_bf16(lo)]
    st["ws"] = torch.zeros(512 * 32 * 16, dtype=torch.float32, device=dev)
    st["cnt"] = torch.zeros(512, dtype=torch.int32, device=dev)
    empty = torch.zeros(0, dtype=torch.uint8, device=dev)
    dbg = torch.zeros(0, dtype=torch.int64, device=dev)
    for name in LAYER_NAMES:
        S = 64 if name == "unpooler" else st["comp"][name][0]["S"]
        for split in (False, True):
            st["plans"][(name, split)] = make_plan(st, name, S, split)
    for m in (1, 8):
        for name in LAYER_NAMES:
            comp = st["comp"][name]
            dual = len(comp) == 2
            K = comp[0]["K"]
            n = 1024 if name == "unpooler" else comp[0]["N"]
            xin = torch.randn(m, K, device=dev).to(torch.bfloat16)
            o_ = torch.empty((m, n), dtype=torch.float32 if dual else torch.bfloat16, device=dev)
            cfgs = []
            for split in (False, True):
                if not split and name in ("unpooler", "router", "qkv_gate"):
                    continue
                plan = st["plans"][(name, split)]
                for U in (2, 3, 4):
                    if dual and U == 4:
                        continue
                    cfgs.append((f"{{'sp' if split else 'dp'}}U{{U}}", lambda plan=plan, U=U: ext.skinny6(
                        comp[0]["units"], comp[1]["units"] if dual else empty, xin, o_, st["ws"], st["cnt"], plan["nparts"],
                        plan["esc"], plan["emax"], dbg, n, comp[0]["base"], comp[1]["base"] if dual else 0, plan["S"],
                        plan["scheme"], G, U)))
            w = weights[name][:n]
            if dual:
                cfgs.append(("cublas", lambda: torch.mm(xin.float(), w.t())))
            else:
                cfgs.append(("cublas", lambda: torch.mm(xin, w.t())))
            gs = [_graph(f) for _, f in cfgs] + [gfix]
            ts = _time(gs)
            fixed = ts[-1]
            print(f"m={{m}} {{name}} | " + " | ".join(f"{{nm}} {{t - fixed:.2f}}" for (nm, _), t in zip(cfgs, ts[:-1])), flush=True)
    print(f"probe done {{time.time() - t0:.0f}}s", flush=True)
    st2 = {{name: w.contiguous() for name, w in weights.items()}}
    hi_t = hi.t().contiguous()
    lo_t = lo.t().contiguous()
    st2["router_hi_t"] = hi_t
    st2["router_lo_t"] = lo_t
    return st2


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
'''
open('/home/ubuntu/okc-work/muse_bf16_proj/probe/probe1.py', 'w').write(src)
print("ok", len(src))
