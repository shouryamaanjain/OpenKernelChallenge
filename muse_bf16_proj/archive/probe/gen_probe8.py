root = '/home/ubuntu/okc-work/muse_bf16_proj/'
t = open(root + 'sub_v13.py').read()
cu13 = t[t.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
cu13 = cu13[:cu13.index('"""')]
cu13 = open(root + 'src/sk13.cu').read()
py = t[t.index("# ----------------------------------------------------------------------------------------------\n# Compression"):t.index("LAYER_NAMES = ")]
bk = open(root + 'probe/buildk3.cu').read()
bw = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ uint4 ldgq(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__global__ void __launch_bounds__(512, 1) bwk(const uint8_t* __restrict__ src, int per, uint32_t* out) {
  const int c = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint8_t* base = src + (size_t)c * per * 1536 + lane * 16;
  uint32_t acc = 0;
  for (int i0 = w; i0 < per; i0 += 64) {
    uint4 v[4][3];
#pragma unroll
    for (int u = 0; u < 4; u++) { int i = i0 + u * 16; if (i < per) { const uint8_t* p = base + (size_t)i * 1536; v[u][0] = ldgq(p); v[u][1] = ldgq(p + 512); v[u][2] = ldgq(p + 1024); } }
#pragma unroll
    for (int u = 0; u < 4; u++) { int i = i0 + u * 16; if (i < per) acc ^= v[u][0].x ^ v[u][0].y ^ v[u][0].z ^ v[u][0].w ^ v[u][1].x ^ v[u][1].y ^ v[u][1].z ^ v[u][1].w ^ v[u][2].x ^ v[u][2].y ^ v[u][2].z ^ v[u][2].w; }
  }
  if (acc == 0x12345678u) out[0] = acc;
}
void bw_run(torch::Tensor src, int64_t n, int64_t per, torch::Tensor out) {
  bwk<<<(int)n, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)src.data_ptr(), (int)per, (uint32_t*)out.data_ptr());
}
// cluster occupancy for the sk13 router kernel shape (512 threads, static smem)
__global__ void __launch_bounds__(512, 1) dummyk(float* p) { __shared__ float s[11000]; s[threadIdx.x] = 1.f; __syncthreads(); if (p) p[threadIdx.x] = s[threadIdx.x ^ 1]; }
int64_t clusters(int64_t cl) {
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(132 * 4); lc.blockDim = dim3(512); lc.dynamicSmemBytes = 0;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  if (cl > 8) cudaFuncSetAttribute(dummyk, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  int n = -1;
  cudaError_t e = cudaOccupancyMaxActiveClusters(&n, dummyk, &lc);
  if (e != cudaSuccess) return -100 - (int)e;
  return n;
}
'''
out = f'''# okc: problem=muse_bf16_proj
"""Probe run 8 (check only): H200 per-SM streaming bandwidth, cluster occupancy, and sk13 partitions
for every layer at m = 1 and 8. kernel_fn is the plain cuBLAS computation (correct, unoptimized)."""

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


SK_SRC = r"""{cu13}"""
BK_SRC = r"""{bk}"""
BW_SRC = r"""{bw}"""

{py}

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
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    dev = weights["qkv_gate"].device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    print("GPU", torch.cuda.get_device_name(dev), G, flush=True)
    flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
    esk = load_inline("probe8_sk", cpp_sources="void sk13_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc, int64_t base, int64_t baseb, int64_t G, int64_t U, int64_t maxseg, int64_t router, int64_t clus, torch::Tensor dbg, int64_t abl);",
                      cuda_sources=SK_SRC, functions=["sk13_run"], extra_cuda_cflags=flags + ["-DSK_ABL"])
    ebk = load_inline("probe8_bk", cpp_sources="void build3_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t emax, int64_t S, int64_t KB, int64_t base, int64_t U, int64_t fl);",
                      cuda_sources=BK_SRC, functions=["build3_run"], extra_cuda_cflags=flags)
    ebw = load_inline("probe8_bw", cpp_sources="void bw_run(torch::Tensor src, int64_t n, int64_t per, torch::Tensor out); int64_t clusters(int64_t cl);",
                      cuda_sources=BW_SRC, functions=["bw_run", "clusters"], extra_cuda_cflags=flags)
    print(f"compiled {{time.time() - t0:.0f}}s", flush=True)
    sink = torch.zeros(4, dtype=torch.int32, device=dev)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    src = torch.randint(0, 255, (132 * 512 * 1536,), dtype=torch.uint8, device=dev)
    dbg = torch.zeros(0, dtype=torch.int64, device=dev)
    for name in ["unpooler", "pooler"]:
        comp = compress_bf16(weights[name])
        S, KB, K, N = comp["S"], comp["KB"], comp["K"], comp["N"]
        if name == "unpooler":
            S, N = 64, 1024
        keep = comp["rows"] < S * 16
        rows, cols, hb = comp["rows"][keep], comp["cols"][keep], comp["hb"][keep]
        lane, elem = perm_lane_elem(rows, cols)
        uidx = (rows // 16) * KB + cols // 64
        Gl = 64 if name == "unpooler" else 128
        spc = S // Gl
        esc = skinny_plan(S * KB, KB, Gl, 0, uidx, lane, elem, hb, 0).to(dev)
        per = S * KB // Gl
        for m in (1, 8):
            xin = torch.randn(m, K, device=dev).to(torch.bfloat16)
            o_ = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
            cfgs = [(f"bw", lambda: ebw.bw_run(src, Gl, per, sink))]
            for ab in (0, 1, 16, 2, 4, 8, 24, 15):
                cfgs.append((f"abl{{ab}}", lambda ab=ab: esk.sk13_run(comp["units"], xin, o_, esc, KB, spc, comp["base"], comp["base"], Gl, 4, spc, 0, 0, dbg, ab)))
            gs = [_graph(f) for _, f in cfgs] + [gfix]
            ts = _time(gs)
            print(f"m={{m}} {{name:8s}} | " + " | ".join(f"{{n_}} {{t - ts[-1]:.2f}}" for (n_, _), t in zip(cfgs, ts[:-1])), flush=True)
    print(f"probe done {{time.time() - t0:.0f}}s", flush=True)
    st2 = {{name: w.contiguous() for name, w in weights.items()}}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st2["router_hi_t"] = hi.t().contiguous()
    st2["router_lo_t"] = lo.t().contiguous()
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
open(root + 'probe/probe8.py', 'w').write(out)
print('ok', len(out))
