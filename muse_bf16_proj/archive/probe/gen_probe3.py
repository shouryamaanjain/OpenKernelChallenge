root = '/home/ubuntu/okc-work/muse_bf16_proj/'
def cuda_of(path, var='CUDA_SRC'):
    s = open(path).read()
    c = s[s.index(var + ' = r"""') + len(var + ' = r"""'):]
    return c[:c.index('"""')]
v11 = open(root + 'sub_v11.py').read()
py_a = v11.index("# ----------------------------------------------------------------------------------------------\n# Compression")
py_b = v11.index("def prepare(")
py = v11[py_a:py_b]
cu10 = cuda_of(root + 'sub_v11.py', 'CUDA_SRC')
cu11 = cuda_of(root + 'sub_v11.py', 'CUDA11_SRC')
cpp10 = cuda_of(root + 'sub_v11.py', 'CPP_SRC') if False else None
MICRO = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
__global__ void __launch_bounds__(512) l2read(const uint4* __restrict__ src, int n16, int passes, uint32_t* out) {
  uint32_t acc = 0;
  for (int p = 0; p < passes; p++) {
    int start = (blockIdx.x * 37 + p * 101) % n16;
    for (int i = threadIdx.x; i < n16; i += blockDim.x * 4) {
      uint4 v[4];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        int j = i + u * blockDim.x; j = j < n16 ? j : i;
        int jj = j + start; jj = jj >= n16 ? jj - n16 : jj;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(src + jj));
      }
#pragma unroll
      for (int u = 0; u < 4; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
  }
  if (acc == 0x12345678u) out[0] = acc;
}
int max_clusters(int64_t cs, int64_t smem) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(132 * 8, 1, 1); cfg.blockDim = dim3(256, 1, 1); cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cs; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaFuncSetAttribute((void*)l2read, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (cs > 8) cudaFuncSetAttribute((void*)l2read, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  int n = -1; cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)l2read, &cfg);
  if (e != cudaSuccess) { cudaGetLastError(); return -int(e); }
  return n;
}
void l2run(torch::Tensor src, int64_t nbytes, int64_t passes, torch::Tensor out) {
  l2read<<<132, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src.data_ptr(), nbytes / 16, passes, (uint32_t*)out.data_ptr());
}
'''
out = f'''# okc: problem=muse_bf16_proj
"""Probe run 3 (check only): H200 L2 bandwidth, cluster occupancy, v10 (m <= 8) and v11 (m 9..32) timings.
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


CUDA_SRC = r"""{cu10}"""
CUDA11_SRC = r"""{cu11}"""
MICRO_SRC = r"""{MICRO}"""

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


def _time(graphs, reps=40, flush=True):
    ev = [[] for _ in graphs]
    for r in range(reps):
        order = range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))
        for i in order:
            if flush:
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
    print("GPU", torch.cuda.get_device_name(dev), flush=True)
    mic = load_inline("probe3_micro", cpp_sources="void l2run(torch::Tensor src, int64_t nbytes, int64_t passes, torch::Tensor out); int max_clusters(int64_t cs, int64_t smem);",
                      cuda_sources=MICRO_SRC, functions=["l2run", "max_clusters"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
    for cs in [1, 2, 3, 4, 6, 8]:
        print(f"cluster {{cs}}: max active clusters smem 100KB {{mic.max_clusters(cs, 100 * 1024)}}, 200KB {{mic.max_clusters(cs, 200 * 1024)}}", flush=True)
    buf = torch.randint(0, 255, (4 << 20,), dtype=torch.uint8, device=dev)
    o4 = torch.zeros(4, dtype=torch.int32, device=dev)
    for xb, passes in [(128 << 10, 16), (512 << 10, 8), (2 << 20, 4)]:
        g = _graph(lambda: mic.l2run(buf, xb, passes, o4))
        t = _time([g], 20, flush=False)[0]
        print(f"L2 read {{xb >> 10}}KB x{{passes}} by 132 CTAs: {{t:.1f}} us -> {{132 * passes * xb / t / 1e6:.2f}} TB/s", flush=True)
    import importlib
    os.environ["U10"] = "2"
    e10 = load_inline("probe3_v10", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["skinny10", "router10"],
                      extra_cuda_cflags=["-O3", "-arch=sm_90a"])
    e11 = load_inline("probe3_v11", cpp_sources=CPP11_SRC, cuda_sources=CUDA11_SRC, functions=["skinny11"],
                      extra_cuda_cflags=["-O3", "-arch=sm_90a"])
    print(f"compiled {{time.time() - t0:.0f}}s", flush=True)
    st = {{"G": G, "plans": {{}}, "comp": {{}}}}
    st["ws"] = torch.zeros(512 * 32 * 16, dtype=torch.float32, device=dev)
    st["cnt"] = torch.zeros(512, dtype=torch.int32, device=dev)
    dbg = torch.zeros(0, dtype=torch.int64, device=dev)
    for name in LAYER_NAMES:
        st["comp"][name] = compress_bf16(weights[name])
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    router = weights["router"].contiguous()
    for m in (1, 8):
        for name in LAYER_NAMES + ["router"]:
            cfgs = []
            if name == "router":
                xin = torch.randn(m, 8192, device=dev).to(torch.bfloat16)
                o_ = torch.empty((m, 256), dtype=torch.float32, device=dev)
                cfgs.append(("fp32cc", lambda: e10.router10(router, xin, o_)))
                cfgs.append(("cublas", lambda: torch.mm(xin.float(), router.t())))
            else:
                comp = st["comp"][name]
                S = 64 if name == "unpooler" else comp["S"]
                n = S * 16
                xin = torch.randn(m, comp["K"], device=dev).to(torch.bfloat16)
                o_ = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                for U in (2, 3, 4):
                    plan = make_plan(st, name, S, SCHEMES[name], U)
                    cfgs.append((f"v10U{{U}}", lambda plan=plan, comp=comp, n=n: e10.skinny10(comp["units"], xin, o_, st["ws"], st["cnt"], plan["nparts"], plan["esc"], plan["emax"], plan["sesc_off"], plan["sesc"], n, comp["base"], plan["S"], plan["scheme"], plan["G"], plan["U"])))
                wt = weights[name][:n]
                cfgs.append(("cublas", lambda wt=wt: torch.mm(xin, wt.t())))
            gs = [_graph(f) for _, f in cfgs] + [gfix]
            ts = _time(gs)
            print(f"m={{m}} {{name}} | " + " | ".join(f"{{nm}} {{t - ts[-1]:.2f}}" for (nm, _), t in zip(cfgs, ts[:-1])), flush=True)
    for m, MT in ((16, 2), (32, 4)):
        for name in LAYER_NAMES:
            comp = st["comp"][name]
            n = comp["N"]
            xin = torch.randn(m, comp["K"], device=dev).to(torch.bfloat16)
            o_ = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            cfgs = []
            cand = {{2: [(4, 1, 1, 1, 16), (4, 1, 2, 1, 16), (4, 2, 2, 1, 16), (2, 2, 2, 1, 16), (2, 2, 2, 2, 16), (4, 1, 3, 1, 16)],
                    4: [(4, 1, 1, 1, 8), (4, 1, 2, 1, 8), (2, 2, 2, 1, 16), (1, 4, 2, 1, 16), (2, 2, 2, 2, 8), (4, 1, 3, 1, 8)]}}[MT]
            for NS, SUB, KP, U, NW in cand:
                if comp["S"] % (NS * SUB) and KP > 1:
                    pass
                try:
                    pl = make_plan11(comp, comp["S"], NS, SUB, KP, MT, U, NW, dev)
                except AssertionError:
                    continue
                cfgs.append((f"{{NS}},{{SUB}},{{KP}},{{U}},{{NW}}", lambda pl=pl, comp=comp, n=n: e11.skinny11(comp["units"], xin, o_, pl["esc"], pl["emax"], n, comp["base"], pl["S"], pl["G"], pl["cfg"], dbg)))
            wt = weights[name]
            cfgs.append(("cublas", lambda wt=wt: torch.mm(xin, wt.t())))
            gs = [_graph(f) for _, f in cfgs] + [gfix]
            ts = _time(gs)
            print(f"m={{m}} {{name}} | " + " | ".join(f"{{nm}} {{t - ts[-1]:.2f}}" for (nm, _), t in zip(cfgs, ts[:-1])), flush=True)
    print(f"probe done {{time.time() - t0:.0f}}s", flush=True)
    st2 = {{name: w.contiguous() for name, w in weights.items()}}
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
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
# CPP sources from sub_v11
s11 = open(root + 'sub_v11.py').read()
cpp = s11[s11.index('CPP11_SRC = """'):s11.index('_ext = None')]
out = out.replace('CUDA_SRC = r"""', cpp + '\nCUDA_SRC = r"""', 1)
open(root + 'probe/probe3.py', 'w').write(out)
print('ok', len(out))
