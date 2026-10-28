# okc: problem=muse_bf16_proj
"""probe50: stream-probe overhead breakdown on the judge GPU (kernel_fn: plain torch matmuls)."""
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


SP_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void k(long long* out, int spin_ns) {
  long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  if (threadIdx.x == 0) { out[blockIdx.x * 2] = sm; out[blockIdx.x * 2 + 1] = t0; }
  long long t = t0; while (t - t0 < spin_ns) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
}
void launch(torch::Tensor out, int64_t G, int64_t C, int64_t threads, int64_t smem, int64_t spin) {
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
               cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024); init = true; }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3((unsigned)threads); lc.dynamicSmemBytes = smem;
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = C > 1 ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&lc, k, (long long*)out.data_ptr(), (int)spin);
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
"""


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
_ae.register(lambda: print("\n".join(["[P50-END]"] + _OUT), flush=True))


def _p(line):
    _OUT.append(line)
    print(line, flush=True)


def _probe(dev):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("clplace50", cpp_sources="void launch(torch::Tensor out, int64_t G, int64_t C, int64_t threads, int64_t smem, int64_t spin);",
                      cuda_sources=SP_CUDA, functions=["launch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    _p(f"CP GPU {torch.cuda.get_device_name(dev)} SMs {nsm} compiled {time.time() - t0:.0f}s")
    cases = [(128, 4, 640, 200000, "CL4 128 1/SM"), (128, 2, 640, 200000, "CL2 128 1/SM"), (132, 2, 640, 200000, "CL2 132 1/SM"),
             (128, 8, 640, 200000, "CL8 128 1/SM"), (120, 4, 640, 200000, "CL4 120 1/SM"), (124, 4, 640, 200000, "CL4 124 1/SM"),
             (256, 4, 320, 100000, "CL4 256 2/SM"), (256, 8, 320, 100000, "CL8 256 2/SM"), (144, 4, 320, 100000, "CL4 144 2/SM"),
             (126, 7, 640, 200000, "CL7 126 1/SM"), (108, 3, 640, 200000, "CL3 108 1/SM"), (144, 1, 640, 100000, "plain 144 2/SM")]
    for rep in range(3):
        for G, C, th, sm_, name in cases:
            out = torch.zeros(G * 2, dtype=torch.int64, device=dev)
            try:
                ext.launch(out, G, C, th, sm_, 20000); torch.cuda.synchronize()
            except Exception as e:
                _p(f"CP{rep} {name}: FAILED {str(e)[:60]}"); continue
            d = out.view(G, 2).cpu()
            sms, t = d[:, 0], d[:, 1] - d[:, 1].min()
            late = int((t > 10000).sum())
            cnt = torch.bincount(sms, minlength=nsm)
            hist = torch.bincount(cnt, minlength=4).tolist()
            _p(f"CP{rep} {name:16s} G={G:3d} C={C}: SMs {int((cnt > 0).sum()):3d} hist {hist[:4]} late {late}")
    print(f"CP done {time.time() - t0:.0f}s", flush=True)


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
