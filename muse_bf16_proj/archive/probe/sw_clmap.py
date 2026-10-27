# okc: problem=muse_bf16_proj
"""sw_clmap: H200 cluster placement map (SMs used / CTAs per SM / second-wave CTAs per cluster size and grid). kernel_fn is plain torch; everything else happens in prepare()."""
import os
import statistics
import time
import atexit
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


_OUT = []
atexit.register(lambda: print("\n".join(["[CL-END]"] + _OUT), flush=True))
def _p(line):
    _OUT.append(line)
    print(line, flush=True)
CL_SRC = r'''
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
'''


def _probe():
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("clmapp", cpp_sources="void launch(torch::Tensor out, int64_t G, int64_t C, int64_t threads, int64_t smem, int64_t spin);",
                      cuda_sources=CL_SRC, functions=["launch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    _p(f"[CL] {torch.cuda.get_device_name()} {torch.cuda.get_device_properties(0).multi_processor_count} SMs")
    cases = [(432, 12, 160, 50000, "wq qkv m=32 CL12"), (396, 11, 160, 50000, "wq CL11"), (216, 6, 160, 100000, "wq CL6"),
             (256, 16, 256, 60000, "router CS16 (3/SM)"), (256, 16, 256, 100000, "router CS16 (2/SM)"), (128, 16, 256, 150000, "router CS16 (1/SM)"),
             (576, 4, 128, 40000, "rd qkv m=16 S=4"), (132, 1, 128, 150000, "plain 132"), (144, 1, 512, 100000, "rd qkv m=1 (2/SM)"),
             (126, 7, 256, 150000, "CL7 1/SM"), (128, 8, 256, 150000, "CL8 1/SM"), (128, 4, 256, 150000, "CL4 1/SM"), (132, 2, 256, 150000, "CL2 1/SM"),
             (128, 2, 256, 150000, "CL2 128")]
    
    for G, C, th, sm_, name in cases:
        for rep in range(2):
            out = torch.zeros(G * 2, dtype=torch.int64, device="cuda")
            ext.launch(out, G, C, th, sm_, 20000); torch.cuda.synchronize()
            d = out.view(G, 2).cpu()
            sms, t = d[:, 0], d[:, 1] - d[:, 1].min()
            late = int((t > 10000).sum())
            cnt = torch.bincount(sms, minlength=132)
            hist = torch.bincount(cnt, minlength=6).tolist()
            _p(f"[CL] {name:22s} G={G:4d} C={C:2d} rep {rep}: SMs used {int((cnt > 0).sum()):3d}, CTAs-per-SM histogram {hist[:7]}, second-wave CTAs {late}")


def prepare(weights: Weights):
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    try:
        _probe()
    except Exception as e:
        _p(f"[CL] probe failed: {str(e)[:300]}")
    torch.cuda.synchronize()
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
