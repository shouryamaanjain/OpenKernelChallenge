# Local H200 emulation on the H100 (diagnostics only, never in a submission): an L2 access-policy window with
# hitRatio h keeps a random fraction h of a buffer's lines persisting in L2 across the judge-style flush, so the
# kernel reads only (1 - h) of those bytes from DRAM (h = 0.31 ~ the H200 / H100 bandwidth ratio 1.45).
import torch
from torch.utils.cpp_extension import load_inline
_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
int64_t set_limit(int64_t bytes) { return (int64_t)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)bytes); }
int64_t max_window() { int v = 0; cudaDeviceGetAttribute(&v, cudaDevAttrMaxAccessPolicyWindowSize, 0); return v; }
int64_t max_persist() { int v = 0; cudaDeviceGetAttribute(&v, cudaDevAttrMaxPersistingL2CacheSize, 0); return v; }
int64_t set_window(int64_t ptr, int64_t bytes, double hit) {
  cudaStreamAttrValue a = {};
  a.accessPolicyWindow.base_ptr = (void*)ptr;
  a.accessPolicyWindow.num_bytes = (size_t)bytes;
  a.accessPolicyWindow.hitRatio = (float)hit;
  a.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
  a.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
  return (int64_t)cudaStreamSetAttribute(at::cuda::getCurrentCUDAStream(), cudaStreamAttributeAccessPolicyWindow, &a);
}
int64_t clear_window() {
  cudaStreamAttrValue a = {};
  a.accessPolicyWindow.num_bytes = 0;
  int64_t r = (int64_t)cudaStreamSetAttribute(at::cuda::getCurrentCUDAStream(), cudaStreamAttributeAccessPolicyWindow, &a);
  cudaCtxResetPersistingL2Cache();
  return r;
}
"""
_ext = None
def ext():
    global _ext
    if _ext is None:
        _ext = load_inline("l2emu_ext2", cpp_sources="int64_t set_limit(int64_t bytes); int64_t max_window(); int64_t max_persist(); int64_t set_window(int64_t ptr, int64_t bytes, double hit); int64_t clear_window();",
                           cuda_sources=_SRC, functions=["set_limit", "max_window", "max_persist", "set_window", "clear_window"], verbose=False)
    return _ext
