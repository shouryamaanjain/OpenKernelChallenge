"""Small-batch ``x @ w.T`` on Hopper for decode and verify forwards, one launch each.

BF16 weights give BF16 outputs. An FP32 weight (the router) gives FP32 logits with
the products stock computes: TF32 for FP32 x, the BF16 hi + lo weight split for BF16
x (split in registers: no second copy). See muse_spark/dense_proj.cuh.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_BF16, _FP32 = torch.bfloat16, torch.float32
# (tokens bucket, n, k, x dtype, w dtype) -> (steps, k-slice warps, row tiles, cluster, steps in
# flight) of the kernel template; measured on H100 under CUDA-graph replay with a cold L2.
CONFIGS = {
    (8, 2304, 8192, _BF16, _BF16): (4, 8, 1, 8, 4),
    (16, 2304, 8192, _BF16, _BF16): (4, 8, 1, 8, 4),
    (32, 2304, 8192, _BF16, _BF16): (4, 8, 1, 8, 4),
    (8, 8192, 1024, _BF16, _BF16): (4, 8, 1, 1, 4),
    (16, 8192, 1024, _BF16, _BF16): (4, 8, 1, 1, 4),
    (32, 8192, 1024, _BF16, _BF16): (4, 8, 1, 1, 4),
    (8, 256, 8192, _FP32, _FP32): (4, 8, 1, 8, 4),
    (16, 256, 8192, _BF16, _FP32): (4, 8, 1, 8, 4),
    (32, 256, 8192, _BF16, _FP32): (4, 8, 1, 8, 4),
}


def _name(key: tuple, config: tuple) -> str:
    return "_".join(map(str, ("gemm", *key[:3], *make_cpp_args(*key[3:]), *config)))


@cache_once
def _module(items: tuple) -> Module:
    pdl = is_arch_support_pdl()
    wrappers = [
        (
            _name(key, config),
            f"MuseSparkSkinnyGemm<{make_cpp_args(key[4], key[3], key[0], *config, pdl)}>::run",
        )
        for key, config in items
    ]
    return load_jit(
        "muse_spark_dense_proj",
        cuda_files=["muse_spark/dense_proj.cuh"],
        cuda_wrappers=wrappers,
    )


def load_kernels() -> Module:
    """Compile every configured kernel; call before serving (CUDA-graph capture)."""
    return _module(tuple(CONFIGS.items()))


@cache_once
def _is_sm90(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (9, 0)


def skinny_gemm_key(x: torch.Tensor, w: torch.Tensor) -> Optional[tuple]:
    """The kernel for ``x @ w.T``, or None to keep the caller's path."""
    if not (x.dim() == 2 and x.is_cuda and 0 < x.shape[0] <= 32):
        return None
    m = x.shape[0]
    # FP32 x runs as TF32: only where cuBLAS rounds to TF32 itself (on H100: 2 <= m, TF32 allowed).
    if x.dtype == _FP32 and (m < 2 or torch.get_float32_matmul_precision() != "high"):
        return None
    key = (8 if m <= 8 else 16 if m <= 16 else 32, *w.shape, x.dtype, w.dtype)
    if key not in CONFIGS or not (x.is_contiguous() and w.is_contiguous()):
        return None
    if x.data_ptr() % 16 or w.data_ptr() % 16 or not _is_sm90(x.device.index):
        return None
    return key


@cache_once
def _kernel(key: tuple):
    return getattr(load_kernels(), _name(key, CONFIGS[key]))


def skinny_gemm(x: torch.Tensor, w: torch.Tensor, key: tuple) -> torch.Tensor:
    """``x @ w.T`` in w's dtype; ``key`` from `skinny_gemm_key`."""
    out = torch.empty((x.shape[0], w.shape[0]), dtype=w.dtype, device=x.device)
    _kernel(key)(x, w, out)
    return out
