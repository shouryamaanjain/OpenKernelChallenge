"""Test-only CUDA entry point to return the production confidence numerically."""

import triton
import triton.language as tl
from sglang.kernels.ops.speculative.dflash import _walk_confidence


@triton.jit
def read_confidence(
    scores, output, STRIDES: tl.constexpr, K: tl.constexpr, STEPS: tl.constexpr
):
    b = tl.program_id(0)
    confidence, _ = _walk_confidence(scores, b, STRIDES, K, STEPS, 0, STEPS)
    tl.store(output + b, confidence)
