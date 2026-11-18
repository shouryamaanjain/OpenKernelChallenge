#!/usr/bin/env python3
"""Condense the prose of F1's two new files in a PL9q12 tree (comments / docstrings only; the full derivation of the
bit-identity stays in research/b41/f1/NOTE.md). Prove with identity_check_q12.py.
    trim_f1.py TREE"""
import sys

CUH = "python/sglang/kernels/jit/csrc/muse_spark/rms_norm_torch_order.cuh"
PY = "python/sglang/kernels/ops/layernorm/muse_spark_rms_norm.py"
TRIMS = [
    (CUH,
     """/**
 * \\brief bf16 RMSNorm that is bit-identical to torch's fused CUDA `F.rms_norm`.
 *
 * Reproduces `vectorized_layer_norm_kernel<BFloat16, float, rms_norm=true>` of
 * aten/src/ATen/native/cuda/layer_norm_kernel.cu (torch 2.14.1, commit 5c48869),
 * which `F.rms_norm` reaches for bf16 input and bf16 (or no) weight when input,
 * output and weight are 8-byte aligned and the hidden size is a multiple of 4:
 *   one 128-thread CTA per row; thread t sums v * v over the 4-element chunks
 *   t, t + 128, t + 256, ... in element order (fused multiply-add); warp
 *   shuffle-down tree with offsets 16..1; cross-warp tree (w0 + w2) + (w1 + w3);
 *   ms = sum / H (IEEE division); rstd = rsqrtf(ms + eps);
 *   y = bf16_rn(w * (rstd * x)), or bf16_rn(rstd * x) without a weight.
 * Only the load schedule differs: every chunk of the row is loaded into registers
 * up front and the second pass reads registers instead of global memory.
 *
 * input:  [M, H] bf16, row-contiguous, 8-byte aligned.
 * weight: [H] bf16 or absent.
 * output: [M, H] bf16, row-contiguous, 8-byte aligned.
 */""",
     """/**
 * \\brief bf16 RMSNorm bit-identical to torch's fused CUDA `F.rms_norm`.
 *
 * Repeats `vectorized_layer_norm_kernel<BFloat16, float, rms_norm=true>` (aten/src/ATen/native/cuda/
 * layer_norm_kernel.cu, torch 2.14.1, 5c48869; F.rms_norm takes it for bf16 input with a bf16 or no weight, all
 * pointers 8-byte aligned, H % 4 == 0) operation for operation; only the loads differ: the row is read once, into
 * registers. input / output: [M, H] bf16, row-contiguous, 8-byte aligned; weight: [H] bf16 or absent.
 */"""),
    (CUH,
     """// torch launches dim3(32, num_threads() / 32) = (32, 4) threads with vec_size 4;
// these must not change, the summation order is derived from them.""",
     """// torch launches dim3(32, 4) threads with vec_size 4; the summation order follows from them."""),
    (CUH,
     """ * \\brief One row per CTA; see the file comment for the operation order.
 *
 * \\tparam kHidden""",
     """ * \\brief One row per CTA, torch's operation order.
 * \\tparam kHidden"""),
    (CUH,
     """  // torch's thrx = threadIdx.x + threadIdx.y * 32 is this linear index, and its
  // warp threadIdx.y is tid / 32.""",
     """  // torch's thrx = threadIdx.x + threadIdx.y * 32; its warp threadIdx.y = tid / 32."""),
    (CUH,
     """  // The input comes from the preceding kernel and the output buffer may still
  // be in use by it, so every input load and output store follows the wait.""",
     """  // The previous kernel writes the input and may still read the output buffer: loads and stores follow the wait."""),
    (CUH,
     """  // compute_stats: `sigma2 + val * val`, contracted to one FMA by nvcc's default
  // -fmad=true in torch's build; chunk-major, element-minor order.""",
     """  // torch's compute_stats: `sigma2 + val * val`, one FMA (nvcc's default -fmad=true); chunk-major, element-minor."""),
    (CUH,
     """/**
 * \\brief Validates the tensors and launches one CTA per row.
 *
 * \\tparam kHidden    Row length H, a multiple of 512.
 * \\tparam kHasWeight Whether a weight is passed; must match `weight.has_value()`.
 * \\tparam kUsePDL    Launch with programmatic dependent launch.
 */""",
     """/// \\brief Validates the tensors and launches one CTA per row (template arguments as the kernel's)."""),
    (CUH,
     """   * \\param weight [H] bf16 effective weight, or None.
   * \\param output [M, H] bf16 CUDA tensor, contiguous, 8-byte aligned.""",
     """   * \\param weight [H] bf16 effective weight, or None; present iff kHasWeight.
   * \\param output Like input."""),
    (CUH,
     """    // torch takes the vectorized kernel only when every pointer is aligned to
    // vec_size * sizeof(bf16) = 8 bytes; the caller falls back to torch otherwise.""",
     """    // torch's vectorized kernel needs vec_size * sizeof(bf16) = 8-byte pointers; callers fall back to torch."""),
    (PY,
     '''"""bf16 RMSNorm bit-identical to torch's fused CUDA ``F.rms_norm``, with faster loads.

``F.rms_norm`` on a bf16 CUDA input with a bf16 (or no) weight runs torch's
``vectorized_layer_norm_kernel`` when every pointer is 8-byte aligned. At decode
sizes that kernel is latency bound: each thread walks its eight (H 4096) or
sixteen (H 8192) chunks one dependent load at a time, then reads the row again.
``rms_norm_torch_order`` repeats its arithmetic operation for operation (see
``muse_spark/rms_norm_torch_order.cuh``) with all loads issued up front, so
callers may swap it in wherever ``can_use_rms_norm_torch_order`` holds.
"""''',
     '''"""bf16 RMSNorm bit-identical to torch's fused CUDA ``F.rms_norm``, with faster loads.

Torch's ``vectorized_layer_norm_kernel`` is latency bound at decode sizes (one dependent
load per chunk, then a second read of the row); this op repeats its arithmetic with all
loads up front, wherever ``can_use_rms_norm_torch_order`` holds.
"""'''),
    (PY,
     '''    """``F.rms_norm(x, (H,), weight, eps)`` for 2-D bf16 ``x``, bit for bit.

    Only valid where :func:`can_use_rms_norm_torch_order` holds; the C++ launcher
    rejects other shapes, dtypes and misaligned pointers.
    """''',
     '''    """``F.rms_norm(x, (H,), weight, eps)`` bit for bit where `can_use_rms_norm_torch_order`
    holds; the C++ launcher rejects other shapes, dtypes and misaligned pointers."""'''),
]


def main():
    tree = sys.argv[1].rstrip("/")
    saved = 0
    for rel, old, new in TRIMS:
        path = f"{tree}/{rel}"
        text = open(path).read()
        if text.count(new) == 1 and old not in text:
            continue  # applied already
        assert text.count(old) == 1, (rel, old[:50], text.count(old))
        limit = 120 if rel.endswith(".cuh") else 92
        assert all(len(x) <= limit for x in new.split("\n")), (rel, new[:50])
        open(path, "w").write(text.replace(old, new))
        saved += len(old) - len(new)
    print(f"saved {saved} B")


if __name__ == "__main__":
    main()
