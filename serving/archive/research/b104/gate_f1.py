#!/usr/bin/env python3
"""F1's row gate (the lead's rule: never slower where it is enabled): the JIT norm only up to _MAX_ROWS rows, the
largest row count at which every after-GEMM timing of rig/logs/pl99-f1-*.out (H100, 3 runs, H 4096 / 8192, with and
without weight) saved time; above it some runs were slower (2,048 / 8,192 rows at H 4096 by up to 1.1 us, pl96 -8.6
us once at 2,048). Same result either way: the op is bit-identical to torch's kernel.
    gate_f1.py TREE"""
import sys

P = f"{sys.argv[1].rstrip('/')}/python/sglang/kernels/ops/layernorm/muse_spark_rms_norm.py"
EDITS = [
    ("""_ALIGN_BYTES = 8
""",
     """_ALIGN_BYTES = 8
# Measured on H100 after a GEMM: faster up to here at H 4096 and 8192, not always above.
_MAX_ROWS = 1536
"""),
    ('''    """Whether ``F.rms_norm(x, (H,), weight, eps)`` runs the kernel this op reproduces."""
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 2
''',
     '''    """Whether ``F.rms_norm(x, (H,), weight, eps)`` runs the kernel this op reproduces,
    at a row count where this op is faster."""
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.shape[0] <= _MAX_ROWS
'''),
]
t = open(P).read()
for old, new in EDITS:
    if new in t:
        continue
    assert t.count(old) == 1, old[:60]
    t = t.replace(old, new)
open(P, "w").write(t)
print("gated")
