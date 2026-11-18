#!/usr/bin/env python3
"""compute-sanitizer memcheck cases for the JIT RMSNorm of PL9q12 (run inside okc-serve with PYTHONPATH=TREE/python):
    compute-sanitizer --tool memcheck python f1_sanitize.py
Every shape the op's predicate admits at its edges: H 4096 / 8192 (and 512, the granule), weight / no weight, rows 1,
8, 31, 32, 255, 256, 1536; each result compared bit for bit with torch's F.rms_norm."""
import torch
import torch.nn.functional as F

from sglang.kernels.ops.layernorm.muse_spark_rms_norm import (
    can_use_rms_norm_torch_order,
    rms_norm_torch_order,
)

torch.manual_seed(0)
dev = torch.device("cuda")
bad = 0
n = 0
for hidden in (512, 4096, 8192):
    weight = torch.randn(hidden, device=dev).to(torch.bfloat16)
    for rows in (1, 8, 31, 32, 255, 256, 1536):
        x = (torch.randn(rows, hidden, device=dev) * 3).to(torch.bfloat16)
        for w in (weight, None):
            assert can_use_rms_norm_torch_order(x, w), (rows, hidden, w is not None)
            out = rms_norm_torch_order(x, weight=w, eps=1e-6)
            ref = F.rms_norm(x, (hidden,), w, 1e-6)
            torch.cuda.synchronize()
            n += 1
            if not torch.equal(out.view(torch.int16), ref.view(torch.int16)):
                bad += 1
                print("MISMATCH", rows, hidden, w is not None)
# the gate: one row past it must be refused by the predicate
x = torch.zeros(1537, 4096, device=dev, dtype=torch.bfloat16)
print("predicate past the gate:", can_use_rms_norm_torch_order(x, None))
print(f"cases {n}, mismatches {bad}")
