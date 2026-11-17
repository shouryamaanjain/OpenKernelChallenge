"""One-shot runs of a dense-proj config for Nsight Compute: python proj_ncu_probe.py qkv 8 8,4,1,8"""
import sys

import torch

sys.path.insert(0, "/work/serving/rig/bench")
from proj_kernels import SHAPES, make_inputs  # noqa: E402

from sglang.kernels.ops.gemm import muse_spark_dense_proj as P  # noqa: E402

which, m, cfg = sys.argv[1], int(sys.argv[2]), tuple(int(v) for v in sys.argv[3].split(","))
n, k = SHAPES.get(which, (256, 8192))
wdt = torch.float32 if which.startswith("router") else torch.bfloat16
xdt = torch.float32 if which == "router8" else torch.bfloat16
bucket = next(b for b in (8, 16, 32) if m <= b)
key = (bucket, n, k, xdt, wdt)
mod = P._module(((key, cfg),))
fn = getattr(mod, P._name(key, cfg))
x, w = make_inputs("rand", m, n, k, seed=1, xdtype=xdt, wdtype=wdt)
out = torch.empty((m, n), dtype=wdt, device="cuda")
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
for _ in range(3):
    flush.zero_()
    fn(x, w, out)
torch.cuda.synchronize()
