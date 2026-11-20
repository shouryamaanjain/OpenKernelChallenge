"""Run every router-logits instantiation over its m range once (for compute-sanitizer memcheck / racecheck)."""
import sys

import torch

sys.path.insert(0, "/work/serving/rig/bench")
from proj_kernels import K, N, make_inputs  # noqa: E402

from sglang.kernels.ops.gemm import muse_spark_router_logits as R  # noqa: E402

torch.set_float32_matmul_precision("high")
n_calls = 0
for m in list(range(2, 9)) + list(range(1, 33)):
    xdt = torch.float32 if n_calls < 7 else torch.bfloat16
    for n in (N, 128, 512):
        x, w = make_inputs("rand", m, n, K, seed=m, xdtype=xdt)
        key = R.router_logits_key(x, w)
        assert key is not None, (m, n, xdt)
        R.router_logits(x, w, key)
    n_calls += 1
torch.cuda.synchronize()
print("calls ok", n_calls)
