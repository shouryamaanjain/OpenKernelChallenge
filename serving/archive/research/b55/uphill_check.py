"""snap-V2's plan_loans (exact moved routes, split guessed from the count) on recorded routing in shard order: how often
a loan moves more than the gap (borrower ends above the donor's old load, i.e. uphill), and whether the busiest rank
ever ends busier than before. Imports only the plan part of the V2 module (CPU)."""
import types

import numpy as np

src = open("/work/serving/snap-V2/python/sglang/srt/layers/muse_spark/muse_spark_expert_lending.py").read()
head = src[: src.index("class _Scratch")]
for line in ("from sglang.kernels.ops.communication.all_reduce import IPCManager\n",
             "from sglang.kernels.ops.moe import muse_spark_expert_lending as lending_ops\n",
             "from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as experts_kernel\n",
             "from sglang.srt.runtime_context import get_parallel\n",
             "from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer, tensor_from_pointer\n",
             "import torch\n"):
    head = head.replace(line, "")
head = (head.replace("lending_ops.SPLIT_UNITS", "8").replace("lending_ops.MAX_LENT_EXPERTS", "4")
        .replace("lending_ops.MAX_BORROWED_EXPERTS", "2"))
mod = types.ModuleType("plan")
exec(compile(head, "plan", "exec"), mod.__dict__)
R, PER = 8, 32
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
rng = np.random.default_rng(1)


def shard_order(T, parts):
    rows = T // (parts * R)
    g = np.arange(T)
    r, rem = g // (T // R), g % (T // R)
    return (rem // rows) * (T // parts) + r * rows + rem % rows


for T, parts in ((16384, 4), (8192, 2), (6144, 1), (5120, 1)):
    tok = shard_order(T, parts)
    unit = np.arange(T) % 8
    loans_n = over_gap = worse = 0
    worst = 0
    for _ in range(400):
        s0 = int(rng.integers(0, routes.shape[0] - T)); li = int(rng.integers(1, 61))
        ids = np.asarray(routes[s0:s0 + T, li, :]).astype(np.int64)[tok]
        hist = np.bincount((ids * 8 + unit[:, None]).reshape(-1), minlength=256 * 8).reshape(256, 8).astype(np.int32)
        loans = mod.plan_loans(hist, num_ranks=R)
        load = hist.reshape(R, PER, 8).sum((1, 2)).astype(np.int64)
        before = load.max()
        for l in loans:
            loans_n += 1
            gap_now = load[l.donor] - load[l.borrower]
            if l.routes > gap_now:
                over_gap += 1
                worst = max(worst, l.routes - gap_now)
            load[l.donor] -= l.routes
            load[l.borrower] += l.routes
        worse += load.max() > before
    print(f"T={T}: {loans_n} loans; moved > donor-borrower gap (uphill): {over_gap} (worst by {worst} routes); "
          f"layer-passes whose busiest rank got busier: {worse} of 400")
