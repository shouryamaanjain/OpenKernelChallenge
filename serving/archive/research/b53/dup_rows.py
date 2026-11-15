"""Lending v2 (wt-g plan_loans, CPU): how many borrowed routes share a row with another borrowed route of the same
borrower (the rows that appear twice in the packed slots and are summed twice by index_add_), and how many packed
slots are padding (num_slots = the hosted experts' full counts) on recorded routing at 8 ranks."""
import sys
import types

import numpy as np

src = open("/work/serving/wt-g/python/sglang/srt/layers/muse_spark/muse_spark_expert_lending.py").read()
head = src[: src.index("class _Scratch")]
for line in ("from sglang.kernels.ops.communication.all_reduce import IPCManager\n",
             "from sglang.kernels.ops.moe import muse_spark_expert_lending as lending_ops\n",
             "from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as experts_kernel\n",
             "from sglang.srt.runtime_context import get_parallel\n",
             "from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer, tensor_from_pointer\n",
             "import torch\n"):
    head = head.replace(line, "")
head = head.replace("lending_ops.MAX_LENT_EXPERTS", "4").replace("lending_ops.MAX_BORROWED_EXPERTS", "2")
mod = types.ModuleType("plan")
exec(compile(head, "plan", "exec"), mod.__dict__)
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
print("routes", routes.shape, routes.dtype)
rng = np.random.default_rng(0)
for T in (16384, 8192, 6144):
    taken = dup = slots = hosted2 = borrowers = 0
    for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 300):
        s = int(rng.integers(0, routes.shape[0] - T)); li = int(rng.integers(1, routes.shape[1]))
        ids = np.asarray(routes[s:s + T, li, :]).astype(np.int64)
        counts = np.bincount(ids.reshape(-1), minlength=256)
        loans = mod.plan_loans(counts, num_ranks=8)
        unit = np.arange(T) % 8
        for rank in range(8):
            mine = [l for l in loans if l.borrower == rank]
            if not mine:
                continue
            borrowers += 1
            hosted2 += len(mine) == 2
            per = [((ids == l.expert).any(1) & (unit < l.split)) for l in mine]
            taken += sum(int(p.sum()) for p in per)
            if len(per) == 2:
                dup += int((per[0] & per[1]).sum())
            slots += sum(int(counts[l.expert]) for l in mine)
    print(f"T={T}: borrowers {borrowers}, hosting 2: {hosted2} ({100 * hosted2 / max(borrowers, 1):.0f}%), "
          f"taken routes {taken}, rows counted twice {dup} ({100 * dup / max(taken, 1):.2f}% of taken routes), "
          f"padding slots {slots - taken} ({100 * (slots - taken) / max(slots, 1):.0f}% of num_slots)")
