"""Old (snap-S1) and new (wt-g) plan_loans must give identical plans on the recorded routing; times both."""
import importlib.util, sys, time, types
import numpy as np

def load(path):
    src = open(path).read()
    # only the plan part: cut the module before the GPU pieces
    head = src[: src.index("class _Scratch")]
    head = head.replace("from sglang.kernels.ops.communication.all_reduce import IPCManager\n", "")
    head = head.replace("from sglang.kernels.ops.moe import muse_spark_expert_lending as lending_ops\n", "")
    head = head.replace("from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as experts_kernel\n", "")
    head = head.replace("from sglang.srt.runtime_context import get_parallel\n", "")
    head = head.replace("from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer, tensor_from_pointer\n", "")
    head = head.replace("import torch\n", "")
    head = head.replace("lending_ops.MAX_LENT_EXPERTS", "2")
    mod = types.ModuleType("m"); exec(compile(head, path, "exec"), mod.__dict__); return mod

old = load("/work/serving/snap-S1/python/sglang/srt/layers/muse_spark/muse_spark_expert_lending.py")
new = load("/work/serving/wt-g/python/sglang/srt/layers/muse_spark/muse_spark_expert_lending.py")
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
rng = np.random.default_rng(1)
same = n = 0; t_old = t_new = 0.0
for T in (16384, 8192, 4096):
    for _ in range(400):
        s = int(rng.integers(0, routes.shape[0] - T)); li = int(rng.integers(0, routes.shape[1]))
        counts = np.bincount(np.asarray(routes[s:s + T, li, :]).astype(np.int64).reshape(-1), minlength=256)
        t0 = time.perf_counter(); a = old.plan_loans(counts, num_ranks=8); t1 = time.perf_counter()
        b = new.plan_loans(counts, num_ranks=8); t2 = time.perf_counter()
        t_old += t1 - t0; t_new += t2 - t1; n += 1
        same += [(l.expert, l.donor, l.borrower, l.split) for l in a] == [(l.expert, l.donor, l.borrower, l.split) for l in b]
print(f"{same} / {n} plans identical; host time per plan {t_old / n * 1e6:.0f} -> {t_new / n * 1e6:.0f} us")
