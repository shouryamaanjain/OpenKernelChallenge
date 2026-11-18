"""The lending route kernels against torch references (rig-only, single GPU; trees with lending v2).

    cd /tmp && PYTHONPATH=/work/serving/wt-g/python python /work/serving/rig/tests/lending_ops_check.py
route_histogram: routes per (expert, row % 8).
mask_lent_routes: ids with the lent routes set to -1, for one to four loans.
pack_borrowed_rows: the rows with a taken route of one or two borrowed experts, one slot per row, in row order,
slots past them defaulted; loan j's route sits in column j with its weight.
Row counts 1 .. 20,000, splits 0 .. 8, slot counts exact and larger, experts with no route, rows holding both
borrowed experts.
"""
import sys

import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_expert_lending as ops  # noqa: E402

dev = torch.device("cuda", 0)
g = torch.Generator(device="cpu").manual_seed(0)
checks = fails = 0


def routes(rows, experts=256):
    # 8 distinct experts per row; few experts, so pairs of them share rows often
    ids = torch.stack([torch.randperm(experts, generator=g)[:8] for _ in range(min(rows, 512))])
    ids = ids.repeat((rows + 511) // 512, 1)[:rows]
    perm = torch.randperm(rows, generator=g)
    return ids[perm].to(dev, torch.int32).contiguous(), torch.rand((rows, 8), generator=g).to(dev).contiguous()


for rows in (1, 7, 8, 9, 255, 256, 257, 1000, 4096, 16384, 20000):
    for experts in (256, 16):
        ids, weights = routes(rows, experts)
        unit = (torch.arange(rows, device=dev) % 8).view(rows, 1)
        cand = [int(ids[0, k]) for k in (0, 5, 2, 7)]
        hist = ops.route_histogram(ids, num_experts=experts)
        want = torch.bincount((ids.long() * 8 + unit).reshape(-1), minlength=experts * 8).reshape(experts, 8)
        checks += 1
        fails += not torch.equal(hist.long(), want)
        for splits in ((8, 0, 3, 1), (3, 5, 8, 8), (1, 8, 0, 0), (0, 0, 0, 0), (8, 8, 8, 8)):
            for n in (1, 2, 3, 4):
                lent = list(zip(cand[:n], splits[:n]))
                ref = ids.clone()
                for e, s in lent:
                    ref = ref.masked_fill((ids == e) & (unit < s), -1)
                out = ops.mask_lent_routes(ids, lent)
                checks += 1
                fails += not torch.equal(out, ref)
            for borrowed in ([(cand[0], splits[0])], [(cand[1], splits[1])], [(999, 8)],
                             [(cand[0], splits[0]), (cand[1], splits[1])], [(cand[2], splits[2]), (999, 8)],
                             [(999, 8), (cand[3], splits[3])]):
                # taken[row, loan], and the weight of that route
                taken = torch.stack([((ids == e) & (unit < s)).any(1) for e, s in borrowed], dim=1)
                route_w = torch.stack([(weights * ((ids == e) & (unit < s))).sum(1) for e, s in borrowed], dim=1)
                want_rows = taken.any(1).nonzero().flatten()
                m = want_rows.numel()
                n = len(borrowed)
                want_ids = torch.full((m, 8), -1, dtype=torch.int32, device=dev)
                want_ids[:, :n] = torch.where(taken[want_rows], torch.arange(n, device=dev, dtype=torch.int32), -1)
                want_w = torch.zeros((m, 8), device=dev)
                want_w[:, :n] = route_w[want_rows] * taken[want_rows]
                bound = int(taken.sum())
                for slots in sorted({m, m + 1, m + 37, bound} - {0}):
                    r, pi, pw = ops.pack_borrowed_rows(ids, weights, borrowed=borrowed, num_slots=slots)
                    # slots past the taken rows name rows 0, 1, 2, ... (they add zeros)
                    ok = torch.equal(r[:m], want_rows) and torch.equal(r[m:], torch.arange(slots - m, device=dev).clamp(max=rows - 1))
                    ok &= torch.equal(pi[:m], want_ids) and bool((pi[m:] == -1).all())
                    ok &= torch.equal(pw[:m], want_w) and bool((pw[m:] == 0).all())
                    checks += 1
                    fails += not ok
                    if not ok and fails <= 5:
                        print(f"FAIL pack rows {rows} experts {experts} borrowed {borrowed} slots {slots} taken rows {m}")
print(f"RESULT: {checks} comparisons, {fails} failures")
