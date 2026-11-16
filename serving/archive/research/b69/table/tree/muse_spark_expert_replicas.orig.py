"""Replicas of other ranks' most routed experts, for calls of a few tokens.

With rank-local experts a layer waits for the rank its routing loads most, and
in a decode step that is the rank with the most routed experts: each one is a
pass over its weights. Every rank therefore keeps a few rows after its own
experts and fills them once, at the layer's first lending pass, with copies of
the experts that pass routed most. The expert kernel then moves a routed expert
to the rank holding its copy whenever that rank would otherwise compute fewer
experts than the owner.
The moves follow from the call's routing and the table alone, which are the same
on every rank: every route is still computed once, by the same kernel on the
same weights; only the rank whose partial sum it joins changes.
"""

from __future__ import annotations

import msgspec
import numpy as np
import torch

from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as experts_kernel
from sglang.srt.runtime_context import get_parallel

_LOCAL_EXPERTS = experts_kernel.NUM_LOCAL_EXPERTS


class ExpertReplicas(msgspec.Struct):
    # The rank's packed experts, then the replica rows; the layer's own tables
    # are views of the first rows.
    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor
    # The kernel's replica table: empty until the rows are filled.
    table: torch.Tensor
    filled: bool = False


def allocate(
    *,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> ExpertReplicas:
    """``w13`` / ``w2`` packed with spare rows, and the local experts' scales."""
    rows = w13.shape[0] - _LOCAL_EXPERTS
    return ExpertReplicas(
        w13=w13,
        w2=w2,
        w13_scale=torch.cat([w13_scale, w13_scale.new_ones(rows)]),
        w2_scale=torch.cat([w2_scale, w2_scale.new_ones(rows)]),
        table=torch.zeros(
            experts_kernel.REPLICA_TABLE_INTS, dtype=torch.int32, device=w13.device
        ),
    )


def plan_replicas(
    routes: list[int], *, num_ranks: int, rows: int
) -> list[tuple[int, int, int]]:
    """``(expert, host rank, bank row)`` of every replica, most routed expert first,
    from the routes per physical expert. Hosts are dealt in turn, skipping an
    expert's owner and ranks whose rows are taken."""
    plan: list[tuple[int, int, int]] = []
    taken = [0] * num_ranks
    turn = 0
    for expert in sorted(
        range(len(routes)), key=lambda expert: (-routes[expert], expert)
    ):
        if len(plan) == num_ranks * rows:
            break
        for _ in range(num_ranks):
            host = turn % num_ranks
            turn += 1
            if taken[host] < rows and host != expert // _LOCAL_EXPERTS:
                plan.append((expert, host, _LOCAL_EXPERTS + taken[host]))
                taken[host] += 1
                break
    return plan


@torch.no_grad()
def fill(experts, counts: np.ndarray) -> None:
    """Fill this rank's replica rows and publish the layer's table, from a pass's
    routes per physical expert (``[num_experts, ...]``, the same on every rank).
    The copies read the owners' tables in place, as lending does."""
    replicas = experts.replicas
    tp_group = get_parallel().tp_group
    plan = plan_replicas(
        counts.reshape(counts.shape[0], -1).sum(axis=1).tolist(),
        num_ranks=tp_group.world_size,
        rows=replicas.w13.shape[0] - _LOCAL_EXPERTS,
    )
    for expert, host, row in plan:
        if host == tp_group.rank_in_group:
            owner, local = divmod(expert, _LOCAL_EXPERTS)
            replicas.w13[row].copy_(experts.experts_w13_peers[owner][local])
            replicas.w2[row].copy_(experts.experts_w2_peers[owner][local])
            replicas.w13_scale[row] = experts.experts_w13_scale_all[expert]
            replicas.w2_scale[row] = experts.experts_w2_scale_all[expert]
    entries = [len(plan)]
    entries += [expert | host << 8 | row << 16 for expert, host, row in plan]
    # Behind the copies in stream order: a call reads the table and the rows together.
    replicas.table[: len(entries)] = torch.tensor(entries, dtype=torch.int32)
    replicas.filled = True
