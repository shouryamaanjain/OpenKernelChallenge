"""Per-pass expert lending for sequence-parallel prefill with rank-local experts.

In a large SP prefill pass every rank runs its own experts over the whole
sequence, and the layer waits for the rank that the routing loads most. Before a
layer's experts run, every rank already holds the layer's routes, so the busiest
ranks lend packed experts to the idlest ones for this layer only: the borrower
copies the lent expert's weights out of its owner's tables, and the expert's
routes are split between owner and borrower by row index. Every route is still
computed once, by the same kernel on the same weights; only the rank whose
partial sum it joins changes.
Nothing is fitted and no placement changes: the plan comes from the pass's own
route counts, which are identical on every rank.
"""

from __future__ import annotations

import functools
from bisect import bisect_left
from typing import Optional

import msgspec
import numpy as np
import torch

from sglang.kernels.ops.communication.all_reduce import IPCManager
from sglang.kernels.ops.moe import muse_spark_expert_lending as lending_ops
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as experts_kernel
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer, tensor_from_pointer

_SPLIT_UNITS = lending_ops.SPLIT_UNITS
# Arbitrary; twice what one donor may lend.
_MAX_LOANS = 8
# One mask call drops a donor's lent routes, and one extra kernel call runs a
# borrower's borrowed experts.
_MAX_LENT_PER_RANK = lending_ops.MAX_LENT_EXPERTS
_MAX_BORROWED_PER_RANK = lending_ops.MAX_BORROWED_EXPERTS
# A loan copies an expert's weights and adds a kernel call on the borrower.
_MIN_MOVED_ROUTES = 512
# The borrowed call's fixed cost (about 0.1 ms on an H100), in routes of expert
# work; a borrower pays it once however many experts it hosts.
_BORROWED_CALL_ROUTES = 512
# Kernel LAUNCH_FILL_ROWS: a rank's own call opens a new launch past this many rows.
_LAUNCH_ROWS = experts_kernel.LAUNCH_FILL_ROWS
# A launch re-streams the weights of every expert its rows touch: about 0.26 ms on
# an H100 (~1,450 routes), less on an H200; any value in 700..2,200 plans the same.
_LAUNCH_ROUTES = 1024


def _own_call_load(routes: int) -> int:
    return routes + _LAUNCH_ROUTES * -(-routes // _LAUNCH_ROWS)


class Loan(msgspec.Struct, frozen=True):
    expert: int  # physical expert id
    donor: int  # rank that owns it
    borrower: int  # rank that takes over part of its routes
    # Rows with index % _SPLIT_UNITS below this go to the borrower.
    split: int
    routes: int  # routes the borrower takes over


def plan_loans(counts: np.ndarray, *, num_ranks: int) -> list[Loan]:
    """Loans for one layer from its routes per physical expert and row unit
    (``[num_experts, _SPLIT_UNITS]``).

    Greedy, in integers so every rank derives the same plan: the busiest rank that
    may still lend gives the idlest rank that may still borrow the expert and split
    that lower the larger of their two new loads most. A rank's load counts its own
    call's launches. A loan never moves load uphill.
    """
    # Plain ints: this runs on the host while the expert inputs are in flight.
    # taken[rank][local][split - 1]: the routes a split moves to the borrower.
    taken = counts.reshape(num_ranks, -1, _SPLIT_UNITS).cumsum(axis=2).tolist()
    experts_per_rank = len(taken[0])
    own = [sum(expert[-1] for expert in rank) for rank in taken]
    # Borrowed routes plus the borrowed call's charge.
    borrowed = [0] * num_ranks
    load = [_own_call_load(routes) for routes in own]
    lends = [0] * num_ranks
    hosts = [0] * num_ranks
    lent: set[int] = set()
    loans: list[Loan] = []
    for _ in range(_MAX_LOANS):
        donors = [rank for rank in range(num_ranks) if lends[rank] < _MAX_LENT_PER_RANK]
        if not donors:
            break
        donor = max(donors, key=lambda rank: (load[rank], -rank))
        borrowers = [
            rank
            for rank in range(num_ranks)
            if hosts[rank] < _MAX_BORROWED_PER_RANK and rank != donor
        ]
        if not borrowers:
            break
        borrower = min(borrowers, key=lambda rank: (load[rank], rank))
        # Twice the routes to move, once the borrower has paid for its extra call.
        charge = 0 if hosts[borrower] else _BORROWED_CALL_ROUTES
        gap = load[donor] - load[borrower] - charge
        # Moving at least the routes of the donor's last launch saves that launch.
        last_launch = own[donor] - _LAUNCH_ROWS * ((own[donor] - 1) // _LAUNCH_ROWS)
        best: Optional[tuple[int, int, int, int, int, int]] = None
        for local, by_split in enumerate(taken[donor]):
            expert = donor * experts_per_rank + local
            count = by_split[-1]
            if count == 0 or expert in lent:
                continue
            # The split that fits evenly spread routes, and the smallest that saves
            # the donor's last launch; their exact routes decide.
            even = min(_SPLIT_UNITS, (_SPLIT_UNITS * gap + count) // (2 * count))
            cut = bisect_left(by_split, last_launch) + 1
            for split in (even, cut) if cut != even else (even,):
                if split <= 0 or split > _SPLIT_UNITS:
                    continue
                moved = by_split[split - 1]
                if moved < _MIN_MOVED_ROUTES:
                    continue
                donor_load = _own_call_load(own[donor] - moved) + borrowed[donor]
                borrower_load = load[borrower] + moved + charge
                peak = max(donor_load, borrower_load)
                if peak < load[donor] and (best is None or peak < best[0]):
                    best = (peak, expert, split, moved, donor_load, borrower_load)
        if best is None:
            break
        _, expert, split, moved, donor_load, borrower_load = best
        loans.append(
            Loan(
                expert=expert,
                donor=donor,
                borrower=borrower,
                split=split,
                routes=moved,
            )
        )
        lent.add(expert)
        lends[donor] += 1
        hosts[borrower] += 1
        own[donor] -= moved
        borrowed[borrower] += moved + charge
        load[donor] = donor_load
        load[borrower] = borrower_load
    return loans


class _Scratch(msgspec.Struct):
    # Tables in the experts' own layout; the first slots hold the borrowed experts.
    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor
    # Reads the route counts back without waiting for later main-stream work.
    readback: torch.cuda.Stream
    # Copies a borrowed expert in while the main stream runs this rank's own.
    pull: torch.cuda.Stream


@functools.cache
def _scratch(device_index: int, w13_shape: tuple[int, ...], w2_shape: tuple[int, ...]):
    device = torch.device("cuda", device_index)
    slots = w13_shape[0]
    return _Scratch(
        w13=torch.empty(w13_shape, dtype=torch.uint8, device=device),
        w2=torch.empty(w2_shape, dtype=torch.uint8, device=device),
        w13_scale=torch.ones(slots, dtype=torch.float32, device=device),
        w2_scale=torch.ones(slots, dtype=torch.float32, device=device),
        readback=torch.cuda.Stream(device=device),
        pull=torch.cuda.Stream(device=device),
    )


def scratch_for(experts) -> _Scratch:
    return _scratch(
        experts.experts_w13.device.index,
        tuple(experts.experts_w13.shape),
        tuple(experts.experts_w2.shape),
    )


class PendingCounts(msgspec.Struct):
    counts: torch.Tensor
    ready: torch.cuda.Event


def count_routes(topk_ids: torch.Tensor, num_experts: int) -> PendingCounts:
    """Start counting a layer's routes (``topk_ids`` int32 ``[rows, 8]``) per
    physical expert and row unit; `read_counts` fetches them. Work issued on the
    calling stream in between does not delay the fetch."""
    counts = lending_ops.route_histogram(topk_ids, num_experts=num_experts)
    return PendingCounts(
        counts=counts, ready=torch.cuda.current_stream().record_event()
    )


def read_counts(pending: PendingCounts, readback: torch.cuda.Stream) -> np.ndarray:
    readback.wait_event(pending.ready)
    with torch.cuda.stream(readback):
        return pending.counts.cpu().numpy()


@functools.cache
def _ipc_manager() -> IPCManager:
    # Destroying it unmaps every peer's tables, so it lives as long as the process.
    return IPCManager()


@torch.no_grad()
def prepare(experts) -> None:
    """Give this rank what borrowing any expert of this layer takes: every rank's
    per-expert scales, by physical expert id, and every rank's packed tables,
    the peers' read in place through CUDA IPC mappings. A collective call; it
    runs while the weights load, so the scratch is there before the KV pool is
    sized."""
    tp_group = get_parallel().tp_group
    tables = [experts.experts_w13.data, experts.experts_w2.data]
    pointers = [table.data_ptr() for table in tables]
    if any(is_vmm_pointer(pointer) for pointer in pointers):
        raise RuntimeError(
            "--layernorm-sp-lend-experts reads the peers' expert weights through "
            "CUDA IPC, which expandable_segments allocations do not support"
        )
    manager = _ipc_manager()
    local = (
        [
            (list(handle), int(offset))
            for handle, offset in manager.batch_get_handles(pointers)
        ],
        experts.experts_w13_scale.tolist(),
        experts.experts_w2_scale.tolist(),
    )
    gathered = [None] * tp_group.world_size
    torch.distributed.all_gather_object(gathered, local, group=tp_group.cpu_group)
    peers = []
    for rank, (handles, _, _) in enumerate(gathered):
        if rank == tp_group.rank_in_group:
            peers.append(tables)
            continue
        peers.append(
            [
                tensor_from_pointer(
                    pointer,
                    table.numel() * table.element_size(),
                    shape=tuple(table.shape),
                    dtype=table.dtype,
                    device_id=table.device.index,
                )
                for pointer, table in zip(manager.batch_open_handles(handles), tables)
            ]
        )
    experts.experts_w13_peers = [w13 for w13, _ in peers]
    experts.experts_w2_peers = [w2 for _, w2 in peers]
    scale = experts.experts_w13_scale
    experts.experts_w13_scale_all = scale.new_tensor(
        [value for _, w13_scale, _ in gathered for value in w13_scale]
    )
    experts.experts_w2_scale_all = scale.new_tensor(
        [value for _, _, w2_scale in gathered for value in w2_scale]
    )
    scratch = scratch_for(experts)
    # Read every peer table once: peer access to a mapping is set up at its first
    # use, which is otherwise the first loan from that rank.
    for rank, (w13, w2) in enumerate(peers):
        if rank != tp_group.rank_in_group:
            scratch.w13[0, 0, 0].copy_(w13[0, 0, 0])
            scratch.w2[0, 0, 0].copy_(w2[0, 0, 0])
    lending_ops.load_kernels()


def _pull(borrowed: list[Loan], *, experts, scratch: _Scratch) -> torch.cuda.Event:
    """Start copying the borrowed experts' packed weights from their owners' tables
    into the first slots of the scratch tables, loan ``j`` into slot ``j``, beside
    the calling stream's work. Returns the event that marks them there."""
    experts_per_rank = experts.experts_w13.shape[0]
    # Behind everything issued so far: the last borrowed call no longer reads the
    # tables, and the copies do not share the links with the expert-input gather.
    scratch.pull.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(scratch.pull):
        for slot, loan in enumerate(borrowed):
            local = loan.expert - loan.donor * experts_per_rank
            scratch.w13[slot].copy_(experts.experts_w13_peers[loan.donor][local])
            scratch.w2[slot].copy_(experts.experts_w2_peers[loan.donor][local])
        arrived = scratch.pull.record_event()
    for slot, loan in enumerate(borrowed):
        scratch.w13_scale[slot] = experts.experts_w13_scale_all[loan.expert]
        scratch.w2_scale[slot] = experts.experts_w2_scale_all[loan.expert]
    return arrived


def _borrowed_outputs(
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    borrowed: list[Loan],
    num_slots: int,
    scratch: _Scratch,
    post_norm_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The borrowed experts' outputs for the rows with a route this rank took over.

    The rows are packed into ``num_slots`` slots, a host-known bound on their
    number, so no size is read back: returns the slots' row indices and their
    outputs, zeros in the slots past the last taken row.
    """
    rows, ids, weights = lending_ops.pack_borrowed_rows(
        topk_ids,
        topk_weights,
        borrowed=[(loan.expert, loan.split) for loan in borrowed],
        num_slots=num_slots,
    )
    outputs = experts_kernel.muse_spark_nvfp4_experts(
        hidden_states=hidden_states.index_select(0, rows),
        topk_ids=ids,
        topk_weights=weights,
        w13=scratch.w13,
        w2=scratch.w2,
        w13_scale=scratch.w13_scale,
        w2_scale=scratch.w2_scale,
        post_norm_weight=post_norm_weight,
        local_start=0,
    )
    return rows, outputs


def run_experts(
    *,
    experts,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    post_norm_weight: torch.Tensor,
    loans: list[Loan],
) -> torch.Tensor:
    """This rank's partial sums over ``hidden_states`` ``[rows, hidden]`` with the
    loans applied: its own experts minus the routes it lent, plus the routes it
    took over on borrowed experts."""
    rank = get_parallel().tp_group.rank_in_group
    scratch = scratch_for(experts)
    borrowed = [loan for loan in loans if loan.borrower == rank]
    arrived = _pull(borrowed, experts=experts, scratch=scratch) if borrowed else None
    hidden_states = hidden_states.contiguous()
    topk_weights = topk_scores.to(torch.float32).contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    lent = [(loan.expert, loan.split) for loan in loans if loan.donor == rank]
    own_ids = lending_ops.mask_lent_routes(ids, lent) if lent else ids
    partial = experts_kernel.muse_spark_nvfp4_experts(
        hidden_states=hidden_states,
        topk_ids=own_ids,
        topk_weights=topk_weights,
        w13=experts.experts_w13,
        w2=experts.experts_w2,
        w13_scale=experts.experts_w13_scale,
        w2_scale=experts.experts_w2_scale,
        post_norm_weight=post_norm_weight,
        local_start=experts.local_expert_offset,
    )
    if not borrowed:
        return partial
    main = torch.cuda.current_stream()
    main.wait_event(arrived)
    rows, outputs = _borrowed_outputs(
        hidden_states=hidden_states,
        topk_ids=ids,
        topk_weights=topk_weights,
        borrowed=borrowed,
        # Exact with one loan; rows holding both borrowed experts take one slot.
        num_slots=sum(loan.routes for loan in borrowed),
        scratch=scratch,
        post_norm_weight=post_norm_weight,
    )
    # Slots past the last taken row add zeros.
    return partial.index_add_(0, rows, outputs)
