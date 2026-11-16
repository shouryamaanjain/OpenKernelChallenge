"""Route bookkeeping of per-pass expert lending (see
``srt/layers/muse_spark/muse_spark_expert_lending.py``): the routes a donor stops
running, and the rows a borrower runs instead, packed for the expert kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# A lent expert's routes are split by row index modulo this: the kernels'
# kSplitUnits.
SPLIT_UNITS = 8
# Loans a rank takes part in per pass: the kernels' kMaxLent / kMaxBorrowed.
MAX_LENT_EXPERTS = 4
MAX_BORROWED_EXPERTS = 2
# An id no route has: an unused (expert, split) pair.
_NO_EXPERT = -2


def _flat_pairs(pairs: list[tuple[int, int]], count: int) -> list[int]:
    assert len(pairs) <= count
    padded = pairs + [(_NO_EXPERT, 0)] * (count - len(pairs))
    return [value for pair in padded for value in pair]


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_expert_lending",
        cuda_files=["muse_spark/expert_lending.cuh"],
        cuda_wrappers=[
            ("route_histogram", "muse_spark_route_histogram"),
            ("mask_lent_routes", "muse_spark_lent_routes_mask"),
            ("pack_borrowed_rows", "muse_spark_borrowed_rows_pack"),
        ],
    )


def load_kernels() -> None:
    """Compile and load the lending kernels. Their first use is inside a large
    prefill forward, which would otherwise wait for the compiler."""
    _jit_module()


def route_histogram(topk_ids: torch.Tensor, *, num_experts: int) -> torch.Tensor:
    """Routes of ``topk_ids`` int32 ``[rows, 8]`` per expert and row unit
    (``row % SPLIT_UNITS``): int32 ``[num_experts, SPLIT_UNITS]``."""
    histogram = torch.zeros(
        (num_experts, SPLIT_UNITS), dtype=torch.int32, device=topk_ids.device
    )
    _jit_module().route_histogram(topk_ids, histogram)
    return histogram


def mask_lent_routes(
    topk_ids: torch.Tensor, lent: list[tuple[int, int]]
) -> torch.Tensor:
    """``topk_ids`` int32 ``[rows, 8]`` with the routes lent away set to -1.

    ``lent`` holds up to ``MAX_LENT_EXPERTS`` ``(expert, split)`` pairs: the routes
    to ``expert`` of rows with ``row % SPLIT_UNITS < split`` go to its borrower.
    """
    out = torch.empty_like(topk_ids)
    _jit_module().mask_lent_routes(
        topk_ids, out, _flat_pairs(pairs=lent, count=MAX_LENT_EXPERTS)
    )
    return out


def pack_borrowed_rows(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    borrowed: list[tuple[int, int]],
    num_slots: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The rows with a route a borrower takes over, one slot per row, in row order.

    ``borrowed`` holds up to ``MAX_BORROWED_EXPERTS`` ``(expert, split)`` pairs: the
    borrower takes the routes to ``expert`` of rows with ``row % SPLIT_UNITS < split``,
    and pair ``j``'s expert is slot ``j`` of the borrowed tables. ``num_slots`` is an
    upper bound on the taken rows.

    Returns ``rows`` int64 ``[num_slots]`` (any row past the last taken one), ids int32
    ``[num_slots, 8]`` for the borrowed tables (``j`` in column ``j`` where the
    row's route of pair ``j`` is taken, -1 elsewhere) and weights fp32
    ``[num_slots, 8]`` (the taken routes' weights in the same columns).
    """
    device = topk_ids.device
    rows = torch.empty(num_slots, dtype=torch.int64, device=device)
    ids = torch.empty((num_slots, topk_ids.shape[1]), dtype=torch.int32, device=device)
    weights = torch.empty_like(ids, dtype=torch.float32)
    _jit_module().pack_borrowed_rows(
        topk_ids,
        topk_weights,
        rows,
        ids,
        weights,
        _flat_pairs(pairs=borrowed, count=MAX_BORROWED_EXPERTS),
    )
    return rows, ids, weights
