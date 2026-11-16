@@! 1-13
"""Per-pass expert lending for sequence-parallel prefill with rank-local experts.

A large SP prefill pass waits for the rank its routing loads most. Every rank holds a
layer's routes before its experts run, so the busiest ranks lend packed experts to the
idlest ones for this layer only: the borrower copies the expert's weights out of its
owner's tables, and the expert's routes are split between them by row index. Every
route is still computed once, by the same kernel on the same weights. Nothing is fitted
and no placement changes: the plan comes from the pass's own route counts, identical on
every rank.
"""

@@! 188-192
    """Give this rank what borrowing any expert of this layer takes: every rank's
    per-expert scales and packed tables (the peers' read through CUDA IPC). Collective;
    it runs while the weights load, so the scratch exists before the KV pool is sized."""

@@! 249-251
    """Start copying the borrowed experts' packed weights from their owners' tables
    into scratch slot ``j`` (loan ``j``) on the pull stream; returns the event that
    marks them there."""

@@! 278-283
    """The borrowed experts' outputs for the rows this rank took over, packed into
    ``num_slots`` slots (a host-known bound, so no size is read back): the slots' row
    indices and outputs, zeros past the last taken row."""
