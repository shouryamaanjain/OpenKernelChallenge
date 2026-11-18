#!/usr/bin/env python3
"""Condense multi-line docstrings of a PL9q11 tree (patch room under the 400,000 B limit; model: b95/trim_docs.py).
    trim_docs_q11.py TREE [--check REFERENCE_TREE]
Only prose changes: --check compares every touched file's AST (docstrings removed) with the reference tree's.
Python comments are not in the AST, so the check covers them by construction."""
import ast
import sys

OPS = "python/sglang/kernels/ops"
LAY = "python/sglang/srt/layers"
TRIMS = [
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''    """Weighted sum of the post-normed outputs of the local experts each token routes to.

    ``hidden_states`` is bf16 ``[tokens, 4096]`` after the pre-expert norm, ``topk_ids``
    int32 ``[tokens, 8]`` global expert ids, ``topk_weights`` fp32 ``[tokens, 8]``. The
    local experts are ``local_start .. local_start + 31``; ``w13`` / ``w2`` come from
    `pack_muse_spark_nvfp4_experts`, ``w13_scale`` / ``w2_scale`` are fp32 ``[bank rows]``
    (32, plus any replica rows) holding 128 x the BF16 global scales, ``post_norm_weight``
    fp32 ``[4096]``. Tokens without a local expert get zeros.

    The banks may hold up to `MAX_REPLICA_ROWS` more rows, copies of other ranks' experts
    listed in ``replica_table``: int32 ``[REPLICA_TABLE_INTS]``, the entry count, then
    ``id | host rank << 8 | bank row << 16`` for all ranks, most popular first. In a call
    of at most 1,024 tokens a routed entry moves from its owner to its host when that
    leaves the host with fewer experts than the owner had; every rank must pass the same
    table, and an entry's host is never its owner.
    """''',
     '''    """Weighted sum of the post-normed outputs of the local experts each token routes to.

    ``hidden_states`` bf16 ``[tokens, 4096]`` (pre-expert normed), ``topk_ids`` int32 /
    ``topk_weights`` fp32 ``[tokens, 8]`` (global ids), local experts ``local_start ..
    local_start + 31``, ``w13`` / ``w2`` from `pack_muse_spark_nvfp4_experts`, scales
    fp32 ``[bank rows]`` (32 + replica rows) of 128 x the BF16 global scales,
    ``post_norm_weight`` fp32 ``[4096]``. Tokens without a local expert get zeros.

    Up to `MAX_REPLICA_ROWS` more bank rows copy other ranks' experts listed in
    ``replica_table`` (int32 ``[REPLICA_TABLE_INTS]``: the count, then every rank's ``id |
    host rank << 8 | bank row << 16``, most popular first; the same on every rank, a host
    never the owner). In calls of <= 1,024 tokens a routed entry moves to its host when
    that leaves the host fewer experts than the owner had.
    """'''),
    (f"{OPS}/moe/muse_spark_expert_lending.py",
     '''    """The rows with a route a borrower takes over, one slot per row, in row order.

    ``borrowed`` holds up to ``MAX_BORROWED_EXPERTS`` ``(expert, split)`` pairs: the
    borrower takes the routes to ``expert`` of rows with ``row % SPLIT_UNITS < split``,
    and pair ``j``'s expert is slot ``j`` of the borrowed tables. ``num_slots`` is an
    upper bound on the taken rows.

    Returns ``rows`` int64 ``[num_slots]`` (any row past the last taken one), ids int32
    ``[num_slots, 8]`` for the borrowed tables (``j`` in column ``j`` where the
    row's route of pair ``j`` is taken, -1 elsewhere) and weights fp32
    ``[num_slots, 8]`` (the taken routes' weights in the same columns).
    """''',
     '''    """The rows with a route a borrower takes over, one slot per row, in row order.

    ``borrowed``: up to ``MAX_BORROWED_EXPERTS`` ``(expert, split)`` pairs; the borrower
    takes the routes to ``expert`` of rows with ``row % SPLIT_UNITS < split``; pair ``j``'s
    expert is slot ``j`` of the borrowed tables. ``num_slots`` bounds the taken rows.

    Returns ``rows`` int64 ``[num_slots]`` (any row past the last taken one), ids int32
    ``[num_slots, 8]`` (``j`` in column ``j`` where the row's route of pair ``j`` is taken,
    else -1) and weights fp32 ``[num_slots, 8]`` (those routes' weights).
    """'''),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     '''    ``qkv`` is bf16 ``[8 B, (16 Hkv + 2 Hkv) * 64]`` (q, k, v, gate; request-major),
    ``positions`` int64 ``[8 B]``, ``cos_sin_cache`` fp32 ``[max_position, 64]`` on RoPE
    layers and None otherwise, ``cache_seqlens`` int32 ``[B]`` counting the block,
    ``page_table`` int32 ``[B, W]`` and ``cache_loc`` int64 ``[8 B]`` with page size 1,
    ``k_cache`` / ``v_cache`` fp8 e4m3 ``[rows, Hkv * 64]`` with unit scales (the
    block's rows are written). ``window`` is the keys a query sees including itself on a sliding layer
    (RoPE on) and 0 on a full layer (RoPE off).''',
     '''    ``qkv`` bf16 ``[8 B, (16 Hkv + 2 Hkv) * 64]`` (q, k, v, gate; request-major),
    ``positions`` int64 ``[8 B]``, ``cos_sin_cache`` fp32 ``[max_position, 64]`` on RoPE
    layers else None, ``cache_seqlens`` int32 ``[B]`` counting the block, ``page_table``
    int32 ``[B, W]`` and ``cache_loc`` int64 ``[8 B]`` (page size 1), ``k_cache`` /
    ``v_cache`` fp8 e4m3 ``[rows, Hkv * 64]``, unit scales (the block's rows are written).
    ``window``: keys a query sees, itself included, on a sliding layer (RoPE on); 0 on a
    full layer (RoPE off).'''),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     '''"""Replicas of other ranks' most routed experts, for calls of a few tokens.

A decode layer waits for the rank with the most routed experts. Every rank keeps
a few rows after its own experts, filled at the layer's first lending pass with
copies of other ranks' experts; the expert kernel moves a routed expert to its
copy's rank when that leaves it fewer experts than the owner had. The choice
simulates that rule on the pass's own routing, in integers: the same table on
every rank. Every route is still computed once, by the same kernel on the same
weights; only the rank whose partial sum it joins changes.
"""''',
     '''"""Replicas of other ranks' most routed experts, for calls of a few tokens.

A decode layer waits for the rank with the most routed experts. Every rank keeps a
few rows after its own experts, filled at the layer's first lending pass with copies
of other ranks' experts; the expert kernel moves a routed expert to its copy's rank
when that leaves it fewer experts than the owner had. The choice simulates that rule
on the pass's own routing, in integers: the same table on every rank. Every route is
still computed once, by the same kernel and weights; only the summing rank changes.
"""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     '''    """The experts each simulated decode step routes to, ``[num_experts, steps]``
    per batch size: every ``step_rows`` consecutive rows are one request, and a
    step of ``b`` requests takes ``b`` of them spread evenly over the pass. The
    batch sizes are the powers of two whose steps fit a call that moves experts."""''',
     '''    """Per batch size (the powers of two whose steps fit a call that moves experts),
    the experts each simulated decode step routes to, ``[num_experts, steps]``: each
    ``step_rows`` rows are a request; a step of ``b`` takes ``b`` spread over the pass."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     '''    """The kernel's rule on many steps at once: the per-rank expert counts
    ``[ranks, steps]`` after the moves. In table order, a routed replicated expert
    goes to its host when the host would still compute fewer experts than the
    owner."""''',
     '''    """The kernel's rule on many steps: per-rank expert counts ``[ranks, steps]`` after
    the moves. In table order a routed replica goes to its host when the host would
    still compute fewer experts than the owner."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''"""Per-pass expert lending for sequence-parallel prefill with rank-local experts.

A large SP pass waits for the rank its routing loads most, so for one layer the busiest
ranks lend packed experts to the idlest: the borrower copies the expert's weights out of
its owner's tables, and the expert's routes are split between them by row index. Every
route is still computed once, by the same kernel on the same weights; the plan comes
from the pass's own route counts, identical on every rank.
"""''',
     '''"""Per-pass expert lending for sequence-parallel prefill with rank-local experts.

A large SP pass waits for its most loaded rank, so for one layer the busiest ranks lend
packed experts to the idlest: the borrower copies the expert's weights out of its owner's
tables and the two split its routes by row index. Every route is still computed once, by
the same kernel and weights; the plan comes from the pass's route counts, the same on
every rank.
"""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    """Loans for one layer from its routes per physical expert and row unit
    (``[num_experts, _SPLIT_UNITS]``).

    Greedy, in integers so every rank derives the same plan: the busiest rank that
    may still lend gives the idlest rank that may still borrow the expert whose
    split comes closest to evening the two out. A loan never moves load uphill.
    """''',
     '''    """Loans for one layer from its routes per physical expert and row unit
    (``[num_experts, _SPLIT_UNITS]``). Greedy, in integers (the same plan on every rank):
    the busiest rank that may still lend gives the idlest that may still borrow the
    expert whose split best evens the two out. A loan never moves load uphill."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    """Give this rank what borrowing any expert of this layer takes: every rank's
    per-expert scales and packed tables (the peers' read through CUDA IPC). Collective;
    it runs while the weights load, so the scratch exists before the KV pool is sized."""''',
     '''    """Give this rank every rank's per-expert scales and packed tables (peers' through
    CUDA IPC), for borrowing. Collective; run while the weights load, so the scratch
    exists before the KV pool is sized."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    """The borrowed experts' outputs for the rows this rank took over, packed into
    ``num_slots`` slots (a host-known bound, so no size is read back): the slots' row
    indices and outputs, zeros past the last taken row."""''',
     '''    """Row indices and outputs of the borrowed experts for the rows this rank took
    over, in ``num_slots`` slots (a host-known bound: no size read back), zeros after."""'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''    """A pipelined pass's exchanges as copies over CUDA IPC, which take no SMs.

    A part copies what it sends into an outbox every peer maps and records an
    interprocess event behind it; a peer's exchange stream waits for it and copies
    its share out. ``cudaStreamWaitEvent`` takes the event's latest record at the
    call, so a peer calls it once the rank's count of recorded exchanges is there."""''',
     '''    """A pipelined pass's exchanges as copies over CUDA IPC, which take no SMs.

    A part copies what it sends into an outbox every peer maps and records an IPC
    event behind it; a peer's exchange stream waits for it and copies its share out.
    ``cudaStreamWaitEvent`` takes the event's latest record, so a peer calls it once
    the rank's count of recorded exchanges is there."""'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''"""Turn-taking for the parts of one pipelined sequence-parallel pass.

Each part runs its layers as an SP forward of its own, issues every exchange
with the TP group on its own stream and hands the calling stream to the next
part: one part's stage computes while another's exchange is in flight. The
parts are threads passing a baton, at the same exchanges on every rank.
"""''',
     '''"""Turn-taking for the parts of one pipelined sequence-parallel pass.

Each part runs its layers as an SP forward of its own, issues every TP exchange on
its own stream and hands the calling stream to the next part: one part computes
while another's exchange is in flight. The parts are threads passing a baton, at
the same exchanges on every rank.
"""'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''        """Send ``payload`` to the peers and fill ``into`` (contiguous, one equal
        slice per rank) with each peer's payload from element ``offset`` on; the
        other parts take their turn meanwhile. Without a pipeline: part 0's."""''',
     '''        """Send ``payload`` and fill ``into`` (contiguous, an equal slice per rank) with
        each peer's from element ``offset`` on, other parts taking their turn meanwhile.
        Without a pipeline: part 0's."""'''),
    ("python/sglang/srt/models/dflash.py",
     '''            # Replicated rows: each rank projects its hidden columns and the gather rebuilds
            # the rows (the draft's TP ranks share token rows, SINGLE_GROUP). The rows of a
            # sequence-parallel pass go through the whole weight on the rank that holds them.''',
     '''            # Replicated rows: each rank projects its columns, the gather rebuilds rows
            # (SINGLE_GROUP); an SP pass's rows take the whole weight on their rank.'''),
    ("python/sglang/srt/models/dflash.py",
     '''        """The projection of a sequence-parallel pass's captured rows on the rank that
        holds them, before their gather (a fifth of the bytes), or None: such rows then
        reach ``project_target_hidden`` unprojected."""''',
     '''        """Projection of an SP pass's captured rows on their rank before the gather (a
        fifth of the bytes), or None: they then reach ``project_target_hidden`` raw."""'''),
    ("python/sglang/srt/models/muse_spark.py",
     '''        """Build the kernels that only eager prefill forwards reach: prefill graphs end
        at --cuda-graph-max-bs-prefill, and a kernel compiled or first loaded while
        serving runs beside the other ranks' collectives."""''',
     '''        """Build the kernels only eager prefill reaches (prefill graphs end at
        --cuda-graph-max-bs-prefill): one compiled or first loaded while serving runs
        beside other ranks' collectives."""'''),
    ("python/sglang/srt/models/muse_spark.py",
     '''        """SP with rank-local experts: every rank runs its experts over the whole
        sequence (shards all-gathered in, partial sums reduce-scattered out). Rows
        keep the entry-scatter padding and shard order."""''',
     '''        """SP with rank-local experts: every rank runs its experts on all rows (shards
        gathered in, partial sums reduce-scattered out), in entry-scatter padding and
        shard order."""'''),
    # ---- batch 2
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     """    \"\"\"Pack NVFP4 expert weights into the kernel's unit layout.

    ``w13`` is uint8 ``[experts, 2 * 4096, 4096 / 2]`` (two E2M1 codes per byte, gate rows
    then up rows) with E4M3 block scales ``[experts, 2 * 4096, 4096 / 16]``; ``w2`` and its
    scales likewise for ``[experts, 4096, ...]``. Returns uint8 ``[experts, 512, 32, 1152]``
    and ``[experts, 256, 32, 1152]``: one unit per 16 output rows (8 gate + 8 up rows for
    w13) holding 32 granules of 128 input columns, 1024 B of codes then 128 B of scales.
    ``spare_rows`` zeroed rows follow the experts, for replicas.
    \"\"\"""",
     """    \"\"\"Pack NVFP4 expert weights into the kernel's unit layout.

    ``w13`` uint8 ``[experts, 2 * 4096, 4096 / 2]`` (two E2M1 codes a byte, gate then up
    rows), E4M3 block scales ``[experts, 2 * 4096, 4096 / 16]``; ``w2`` likewise for
    ``[experts, 4096, ...]``. Returns uint8 ``[experts, 512, 32, 1152]`` / ``[experts,
    256, 32, 1152]``: a unit per 16 output rows (8 gate + 8 up for w13) of 32 granules of
    128 input columns, 1024 B of codes then 128 B of scales; then ``spare_rows`` zeroed
    rows, for replicas.
    \"\"\""""),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     """One launch replaces the Marlin chain (align, gate/up GEMM, SiLU, down GEMM, post-expert
finalize) for W4A16 on Hopper; calls above 1,024 tokens run as launches of local routes.
`pack_muse_spark_nvfp4_experts` only permutes codes and re-encodes block scales exactly,
and every BF16 rounding point of the chain is kept: outputs differ only by fp32 sum order.""",
     """One launch replaces the Marlin chain (align, gate/up GEMM, SiLU, down GEMM, finalize)
for W4A16 on Hopper; calls above 1,024 tokens run as launches of local routes. Packing
only permutes codes and re-encodes block scales exactly, and every BF16 rounding point
of the chain is kept: outputs differ only by fp32 sum order."""),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     """    \"\"\"``(expert, host rank, bank row)`` of every replica, most routed expert first,
    from a pass's top-k physical expert ids (``[tokens, top_k]``).

    Greedy, in integers so every rank derives the same table: each round runs the
    kernel's rule on decode-shaped steps cut from the pass and replicates the expert
    that most often keeps its owner the busiest rank (steps weighted inversely to
    their batch size's mean busiest count). Hosts in turn, skipping owner and full ranks.
    \"\"\"""",
     """    \"\"\"``(expert, host rank, bank row)`` of every replica, most routed first, from a
    pass's top-k physical expert ids (``[tokens, top_k]``). Greedy, in integers (the same
    table on every rank): each round runs the kernel's rule on decode-shaped steps of the
    pass and replicates the expert that most often keeps its owner the busiest rank (steps
    weighted inversely to their batch size's mean busiest count). Hosts in turn, skipping
    owner and full ranks.\"\"\""""),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     """    \"\"\"Fill this rank's replica rows and publish the layer's table, from a pass's
    top-k physical expert ids (the same on every rank). The copies read the
    owners' tables in place, as lending does.\"\"\"""",
     """    \"\"\"Fill this rank's replica rows and publish the layer's table from a pass's top-k
    physical ids (same on every rank); copies read owners' tables in place as lending.\"\"\""""),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     """    \"\"\"Start counting a layer's routes (``topk_ids`` int32 ``[rows, 8]``) per
    physical expert and row unit; `read_counts` fetches them. Work issued on the
    calling stream in between does not delay the fetch.\"\"\"""",
     """    \"\"\"Start counting a layer's routes (``topk_ids`` int32 ``[rows, 8]``) per physical
    expert and row unit for `read_counts`, which later work on the stream does not delay.\"\"\""""),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     """    \"\"\"Start copying the borrowed experts' packed weights from their owners' tables
    into scratch slot ``j`` (loan ``j``) on the pull stream; returns the event that
    marks them there.\"\"\"""",
     """    \"\"\"Start copying the borrowed experts' packed weights from their owners' tables into
    scratch slot ``j`` (loan ``j``) on the pull stream; returns the event marking them.\"\"\""""),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     """    \"\"\"This rank's partial sums over ``hidden_states`` ``[rows, hidden]`` with the
    loans applied: its own experts minus the routes it lent, plus the routes it
    took over on borrowed experts. Written to ``out`` if given.\"\"\"""",
     """    \"\"\"This rank's partial sums over ``hidden_states`` ``[rows, hidden]``, loans applied:
    its experts minus the routes it lent, plus those it took over. Into ``out`` if given.\"\"\""""),
    (f"{LAY}/layernorm_sp_pipeline.py",
     """    \"\"\"``batch``'s rows cut at the row indices ``cuts`` into EXTEND batches of their
    own. A sequence a cut falls in becomes consecutive chunks of it: each part
    attends to the keys the parts before it have written.\"\"\"""",
     """    \"\"\"``batch``'s rows cut at row indices ``cuts`` into EXTEND batches of their own; a
    sequence a cut falls in becomes consecutive chunks, each part attending to the keys
    the parts before it wrote.\"\"\""""),
    (f"{LAY}/layernorm_sp_pipeline.py",
     """        \"\"\"The outbox of the part's next exchange as ``[rows, width]``: a payload
        produced there is sent without a copy. The peers are through with the
        outbox once the part's last exchange has arrived.\"\"\"""",
     """        \"\"\"The outbox of the part's next exchange, ``[rows, width]`` (a payload made
        there goes without a copy); peers are done with it once the part's last arrived.\"\"\""""),
    (f"{LAY}/layernorm_sp_pipeline.py",
     """        # Parts taking turns so far. With more than two, part j starts one exchange behind
        # part j - 1, so that no exchange has only a layer's short stages to travel behind.""",
     """        # Parts taking turns so far. Beyond two, part j starts an exchange behind part
        # j - 1, so no exchange has only a layer's short stages to travel behind."""),
    ("python/sglang/srt/models/muse_spark.py",
     """        \"\"\"This rank's BF16 experts over an SP pass: one cuBLAS GEMM pair per expert
        on its rows, with the fused path's activation and finalize, a block of routes
        and of rows at a time (a fifth of the fused path's scratch at 16,384 rows).\"\"\"""",
     """        \"\"\"This rank's BF16 experts over an SP pass: a cuBLAS GEMM pair per expert on
        its rows, the fused path's activation and finalize, a block of routes and of rows
        at a time (a fifth of the fused path's scratch at 16,384 rows).\"\"\""""),
    ("python/sglang/srt/models/muse_spark.py",
     """        \"\"\"A rank's shard of an SP pass's captured states as one tensor, through the
        drafter's projection if it gave one.\"\"\"""",
     """        \"\"\"A rank's SP shard of captured states as one tensor, drafter-projected if set.\"\"\""""),
    ("python/sglang/srt/models/muse_spark.py",
     """            # The host plans the loans from the gathered routes: send them ahead of the
            # projection, so that it, the norm and the input gather run meanwhile.""",
     """            # The host plans loans from the gathered routes: sent ahead of the projection,
            # which runs meanwhile with the norm and the input gather."""),
    ("python/sglang/srt/models/muse_spark.py",
     """        # The router branch goes first so its small kernels are issued ahead of the
        # projection, whose blocks fill the device.""",
     """        # The router's small kernels go ahead of the projection, which fills the device."""),
    ("python/sglang/srt/models/muse_spark.py",
     """            # A part's o_proj partial sums, the largest exchange of a layer: bf16
            # rows of the hidden size.""",
     """            # A part's o_proj partial sums (bf16, hidden wide): a layer's largest exchange."""),
    ("python/sglang/srt/models/muse_spark.py",
     """        # One gather for both routing outputs: the fp32 scores ride as raw int32
        # next to the int32 ids.""",
     """        # One gather for both routing outputs: fp32 scores as raw int32 beside the ids."""),
    ("python/sglang/srt/models/muse_spark.py",
     """    # The routes per physical expert and row unit, still on the device, when the
    # pass lends.""",
     """    # Routes per physical expert and row unit, still on the device, when the pass lends."""),
    # ---- batch 3
    ("python/sglang/srt/arg_groups/layernorm_sp_hook.py",
     """        # A lent route joins another rank's partial sum, so its rounding
        # depends on the batch's routing.""",
     """        # A lent route joins another rank's sum: rounding depends on the batch's routing."""),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     """# One mask call drops a donor's lent routes, and one extra kernel call runs a
# borrower's borrowed experts.""",
     """# One mask call drops a donor's lent routes; one more kernel call runs a borrower's."""),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     """    # The rank's packed experts, then the replica rows; the layer's own tables
    # are views of the first rows.""",
     """    # The rank's packed experts, then replica rows; the layer's tables view the first."""),
    (f"{LAY}/layernorm_sp.py",
     """    # Run the plain collectives between the segments of a breakable prefill
    # graph instead of capturing them.""",
     """    # Plain collectives between a breakable prefill graph's segments, not captured."""),
    (f"{LAY}/layernorm_sp.py",
     """# Parts of a pipelined pass at most. Arbitrary: every part holds its activations
# and two outboxes at once.""",
     """# Parts of a pipelined pass at most. Arbitrary: each holds its activations and outboxes."""),
    (f"{LAY}/layernorm_sp.py",
     """    \"\"\"Scope of one collective with the TP group. A pipelined pass issues it on
    the running part's stream and gives the next part its turn meanwhile.\"\"\"""",
     """    \"\"\"Scope of one TP collective: a pipelined pass issues it on the running part's
    stream, giving the next part its turn meanwhile.\"\"\""""),
    (f"{LAY}/layernorm_sp.py",
     """    \"\"\"The rows a pipelined pass is cut at, where chunks of the part size would
    end. A last part shorter than ``_MIN_PART_TOKENS`` joins the one before it.\"\"\"""",
     """    \"\"\"Rows a pipelined pass is cut at, where part-size chunks would end; a last part
    under ``_MIN_PART_TOKENS`` joins the one before it.\"\"\""""),
    (f"{LAY}/layernorm_sp.py",
     """    \"\"\"Parts at most, and rows of the longest part, of passes of up to
    ``max_tokens`` rows.\"\"\"""",
     """    \"\"\"Parts at most, and the longest part's rows, of passes of up to ``max_tokens``.\"\"\""""),
    (f"{LAY}/layernorm_sp.py",
     """    \"\"\"Where to produce the ``[rows, width]`` operand of the ``sp_reduce_scatter``
    that follows (no other exchange in between): the outbox a pipelined part
    sends it from, if it holds it.\"\"\"""",
     """    \"\"\"Where to produce the ``[rows, width]`` operand of an ``sp_reduce_scatter`` that is
    the next exchange: the outbox a pipelined part sends it from, if it holds it.\"\"\""""),
    (f"{LAY}/layernorm_sp.py",
     """    \"\"\"Each timing's minimum over the TP group: a rank's own includes its wait for
    the last rank to arrive.\"\"\"""",
     """    \"\"\"Each timing's TP-group minimum: a rank's own includes its wait for the last.\"\"\""""),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     """    layer (``window`` 0) of contexts up to ``max_context`` tokens; None when the kernels
    do not cover it on this device.\"\"\"""",
     """    layer (``window`` 0) of contexts up to ``max_context`` tokens; None where the kernels
    do not cover it.\"\"\""""),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     """For target-verify forwards of 8 tokens per request on Hopper, one kernel replaces the
chain fused QK-norm (+ RoPE), FP8 KV cache write, FlashAttention-3 and RMS-norm gate,
keeping its rounding points (see verify_attention.cuh).""",
     """For 8-token-a-request target verify on Hopper, one kernel replaces the chain fused
QK-norm (+ RoPE), FP8 KV cache write, FlashAttention-3, RMS-norm gate, keeping its
rounding points (see verify_attention.cuh)."""),
    (f"{OPS}/attention/muse_spark_qk_norm_rope_store.py",
     """        \"\"\"Compile and load the Triton specializations that only eager prefill
        forwards (no KV store) reach: the two largest row blocks, each with a row
        count divisible by 16 and one that is not (Triton specializes on it).\"\"\"""",
     """        \"\"\"Compile and load the Triton specializations only eager prefill (no KV store)
        reaches: the two largest row blocks, each at a row count divisible by 16 and one
        not (Triton specializes on it).\"\"\""""),
    # ---- batch 4
    ("python/sglang/srt/models/muse_spark.py",
     """        \"\"\"The verify attention kernel's inputs for this forward, or None when the
        stock chain must run.\"\"\"""",
     """        \"\"\"The verify attention kernel's inputs, or None: the stock chain runs.\"\"\""""),
    ("python/sglang/srt/models/muse_spark.py",
     """        \"\"\"All-gather the shard's routing, and start counting the routes per expert
        when this pass lends experts.\"\"\"""",
     """        \"\"\"All-gather the shard's routing; count routes per expert if the pass lends.\"\"\""""),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     """    ``window``: keys a query sees, itself included, on a sliding layer (RoPE on); 0 on a
    full layer (RoPE off).""",
     """    ``window``: keys a query sees (itself included) on a sliding RoPE layer; 0 on a full."""),
    ("python/sglang/srt/environ.py",
     """    # Muse Spark NVFP4 experts on Hopper: one persistent kernel per EP rank of 32 experts in
    # place of the Marlin chain; other shapes, or False, run the Marlin chain.""",
     """    # Muse Spark NVFP4 experts on Hopper: one persistent kernel per EP rank of 32 experts;
    # other shapes, or False, run the Marlin chain."""),
    ("python/sglang/srt/environ.py",
     """    # Muse Spark on Hopper: one kernel for an 8-token target-verify attention block (QK-norm,
    # FP8 KV write, attention, output gate); otherwise, or False, the stock chain.""",
     """    # Muse Spark on Hopper: one kernel per 8-token verify attention block (QK-norm, FP8 KV
    # write, attention, output gate); otherwise, or False, the stock chain."""),
    ("python/sglang/srt/entrypoints/engine.py",
     """    # Lazy loading loads a kernel at its first launch, serialized with running kernels;
    # beside an SP eager collective waiting for another rank that can deadlock.""",
     """    # Lazy loading loads a kernel at first launch, serialized with running kernels: beside
    # an SP eager collective waiting for another rank, a deadlock."""),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     """    # Behind everything issued so far: the last borrowed call no longer reads the
    # tables, and the copies do not share the links with the expert-input gather.""",
     """    # Behind all issued work: the last borrowed call is done with the tables, and the
    # copies do not share links with the expert-input gather."""),
    ("python/sglang/srt/arg_groups/layernorm_sp_hook.py",
     """        # Lending and the replicas run inside the NVFP4 expert kernel, which takes
        # ranks of NUM_LOCAL_EXPERTS experts; without it the flags would do nothing.""",
     """        # Lending and replicas run in the NVFP4 expert kernel (ranks of NUM_LOCAL_EXPERTS
        # experts); without it the flags would do nothing."""),
    ("python/sglang/srt/arg_groups/layernorm_sp_hook.py",
     """        # Marlin experts stay on their rank: SP all-gathers their input and
        # reduce-scatters their output, with no A2A dispatch.""",
     """        # Marlin experts stay on their rank: SP gathers their input, reduce-scatters
        # their output, no A2A dispatch."""),
    ("python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py",
     """        # A collection can finalize a Triton kernel, and unloading its module
        # on a capturing stream is not permitted and invalidates the capture.""",
     """        # A collection can finalize a Triton kernel; unloading its module on a
        # capturing stream is not permitted and invalidates the capture."""),
    # ---- batch 5
    (f"{LAY}/layernorm_sp.py",
     """    \"\"\"Whether ``rows`` of an SP pass is still a rank's shard, a tp_size-th of its
    tokens: a pipelined pass returns every row.\"\"\"""",
     """    \"\"\"Whether an SP pass's ``rows`` are still a rank's shard (a tp_size-th of its
    tokens); a pipelined pass returns all.\"\"\""""),
    (f"{LAY}/layernorm_sp_pipeline.py",
     """        \"\"\"Hold the running part at ``checkpoint`` (increasing) until the parts
        before it have reached it: a part reads what those have written there.\"\"\"""",
     """        \"\"\"Hold the running part at ``checkpoint`` (increasing) until earlier parts
        reach it: a part reads what those wrote there.\"\"\""""),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     """    \"\"\"Allocate before CUDA-graph capture. A plan with several clusters per request
    launches them all in one wave, so the SM count bounds every size here.\"\"\"""",
     """    \"\"\"Allocate before CUDA-graph capture. A plan's clusters all launch in one wave,
    so the SM count bounds every size here.\"\"\""""),
    (f"{LAY}/muse_spark/muse_spark_fp4_moe.py",
     """        # One persistent kernel replaces the Marlin chain where its fixed shape
        # applies: one EP rank of 32 experts, 4096 wide, top-8, BF16, on Hopper.""",
     """        # One persistent kernel replaces the Marlin chain for its fixed shape: an EP
        # rank of 32 experts, 4096 wide, top-8, BF16, on Hopper."""),
    ("python/sglang/srt/models/muse_spark.py",
     """            # Marlin experts stay on their rank, and SM80-SM90 has neither the
            # CUTLASS collective GEMMs nor the A2A expert runner.""",
     """            # Marlin experts stay on their rank; SM80-SM90 lacks the CUTLASS
            # collective GEMMs and the A2A expert runner."""),
    ("python/sglang/srt/models/muse_spark.py",
     """        \"\"\"The SP pass as parts of its rows whose layers take turns at the TP
        exchanges. Returns all rows' hidden states and packed taps, gathered.\"\"\"""",
     """        \"\"\"The SP pass as parts whose layers take turns at the TP exchanges; returns
        all rows' hidden states and packed taps, gathered.\"\"\""""),
]


def code(path):
    tree = ast.parse(open(path).read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree)


def main():
    tree = sys.argv[1].rstrip("/")
    saved = 0
    for rel, old, new in TRIMS:
        path = f"{tree}/{rel}"
        text = open(path).read()
        if text.count(new) == 1 and old not in text:
            continue  # applied already
        assert text.count(old) == 1, (rel, old[:50], text.count(old))
        assert all(len(x) <= 92 for x in new.split("\n") if x not in old), (rel, new[:50])
        open(path, "w").write(text.replace(old, new))
        saved += len(old) - len(new)
    print(f"saved {saved} B")
    if "--check" in sys.argv:
        ref = sys.argv[sys.argv.index("--check") + 1].rstrip("/")
        for rel in sorted({t[0] for t in TRIMS}):
            print(rel, "code unchanged:", code(f"{tree}/{rel}") == code(f"{ref}/{rel}"))


if __name__ == "__main__":
    main()
