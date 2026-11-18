#!/usr/bin/env python3
"""Condense prose (docstrings, comments) of a PL9x tree, round C (patch room under the 400,000 B limit;
model: b98/trim_docs_q11.py). Relative to wt-pl9x as of Nov 18 12:33 UTC, which already holds round C1
(trim_docs_C_r1.py, 786 B); on a pristine tree run trim_docs_C_r1.py first.
    trim_docs_C.py TREE [--check REFERENCE_TREE]
Only prose changes: --check compares every touched file's AST (docstrings removed) with the reference tree's.
Python comments are not in the AST, so the check covers them by construction."""
import ast
import sys

OPS = "python/sglang/kernels/ops"
LAY = "python/sglang/srt/layers"
MS = "python/sglang/srt/models/muse_spark.py"
TRIMS = [
    # ---- kernels/ops/moe/muse_spark_nvfp4_experts.py
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''One launch replaces the Marlin chain (align, gate/up GEMM, SiLU, down GEMM, finalize)
for W4A16 on Hopper; calls over 1,024 tokens run as launches of local routes. Packing
only permutes codes and exactly re-encodes block scales, and all the chain's BF16
rounding points are kept: outputs differ only by fp32 sum order.''',
     '''It replaces the Marlin chain for W4A16 on Hopper. Packing only permutes codes and
exactly re-encodes block scales, and the chain's BF16 rounding points are kept:
outputs differ only by fp32 sum order.'''),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''# Tokens per launch (kernel MAXM): the route lists must fit in shared memory.''',
     '''# Tokens per launch (kernel MAXM): route lists must fit in shared memory.'''),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''# Rows of a route-row launch (that build's MAXM); each launch re-streams its experts.
# 16,384 tokens put 16,384 routes on the mean of 8 ranks; the 25% over is arbitrary.''',
     '''# Rows of a route-row launch (that build's MAXM); arbitrary.'''),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''# Kernel LAUNCH_FILL_ROWS: rows laid out before the next token opens a new launch.''',
     '''# Kernel LAUNCH_FILL_ROWS: rows laid out before the next token opens a launch.'''),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''    - NUM_LOCAL_EXPERTS
)
# Packed operand tiles: every route plus the padding of the expert passes.''',
     '''    - NUM_LOCAL_EXPERTS
)'''),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''# Kernel MAX_CTAS: the persistent grid its schedule arrays hold (H100 / H200: 132 SMs).''',
     '''# Kernel MAX_CTAS: the persistent grid its schedule arrays hold.'''),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''# Kernel replica table: the entry count, then one entry per replica row of each of 8 ranks.''',
     '''# Kernel replica table: the count, then an entry per replica row of each of 8 ranks.'''),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''    # A zero block scale makes the block zero whatever its codes are.''',
     '''    # A zero block scale zeroes the block whatever its codes are.'''),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''    rows. Returns uint8 ``[experts + spare_rows, 512 / 256, 32, 1152]`` (w13 / w2): a
    unit per 16 output rows (8 gate + 8 up for w13) of 32 granules of 128 input columns,
    1024 B of codes then 128 B of scales; the spare rows (for replicas) are zero.''',
     '''    rows. Returns uint8 ``[experts + spare_rows, 512 / 256, 32, 1152]`` (w13 / w2): a unit
    per 16 output rows (8 gate + 8 up for w13) of 32 granules; spare (replica) rows zero.'''),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''    local_start + 31``, ``w13`` / ``w2`` from `pack_muse_spark_nvfp4_experts`, scales
    fp32 ``[bank rows]`` (32 + replica rows) of 128 x the BF16 global scales,
    ``post_norm_weight`` fp32 ``[4096]``. Tokens without a local expert get zeros.

    Up to `MAX_REPLICA_ROWS` more bank rows copy other ranks' experts listed in
    ``replica_table`` (int32 ``[REPLICA_TABLE_INTS]``: the count, then every rank's ``id |
    host rank << 8 | bank row << 16``, most popular first; the same on every rank, a host
    never the owner). In calls of <= 1,024 tokens a routed entry moves to its host when''',
     '''    local_start + 31``, ``w13`` / ``w2`` from `pack_muse_spark_nvfp4_experts`, scales from
    `kernel_global_scale` per bank row, ``post_norm_weight`` fp32 ``[4096]``. Tokens
    without a local expert get zeros. Bank rows past the 32 local ones hold the experts of
    ``replica_table`` (int32 ``[REPLICA_TABLE_INTS]``, the same on every rank: the count,
    then every rank's ``id | host rank << 8 | bank row << 16``, most popular first, a host
    never the owner); in calls of <= 1,024 tokens a routed entry moves to its host when'''),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''        # Several launches, each filled with local routes (one row per route), not tokens.''',
     '''        # Launches filled with local routes (a row per route), not tokens.'''),
    # ---- srt/layers/muse_spark/muse_spark_expert_lending.py
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''A large SP pass waits for its most loaded rank, so per layer the busiest ranks lend
packed experts to the idlest: the borrower copies an expert's weights from its owner's
tables and the two split its routes by row index. Each route is still computed once, by
the same kernel and weights.''',
     '''Per layer, the busiest ranks lend packed experts to the idlest, which copy the weights
from the owners' tables and take some of the routes by row index. Each route is still
computed once, by the same kernel and weights.'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''_MAX_LOANS = 8
# One mask call drops a donor's lent routes; one more kernel call runs a borrower's.''',
     '''_MAX_LOANS = 8'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''# A loan costs a weight copy and a kernel call. 512 = four 128-route passes; a time
# model on recorded routing put 256 and 512 within 1%.
_MIN_MOVED_ROUTES = 512
# The borrowed call's fixed cost (~0.1 ms on an H100) in routes of expert work; a
# borrower pays it once however many experts it hosts.''',
     '''# Four 128-route passes; from a time model on recorded routing.
_MIN_MOVED_ROUTES = 512
# The borrowed call's fixed cost in routes of expert work (measured), once per borrower.'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    donor: int  # rank that owns it
    borrower: int  # rank that takes over part of its routes''',
     '''    donor: int
    borrower: int'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    routes: int  # routes the borrower takes over''',
     '''    routes: int'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    (``[num_experts, _SPLIT_UNITS]``). Greedy, in integers (the same plan on every rank):
    the busiest rank still able to lend gives the idlest still able to borrow the expert
    whose split best evens the two; a loan never moves load uphill."""
    # Plain ints: this runs on the host while the expert inputs are in flight.''',
     '''    (``[num_experts, _SPLIT_UNITS]``); greedy, in integers: the same plan on every rank."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''            # Unevenly spread routes can exceed the gap: that loan would move load uphill.''',
     '''            # Unevenly spread routes can exceed the gap: no uphill loans.'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    # Reads the route counts back without waiting for later main-stream work.
    readback: torch.cuda.Stream
    # Copies a borrowed expert in while the main stream runs this rank's own.''',
     '''    readback: torch.cuda.Stream'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    device = torch.device("cuda", device_index)
    # Weight rows for the borrowed experts only; the kernel reads a scale per slot.''',
     '''    device = torch.device("cuda", device_index)'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    expert and row unit for `read_counts`, which later work on the stream does not delay."""''',
     '''    expert and row unit; `read_counts` does not wait for later stream work."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    # Destroying it unmaps every peer's tables, so it lives as long as the process.''',
     '''    # Destroying it unmaps every peer's tables: it lives as long as the process.'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    """Give this rank every rank's per-expert scales and packed tables (peers' via CUDA
    IPC) for borrowing. Collective; run while the weights load, so the scratch exists
    before the KV pool is sized."""''',
     '''    """Give this rank every rank's expert scales and packed tables (peers' via CUDA IPC).
    Collective; run while the weights load: its scratch must predate KV pool sizing."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    """Start copying loan ``j``'s packed weights from its owner's tables into scratch
    slot ``j`` on the pull stream; returns the event marking the copies."""
    experts_per_rank = experts.experts_w13.shape[0]
    # Behind all issued work: the last borrowed call is done with the tables, and the
    # copies do not share links with the expert-input gather.''',
     '''    """Start copying loan ``j``'s packed weights into scratch slot ``j`` on the pull
    stream; returns the copies' event."""
    experts_per_rank = experts.experts_w13.shape[0]
    # Behind all issued work: the last borrowed call is then done with the tables.'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    ``num_slots`` slots (a host-known bound: no size read back), zeros after."""''',
     '''    ``num_slots`` slots (a host-known bound), zeros after."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    """This rank's partial sums over ``hidden_states`` ``[rows, hidden]``, loans applied:
    its experts minus the routes it lent, plus those it took over. Into ``out`` if given."""''',
     '''    """This rank's partial sums over ``hidden_states`` ``[rows, hidden]``, into ``out`` if
    given: its experts minus the routes it lent, plus those it took over."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''        post_norm_weight=post_norm_weight,
    )
    # Slots past the last taken row add zeros.''',
     '''        post_norm_weight=post_norm_weight,
    )'''),
    # ---- srt/layers/layernorm_sp_pipeline.py
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''Each part runs its layers as an SP forward of its own, issues every TP exchange on its
own stream and hands the calling stream to the next part: one part computes while
another's exchange is in flight. The parts are threads passing a baton at the same
exchanges on every rank.''',
     '''Each part is a thread running its layers as an SP forward of its own; at each TP
exchange (the same on every rank) it issues the exchange on its own stream and hands
the calling stream to the next part.'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''        self._running = [True] * len(exchange_streams)
        # The last checkpoint each part has reached.''',
     '''        self._running = [True] * len(exchange_streams)'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''        # Parts taking turns so far. Beyond two, part j starts an exchange behind part
        # j - 1, so no exchange has only a layer's short stages to travel behind.''',
     '''        # Parts taking turns so far; beyond two, they join one at a time.'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''    def run(self, bodies: list[Callable[[], Any]]) -> list:
        """Run one body per part, part 0 on the calling thread."""''',
     '''    def run(self, bodies: list[Callable[[], Any]]) -> list:'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''    """A pipelined pass's exchanges as copies over CUDA IPC, which take no SMs.

    A part copies what it sends into an outbox every peer maps and records an IPC
    event behind it; a peer's exchange stream waits for it and copies its share out.
    ``cudaStreamWaitEvent`` takes the event's latest record, so a peer calls it once
    the rank's count of recorded exchanges is there."""''',
     '''    """A pipelined pass's exchanges as CUDA IPC copies (no SMs): a part copies its payload
    into an outbox every peer maps and records an IPC event; peers wait for it and copy
    their share out. ``cudaStreamWaitEvent`` takes the event's latest record, so a peer
    calls it only once the rank's count of recorded exchanges is there."""'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''        """The outbox of the part's next exchange, ``[rows, width]`` (a payload made
        there goes without a copy); peers are done with it once the part's last arrived."""''',
     '''        """The outbox of the part's next exchange, ``[rows, width]``; peers are done with
        it once the part's last exchange arrived."""'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''            for step in range(1, world):
                # At each step every rank reads a different peer.''',
     '''            for step in range(1, world):'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''    """``batch``'s rows cut at row indices ``cuts`` into EXTEND batches of their own; a
    sequence a cut falls in becomes consecutive chunks, each part attending to the keys
    the parts before it wrote."""''',
     '''    """``batch`` cut at row indices ``cuts`` into EXTEND batches of their own; a sequence
    a cut falls in becomes chunks, each attending to the keys earlier parts wrote."""'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''    assert num_tokens == sum(lens)
    # The row each sequence starts at, and the pass's end.''',
     '''    assert num_tokens == sum(lens)'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''            out_num_token_non_padded_cpu=count,
        )
        # A sequence's rows in the part are a chunk of it, behind its rows before.''',
     '''            out_num_token_non_padded_cpu=count,
        )'''),
    # ---- srt/layers/muse_spark/muse_spark_expert_replicas.py
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     '''A decode layer waits for the rank with the most routed experts. Each rank keeps a few
rows after its own experts, filled at the layer's first lending pass with copies of
other ranks' experts; the expert kernel moves a routed expert to its copy's rank when
that leaves it fewer experts than the owner had. Each route is still computed once, by
the same kernel and weights; only the summing rank changes.''',
     '''A few bank rows after a rank's experts, filled at the layer's first lending pass, copy
other ranks' experts for the kernel to run instead of their owners. Each route is still
computed once, by the same kernel and weights; only the summing rank changes.'''),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     '''# Arbitrary; on recorded routing twice as many moved the busiest rank by 0.15 experts.''',
     '''# Arbitrary.'''),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     ''') -> ExpertReplicas:
    """``w13`` / ``w2`` packed with spare rows, and the local experts' scales."""''',
     ''') -> ExpertReplicas:'''),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     '''    """Per batch size (the powers of two whose steps fit a call that moves experts),
    the experts each simulated decode step routes to, ``[num_experts, steps]``: each
    ``step_rows`` rows are a request; a step of ``b`` takes ``b`` spread over the pass."""''',
     '''    """Per batch size (powers of two whose steps fit a call that moves experts), the
    experts each simulated decode step of the pass routes to, ``[num_experts, steps]``."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     '''    pass's ``[tokens, top_k]`` physical expert ids. Greedy, in integers (the same table
    on every rank): each round runs the kernel's rule on decode-shaped steps of the pass
    and replicates the expert that most often keeps its owner the busiest rank (steps
    weighted inversely to their batch size's mean busiest count). Hosts in turn,
    skipping owner and full ranks."""''',
     '''    pass's ``[tokens, top_k]`` physical expert ids; greedy, in integers: the same table on
    every rank. Each round replicates the expert that, under the kernel's rule on
    decode-shaped steps of the pass, most often keeps its owner the busiest rank."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     '''        if not candidate.any():
            break
        # Most credit, then most routed, then the lowest id.''',
     '''        if not candidate.any():
            break'''),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     '''    """Fill this rank's replica rows and publish the layer's table from a pass's top-k
    physical ids (same on every rank); copies read owners' tables in place as lending."""''',
     '''    """Fill this rank's replica rows from the owners' tables and publish the layer's
    table, from a pass's top-k physical ids (the same on every rank)."""'''),
    # ---- kernels/ops/attention/muse_spark_verify_attention.py
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     '''"""Speculative-verify attention of one Muse Spark attention-TP rank as one launch per layer.

For 8-token-a-request target verify on Hopper, one kernel replaces the chain fused
QK-norm (+ RoPE), FP8 KV cache write, FlashAttention-3, RMS-norm gate, keeping its
rounding points (see verify_attention.cuh).''',
     '''"""Muse Spark target verify (8 tokens a request, Hopper) attention as one launch a layer.

It replaces an attention-TP rank's chain fused QK-norm (+ RoPE), FP8 KV cache write,
FlashAttention-3, RMS-norm gate, keeping its rounding points (verify_attention.cuh).'''),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     '''# Sliding layers take one cluster per request and KV-head pair; larger clusters are faster
# while all requests' clusters run in the first wave. Measured on H100.
_SLIDING_CLUSTER_SIZES = (12, 6, 3)
# attn8w (two consumers on alternate key tiles) pays for long per-CTA key ranges: measured
# on H100, the crossover lies between 2,200 and 3,300 keys per CTA.''',
     '''# Sliding layers take one cluster per request and KV-head pair; larger is faster while
# all fit the first wave (measured).
_SLIDING_CLUSTER_SIZES = (12, 6, 3)
# attn8w (two consumers on alternate key tiles) wins on long per-CTA key ranges (measured).'''),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     '''class VerifyAttentionInputs(msgspec.Struct, frozen=True):
    """One layer's arguments of `muse_spark_verify_attention` besides qkv and positions."""
''',
     '''class VerifyAttentionInputs(msgspec.Struct, frozen=True):'''),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     '''    # lean8s (2 clusters of 16 small CTAs per KV head) wins while all of them run in the
    # first wave (measured on H100, 1 to 4 requests).''',
     '''    # lean8s (2 clusters of 16 small CTAs per KV head) wins while all run in the first
    # wave (measured).'''),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     '''    """The split with the most CTAs per request that runs in one wave: as many
    clusters per request as fit, of the largest cluster size among equals."""''',
     '''    """The split with the most CTAs per request that runs in one wave, preferring the
    largest cluster size among equals."""'''),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     '''    ``positions`` int64 ``[8 B]``, ``cos_sin_cache`` fp32 ``[max_position, 64]`` on RoPE
    layers else None, ``cache_seqlens`` int32 ``[B]`` counting the block, ``page_table``
    int32 ``[B, W]`` and ``cache_loc`` int64 ``[8 B]`` (page size 1), ``k_cache`` /
    ``v_cache`` fp8 e4m3 ``[rows, Hkv * 64]``, unit scales (the block's rows are written).
    ``window``: keys a query sees (itself included) on a sliding RoPE layer; 0 on a full.''',
     '''    ``positions`` int64 ``[8 B]``, ``cos_sin_cache`` fp32 ``[max_position, 64]`` or None
    (no RoPE), ``cache_seqlens`` int32 ``[B]`` counting the block, ``page_table`` int32
    ``[B, W]``, ``cache_loc`` int64 ``[8 B]`` (page size 1), ``k_cache`` / ``v_cache`` fp8
    e4m3 ``[rows, Hkv * 64]``, unit scales (the block's rows are written). ``window``: keys
    a query sees (itself included) on a sliding (RoPE) layer; 0 on a full one.'''),
    # ---- kernels/ops/moe/muse_spark_expert_lending.py
    (f"{OPS}/moe/muse_spark_expert_lending.py",
     '''``srt/layers/muse_spark/muse_spark_expert_lending.py``): the routes a donor stops
running, and the rows a borrower runs instead, packed for the expert kernel."""''',
     '''``srt/layers/muse_spark/muse_spark_expert_lending.py``): the routes a donor drops and
the rows a borrower runs, packed for the expert kernel."""'''),
    (f"{OPS}/moe/muse_spark_expert_lending.py",
     '''    """Compile and load the lending kernels: their first use, in a large prefill
    forward, would otherwise wait for the compiler."""''',
     '''    """Compile and load the lending kernels before their first use, in a large prefill."""'''),
    (f"{OPS}/moe/muse_spark_expert_lending.py",
     '''    routes to ``expert`` of rows with ``row % SPLIT_UNITS < split``.
    """''',
     '''    routes to ``expert`` of rows with ``row % SPLIT_UNITS < split``."""'''),
    (f"{OPS}/moe/muse_spark_expert_lending.py",
     '''    the taken rows.

    Returns ``rows`` int64 ``[num_slots]`` (any row past the last taken one), ids int32
    ``[num_slots, 8]`` (``j`` in column ``j`` where the row's route of pair ``j`` is taken,
    else -1) and weights fp32 ``[num_slots, 8]`` (those routes' weights).''',
     '''    the taken rows. Returns ``rows`` int64 ``[num_slots]`` (any row past the last taken
    one), ids int32 ``[num_slots, 8]`` (``j`` in column ``j`` where the row's route of pair
    ``j`` is taken, else -1) and those routes' weights, fp32 ``[num_slots, 8]``.'''),
    # ---- srt/models/muse_spark.py
    (MS,
     '''# Archs whose pooler runs as slice GEMM + all-gather past the small-M range;
# the per-width M bounds live in muse_spark_all_gather.projection_max_tokens.''',
     '''# Archs whose pooler runs as slice GEMM + all-gather past small M; M bounds per width
# in muse_spark_all_gather.projection_max_tokens.'''),
    (MS,
     '''# 16 MB (2048 rows of 4096); how far above is arbitrary.
_SP_GATHERED_EXPERTS_MIN_TOKENS = 4096
# Measured with lending (H100, recorded routing): slowest rank's expert time x0.98 at
# 4,608 rows, x0.87 at 5,120, x0.80 at 6,144.
_SP_LENDING_MIN_TOKENS = 5120
# From here an eager SP pass runs BF16 experts by expert. Measured (H100) vs the fused
# kernel at 4,096 / 8,192 rows: time x0.91 / x0.73, peak memory x0.49 / x0.29.''',
     '''# 16 MB (2048 rows of 4096), by an arbitrary margin.
_SP_GATHERED_EXPERTS_MIN_TOKENS = 4096
# Lending pays from here (measured).
_SP_LENDING_MIN_TOKENS = 5120
# From here an eager SP pass runs BF16 experts by expert (measured).'''),
    (MS,
     '''        # The page table is as wide as the longest context it can hold; rounded up so
        # eager forwards (tables cut to the batch) share a few plans.''',
     '''        # The page table spans the longest context it holds; rounded up: fewer plans.'''),
    (MS,
     '''        self.sp_gathers_expert_input = False
        # Per-pass expert lending in large eager SP passes (--layernorm-sp-lend-experts).''',
     '''        self.sp_gathers_expert_input = False'''),
    (MS,
     '''            side_stream.wait_stream(main_stream)
        # The router's small kernels go ahead of the projection, which fills the device.''',
     '''            side_stream.wait_stream(main_stream)'''),
    (MS,
     '''            # The host plans loans from the gathered routes: sent ahead of the projection,
            # which runs meanwhile with the norm and the input gather.''',
     '''            # Gathered ahead of the projection: the host plans loans meanwhile.'''),
    (MS,
     '''                expert_input, self.pre_expert_norm
            )
        # The pre-expert norm does not need the routing: run it before the join.''',
     '''                expert_input, self.pre_expert_norm
            )'''),
    (MS,
     '''    ) -> _SpRoutes:
        """All-gather the shard's routing; count routes per expert if the pass lends."""''',
     '''    ) -> _SpRoutes:'''),
    (MS,
     '''            topk_scores=topk_scores.contiguous(),
            topk_ids=topk_ids,
            # Fetched on the host while the work issued after it is in flight.''',
     '''            topk_scores=topk_scores.contiguous(),
            topk_ids=topk_ids,'''),
    (MS,
     '''        """This rank's BF16 experts over an SP pass: a cuBLAS GEMM pair per expert on
        its rows, the fused path's activation and finalize, a block of routes and of rows
        at a time (a fifth of the fused path's scratch at 16,384 rows)."""''',
     '''        """This rank's BF16 experts over an SP pass, a block of routes / rows at a time: a
        cuBLAS GEMM pair per expert, then the fused path's activation and finalize."""'''),
    (MS,
     '''        ids = routes.topk_ids.reshape(-1) - first
        # This rank's routes by expert, in row order within one.''',
     '''        ids = routes.topk_ids.reshape(-1) - first'''),
    (MS,
     '''        # most half a block of rows (below 32 rows it leaves its kernel): a slot's
        # route, or the zero row for another rank's expert.''',
     '''        # most half a block (below 32 rows it leaves its kernel): a slot's route, or the
        # zero row for other ranks' experts.'''),
    (MS,
     '''        """SP with rank-local experts: every rank runs its experts on all rows (shards
        gathered in, partial sums reduce-scattered out), in entry-scatter padding and
        shard order."""''',
     '''        """SP with rank-local experts: each rank runs its experts on all rows (gathered in,
        partial sums reduce-scattered out), in entry-scatter padding and shard order."""'''),
    (MS,
     '''        """Build the kernels only eager prefill reaches (prefill graphs end at
        --cuda-graph-max-bs-prefill): one compiled or first loaded while serving runs
        beside other ranks' collectives."""''',
     '''        """Build the kernels only eager prefill (past --cuda-graph-max-bs-prefill) reaches,
        lest one compile or first load while serving, beside other ranks' collectives."""'''),
    # ---- srt/arg_groups/layernorm_sp_hook.py
    ("python/sglang/srt/arg_groups/layernorm_sp_hook.py",
     '''        # Lending and replicas run in the NVFP4 expert kernel (ranks of NUM_LOCAL_EXPERTS
        # experts); without it the flags would do nothing.''',
     '''        # Lending and replicas need the NVFP4 expert kernel: NUM_LOCAL_EXPERTS per rank.'''),
    # ---- srt/layers/muse_spark/muse_spark_fp4_moe.py
    (f"{LAY}/muse_spark/muse_spark_fp4_moe.py",
     '''        # One persistent kernel replaces the Marlin chain for its fixed shape: an EP
        # rank of 32 experts, 4096 wide, top-8, BF16, on Hopper.''',
     '''        # The persistent kernel's fixed shape: an EP rank of 32 experts, 4096 wide,
        # top-8, BF16, on Hopper.'''),
    (f"{LAY}/muse_spark/muse_spark_fp4_moe.py",
     '''        # experts_w13 / experts_w2 of every rank, by rank; set with the scales.
        # The peers' are views of their memory, so they are not buffers.''',
     '''        # Every rank's experts_w13 / experts_w2, set with the scales; the peers' are
        # views of their memory, not buffers.'''),
    # ---- srt/layers/muse_spark/muse_spark_nvfp4_moe.py
    (f"{LAY}/muse_spark/muse_spark_nvfp4_moe.py",
     '''        # them first, or a packed tensor carved from such a block pins it (~0.2 GB a layer).''',
     '''        # them first, or a packed tensor carved from such a block pins it.'''),
    # ---- srt/models/dflash.py
    ("python/sglang/srt/models/dflash.py",
     '''        """Projection of an SP pass's captured rows on their rank before the gather (a
        fifth of the bytes), or None: they then reach ``project_target_hidden`` raw."""''',
     '''        """Projection of an SP pass's captured rows on their rank before the gather, or
        None: they then reach ``project_target_hidden`` raw."""'''),
    # ---- kernels/ops/attention/muse_spark_qk_norm_rope_store.py
    (f"{OPS}/attention/muse_spark_qk_norm_rope_store.py",
     '''        reaches: the two largest row blocks, each at a row count divisible by 16 and one
        not (Triton specializes on it)."""''',
     '''        reaches: the two largest row blocks (Triton specializes on divisibility by 16)."""'''),
    # ---- kernels/ops/communication/muse_spark_all_gather.py
    (f"{OPS}/communication/muse_spark_all_gather.py",
     '''# SM90 pays the [M, N] gather inline. Measured on H200 at TP8, 8192 wide: it outgrows
# the GEMM saving past 64 rows; TP4 not measured.''',
     '''# SM90 pays the [M, N] gather inline. Measured at TP8; TP4 not measured.'''),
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
