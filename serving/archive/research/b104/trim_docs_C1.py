#!/usr/bin/env python3
"""Condense prose (docstrings, comments) of a PL9x tree, round C (patch room under the 400,000 B limit;
model: b98/trim_docs_q11.py).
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
     '''"""Routed NVFP4 experts of one Muse Spark expert-parallel rank as one persistent kernel.

One launch replaces the Marlin chain (align, gate/up GEMM, SiLU, down GEMM, finalize)
for W4A16 on Hopper; calls above 1,024 tokens run as launches of local routes. Packing
only permutes codes and re-encodes block scales exactly, and every BF16 rounding point
of the chain is kept: outputs differ only by fp32 sum order.
"""''',
     '''"""Routed NVFP4 experts of one Muse Spark EP rank as one persistent kernel.

One launch replaces the Marlin chain (align, gate/up GEMM, SiLU, down GEMM, finalize)
for W4A16 on Hopper; calls over 1,024 tokens run as launches of local routes. Packing
only permutes codes and exactly re-encodes block scales, and all the chain's BF16
rounding points are kept: outputs differ only by fp32 sum order.
"""'''),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     """# The post-expert RMSNorm the kernel applies: weight first, then normalize with this eps.""",
     """# The kernel's post-expert RMSNorm: weight first, then normalize with this eps."""),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     """# Rows of a route-row launch (MAXM of that build); each launch streams its experts again.
# 16,384 tokens put 16,384 routes on the mean of 8 ranks; 25% above is arbitrary.""",
     """# Rows of a route-row launch (that build's MAXM); each launch re-streams its experts.
# 16,384 tokens put 16,384 routes on the mean of 8 ranks; the 25% over is arbitrary."""),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     """# Kernel SCRATCH_PAIRS: rows per copy of the row scratch, the same for every build.""",
     """# Kernel SCRATCH_PAIRS: rows per copy of the row scratch, in every build."""),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     """# Kernel TILE_PAD_ROWS: padding rows of a launch's packed operand tiles (the kernel checks the size).""",
     """# Kernel TILE_PAD_ROWS: padding rows of a launch's packed operand tiles (kernel-checked)."""),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     """# Kernel WMIN: an expert needs this many tokens to take the wide-tile path.""",
     """# Kernel WMIN: the tokens an expert needs to take the wide-tile path."""),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     """# Kernel MAX_CTAS: the persistent grid its schedule arrays hold (H100 and H200 have 132 SMs).""",
     """# Kernel MAX_CTAS: the persistent grid its schedule arrays hold (H100 / H200: 132 SMs)."""),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     """# Kernel RMAX: rows a bank can hold after the local experts, for copies of other ranks' experts.""",
     """# Kernel RMAX: bank rows after the local experts, for copies of other ranks' experts."""),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     """# Calls of more tokens run as route-row launches, which do not move experts to replicas.""",
     """# Larger calls run as route-row launches, which do not move experts to replicas."""),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''    """Per-device scratch shared by every layer (1.06 GB); calls on a device must be
    serialized. Allocate it while the weights load: the first use may be inside a
    CUDA graph capture, and the KV pool is sized from what is free after loading."""''',
     '''    """Per-device scratch shared by every layer (1.06 GB); calls on a device must be
    serialized. Allocate while the weights load: first use may be in a CUDA graph
    capture, and the KV pool is sized from what is free after loading."""'''),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''    """One expert's matrix: w uint8 [R, K/2], sf e4m3 [R, K/16], rows [n_mt, 16] (row of each m-tile row)
    -> uint8 [n_mt, 32 granules, 1152]: granule G covers K [128 G, 128 G + 128): codes [chunk 2][lane 32][16 B]
    (a lane's word holds its 8 codes of one mma k-step), then scales [lane 32][chunk 2][rows g, g + 8]."""''',
     '''    """One expert's matrix: w uint8 [R, K/2], sf e4m3 [R, K/16], rows [n_mt, 16] (row of
    each m-tile row) -> uint8 [n_mt, 32 granules, 1152], granule G for K [128 G, 128 G +
    128): codes [chunk 2][lane 32][16 B] (a lane's word: its 8 codes of an mma k-step),
    then scales [lane 32][chunk 2][rows g, g + 8]."""'''),
    (f"{OPS}/moe/muse_spark_nvfp4_experts.py",
     '''    ``w13`` uint8 ``[experts, 2 * 4096, 4096 / 2]`` (two E2M1 codes a byte, gate then up
    rows), E4M3 block scales ``[experts, 2 * 4096, 4096 / 16]``; ``w2`` likewise for
    ``[experts, 4096, ...]``. Returns uint8 ``[experts, 512, 32, 1152]`` / ``[experts,
    256, 32, 1152]``: a unit per 16 output rows (8 gate + 8 up for w13) of 32 granules of
    128 input columns, 1024 B of codes then 128 B of scales; then ``spare_rows`` zeroed
    rows, for replicas.''',
     '''    ``w13`` uint8 ``[experts, 2 * 4096, 4096 / 2]`` (two E2M1 codes a byte, gate then up
    rows), E4M3 block scales ``[experts, 2 * 4096, 4096 / 16]``; ``w2`` likewise, 4096
    rows. Returns uint8 ``[experts + spare_rows, 512 / 256, 32, 1152]`` (w13 / w2): a
    unit per 16 output rows (8 gate + 8 up for w13) of 32 granules of 128 input columns,
    1024 B of codes then 128 B of scales; the spare rows (for replicas) are zero.'''),
    # ---- srt/layers/muse_spark/muse_spark_expert_lending.py
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''A large SP pass waits for its most loaded rank, so for one layer the busiest ranks lend
packed experts to the idlest: the borrower copies the expert's weights out of its owner's
tables and the two split its routes by row index. Every route is still computed once, by
the same kernel and weights; the plan comes from the pass's route counts, the same on
every rank.''',
     '''A large SP pass waits for its most loaded rank, so per layer the busiest ranks lend
packed experts to the idlest: the borrower copies an expert's weights from its owner's
tables and the two split its routes by row index. Each route is still computed once, by
the same kernel and weights.'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     """# A loan costs a weight copy and a kernel call: not for a few routes. 512 = four
# 128-route passes; a time model on recorded routing put 256 and 512 within 1%.""",
     """# A loan costs a weight copy and a kernel call. 512 = four 128-route passes; a time
# model on recorded routing put 256 and 512 within 1%."""),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     """# The borrowed call's fixed cost (about 0.1 ms on an H100), in routes of expert
# work; a borrower pays it once however many experts it hosts.""",
     """# The borrowed call's fixed cost (~0.1 ms on an H100) in routes of expert work; a
# borrower pays it once however many experts it hosts."""),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    (``[num_experts, _SPLIT_UNITS]``). Greedy, in integers (the same plan on every rank):
    the busiest rank that may still lend gives the idlest that may still borrow the
    expert whose split best evens the two out. A loan never moves load uphill."""''',
     '''    (``[num_experts, _SPLIT_UNITS]``). Greedy, in integers (the same plan on every rank):
    the busiest rank still able to lend gives the idlest still able to borrow the expert
    whose split best evens the two; a loan never moves load uphill."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     """    # Rows in the experts' packed layout, one per borrowed expert, and every slot's scales.""",
     """    # Packed-layout rows, one per borrowed expert, and every slot's scales."""),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    """Give this rank every rank's per-expert scales and packed tables (peers' through
    CUDA IPC), for borrowing. Collective; run while the weights load, so the scratch
    exists before the KV pool is sized."""''',
     '''    """Give this rank every rank's per-expert scales and packed tables (peers' via CUDA
    IPC) for borrowing. Collective; run while the weights load, so the scratch exists
    before the KV pool is sized."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     """    # Read every peer table once: peer access to a mapping is set up at its first
    # use, which is otherwise the first loan from that rank.""",
     """    # Touch every peer table: peer access to a mapping is set up at first use,
    # otherwise the first loan from that rank."""),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    """Start copying the borrowed experts' packed weights from their owners' tables into
    scratch slot ``j`` (loan ``j``) on the pull stream; returns the event marking them."""''',
     '''    """Start copying loan ``j``'s packed weights from its owner's tables into scratch
    slot ``j`` on the pull stream; returns the event marking the copies."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_lending.py",
     '''    """Row indices and outputs of the borrowed experts for the rows this rank took
    over, in ``num_slots`` slots (a host-known bound: no size read back), zeros after."""''',
     '''    """Row indices and borrowed-expert outputs of the rows this rank took over, in
    ``num_slots`` slots (a host-known bound: no size read back), zeros after."""'''),
    # ---- kernels/ops/moe/muse_spark_expert_lending.py
    (f"{OPS}/moe/muse_spark_expert_lending.py",
     '''    """Compile and load the lending kernels. Their first use is inside a large
    prefill forward, which would otherwise wait for the compiler."""''',
     '''    """Compile and load the lending kernels: their first use, in a large prefill
    forward, would otherwise wait for the compiler."""'''),
    (f"{OPS}/moe/muse_spark_expert_lending.py",
     '''    ``lent`` holds up to ``MAX_LENT_EXPERTS`` ``(expert, split)`` pairs: the routes
    to ``expert`` of rows with ``row % SPLIT_UNITS < split`` go to its borrower.''',
     '''    ``lent``: up to ``MAX_LENT_EXPERTS`` ``(expert, split)`` pairs, each lending the
    routes to ``expert`` of rows with ``row % SPLIT_UNITS < split``.'''),
    (f"{OPS}/moe/muse_spark_expert_lending.py",
     '''    ``borrowed``: up to ``MAX_BORROWED_EXPERTS`` ``(expert, split)`` pairs; the borrower
    takes the routes to ``expert`` of rows with ``row % SPLIT_UNITS < split``; pair ``j``'s
    expert is slot ``j`` of the borrowed tables. ``num_slots`` bounds the taken rows.''',
     '''    ``borrowed``: up to ``MAX_BORROWED_EXPERTS`` pairs as in `mask_lent_routes`, taken
    over; pair ``j``'s expert is slot ``j`` of the borrowed tables. ``num_slots`` bounds
    the taken rows.'''),
    # ---- srt/layers/layernorm_sp_pipeline.py
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''Each part runs its layers as an SP forward of its own, issues every TP exchange on
its own stream and hands the calling stream to the next part: one part computes
while another's exchange is in flight. The parts are threads passing a baton, at
the same exchanges on every rank.''',
     '''Each part runs its layers as an SP forward of its own, issues every TP exchange on its
own stream and hands the calling stream to the next part: one part computes while
another's exchange is in flight. The parts are threads passing a baton at the same
exchanges on every rank.'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     '''    """Unwinds a part that waits for its turn when another part has failed."""''',
     '''    """Unwinds a part waiting for its turn once another part has failed."""'''),
    (f"{LAY}/layernorm_sp_pipeline.py",
     """        # The copies land in tensors the caller has just allocated: behind what the
        # calling stream still has queued on those blocks' previous tenants.""",
     """        # The copies land in blocks the caller just allocated: behind the calling
        # stream's queued work on their previous tenants."""),
    # ---- srt/layers/muse_spark/muse_spark_expert_replicas.py
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     '''A decode layer waits for the rank with the most routed experts. Every rank keeps a
few rows after its own experts, filled at the layer's first lending pass with copies
of other ranks' experts; the expert kernel moves a routed expert to its copy's rank
when that leaves it fewer experts than the owner had. The choice simulates that rule
on the pass's own routing, in integers: the same table on every rank. Every route is
still computed once, by the same kernel and weights; only the summing rank changes.''',
     '''A decode layer waits for the rank with the most routed experts. Each rank keeps a few
rows after its own experts, filled at the layer's first lending pass with copies of
other ranks' experts; the expert kernel moves a routed expert to its copy's rank when
that leaves it fewer experts than the owner had. Each route is still computed once, by
the same kernel and weights; only the summing rank changes.'''),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     '''    """The kernel's rule on many steps: per-rank expert counts ``[ranks, steps]`` after
    the moves. In table order a routed replica goes to its host when the host would
    still compute fewer experts than the owner."""''',
     '''    """The kernel's rule (see `muse_spark_nvfp4_experts`) on many steps, in table order:
    per-rank expert counts ``[ranks, steps]`` after the moves."""'''),
    (f"{LAY}/muse_spark/muse_spark_expert_replicas.py",
     '''    """``(expert, host rank, bank row)`` of every replica, most routed first, from a
    pass's top-k physical expert ids (``[tokens, top_k]``). Greedy, in integers (the same
    table on every rank): each round runs the kernel's rule on decode-shaped steps of the
    pass and replicates the expert that most often keeps its owner the busiest rank (steps
    weighted inversely to their batch size's mean busiest count). Hosts in turn, skipping
    owner and full ranks."""''',
     '''    """``(expert, host rank, bank row)`` of every replica, most routed first, from a
    pass's ``[tokens, top_k]`` physical expert ids. Greedy, in integers (the same table
    on every rank): each round runs the kernel's rule on decode-shaped steps of the pass
    and replicates the expert that most often keeps its owner the busiest rank (steps
    weighted inversely to their batch size's mean busiest count). Hosts in turn,
    skipping owner and full ranks."""'''),
    # ---- kernels/ops/attention/muse_spark_verify_attention.py
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     """# Muse Spark's sliding window (keys a query sees, itself included); lean8s splits it over 16 CTAs.""",
     """# Muse Spark's sliding window; lean8s splits it over 16 CTAs."""),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     """# fp32 values one cluster hands to the cross-cluster merge: 128 query rows x (64 + max, sum, pad).""",
     """# fp32 per cluster for the cross-cluster merge: 128 query rows x (64 + max, sum, pad)."""),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     """# while every request's cluster still runs in the first wave. Measured on H100.""",
     """# while all requests' clusters run in the first wave. Measured on H100."""),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     """# merge_global in the kernel takes at most this many clusters per request.""",
     """# Kernel merge_global takes at most this many clusters per request."""),
    (f"{OPS}/attention/muse_spark_verify_attention.py",
     '''    """Plan for a sliding layer (``window`` keys per query, itself included) or a full
    layer (``window`` 0) of contexts up to ``max_context`` tokens; None where the kernels
    do not cover it."""''',
     '''    """Plan for a sliding (``window`` keys per query) or full (``window`` 0) layer of
    contexts up to ``max_context`` tokens; None where the kernels do not cover it."""'''),
    # ---- srt/models/muse_spark.py (patch-added lines only)
    (MS,
     """# Default of --layernorm-sp-min-tokens with rank-local experts: above the custom all-reduce's
# 16 MB (2048 rows of 4096); the value above that cap is arbitrary.""",
     """# Default --layernorm-sp-min-tokens with rank-local experts: above the custom all-reduce's
# 16 MB (2048 rows of 4096); how far above is arbitrary."""),
    (MS,
     """# Lending costs a copy, a second kernel call and a host plan. Measured (H100, recorded
# routing): slowest rank's expert time x0.98 at 4,608 rows, x0.87 at 5,120, x0.80 at 6,144.""",
     """# Measured with lending (H100, recorded routing): slowest rank's expert time x0.98 at
# 4,608 rows, x0.87 at 5,120, x0.80 at 6,144."""),
    (MS,
     """# From here an eager SP pass runs BF16 experts by expert. Measured on an H100 against
# the fused kernel at 4,096 / 8,192 rows: time x0.91 / x0.73, peak memory x0.49 / x0.29.""",
     """# From here an eager SP pass runs BF16 experts by expert. Measured (H100) vs the fused
# kernel at 4,096 / 8,192 rows: time x0.91 / x0.73, peak memory x0.49 / x0.29."""),
    # ---- srt/layers/muse_spark/muse_spark_fp4_moe.py (patch-added lines only)
    (f"{LAY}/muse_spark/muse_spark_fp4_moe.py",
     """        # experts_w13_scale / experts_w2_scale of every rank, by physical expert id;
        # set after loading under --layernorm-sp-lend-experts.""",
     """        # Every rank's expert scales, by physical expert id; set after loading under
        # --layernorm-sp-lend-experts."""),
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
