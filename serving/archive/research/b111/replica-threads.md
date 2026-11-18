# b111: replica table fill vs threads, streams, graphs, ranks (wt-codex-q12, read-only audit)

Tree: /home/ubuntu/okc-work/serving/wt-codex-q12 (uncommitted diff vs 297e54fd). Flags as briefed (R = 1,
16,384-row parts, 49,152-row passes, lend + pull). Paths below are relative to python/sglang/.

## Verdict

No hang or correctness defect found in the replica fill under these flags. The fill is a deterministic,
rank-identical, collective-free step inside one part's turn, stream-ordered before every reader. Findings
below are ranked; only #3 is a (weak, inferred) correctness dependency, the rest are performance/notes.

## Answers

### 1. Which forward fills, where, and is it rank-identical? (VERIFIED)
- Trigger: srt/models/muse_spark.py:1241-1247, inside `_forward_sp_experts_gathered`, branch taken only when
  `routes.counts is not None` and `self.sp_lends_experts` (1234-1236). counts exist iff `_sp_pass_lends(rows)`
  (1105-1111): `sp_lends_experts` and gathered rows >= `_SP_LENDING_MIN_TOKENS` = 5120 (135) and not capturing.
  `rows` = gathered (padded) rows, identical on all ranks (979, 1138). SP itself needs EXTEND and >= 4096 rows
  (srt/layers/layernorm_sp.py:113-127; min_tokens set at muse_spark.py:1509-1517).
- So: the first EXTEND forward with an SP pass (or SP part) of >= 5120 rows fills every MoE layer's table, layer by
  layer, in that same forward. `filled` is per layer (muse_spark_expert_replicas.py:35, set at 198) and is
  never reset: filled once, never refreshed.
- In a 3-part pass: part 0. Parts take turns deterministically (layernorm_sp_pipeline.py:63-87; admission
  45-46, 85-87; keep_order 63-71, called per layer at muse_spark.py:1628). Part 0 is always at least one
  exchange ahead; the fill sits between the expert-input gather (1226) and the reduce-scatter (1263) with no
  exchange in between, so part 0 reaches every layer's fill first. Part 0 runs on the calling thread
  (layernorm_sp_pipeline.py:140) = the scheduler's forward thread, on the forward stream (parts use the same
  stream: 113, 121). Part 0 is always 16,384 rows (layernorm_sp.py:223-237), so it always lends.
- Source rows: `routes.topk_ids[max(0, n - 8192):n]` with n = `sp_num_tokens()` = the PART's real tokens
  (set per part by sp_entry_scatter, muse_spark.py:1623 / layernorm_sp.py:153-160, saved and restored at each
  hand-over, layernorm_sp.py:396-400 and layernorm_sp_pipeline.py:78-84). The ids are the all-gathered routes,
  byte-identical on all ranks. Plan is pure numpy in integers (exact float64 matmul, comment at
  muse_spark_expert_replicas.py:114), same on every rank.
- No rank-local condition in the trigger: rows, capture state, flags, spec draft tokens, world size are all
  rank-identical; turn order is a host-deterministic coroutine schedule with no timing-dependent choice (the
  pull transport's spin at layernorm_sp_pipeline.py:267-273 only waits, it does not reorder).
- Collectives: none. No all-gather/all-reduce/barrier. The fill reads owners' static packed weights through the
  CUDA IPC views opened at load (`experts_w13_peers`, muse_spark_expert_lending.py:166-222) with plain
  `copy_` on the current stream (muse_spark_expert_replicas.py:187-193). The owner does not participate, so
  ranks cannot "disagree about entering" anything that blocks. It also adds no new GPU wait on other ranks.

### 2. Decode/verify reading a half-written table or row; graphs captured before the fill (VERIFIED)
- Readers: `_forward_experts_kernel` (srt/layers/muse_spark/muse_spark_fp4_moe.py:573-593) passes the bank
  (`replicas.w13/w2/w13_scale/w2_scale`) and `replicas.table` on every non-lending call; the kernel only uses
  the table in token builds (<= 1024 tokens; kernels/ops/moe/muse_spark_nvfp4_experts.py:324-339,
  `REPLICAS = !ROUTE_ROWS` at nvfp4_experts.cuh:165).
- Graph visibility: the table is read on device at every launch, `__ldg(p.rep)` / `__ldg(p.rep + 1 + lane)`
  (nvfp4_experts.cuh:1940-1942); `p.rep` is a pointer (nvfp4_experts_launch.cuh:239). The CUtensorMaps are
  built over the whole bank incl. the replica row (launch.cuh:46, 66-80). The fill writes all of these IN
  PLACE (row copy, scale element writes, `table[:n] = ...`), and the banks are allocated at weight load
  (muse_spark_nvfp4_moe.py:153-185) before capture. So graphs captured with an all-zero table (count 0 = no
  moves) see the filled table at later replays. No host-side flag about replicas is baked into any graph.
- "Early" path: `REPLICAS_EARLY` is a compile-time constant of the A-only builds (cuh:166-170, chosen by token
  count at muse_spark_nvfp4_experts.py:110-118); whether to move is decided on device from rep_n and the
  call's ids (cuh:1964-1968, 2024-2032). Nothing about the table's contents is captured as a constant.
- Half-written: impossible on the GPU because the copies, the scale writes and the table H2D copy are all on the
  forward stream, the same stream every later forward (prefill, verify, decode, graph replays) uses (scheduler
  uses one forward stream: managers/scheduler.py:1160-1165). Within the fill pass itself nobody reads the table
  or row 32: every SP call has >= 4096 rows, so lending (`run_experts` passes the 32-row views and no table,
  muse_spark_expert_lending.py:296-307) or route-row builds (`bank_row(e) = e`). Peers' IPC views cover rows
  0-31 only (shape taken from `experts_w13`), so no peer ever reads another rank's row 32.

### 3. Races between the parts (VERIFIED)
- Only one part runs Python at a time (semaphore hand-off, layernorm_sp_pipeline.py:74-87), and `fill` has no
  exchange or hand-over inside, so it completes within one turn; `filled = True` is published to other threads
  through the semaphore release/acquire (and the GIL). Parts 1-2 then see `filled` and skip. Even in a
  different turn order the result would be the same on every rank, because the order is deterministic.
- GPU ordering: all parts' compute and the fill share one stream; exchanges' side streams `wait_stream(main)`
  first (layernorm_sp.py:191, pipeline.py:255); lending's pull waits on main (expert_lending.py:230).
- Host sync inside the fill (`source.cpu()`, muse_spark.py:1247) drains the shared stream. Not a deadlock: by
  the transport's protocol every event that main waits on was already recorded host-side by its producer
  (pipeline.py:263-284), and all ranks have issued the same exchange set at that point. The 300 s peer timeout
  is far away (planning is ms per layer).

### 4. First lending forward not a full pass (VERIFIED)
- Graph capture / dummy runs: excluded (`not is_current_stream_capturing()`, muse_spark.py:1110). Prefill
  graphs <= 2048 rows are below SP's 4096. No large dummy forward at startup (prepare_before_cuda_graph_capture
  2094-2133 warms kernels on 1-row inputs; post_load_weights runs only collectives and transport timing).
- Short requests (< 4096 tokens, or SP 4096-5119 rows): no lending, no fill; the table stays count 0 on
  every rank and the kernel moves nothing. Consistent.
- Single-part or non-pipelined pass (5120..20479 tokens, or `_split_pass` refused): fills on the calling
  thread from the last <= 8192 real rows of the pass. Consistent.
- 0 local tokens on a rank: impossible in SP (equal padded shards; all decisions use gathered rows/counts).
- `fill` cannot crash on short sources: rows >= 5113 real, so `_decode_steps` always yields steps (an empty
  list would raise at muse_spark_expert_replicas.py:110).
- Consequence of an odd first pass: an unrepresentative table (performance only), never a rank-inconsistent
  one.

### 5. R = 1 at 8 ranks (VERIFIED)
- Table: REPLICA_TABLE_INTS = 1 + 8 * 4 = 33 int32 (muse_spark_nvfp4_experts.py:60-62); with R = 1, 9 used:
  count = 8, then 8 entries `id | host << 8 | 32 << 16`. Unused ints stay 0; the kernel gates on
  `lane < rep_n` (cuh:291, 1972). Bank rows 33 (<= NEXP + RMAX = 36 check, launch.cuh:46).
- Choice: greedy over 8 rounds (`num_ranks * rows`, replicas.py:131): the expert with the largest simulated
  decode-step credit (ties: routes, then id). Host = round-robin `turn % 8`, skipping full ranks and the owner
  (139-143); `candidate` guarantees an eligible host exists among the 8 tried, so host != owner always holds.
  Result: exactly 8 replicas, one per rank, row 32 each, table sorted most-routed first (kernel lane order =
  simulation order, 149-151, 163-165).
- No R-specific arithmetic: no division by R or R-1, no modulo R, arrays sized by RMAX (4) in the kernel;
  `k = row - 32 = 0`; unused hg = NO_ID and ha bytes = 32 never match (cuh:252-253, 264-270). `_TIE_SHARES`
  840 divides tie counts 1..8. No off-by-one found (lane 31 reads index 32 of 33 ints).

### 6. Lossless (VERIFIED with one INFERRED clause)
- The row copy is a byte copy of the owner's packed unit rows (codes + block scales in the granules), w13 and
  w2 (replicas.py:190-191). Global scales are copied exactly (float32 -> Python float -> float32 round-trip,
  expert_lending.py:184-185, 209-214).
- The kernel computes a replica row by the same code with `bank_row` / `alias_row` substitution
  (cuh:236-238, 264-270, 2112-2113); each route is computed exactly once (owner skips lent slots, host takes
  them, same rule on every rank).
- INFERRED: what changes is which rank's bf16 partial sum carries an expert, so outputs differ from the
  no-replica configuration in sum grouping only (same precision as stock), and they depend on batch
  composition (the moves depend on the whole call's routing), like stock Marlin's batch variance.

## Findings, ranked

1. (Low, performance, VERIFIED) The source rows are NOT "the pass's last rows" as the comment at
   muse_spark_expert_replicas.py:22-24 says. In a pipelined pass it is part 0's last 8,192 rows, i.e. tokens
   8,192..16,383 of the first >= 5,120-row SP forward of the server's life (muse_spark.py:1243-1247). The
   table is never refreshed. If that first long prompt is a system prompt or tool list, the table models
   decode badly. This costs performance only.
2. (Low, performance, VERIFIED) The fill pass pays a full drain of the forward stream per MoE layer
   (`source.cpu()` on the main stream, muse_spark.py:1247) plus numpy planning: the pipelining overlap of that
   one pass is lost (62 layers in the rig's target config). This is a one-time cost. The 300 s peer timeout
   is not at risk.
3. (Low, correctness dependency, INFERRED) Replica moves are decided per call from ALL M rows' ids, including
   CUDA-graph padding rows: Muse routing does not mask padded rows (no num_token_non_padded in
   `_routing_op`, muse_spark.py:795-811), and the kernel counts `npairs = p.M * 8` (cuh:1919, 1966-1967, 2087-2096). If any
   rank's ids differed for any row, owner and host could disagree on a move, and a real token's route would be
   computed twice or not at all: silently wrong output, no hang. Stock only needs agreement on real rows.
   This should hold because the router input is post-all-reduce and replicated, and stock EP already assumes
   the same for real rows. It is an assumption I did not verify path by path.
4. (Note, memory, VERIFIED arithmetic) R = 1 adds one bank row per MoE layer: 512*32*1152 + 256*32*1152 =
   28.3 MB (27 MiB) per layer, about 1.75 GB over 62 layers, allocated at load (before KV sizing). The fill
   itself allocates only a few KB.
5. (Note, VERIFIED) EP rank == TP rank is assumed: table host = `tp_group.rank_in_group`, the kernel's own
   rank = `local_start / 32`. This holds for TP8/EP8 with one group, the same assumption lending makes.
