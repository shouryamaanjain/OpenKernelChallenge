# Audit D: `patch-PL9q9.diff` (cc88331d6e82b21b, 399,632 B) + layout D flags, for the Nov 19 scored run

Fresh read-only auditor, Nov 18. I read RULES.md and then the code. Read the earlier whole-patch audit only for context.
No GPU, no `okc`, no edits. Line numbers are in `snap-PL9q9/python/sglang/` unless prefixed `diff:`.

## VERDICT: GO WITH RISKS (no blocker found)

Ranked risks:
1. **First run of three staggered parts on 8 ranks (and of 49,152-row passes on the judge).** I found no hang path in the
   code (section 3). The ways it could still fail end in a crash, not a silent hang: the 300 s peer timeout,
   or a scheduler exception that SIGQUITs the server. This is a reason to check the EXACT patch and flags
   before the scored run. Use 32 users, because that rung has the most mixed passes and the fullest KV pool.
2. **KV pool about 6% smaller than Nov 18 with no host tier (performance and TTFT at 32 users, not validity).** At
   0.726 with R=1 and 3-part outboxes, the static budget changes by +0.824 - 0.671 - 1.699 = **-1.55 GB**. At about
   8.25-8.4 KB per token per rank that is about -185K tokens: **~2.83M against Nov 18's 3,021,734**. 32 conversations at
   their last turn need about 2.75M. The margin over the worst case shrinks from ~9% to ~3%. Evictions now mean
   re-prefill. Read `max_total_num_tokens` and the 32-user later-turn TTFT p90 in the check.
3. **Memory reading.** My prediction from the code is **-3.2 to -5.5 GB** (section 5). It stays below +2 GB even with
   the calibration's ~1.7 GB fit error. What could break it: the pass bound is soft, the multimem buffer is outside
   the allocator (+256 MiB vs Nov 18), and there is fragmentation from mixed pass sizes that the replay ladder does
   not model.
4. **LOW, unchanged from earlier audits:** lending's extra bf16 rounding of a partial sum. `min-free-slots-delay=12`
   acts only near 32 running requests. `_SM90_MAX_TOKENS[8192]=64` sits between the 4- and 16-user decode sizes.

## 0. Identity of what was audited
- `sha256(patch-PL9q9.diff)` = cc88331d6e82b21bc14a560a196fe97a1105c18c700d70e480dfa039574a576d, 399,632 B (368 B under 400,000).
- `git archive 297e54fd python/sglang` + `git apply patch-PL9q9.diff` is byte-identical to `snap-PL9q9/python/sglang`
  (`diff -rq` empty). So everything below is the code that will run.
- Flags give: part tokens P = 16,384, max pass = max(chunked, max_prefill) = 49,152, R = 1, fraction 0.726.

Cuts at these flags (`layernorm_sp.py:225-239`; verified by script):

| Pass rows | Parts |
|---|---|
| 49,152 | 16,384 / 16,384 / 16,384 |
| 25,008 | 16,384 / 8,624 |
| 45,000 | 16,384 / 16,384 / 12,232 |
| 40,000 | 16,384 / 16,384 / 7,232 |
| 36,000 | 16,384 / 19,616 |
| 36,863 | 16,384 / 20,479 |
| 20,480 | 16,384 / 4,096 |
| 20,479 | one unpipelined SP pass |

- Outboxes: `pipeline_outboxes(49152)` = (3 parts, 20,480 rows). Capacity = 2 x 20,480 x 8,192 = 335,544,320 B
  (`muse_spark.py:2148-2149`).
- The largest possible part, 20,479 rows padded to 20,480, has an o_proj partial of exactly capacity. `<=` keeps it
  on the pull path (`layernorm_sp.py:280`).

## 1. Lossless: OK (one LOW note)
The paths these flags enable:
- **Pipelined parts** (`muse_spark.py:1664-1711`, `layernorm_sp_pipeline.py:295-369`).
  - Each part is an EXTEND batch of its rows, with prefix lens advanced (`pipeline.py:336-341`) and positions sliced
    from the parent.
  - Later parts read earlier parts' KV from the FP8 cache, as stock chunked prefill does.
  - Cuts fall at multiples of 16,384 of the pass. For a lone 74,160-token prompt that reproduces stock's 16,384 chunk
    boundaries exactly: pass 1 cut at 16,384 / 32,768, pass 2 at 65,536. For mixed passes it reproduces stock's
    boundaries whenever stock packs the same requests in the same order.
  - The last-part merge (remainder < 4,096) makes a larger chunk. Tokens then see bf16 instead of fp8 keys: higher
    precision, not lower. Same class as a chunk-size flag.
- **Pull exchanges** (`pipeline.py:246-292`, `layernorm_sp.py:306-335`).
  - Gathers are byte copies.
  - The reduce-scatter is `torch.sum(addends, dim=0, out=...)` over bf16 addends. It accumulates in fp32 and rounds
    once, which is at least as precise as NCCL's bf16 ring or the custom AR.
- **Lending** (`muse_spark_expert_lending.py:295-344`).
  - Every route is computed once, on byte-identical weights.
  - The plan is integer and derived from identical counts.
  - **LOW:** `partial.index_add_(0, rows, outputs)` (line 344) adds bf16 to bf16, one more rounding on lent rows only.
    This is the same class as EP partition and ring rounding; it is not a lower-precision operand.
  - Padding slots add exact zeros.
- **Replica rows** (`muse_spark_expert_replicas.py:184-214`).
  - Byte copies with the owner's scales. A moved route is computed once, on the host rank.
  - They are only used by calls of <= 1,024 tokens (`muse_spark_nvfp4_experts.py:67, 332-347`). SP passes never move
    routes.
- **By-expert BF16 path** (`muse_spark.py:1165-1235`).
  - Compared with stock `_forward_triton` (`muse_spark_bf16_moe.py:506-545`, unpatched): stock runs `no_combine=True`
    (line 225). The down GEMM therefore does **not** apply routing weights: `mul_routed_weight = not
    apply_router_weight_on_input and (not no_combine or ...)` = False (`fused_moe.py:932-933`).
  - Ours also leaves weights to the same `fused_post_expert_norm_weighted_sum`, with the same `silu_and_mul`
    (`fused_moe.py:61-66`).
  - Non-local slots read a zero row, as stock's filtered `-1` slots do.
  - The GEMMs run with `allow_bf16_reduced_precision_reduction=False` (1195, restored in `finally` 1213): fp32
    reduction, rounded once. That is more precise, not less.
  - Every finalize slice has at least 2,048 rows (rows >= 8,192, slices of <= 4,096).
- **Skipped work:** none found. Every rank runs its experts on every gathered row, padding included.

## 2. Special-casing of workload or load levels: OK
- No code reads user counts, prompt lengths, token ids or the rung.
- Thresholds are measured crossovers or capacities and apply uniformly: `_SP_GATHERED_EXPERTS_MIN_TOKENS` 4096 (133),
  `_SP_LENDING_MIN_TOKENS` 5120 (136), `_SP_SORTED_BF16_MIN_TOKENS` 8192 (139), `_MIN_PART_TOKENS` 4096,
  `_MAX_PARTS` 8, `_PASS_BYTES_PER_ROW`, `SOURCE_ROWS` 8192, `_TIE_SHARES` 840.
- The replica planner uses powers of two and `speculative_num_draft_tokens`, not 1/4/16/32 (`replicas.py:63-82, 196-201`).
- `_WARM_UP_SHARD_ELEMENTS` and the QK-norm warm-up rows (8192, 65536) are warm-up sizes, not behaviour.
- The 49,152 / 16,384 values are flag values. The rules allow tuning flags.
- `min-free-slots-delay=12` is a stock flag. Its auto value is 4 for DFlash at 32 slots (`min_free_slots_delayer.py:21`).
  At 12 it only acts when fewer than 12 slots are allocatable, i.e. near 32 running requests. It is allowed, but it
  is the item closest to load tuning (LOW, already in the Nov 18 run).

## 3. Hang risks with three staggered parts on 8 ranks: OK (RISK 1: never run there)
**Baton (`layernorm_sp_pipeline.py:29-149`).**
- Admission: with 3 parts, `_admitted` starts at 1 (line 49). It rises by one each time part 0 regains the baton
  (88-90).
- Trace: part 0's 1st exchange has nobody to hand to. At the 2nd it hands to part 1. Part 1 hands back to 0 (count 2).
  At part 0's 3rd it hands to 1, then 1 hands to 2, then 2 hands to 0.
- `_admitted`, the round robin `_next_running` (58-64) and `keep_order` depend only on program order and per-part
  exchange counts. Those counts are identical on every rank (below). So every rank produces the same turn sequence.
- Exactly one thread holds the baton. `hand_over` releases, then acquires (83-84). A semaphore cannot lose a wake-up.
- `_finish` (92-98) sets `_admitted` to all parts, so an unadmitted part is still released and exits (it skips its
  body if `_failure` is set, 104).
- Part 0 never blocks in `keep_order` (range(0) is empty). Part j only waits for parts < j, which run in round robin.
  No livelock.

**Cross-rank waits.**
- A part records its event and publishes its count *before* `hand_over` (`pipeline.py:270-273`). It spins on the
  host until every rank's count for the same (part, exchange) is there (274-280). Only then does it queue
  `wait_event` on the peers' IPC events (289).
- Ranks share one turn sequence. A rank spinning on (p, k) needs a record that sits earlier in that same sequence.
  Suppose a cycle existed: rank A waits for B's record of (p, k), B waits for A's record of (q, j). Then A's
  (q, j) record is earlier than B's position, and B's position is earlier than A's, which is impossible.
- Device side: every `wait_event` targets a record the peer's host already issued. That record sits only behind work
  waiting on earlier, already-issued records. The GPU dependency graph is therefore acyclic in host time.
  - The host syncs inside a turn cannot deadlock: `trim_cache` (`layernorm_sp.py:455`), `read_counts` (`lending.py:173`)
    and the first-pass replica `.cpu()` (`muse_spark.py:1264`).
- No NCCL kernel runs inside a pipelined pass at these flags:
  - every payload fits the capacity (largest = o_proj / dense down partial, <= 335.5 MB);
  - the taps shard is 2,048 x 40,960 x 2 = 168 MB;
  - the expert partial is 4,096 wide (`muse_spark_nvfp4_experts.py:25`).
  - So the persistent expert kernel never shares SMs with a spinning collective.
  - The router side stream is joined before the next exchange (`muse_spark.py:985-991, 1024-1025`).

**Outbox reuse, `_SLOTS = 2` (`pipeline.py:152-154, 236-244, 263-271`).**
- Slots are per part: `[rank][part][slot]`, allocated as parts x 2 (172, 219-222). A third part gets its own two slots
  and its own stream (`layernorm_sp.py:390-392, 408`).
- Slot `k%2` of part p is rewritten at exchange k+2. That happens on main after `main.wait_event(arrived(k+1))` (292).
  `arrived(k+1)` waited for every peer's `posted(k+1)`. Each peer recorded `posted(k+1)` on its main stream after its
  own `main.wait_event(arrived(k))`, which follows its copies out of our slot k%2.
- The waited record is the right one. A peer cannot re-record the same slot (exchange k+2) before we record k+1,
  because its spin for k+1 needs our count.
- `partial_out` / `next_outbox` (`layernorm_sp.py:284-296`) pick slot `(sent+1)%2`, the slot `exchange` then uses.
  No exchange sits in between: `run_experts` has none (`lending.py:295-344`), and `_forward_sp_experts_gathered`
  evaluates `partial_out` after its input gather (`muse_spark.py:1243, 1274`).
- Across passes, per-part `_sent` counters (233) continue in lockstep, so 2-part and 3-part passes interleave
  safely. Part 2's slots simply idle in 2-part passes.

**Parts with different row counts (74,160 = 49,152 + 25,008 = 16,384 + 8,624).**
- A 2-part pass builds a 2-part `Pipeline`, with no stagger (line 49).
- Each exchange is matched by (part, sequence number). Shapes per part are equal on all ranks (padded shards), and
  the reader slices peers' outboxes with its own `into` shape (282-290).
- The 8,624-row part pads to 8,624 (= 1,078 per rank). Odd per-rank row counts are fine for the copies and kernels
  I read.

**KV order for split requests, a mixed tail + head (pass 2 = A[49,152..74,159] + B[0..24,143]).**
- `split_extend_batch` gives the middle part both sequences with advanced prefixes (`pipeline.py:318-341`).
- Proof that an earlier part's layer-L KV write is queued before a later part's layer-L attention:
  - Exactly ONE exchange (the qkv all-gather, `linear.py:619-620` -> `layernorm_sp.py:626`) sits between
    `keep_order(L)` (`muse_spark.py:1643`) and the KV write (`muse_spark.py:596`).
  - When part j passes `keep_order(L)`, every earlier part i has had its turn after the last advance of the parts
    before it. Round robin visits i before j, so i is blocked at its layer-L qkv gather or later.
  - j's own qkv-gather hand-over then gives i a turn first, in which i writes layer-L KV.
  - All parts use one main stream (`pipeline.py:121-129`), so queue order is execution order.
- A part that holds no rows of a request simply excludes it (`pipeline.py:321`).

**Exceptions.**
- An exception in a part sets `_failure`. `_finish` passes the baton on. Every other part raises `_PartAbandoned` at
  its next resume (85-86), and `run` re-raises it on the calling thread (147-148).
- Peers stop at their spin. The scheduler process dies on the exception and SIGQUITs the server, or peers time out
  at 300 s. Either way the result is a crashed run, not a silent hang or a wrong result.
- One residual path (very unlikely): an exception inside `on_thread`'s `with` *before* `_run_part` calls `_finish`
  without holding the baton (131-134).

**Same decisions on every rank.** These all come from identical shapes, flags or all-gathered ids:
- `runs_sp`, `pipelines_pass` (`layernorm_sp.py:375-387`; `is_translating` is only unified / fused-draft,
  `kv_index_translator.py:147`), cuts, `_sp_pass_lends/sorts`, `_pulls`, `partial_out`;
- the lending plan (int histogram plus integer greedy), `replicas.filled`, `plan_replicas` (integer numpy; float64
  sums of integers below 2^53);
- the IPC "usable" flag (min over ranks, `layernorm_sp.py:258`).

`bound_pass_memory` / `trim_cache` are rank-local and contain no exchange. `_split_pass`'s `except` (1658) is rank-uniform
for identical batches; only a rank-local error such as OOM would diverge, and that ends in a crash.

## 4. State kept between calls: OK
- `_pipeline` is reset in `finally`, and the whole pass's `num_tokens` and attention metadata are restored
  (`layernorm_sp.py:412-417`).
- Per-part save/restore covers both mutable globals the parts share (400-404).
- `_pass_budget` is the same constant every pass (rows from flags). `_reserved_bound` is reset at every SP pass start
  (446).
- So a 49,152 pass after a smaller one, or the reverse, starts from `allocated + _unreleasable + budget` and trims
  caches left by other sizes (447, 454-459).
- `_unreleasable` is read once (441-444). It only loosens the bound.
- Transport counters, events and memmap are monotonic and lockstep (above).
- The lending scratch is one per device for all layers (`lending.py:131-152`). Parts serialize its use through the
  shared main stream: `_pull` waits on main (249) before overwriting slots the previous borrowed call read.
- Expert scratch call-parity: all calls are on one stream and every call completes.
- Replica table: filled once per layer, at the first lending pass, from **part 0's** last 8,192 real rows. With
  layout D that is rows 8,192-16,383 of the first prompt served (the 1-user rung), not "the pass's last rows" as the
  comment says.
  - Performance only. It is deterministic across ranks.
- The global cuBLAS flag is toggled inside one turn with no hand-over inside (`muse_spark.py:1193-1213`).

## 5. Memory
| Item | Size per GPU | When |
|---|---|---|
| Pull outboxes 3 x 2 x 335.5 MB (`pipeline.py:172-175`) | **2.013 GB** (1.875 GiB); Nov 18 had 1.342 | load: inside the fraction, shrinks KV |
| Timed exchange, payload + 8 x capacity (`layernorm_sp.py:212-213`) | 3.02 GB, freed + `empty_cache` (272) | load only, before KV sizing |
| Replica bank, R=1: 60 layers x 28.31 MB | 1.70 GB | load (`nvfp4_moe.py` pack `spare_rows`): shrinks KV |
| Expert-kernel scratch / lending scratch | 1.06 GB / 57 MB | load |
| Pass bound, 49,152 x 224 KiB (`layernorm_sp.py:422, 439-440`) | **10.5 GiB** allowance (7.0 at 32,768) | dynamic |
| Taps output, 49,152 x 5 x 8,192 bf16 (`muse_spark.py:1685`) | 3.75 GiB, one block | dynamic, at part 0's end |
| Hidden output; input embeddings of the pass | 0.75 GiB each | dynamic |
| In-flight per part: gathered input / addends 268 MB each; by-expert BF16 ~1-1.5 GB per 16,384-row part (`down` = max(total, 2 rows)+1 rows x 4,096, worst 1.07 GB) | ~2 GiB over 3 parts | dynamic |
| Stock Triton BF16 path for last parts of 4,096-8,191 rows (e.g. 40,000-row passes), 320 KiB/row | <= 2.5 GiB | dynamic, at the end of the pass beside taps |
| Drafter on 49,152 rows: fc [49,152, 1,024] + gathered [49,152, 8,192] + norm | ~1.6 GiB | dynamic |
| Multimem fc buffer, `recommended_max_tokens` = 49,152 (`dflash.py:794`, `triton_symm_mem_ag.py:335`) | **768 MiB** (512 at 32,768) | first eager drafter call, after KV sizing, **outside torch's allocator** |

How the KV pool is sized: after capture, KV = free memory - `pre_model_load_memory` x (1 - fraction)
(`kv_pool_runtime.py:75`). So load-time items shrink KV and do not raise the peak.

Reading prediction, anchored on Nov 18's scored -6.8 GB (PL9q1, 0.72):
- +0.006 x 137.3 GB = **+0.82**;
- dynamic: your replay +11.0..12.3 GiB against PL9q1's +10.0..10.8 = **+0.2..+2.5 GB**;
- multimem **+0.27**;
- = **-5.5 to -3.2 GB**.
- If instead the brief's two-part q9 replay (+9.2..9.6) is the -6.8 anchor: -4.2 to -2.4 GB.
- Either way, at least 4.4 GB under +2 GB nominally, and at least 2.7 GB under it after a +1.7 GB fit error.

What could make it wrong:
- The bound is soft. Trims run only at all-gathers. After a trim the bound ratchets up to reserved + budget/8
  (1.3 GiB, line 458). MoE-stage transients between gathers are unbounded.
- Allocations outside torch's allocator that the replay cannot see: multimem, NCCL, and one cuBLAS handle and
  workspace per part thread (3 now).
- Rig recordings scaled from smaller passes: the single 3.75 GiB taps block and 2 MB rounding may fragment
  differently.
- The 32-user mix of pass sizes, and any re-prefills caused by risk 2.
- Never size from a check reading. The Nov 17 lesson stands.

**KV pool consequence (risk 2):**
- Static change vs Nov 18 = +0.824 - 0.671 - 1.699 = -1.546 GB, about -185K tokens: ~2.83M vs 3,021,734.
- 32 x (74,160 + 12 x 973 + 220) = 2.75M at the end of every conversation.
- 0.737 would restore Nov 18's pool, at about +1.5 GB on the reading (predicted -4.0..-1.7).
- R=0 at 0.72 would cost only -80K tokens.

## 6. Dead for this flag set, dangerous at an edge
- **chunked-prefill-size > 8 x part-tokens (> 131,072).** `_part_tokens` grows with the pass, so the outboxes' part
  count and the pass's part count disagree.
  - Example: max 200,000 gives outboxes for 7 parts (36,864 rows), but a 131,072-row pass cuts into **8 parts**.
    `self._outboxes[rank][7, slot]` / `_recorded[rank, 7]` / `_sent[7]` then raise `IndexError`
    (`layernorm_sp.py:225-246`, `pipeline.py:243, 263-271`). Crash.
- **`--chunked-prefill-size -1` with pull.** Validation only requires max(chunked, max_prefill) > 0
  (`layernorm_sp_hook.py:66-69`). Without chunking, the scheduler admits a first request above the input cap
  (`schedule_policy.py:1627-1633`), so a 74K pass against outboxes sized for 16,384 crashes the same way.
- **Split refused** (`muse_spark.py:1651-1662`). It falls back to ONE unpipelined 49,152-row SP pass (~2x live memory
  per row): likely a memory flag. It needs a ForwardBatch field `filter_batch` rejects; Nov 18's two-part run
  shows the judge's batches split.
- **IPC judged unusable** (`layernorm_sp.py:268-270`). Pipelined passes fall back to NCCL on part streams beside
  the persistent kernel: the co-residency deadlock class (earlier R3b). Also UB: outboxes freed while peers still
  map them. The judge clears the 50 GB/s bar by ~8x.
- **Taps tensor** at 49,152 rows = 2,013,265,920 elements (94% of 2^31) and 4.03e9 bytes. The consumers I read are
  int64-safe: cuBLAS fc, torch copies and index ops. A kernel indexing it in int32 *bytes* would break, and any
  chunk above ~52,400 rows crosses 2^31 elements.
- Chunk not a multiple of the part size: fine. Every pass's largest part is <= part + 4,095 <= the outbox rows.
  Per-rank rows not divisible by 8: only tp-padding is needed. The pull copies are byte ranges.

## 7. TTFT: OK (RISK low; KV note in risk 2)
- The scheduler is unpatched. Passes are capped by `rem_chunk_tokens` = 49,152 (`schedule_policy.py:890, 943, 1646`).
- `min-free-slots-delay` is skipped while a chunked request is in flight (`scheduler.py:4106-4108`).
- A later-turn request waits for the current pass, plus further passes of a chunked request only while that request's
  remainder exceeds 49,152. This workload's 74,160-token first turns never do that, so it joins pass 2. Worst case is
  about 1.6 + 0.85 s.
- The Nov 18 layout's worst case was about 2 x 1.07 + its own pass: the same total.
- Nov 18 scored later-turn p90 was 0.155 / 0.181 / 0.246 / 1.409 s. Against stock checks (0.254 / 0.343 / 2.808 at
  4 / 16 / 32 users) that is a ratio of about 0.5-0.7, against a limit of 2.0.
- First turns: 2 passes instead of 3.
- Nothing in our code holds a request. The only waits are failure timeouts and one-time first-pass syncs (the replica
  fill: 60 layers, once).

## Before the scored run
- One check with the exact patch and all 12 flags at 32 users. Read `over_stock_gb` only as a sanity bound, plus
  `max_total_num_tokens` (expect ~2.83M) and the later-turn TTFT p90.
- Decide the fraction from the KV trade-off in section 5, not from the check's memory reading.

## Could not verify
- Behaviour of 3 parts on 8 real ranks and IPC event visibility under 3 concurrent exchange streams (reasoned, not
  run).
- The alloc-replay numbers themselves.
- Whether any drafter kernel at 49,152 rows has an int32 or launch limit.
- The judge's actual post-D pool size.
- Bit parity of the NVFP4 and verify kernels (as before).
