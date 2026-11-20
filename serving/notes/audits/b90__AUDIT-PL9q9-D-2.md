# Second audit of layout D: patch-PL9q9.diff (cc88331d) + the Nov 19 flags

Independent, read-only (no GPU, no `okc`, no edits). I formed the view below from RULES.md and the code first, and read
`AUDIT-PL9q9-D.md` only at the end (section 9). Line numbers are in `snap-PL9q9/python/sglang/` unless marked `stock:`.

**What I audited:**
- Patch: `patch-PL9q9.diff`, sha256 cc88331d6e82b21b…, 399,632 B.
- Flags: swa 0.15, no HiCache, SP, prefill graphs to 2,048, **mem-fraction 0.725**, min-free-slots-delay 12, lend
  experts, pull, part 16,384, chunked prefill 49,152, max prefill 49,152.
- **No replica rows.**
- Checks run at 1 and 4 users, then 32.

## VERDICT: GO WITH RISKS (no blocker found)

---

## 1. The 16-user and 1-user loads (what a 32-user check does not show)

**Cuts** (`layernorm_sp.py:225-246`; `_MAX_PARTS` 8 at :176, `_MIN_PART_TOKENS` 4,096 at :178). The part size stays
16,384 up to 131,072 rows.

| Pass rows | Parts |
|---|---|
| 49,152 | 3 x 16,384 |
| 36,864-49,151 | 16,384 / 16,384 / 4,096-16,383 |
| 20,480-36,863 | 16,384 / 4,096-20,479 |
| 4,096-20,479 | one unpipelined SP pass (NCCL on the main stream: `_exchange` yields when `_pipeline is None`, :186-189) |
| < 4,096 | no SP at all |

The outboxes are sized for 3 parts of 20,480 rows (`pipeline_outboxes`, :242; `muse_spark.py:2147-2149`). The
scheduler cannot exceed 49,152 rows: `add_chunked_req` and `add_one_req` truncate to `rem_chunk_tokens`
(stock `schedule_policy.py:1140-1222`), and `budget_state` (:874) stops at 0.

**Lone long prompts.**
- A 95K prompt runs as 49,152 (3 parts) + 45,848 (16,384 / 16,384 / 13,080, prefix 49,152).
- Prompts over 98,304 tokens add a third pass. Its remainder is either an unpipelined SP pass or a non-SP pass.
- Every part is at least 4,096 rows. It lends from 5,120 rows (`muse_spark.py:136`) and runs BF16 experts by expert
  from 8,192 (:139).
- No new code path.

**Second conversations beside running decodes.**
- Prefill runs first (stock `scheduler.py:3993`; `prefill_decode_interval` defaults to 0), so decodes pause for the whole
  first-turn prefill.
- `min-free-slots-delay=12` never acts at 16 users or fewer: `should_delay` needs fewer than 12 allocatable slots
  (`min_free_slots_delayer.py:37`), and 32 − 16 = 16.
- It is also skipped while a chunked request is in flight (`scheduler.py:4104`).
- So 16-user admission behaves like 4-user admission, with more requests in a pass. The pass shapes are the same as
  at 4 and 32 users.

**A tail mixed with later turns** (for example A's 25,008-row tail + 15 x 754 = 36,318 rows).
- That splits as 16,384 / 19,934 (two parts; the last is at most 20,479 and fits the outbox at exactly capacity with
  `<=`, :280).
- `split_extend_batch` advances each sequence's prefix (`layernorm_sp_pipeline.py:336-341`). The same mechanism ran on
  the judge on Nov 18.

**A last part of 4,096-8,191 rows.**
- It occurs only in passes of 36,864-40,959 rows. So the taps block beside it is at most 40,959 x 80 KiB = **3.12
  GiB, not 3.75**.
- The BF16 layers (0 and 61) take stock's Triton path. `_sp_pass_sorts` is false below 8,192 (`muse_spark.py:1123`),
  `routes.counts is None` (:1244), and `_forward_triton` (stock `muse_spark_bf16_moe.py:506-545`) needs 320 KiB per
  row, so at most 2.5 GiB.
- Timing: part 2 runs two exchanges behind part 0. When part 0 allocates the hidden and taps outputs after layer 61
  (`muse_spark.py:1685`), part 2 is in layer 61's MoE. So they coexist.
- My live in-pass estimate:

  | Item | Size |
  |---|---|
  | Taps | 3.12 GiB |
  | Hidden | 0.62 GiB |
  | Embeddings | 0.62 GiB |
  | Fused scratch | 2.5 GiB |
  | Part 1 by-expert set | ~1 GiB |
  | Per-part residuals and taps | ~0.5 GiB |
  | **Total** | **~8-8.5 GiB** |

- A full 49,152-row pass comes to ~7.8 GiB, against the 10.5 GiB pass budget (`_PASS_BYTES_PER_ROW` x 49,152,
  `layernorm_sp.py:422, 435-447`). So this case does not trim. It raises the in-pass peak by ~0.7 GiB over a 49,152-row
  pass.
- Your scale-2 replays cannot produce this case. The thresholds (4,096 / 8,192) are absolute, so a half-scale rig
  part never takes this path at the judge's size.

**A remainder under 4,096 rows.**
- `runs_sp` is false (`layernorm_sp.py:114-128`, min_tokens = 4,096 from `muse_spark.py:1528`).
- The pass runs replicated and eager above 2,048 rows, with the stock layer path and all-reduce. Above 2,048 rows the
  all-reduce falls back from the custom all-reduce to NCCL.
- Memory for 4,095 rows:

  | Item | Size |
  |---|---|
  | BF16 layers' Triton scratch | 1.25 GiB |
  | Taps | 0.31 GiB |
  | Activations | < 0.5 GiB |
  | **Total** | **≈ 2 GiB** |

- It is not bounded: there is no `bound_pass_memory`, because that is SP only (`muse_spark.py:1602`). Its cached
  blocks are trimmed by the next SP pass.
- Same as Nov 18 (later-turn batches of 2,049-4,095 rows run here at every load).

## 2. KV pool

**Sizing is pre-capture.**
- Post-capture sizing is off: `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=False` (`environ.py:640`), and
  `max_prefill_buffer_tokens` (49,152) is above the largest prefill bucket (2,048) (`arg_groups/overrides.py:1852`).
- KV = available after load − pre_model_load × (1 − 0.725) − mm reserve (`mem_cache/kv_cache_configurator.py:3007,
  3038`).

**What depends on the chunk at load:**
- The pull outboxes: 6 x 335,544,320 B = 1.875 GiB, against 1.25 GiB on Nov 18. They are allocated in
  `post_load_weights`, before sizing.
- The timed-exchange temporaries (3 GB) are freed with `empty_cache` (`layernorm_sp.py:272`).

**Checked and not applicable or unchanged:**

| Item | Why it does not move the pool |
|---|---|
| `pre_capture_activation_reserve_mb` (`runtime_context.py:1797`) | would be 72 GB at 49,152, but is only used for mamba models or an eager decode gap (`kv_pool_runtime.py:93`), neither of which applies |
| SWA request cap | the ratio is set explicitly |
| Eager registry | `max(max_total_num_tokens, chunk)` (`eager_runner.py:122`) is unchanged |
| Prefill graph `max_bs` | set explicitly |
| deep_gemm / FlashInfer A2A / trtllm / cutlass / megamoe ceilings | not used here |
| `SGLANG_FLASHINFER_AUTOTUNE_EXTEND` | off |

**Result:** the budget changes by +0.005 x ~139 GiB ≈ +0.70 GiB and loses 0.625 GiB to the outboxes. That is ≈ +0.07
GiB, or **+~9K tokens: about 3.03M against Nov 18's 3,021,734**. The 1.70 GB replica bank is absent at these flags.

**The one chunk-sized buffer after sizing.**
- The drafter's split-fc multimem buffer: `recommended_max_tokens(include_prefill=True)` gives 49,152 rows x 8,192 bf16
  = **768 MiB**, against 512 MiB on Nov 18 (`dflash.py:793-794`, `triton_symm_mem_ag.py:334, 427-446`).
- It sits outside torch's allocator, so it adds +0.27 GB to the reading and nothing to KV.

**If the pool runs short with a 49,152-row pass in flight:**
- Admission refuses: `total_tokens >= remaining_total` (`prefill_budget.py:114-124`, SWA :230-262).
- A chunked continuation shrinks to what is free, or parks (`available_chunk_tokens`, :274; `add_chunked_req` returns
  without progress).
- Decode retracts.
- No crash path is reachable while admission gates allocation.
- The cost: re-prefills of evicted prefixes (throughput and TTFT).
- In-flight demand is at most 2 passes (overlap) ≈ 98K + 32 x 220 x ratio. That is +32K against Nov 18, beside a
  margin of ~280K over 2.75M.

## 3. SWA pool at ratio 0.15

- Size: SWA = full x 0.15 (`pool_configurator.py:881`) ≈ **455K tokens**.
- Demand per admitted request: max(alloc − W, 0) + min(extend + new, W) + page (`prefill_budget.py:27-58`, W = 2,048).
- **Worst case at 32 users:**

  | Item | Tokens |
  |---|---|
  | 32 running windows (~2.1-2.6K each) | ≤ 85K |
  | Two passes in flight under overlap (two prompts' parts each: 49,152 + 2 x ~2K) | ~107K |
  | **Total** | **≈ 190-200K** |

- That leaves ≥ 2.2x headroom. Nov 18 had ~33K less.
- **If it ran out:** admission waits ("Transient pressure waits", `prefill_budget.py:257`), chunks shrink only for a
  permanent shortfall, and decode retracts. None of these crashes.
- `validate_swa_pool_size` (:198) only rejects a pool below window + page.
- Not a risk at these sizes.

## 4. 32-bit limits for the 49,152-row tensors

**Taps** = 2,013,265,920 elements (93.75% of INT32_MAX) and 4.03e9 B.

Consumers:
- The pipelined gather is a pull with byte-range `copy_` (`pipeline.py:282-290`), or NCCL with size_t counts.
- `taps[:n]` is a view.
- In the logits processor, `aux[last_index]` uses torch indexing, which is 32-bit-safe below 2^31 elements (stock
  `logits_processor.py:717-731`).
- In the drafter, `project_target_hidden` is a cuBLAS GEMM with M = 49,152 and K = 40,960 (`dflash.py:855-876`).
- Byte offsets already exceeded 2^31 at 32,768 rows on Nov 18 (2.68e9 B). Only element-indexed int32 code could newly
  break, and every element offset is ≤ 2,013,265,919.
- The pull outbox array is also 2,013,265,920 uint8 elements (`pipeline.py:175`), and is used only through slices.

Other tensors:
- Per-part kernels see ≤ 20,480 rows: the expert kernel's route rows (`_MAX_ROWS_PER_LAUNCH` 20,480, any route count
  via launches), the FP8 KV store, FA3 cu_seqlens, the by-expert BF16 path and the finalize slices.
- The multimem fc buffer is 402M elements and 805 MB, so its bytes are below 2^31.
- The draft KV materialize runs on [49,152, 8,192].
- Positions and cache locations are int64; page-table values are below 3.1M.

**No overflow found.** The headroom ends near 52,400 rows.

## 5. Stock paths that change with chunk = 49,152

| Path | Effect |
|---|---|
| PrefillAdder budgets (`rem_input` = `rem_chunk` = 49,152) | passes ≤ 49,152 |
| SWA chunk caps | budget only |
| DFlash fc multimem buffer | +256 MiB outside torch |
| `_pass_budget` (patched) | 7.0 → 10.5 GiB; fewer trims and more cached memory |

Inactive here:
- prefill tile budget (AMD only);
- dynamic chunking (PP only);
- `shortest_prefill_chunk_limit` (needs SPF);
- FULL-graph `max_capture_requests`;
- flashinfer extend autotune;
- k3 / dsv4 / ngram / kv-shard sizing.

Capture is unchanged: the 2,048-row prefill graphs are explicit.

Nothing here stalls. The only memory effects are the 10.5 GiB bound and the +256 MiB symmetric buffer.

## 6. TTFT (gate: ours ≤ 2x stock; 16 users: 0.686 s)

**Overlap is on for consecutive prefills** (`SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP=False`, `environ.py:693`). A
request arriving during pass k is formed two batches later.

**Who can wait behind a first-turn prefill B (74,160):**
- Decode is paused during all of B's passes. So the only later turns that land behind B are those released by the
  decode step just before B's admission, or in flight from the client.

**What those requests wait:**

| Configuration | Wait |
|---|---|
| D | B's pass 1 (1.2-1.4 s) + pass 2 (25,008, ~0.7 s) + own pass ≈ 2.1 s |
| 32,768 chunk | 0.9 + 0.9 + (8,624 + R) ≈ 2.15 s |

- Both are far over 0.686 s, so the count of late later-turns does not change with D.
- A later turn just ahead of B shares B's first pass: ~1.3 s with D, 0.9 s on Nov 18. Both are over the gate.

**Count:** ≈ 15 slots x ~2/63 steps ≈ 0.5 later turns per staggered first turn. With 16 per repetition that is ~2% of
384 later turns, ~6% even with 3x clustering at conversation boundaries.

**Conclusion:** D does not move the 16-user p90 measurably. Nov 18 read 0.246 s. 32 users is covered by check 3.

## 7. Divergent decisions and waits

**Rank-uniform** (from shapes, flags or all-gathered data):
- `runs_sp`, `pipelines_pass` and the cuts;
- `_sp_pass_lends` / `_sp_pass_sorts`, and the lending plan (integer histogram of gathered ids);
- `_pulls` / `partial_out`, `usable` (min over ranks), and the `_split_pass` exception path.

**Rank-local, with no exchange inside:**
- `bound_pass_memory` and `trim_cache` (sync + `empty_cache`);
- `_unreleasable`.

**The one rank-local decision that can hang:** `MultimemAllGatherer._build` (`triton_symm_mem_ag.py:523-554`).
- Each rank does its own `symm_mem.empty` and then a collective rendezvous. An exception on one rank sends that rank to
  NCCL while the others sit in the rendezvous. This is the Nov 16 rig hang.
- With D it is built at the first eager drafter call, right after the first 49,152-row pass (the largest cache growth),
  and it asks for 768 MiB.
- I estimate ≥ ~10 GB free at that moment. Low risk.
- It happens identically at the start of the 1-user check and of the scored run, so check 1 covers it.

**Waits:**
- The pull spin has a 300 s timeout (`pipeline.py:156, 274-280`).
- The baton semaphores and `thread.join` have no timeout. Every exception path calls `_finish` (:100-134).
- NCCL in unpipelined passes is covered by the dist and watchdog timeouts.
- `read_counts` / `trim_cache` are host syncs only on already-recorded events (acyclic).

**Latent dependency:**
- `keep_order` publishes `_reached` before it waits (`pipeline.py:70-74`). So the guarantee that an earlier part has
  queued its layer-L KV write before a later part's layer-L attention rests on every part making the same number of
  exchanges per layer.
- That holds today: attention all-gather, reduce-scatter, routes all-gather, expert-input all-gather and reduce-scatter
  in every part. Lending moves the routes gather but does not add one.
- Not a risk tonight. It would break silently if a size-dependent exchange were ever added.

## 8. Memory reading (full run)

**Anchor:** Nov 18 read −6.8 GB (PL9q1, 0.72, budget 7.0 GiB).

| Delta | GB |
|---|---|
| Fraction +0.005 | +0.70 |
| Multimem buffer | +0.27 |
| Pass peak (your replay: +11.0..12.3 GiB vs +10.0..10.8) | +0.2..+2.5 |
| **Total** | **−5.6..−3.3** |

**My pessimistic case:**
- The cache is full at live + 10.5 GiB, then the 2.5 GiB fused scratch of a 36,864-40,959-row pass allocates fresh
  between all-gathers (trims run only at all-gathers, `layernorm_sp.py:306-307`).
- That reads ≈ −1.3 GB. Still under +2.

**Could not verify:** whether the judge asks for input logprobs over long prompt spans.
- If it does, stock's input-logprob branch concatenates the pruned taps after the last all-gather, outside the bound:
  up to +3.75 GiB, +1.25 over Nov 18 (`logits_processor.py:735-830`).
- Nov 18's clean, calibrated reading suggests it does not.

## 9. Against the first audit (`AUDIT-PL9q9-D.md`)

**(a) What it missed, or what is new here:**
1. **It audited a different flag set: "R = 1, fraction 0.726".** The flags here have no replica rows and 0.725.
   - Its risk 2 (KV ~2.83M, −185K) does not apply. The pool here is ≈ 3.03M (+~9K vs Nov 18).
   - Its +0.82 GB fraction term is +0.70.
2. **The KV pool is sized before capture** (`kv_cache_configurator.py:3007/3038`), not by `kv_pool_runtime.py:75`.
   Post-capture sizing is off (`environ.py:640`; `overrides.py:1852`). The deltas are unchanged; capture memory comes
   out of the slack.
3. **The multimem asymmetric-build hang** at the first post-49,152 drafter call, with a bigger buffer after a bigger
   pass. It counted only the memory.
4. **The 4,096-8,191-row last part** only exists in 36,864-40,959-row passes: taps ≤ 3.12 GiB, live ≈ 8-8.5 GiB, still
   under the bound. The scale-2 replay cannot produce this case.
5. **The KV-order proof also needs equal exchange counts per part.** `keep_order` alone does not suffice.
6. **Input-logprob requests** would place the aux concat outside the bound (could not verify).
7. **SWA pool:** ≈ 455K against ≤ ~200K demand. Shortage only waits or retracts.

**(b) Claims I could not confirm, or think are wrong:**
- **The flags, fraction and replica bank** in its sections 0, 5 and "Before the scored run" (wrong flag set).
- **The "after capture" sizing mechanism** (wrong mechanism, same numbers).
- **"A later turn … joins pass 2":** under overlap it usually joins pass 3. The total is equal to Nov 18, so the
  conclusion holds.
- **"Merged last parts see bf16 keys":** not verified. It depends on FA3 extend's key source, and does not matter
  tonight.
- **"One cuBLAS handle and workspace per part thread":** bounded. Handles return to torch's pool at thread exit.

## Ranked risks (probability that the scored run is invalid, given that checks 1-3 pass)

| # | Risk | Probability |
|---|---|---|
| 1 | Full-run memory over +2 GB (predicted −5.6..−3.3; pessimistic −1.3; the unverified logprob concat adds ~+1.3) | 4% |
| 2 | Crash or hang over the 4-load lifetime: first judge run of 3 parts + lending on 8 ranks across rare shapes; 300 s spin; multimem build | 4% |
| 3 | 16-user later-turn TTFT p90 over 0.686 s (unchecked load; no structural change) | 2% |
| 4 | Agreement gates | 1% |

Total ≈ 10%.

Separately, and not a validity issue: about a 1-in-3 chance that D scores below Nov 18's 2.552.

## The one check before the scored run

**A 32-user check with the exact patch and all 11 flags (check 3).**
- It has the most mixed 2- and 3-part passes, the fullest KV and SWA pools, the highest memory, and the cold
  first-49,152 multimem build.
- Read from it:
  - `over_stock_gb`: about −3 or lower is consistent;
  - the later-turn TTFT p90;
  - KV tokens ≈ 3.03M;
  - a log tail with no "pass not split", "CUDA IPC unusable" or "multimem all-gather disabled".
