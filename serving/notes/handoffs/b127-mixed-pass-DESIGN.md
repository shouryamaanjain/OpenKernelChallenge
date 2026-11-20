# b127 mixed-pass: "the later-turn prefill rides the decode step" (CPU-only design read, Nov 19)

Code read: `research/b119/tree-cand26/python/sglang/srt/` (= stock 297e54fd + PL9q26; the patch touches none of
the mixed-chunk code: `grep -i mixed patch-PL9q26.diff` is empty). Paths below are relative to that `srt/`.
Model run: `research/b127/mixed-pass/sim_rider.py` (copy of `research/b86/sched_sim_pl.py` + a rider option),
driver `ride_drive.py`, output `ride_drive.out` (32 seeds, calibration_joint_v2 check3 + layout D + gate 12,
the same base as `research/b125/gate_d2.py`).

## 0. Verdict

- Stock `--enable-mixed-chunk` works with DFLASH, but a decoder in a mixed step gets ONE token (its pending
  bonus token as a 1-row extend), not a verify block. With our flags it is also unusable as is: MIXED never runs SP,
  so every first-wave chunk with a live decoder would lose sequence parallelism.
- The smallest exact design is Astra's sketch: one causal EXTEND with query lengths [P, 8, ..., 8]. I confirm it
  against the code, with 11 corrections and additions (section 2.2). The two most important: one relay, publish
  and TP sync instead of "two results through their handlers", and a size gate so that only passes that run
  replicated anyway are mixed.
- Ceiling: +1.06% score modelled at our fitted costs (+0.89% at the alternative fit, +1.44% if the step were free).
  I AGREE with Astra's +0.9..1.4% and put the realistic point at about +1.0%. Riding the SP and pipelined passes
  too would add +0.7% (+1.77% total), almost all of it at 32 users, where decoders starve through the first wave.
- Bytes: about 15-17 KB of diff, against 189 B free. Days: about 3.5 (1.5 to build, 2 to validate), and 2-3 more
  for SP riders. This is for a next version only.

## 1. What stock does today (with DFlash), file:line

- Flag: `scheduler.py:1376-1378` `is_mixed_chunk = chunked_prefill_size is not None and enable_mixed_chunk`.
  Neither stock's judge command (RULES.md:72-80) nor ours sets it.
- Allowed with DFLASH: `spec_info.py:147-157` (`supports_mixed_chunk`: EAGLE, EAGLE3, DFLASH, DSPARK);
  `arg_groups/validation_hook.py:226-237` (the assert's comment: "Running requests degrade to a plain 1-token
  decode inside a mixed step"); `arg_groups/speculative_hook.py:1104-1119` switches it off for other algorithms.
- Where the mixed batch is built: `scheduler.py:4375-4412`, at the end of `get_new_batch_prefill`. The adder
  reserves `running_bs` rows for the decoders (`scheduler.py:4165`). Requests finishing in flight are filtered out
  (4386). Decoders without KV room sit out (4393). Then `prepare_for_decode()`, `new_batch.mix_with_running(...)`
  and `decoding_reqs = running_batch.reqs`, the running batch is emptied (4408), and the mixed batch merges back
  into running afterwards like any prefill batch. No size condition: any prefill batch is mixed, first-wave chunks
  included.
- Forward mode and representation: `schedule_batch.py:3267-3366` `mix_with_running`:
  - `forward_mode = MIXED` (3268).
  - With spec, each decoder is a 1-row extend at its committed base: prefix = `r.seqlen - 1`, and its pending
    bonus token is the input (3276-3278, 3290-3305).
  - `seq_lens = tail_base + 1` (3354), `extend_lens += [1] * running_bs` (3359).
  - The input token comes from `future_map.output_tokens_buf` (`overlap_utils.py:121-142`).
- Overlap: the decoders' committed lengths are unknown at schedule time. Stock late-binds them at forward entry,
  with a host synchronisation: `overlap_utils.py:548-588` `resolve_mixed_spec_tails`, `.synchronize()` at 576.
- What the DFlash worker does with it: `MIXED.is_extend()` is True (`model_executor/forward_batch_info.py:227-235`),
  so `dflash_worker_v2.py:2470` takes the PREFILL branch:
  - one target extend with `CaptureHiddenMode.FULL` and `return_kv_loc_plan=True` (2473-2478);
  - one TP sync (2485) and one publish (2489);
  - draft KV for every row, the decoders' bonus row included (2526-2545);
  - `next_draft_input` with bonus = the target's next token (2547-2550);
  - lookup seeding only for the prefill requests (2548: `n = len(reqs) - len(decoding_reqs)`).
  No draft block, no verify, no acceptance.
- Result: `scheduler.py:5095-5103` dispatches on `forward_mode` only, so MIXED goes to the prefill handler.
  `scheduler_components/batch_result_processor.py:370-378` appends that one token and does
  `kv_committed_len += 1` for a mixed spec tail. Each decoder therefore gains exactly 1 token from the mixed step,
  where a verify step gives it about 4.
- SP: `layers/layernorm_sp.py:111-125` `runs_sp` requires `forward_mode == EXTEND` (and >= 4,096 rows), so a MIXED
  pass always runs replicated. The megamoe SP path refuses the flag outright (`arg_groups/layernorm_sp_hook.py:
  124-128`). Our first-wave chunks (49,152 rows, pipelined SP) would run replicated whenever a decoder is live.
- Graphs: MIXED replays the EXTEND-captured prefill graphs (`model_executor/runner/prefill_cuda_graph_runner.py:
  1952-1960`), unless DP attention prefers eager (1375). The default backend is "breakable" (docstring 15-22):
  the transformer body is captured; attention metadata and the LM-head tail run outside it, and any number of
  requests is supported. The FA backend sets no request cap (`prefill_cuda_graph_max_batch_size` is None).
- Modelled as a flag that only mixes replicated passes (variant S1: one token per decoder, plus a 1.3 ms
  sync/epilogue): +0.32% score (4u +0.43%, 16u +0.58%). That is not worth an untested forward mode on our tree.
  Stock's flag without that size gate loses the SP first wave: a non-starter.

## 2. The smallest exact design: "verify tails" on a replicated prefill pass

### 2.1 Astra's sketch against the code: confirmed

| Sketch item | Holds? | Where |
|---|---|---|
| A tail is an ordinary causal extend of 8 rows on prefix = committed length | yes: DFlash verify is a linear chain with standard causal masking | `dflash_worker_v2.py:2956` ("TARGET_VERIFY uses standard causal masking"); positions prefix+0..7 (2648-2700) |
| Disjoint KV write slots | yes: prefill rows write the adder's slots; tails write `req_to_token[req, committed .. committed+7]`, already reserved by spec-v2 `prepare_for_decode` | `dflash_worker_v2.py:2648-2700` (`_prepare_dflash_draft_block_unchecked` / `assign_extend_cache_locs_func`) |
| The replicated prefill graph's total-token buckets | yes: breakable graph, multi-request, MIXED replays EXTEND, P+8B <= 2,048 (our `cuda-graph-max-bs-prefill`), padding <= 2x | `prefill_cuda_graph_runner.py:15-22, 158, 1396-1420, 1952` |
| TARGET_VERIFY mode itself would not do | right: the prefill graph refuses `is_target_verify` | `prefill_cuda_graph_runner.py:1396-1397` |
| Capture all target taps | yes: FULL is already the prefill capture mode for DFlash; the aux buffer is sized for the largest prefill graph | 2476; 3131 ("every decode graph size shares one aux output") |
| Draft KV for every prompt row before the radix cache publishes it | yes: already done synchronously in the prefill branch | 2520-2545 |
| Draft only the decoders | yes: the draft block is a separate draft-model forward (TARGET_VERIFY on the drafter, bs = B, the existing decode draft graphs) | 2620-2830 |
| Normal acceptance | yes: `_accept_block` on the tails' 8B logit rows | 3064 |

### 2.2 What the sketch missed or got wrong

1. **The size gate is the design's core condition.** Mix only when `extend_num_tokens + 8 x running_bs` is below
   the SP threshold (`layernorm_sp_min_tokens`, 4,096; `models/muse_spark.py:1487-1495`) and within the prefill
   graph maximum. Otherwise the first wave loses SP, as in section 1. This is a size rule, not a workload rule.
2. **One relay, one publish, one TP sync, not "two results".** A forward has one set of future indices and one
   relay stash (`scheduler.py:4733-4756`, `_relay_forward_payload` 4965-4990), and the overlap loop appends one
   `(batch, result)` (2112). The prefill branch publishes at 2489 and the verify path at 3121: the mixed step must
   publish once, the merged `new_seq_lens` = [prefill lens, tails' accepted lens]. Its `next_draft_input` is one
   `make_draft_input_v2(bonus = [prefill first tokens, tails' bonus], new_seq_lens = merged)`. The TP sync (2485)
   and the accept syncs (2334-2354) each run once, over their own rows.
3. **Result dispatch must split.** `process_batch_result` dispatches on `forward_mode` only (`scheduler.py:
   5095-5103`), and the prefill handler commits +1 per tail (`batch_result_processor.py:370-378`). Tails need the
   decode handler's semantics: append the `accept_len` tokens and `kv_committed_len += commit_len`, with finish
   checks over several tokens. Smallest form: one result whose tokens are `[n_pref + B, 8]` with `accept_lens` =
   [1, ..., 1, commit_lens]. `process_batch_result` hands the first n_pref requests to the prefill handler and the
   tails to the decode handler, on a request-list view (no second ScheduleBatch).
4. **Overlap late binding.** At schedule time the tails' committed lengths lag the step in flight. Stock rebinds
   them with a host sync (`overlap_utils.py:576`). The verify path already runs on GPU lengths with host upper
   bounds (2735-2741: "reserved is a safe over-estimate"; 2975-2985). Use the same bounds for the extend metadata,
   or accept stock's sync, about a 1 ms bubble per mixed pass, roughly -0.05% score. Tail input ids are the draft
   tokens, made on GPU inside the worker, so the stock gather of `output_tokens_buf` for tails (121-142) must be
   skipped.
5. **KV-location plans must merge.** Tails get their plan from `kv_index_translator.plan(... write_virtual =
   verify_out_cache_loc, read_extent = 8)` (2721). The prefill rows get theirs from `return_kv_loc_plan=True`
   (2477). The target forward and both draft-KV writes (`_draft_write_ids(plan)`, 1941) need one plan over [P rows,
   8B rows], or two plans applied to their row ranges. The hybrid SWA pool is behind this translator.
6. **Logit rows.** An extend keeps only the last row of each request (`layers/logits_processor.py:719-722`), while
   TARGET_VERIFY keeps all rows (680) and uses the deferred vocab-shard argmax (1015-1016, 1097; worker 654-684,
   3027). The tails need all 8 rows, through the deferred argmax (a full gather of 8B x 202,048 fp32 would be
   ~200 MB at B = 31). The prefill request needs its last row. In the breakable graph the LM-head tail is eager,
   so a row index list is enough. Astra had the eager tail; the deferred-argmax keying on `is_target_verify` is
   the missing piece.
7. **Decode-only kernels drop out for the tails.** Our fused verify attention needs TARGET_VERIFY
   (`models/muse_spark.py:429-432`). The fused QK-norm, RoPE and FP8 KV store is excluded in prefill (523, "the
   fused store segfaults at breakable prefill replay"). The finalize + all-reduce fusion is decode/verify only
   (821-840). So the tails pay the prefill path's per-row cost (fitted 0.0438 ms per row, up to 0.073) and run
   stock's own FA3 chain over the FP8 cache. Section 5 covers what that means for exactness.
8. **Adder budget.** `scheduler.py:4165` passes `running_bs` as the decoders' rows; tails need `8 x running_bs`.
   KV for the tails' windows is the spec-v2 reservation (`check_decode_mem`, 4393), not new pages.
9. **Sampling info split.** `apply_dflash_verify_logits_adjustments` (3047) and `_accept_block` (3064) take the
   tails' rows of the merged `sampling_info`. `_can_skip_verify_logits` (665-684) is evaluated for the tails only.
   Non-greedy and grammar requests then work as in a verify step; nothing has to be greedy-only.
10. **Our lookup (PL9q26).** `_lookup_plain` must be staged for the tails before the draft replay (2814),
    `store_lookup` must run over the tails (3088), and the prefill seeding (2548) already excludes
    `decoding_reqs`.
11. **The draft block uses the tails' batch size B, not 1 + B.** It replays the decode draft graph for B (buckets
    up to 32 already captured). The extra compact-draft rebuild (2742) and selector or domino branches stay in
    the draft helper. To stay small, the mixed path can support only the in-graph sampler branch (ours) and fall
    back to an unmixed step otherwise. That is a capability gate, not a workload rule.

### 2.3 Kernels per row group in the mixed pass (TP8, replicated)

| Stage | P prefill rows | 8B tail rows |
|---|---|---|
| Drafter | none (taps only) | draft block: B x 8 rows on the drafter's decode graph (before the target) |
| QKV, QK-norm, RoPE | prefill graph segment | same segment (rows concatenated) |
| KV write | backend `set_kv_buffer` into the FP8 cache before FA3 (`flashattention_backend.py:1507`) | same, into the reserved window |
| Attention | FA3 varlen, paged FP8, causal, prefix = cached context | same launch, q-len 8, prefix = committed length (not the fused verify kernel) |
| o_proj, router, experts, all-reduce | prefill segment; experts on P + 8B rows | shared |
| Logits | last row | all 8 rows, deferred vocab-shard argmax |
| After | draft KV for P rows (taps), first token | accept, draft KV for committed rows, lookup store |

Attention cost of the tails: the FA backend leaves `pack_gqa` unset and `num_splits` = 0
(`flashattention_backend.py:338-350`), so FA3 packs GQA for varlen queries. A tail is then one m-tile per KV
head, 2 tiles per rank, next to the prefill's ~96 tiles (753 x 8 / 128 x 2). Up to B ~ 18 everything fits one
wave on 132 SMs, so the tails' attention is close to free in latency. I count 0-0.5 ms (estimate, not measured).

### 2.4 Everything that assumes "a pass is either prefill or verify"

- `scheduler.py:3990-4000`: prefill preempts decode; the decode batch is built only when no prefill runs.
- `scheduler.py:4375-4412`: the mixed batch, tails at 1 token.
- `scheduler.py:5095-5103`: result dispatch by mode.
- `schedule_batch.py:3267-3366`: `extend_lens += [1]`, `seq_lens = base + 1`.
- `overlap_utils.py:121-142, 548-588`: tail token gather, tail rebinding.
- `batch_result_processor.py:370-378`: +1 commit.
- `dflash_worker_v2.py`:
  - 2470: `is_extend()` selects prefill vs decode.
  - 2489 / 3121: two publish sites.
  - 2547-2556 vs 3088: two lookup sites.
  - 2526-2545 vs 3131-3142: draft KV with `extend_lens` vs with `commit_lens`.
  - 2960-2990: verify ForwardBatch built from the batch.
- `logits_processor.py:680, 719-722, 1015-1016`: row pruning and deferred gather keyed on the mode.
- `models/muse_spark.py`:
  - 429-432: verify attention kernel only in TARGET_VERIFY.
  - 520-528: fused store only in decode/verify.
  - 821-840: finalize-AR fusion only in decode/verify.
- `layers/layernorm_sp.py:123`: SP only for EXTEND.
- `prefill_cuda_graph_runner.py:1396-1397`: no prefill graph for verify.
- The decode CUDA graphs: TARGET_VERIFY buckets 8 x bs, separate from the prefill buckets.

### 2.5 Scheduler change

At `scheduler.py:4375`, under DFlash with the flag on, mix only when the size gate (2.2 #1) holds. Pass
`8 x running_bs` to the adder (4165). Call a `mix_with_running` variant that:
- keeps the running batch's `spec_info` (bonus and future indices) for the tails;
- records `num_tails = B`;
- sets the tails to prefix = committed, `extend_len = 8`, `seq_len = committed + 8`;
- leaves the tails' input ids and slots to the worker.

Everything else (finishing filter, merge into running afterwards) is stock.

### 2.6 Bytes and days

| Piece | Diff size |
|---|---|
| Scheduler gate and adder | ~1.5 KB |
| `mix_with_running` variant | ~2.5 KB |
| Overlap resolve | ~1 KB |
| Worker: draft-tails helper, merged forward, split accept / draft KV / lookup, one relay | ~9-10 KB, if the decode path's draft code is called rather than moved (moving 300 lines would double-count) |
| Logits rows | ~0.8 KB |
| Result split | ~1.5 KB |
| **Total** | **~15-17 KB**, against **189 B free** |

Reusing `--enable-mixed-chunk` with the gate needs no new server argument.

Days, about 3.5: build 1.5; validate 2:
- token agreement and NLL mixed vs unmixed on the real-weights rig;
- multi-rank functional with simulated acceptance;
- a CPU stress of the overlap relay with random arrivals;
- the memory replay;
- a hang soak at 4 and 16 users.

SP riders (section 4, variant B) would add 2-3 days: tails inside pipelined parts, lending route counts, EXTEND
not MIXED for `runs_sp`.

## 3. The cheaper cousin (small pass as ~95 verify pseudo-blocks): dropped, with the reason

The race is real. `verify_attention.cuh:618-627` stages the block's own 8 K/V rows and reads positions < s from
the paged cache (`key_range(p, s, ...)`), and the same launch's other CTAs write those earlier blocks. The way
around is a separate KV-store launch before the kernel and the kernel with its write off. That gives up the fusion,
and each pseudo-block then re-streams its whole ~80-150K-token context in the 16 full layers: 95 x ~26 MB per full
layer, about 2.4 GB per layer and ~8-10 ms over 16 layers on an H200, against ~10 ms for the whole FA3 prefill
attention. Two more problems:
- The verify graphs stop at 32 requests (`--cuda-graph-max-bs-decode 32`), so 95 blocks run eager or need new
  captures (memory).
- The premise, "pay 12.7 ms of fixed cost instead of 36", rests on a weakly identified intercept: 36 + 0.044 per
  row and 60 + 0.073 per row fit equally (`rig/RESEARCH_LOG.md` ~4723-4726).

I agree with dropping it.

## 4. Ceiling by load and score

Rider cost added to the pass:
- 1.35 ms fixed: drafter ~1.0 + epilogue ~0.35, from the Nov 16 judge reading (log ~6378-6382);
- 0.05 ms x B: drafter growth, "~+1 ms at 22 requests" (log ~4089);
- 8B rows x the pass's per-row cost: 0.0438 replicated, 0.026 pipelined SP;
- the tails' attention: 0 in A and B, charged at the prefill ATT rate in Ahi.

The riders then advance one sampled DFlash step. Paired seeds 0-31, throughput ratio to the base. Score uses the
brief's elasticities (+10% at 1/4/16/32 users = +0.8/4.3/2.5/4.9%).

| Variant | 1u | 4u | 16u | 32u | Score | later TTFT p90 4u / 16u (limit 0.50 / 0.69 s) |
|---|---|---|---|---|---|---|
| base | - | - | - | - | - | 0.222 / 0.327 s |
| A (replicated passes, 0.0438/row) | 0 | +0.81% | +2.62% | +0.11% | **+1.06%** | 0.221 / 0.349 |
| Ahi (0.073/row + tail attention charged) | 0 | +0.80% | +1.98% | +0.10% | +0.89% | 0.224 / 0.358 |
| A0 (rider free = "whole step free") | 0 | +1.05% | +3.73% | +0.12% | +1.44% | 0.213 / 0.348 |
| B (every pass, SP / pipelined too) | 0 | +1.11% | +2.94% | +1.14% | +1.77% | 0.218 / 0.313 |
| B0 (B, rider free) | 0 | +1.20% | +4.34% | +1.61% | +2.39% | 0.214 / 0.314 |
| S1 (stock 1-token tails, replicated only) | 0 | +0.43% | +0.58% | -0.01% | +0.32% | 0.224 / 0.325 |

Seed spread: 4u [-1.8, +4.0], 16u [+1.1, +3.5]. The 4-user mean has about ±0.25% standard error.

Hand arithmetic, as a check: a mixed pass saves one verify step minus the rider:
- 16u, B ~ 13.3: 22.9 - (1.35 + 0.67 + 106 rows x 0.0438..0.073 = 4.7..7.8 + ~0.5) = **12.6..15.7 ms**;
- 4u, B ~ 3.4: 15.3 - (1.35 + 0.17 + 27 x 0.0438..0.073 = 1.2..2.0 + ~0.2) = **11.6..12.4 ms**.

So neither 12.7 nor 22.9 is the realistic saving. At 16 users the ~240 rides per run x ~15 ms = 3.6 s out of a
143.6 s wall, i.e. +2.5%, as the table says.
- 1 user: no co-decoder, 0.
- 32 users: later turns batch into SP passes under gate 12, so the replicated-only design does not reach them.

**On Astra's bound:** I AGREE with +0.9..1.4%. Its endpoints match my Ahi / A0 rows (+0.89 / +1.44). The realistic
point at our fitted costs is +1.0%, and the TTFT limits hold with a wide margin.

**One finding beyond the bound:** the scheduler is prefill-first (`scheduler.py:3993`; the model does the same),
so live decoders starve through every first-wave pass. Letting them ride SP and pipelined passes too (variant B)
adds +0.7% score, mostly at 32 users (+1.14%). That is the larger and harder half of this idea.

## 5. Risks

- **Exactness.** Lossless in RULES' sense. Every tail row is verified by the full target, the acceptance rule is
  unchanged, and nothing is skipped or approximated. Bitwise, a tail's numbers change against today:
  - FA3 extend instead of our fused verify kernel (FA3's per-tile E4M3 probability scale against our per-32-key
    one, log ~6985);
  - prefill GEMM and expert tilings at P + 8B rows;
  - no finalize-AR fusion.

  It is the same numerics class: FP8 E4M3 KV and FA3-FP8 as in stock's own verify, BF16 activations, FP32
  accumulation, the same NVFP4 W4A16 experts. On attention it is closer to stock than today. `fa_skip_kv_cache`
  is off for this model (`flashattention_backend.py:367-372`, embedding models only), so tails read their own
  rows back from the FP8 cache, as verify does. Greedy tokens can flip only at near-ties, as with any batch
  composition change (stock's verify bits already depend on batch size). The correctness gate has read the same
  for this whole class in 27 runs (log, Nov 18 20:03).
- **TTFT.** The prefill pass grows by the rider, ~3 ms at 4 users and ~7-10 ms at 16. Modelled later-turn p90:
  0.221-0.224 s at 4 users (limit 0.50 s) and 0.349-0.358 s at 16 (limit 0.69 s).
- **Memory.** No new KV: the tails' 8-slot windows are spec-v2's existing reservation. No new graphs: prefill
  buckets up to 2,048 rows with FULL taps and the decode draft graphs up to B = 32 already exist. Transients per
  pass are the tails' logits shards, 8B x 25,256 x 4 B = 25 MB at B = 31 on the deferred-argmax path, against
  ~200 MB if the full vocab were gathered (avoid that). Well inside the +2 GB rule.
- **Hang surface.** No new collective type, and collectives run in the same order on all ranks if both of these
  hold:
  - the mix decision is rank-uniform: it is computed from the same scheduler state as stock's mixing decision;
  - the graph-vs-eager votes are rank-uniform: the docstring at `prefill_cuda_graph_runner.py:1341-1347`, and the
    padding check depends only on the total row count.

  The draft block and the target pass are two graphs in one worker call; both choices depend only on B and
  P + 8B. Stock's host sync for tail rebinding (`overlap_utils.py:576`) waits on the local stream only. The real
  risk is the overlap relay: a wrong merged `next_draft_input` or a double publish shows up as wrong tokens or a
  stalled request, not as a cross-rank hang. A CPU stress of the relay (as in research/b108) is the test.
- **State between calls.** None new: the merged `next_draft_input` is the existing relay.

## Files

- `research/b127/mixed-pass/DESIGN.md`: this file.
- `research/b127/mixed-pass/sim_rider.py`: model with the RIDE option.
- `research/b127/mixed-pass/ride_drive.py`: driver; `ride_drive.py A,Ahi,A0,B,B0,S1 32` reproduces the table.
- `research/b127/mixed-pass/ride_drive.out`: its output.
