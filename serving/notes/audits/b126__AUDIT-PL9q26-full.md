# AUDIT PL9q26 (full, independent) -- Nov 19 17:30-18:30 UTC, CPU only

**VERDICT: SUBMITTABLE WITH RISKS.** No blocking finding. I found no path by which the lookup changes which tokens
are emitted. It breaks no rule in RULES.md or the judge's API rule summary. It adds no collective and no wait on
another rank, no kernel read or write can go out of bounds, and it adds about 20 MiB per GPU. The remaining risks
are a correctness assumption that only the judge's 8-rank checks can test (R1), PR quality outside the judge's
config (R2), and process items (R3-R5).

Artifact identity (checked mechanically):
- `patch-PL9q26.diff`: sha256 c0632b63fe686cf0..., 399,811 B, 38 files (31 .py, 7 .cuh).
- `git apply` onto `git -C sglang show 297e54fd:<file>` (pristine base, extracted to `research/b126/scratch/full`, since removed; rerun in about a minute)
  gives a `python/sglang` that is byte-identical to `research/b119/tree-cand26/python/sglang`: no file differs and
  no file exists on only one side, `__pycache__` excluded. The tree that was audited is the patch.
- tree-cand25 -> tree-cand26: one file (dflash.py), comment lines only, AST-identical. The ladder therefore ran the
  same code.
- snap-PL9q12 -> tree-cand26: 11 files differ. Seven of them are comment-only: layernorm_sp.py,
  layernorm_sp_pipeline.py and muse_spark.py are AST-identical, and the 4 .cuh files are identical once comments
  are stripped (`research/b126/ast_cmp.py`). The four files with functional changes:
  `kernels/ops/speculative/dflash.py` (+217 lines appended, nothing above line 401 touched),
  `srt/speculative/dflash_worker_v2.py`, `srt/speculative/dflash_disaggregation.py` (+5) and `srt/environ.py` (+1).

## Findings, ranked by severity

**R1 (MEDIUM impact, LOW likelihood): the lookup's decisions assume that every TP rank computes bitwise-identical
lattice scores.**
- Evidence: `dflash.py:459-485` (`_walk_confidence`: a softmax product compared with 0.7) and `dflash.py:546-552`
  (an FP64 pick probability compared with 0.95). The worker does not broadcast proposals. The default
  `SGLANG_SPEC_TP_SYNC="rng"` (`environ.py:1593`, `spec_tp_sync.py:45-63`) covers only the RNG sites and init
  memory. It does not cover DFLASH_ACCEPT_GREEDY or the draft.
- Failure scenario: if two ranks' lattice scores differ by even one ulp, one rank may substitute and another may
  not. The ranks then verify different tokens through shared all-reduces, which corrupts that step. Their KV
  states and finish decisions diverge, which can end in a hang later.
- Why I judge it unlikely: stock's greedy walk (`dflash.py:252-294`) and greedy accept already depend on the same
  bitwise identity. The upstream comment says the only input "measured to differ across ranks" is init memory
  (`spec_tp_sync.py:59-60`). The draft's TP collectives are all-reduce in a fixed rank order, plus the all-gather
  behind `SGLANG_OPT_DFLASH_SPLIT_FC`, so every rank gets the same bits. Every other lookup input is identical
  across ranks: the ring is seeded from host ids that all ranks share, and fed by synced or identical tokens; the
  anchors, the greedy tags (host decision) and the `atomic_max` result (independent of order) are identical too.
- What changes with the lookup is that the softmax gates need all 16 scores per slot to be identical across ranks,
  not just the position of the max. That is the same requirement in practice.
- Mitigation: tonight's checks at 1, 4 and 32 users are the first 8-rank test of this. Any divergence would show as
  a correctness failure or a hang in a check.

**R2 (LOW for the judge run, MEDIUM as PR quality): the ring sits outside the memory planner and is on by
default.**
- Evidence: `dflash_worker_v2.py:794-811` allocates `rows x 131072 x int32`, where `rows = len(req_to_token)`, in
  `init_cuda_graphs`. That is after the KV pool was sized, and `SGLANG_OPT_DFLASH_LOOKUP` defaults to True
  (`environ.py:1578`).
- Judge config (`--max-running-requests 32`): 33 rows = 16.5 MiB per GPU, which is harmless.
- Default deployment of a DFlash2-selector model without `--max-running-requests`: `resolve_max_num_reqs` gives
  2048-4096 rows (`kv_cache_configurator.py:3123-3132`), so 1.0-2.0 GiB that nothing planned for. On a smaller
  GPU that could OOM graph capture, or quietly push the draft-graph `available_mem < 1.0` gate
  (`dflash_worker_v2.py:847`) into eager mode.
- Effect: none on tonight's run. A reviewer could read it as "breaks other deployments", so the rule-risk is low
  but not zero. Upstream fixes would be to size the width from `context_len` and the rows from the running cap, or
  to count the ring in the planner.

**R3 (LOW): the 16-user load is never checked.**
- The checks are at 1, 4 and 32 users, and the lookup runs at every load.
- Nothing in the delta depends on batch size beyond `ROWS = max(128, next_pow2(bs))` (`dflash.py:589`) and the
  graph bs. The 16-user path is the same code at bs 16, which sits between the 4- and 32-user buckets.
- So the risk is the generic "passed the checks, hung in the full run" pattern from Nov 16, not anything specific
  to this delta.

**R4 (LOW): the patch-size margin.**
- 399,811 B is 189 B under 400,000. The judge API's rule is `max_patch_bytes: 409600`
  (`research/audit16/serving_api_now.json`, a Nov 14 copy), so the real margin is 9.8 KB.
- Submit the file as-is. Don't regenerate it through `okc serve diff` from a tree that has `__pycache__` or other
  stray changes.

**R5 (INFO): the PD-disaggregation decode path, which the judge does not use.**
- `dflash_disaggregation.py:21-25` seeds rows on the scheduler thread inside `process_prebuilt`
  (`decode_schedule_batch_mixin.py:111-152`). It runs on the same stream and at the same point where stock enqueues
  `last_tokens_tensor` (the bonus), so the ordering is as safe as stock's.
- `output_ids[-1]` is the bonus, so the seed covers positions 0..L, including the anchor.
- The added `req.refresh_fill_ids()` only restores the documented invariant `full == origin + output`.

**R6 (INFO): a first-use JIT compile outside graphs.**
- `store_lookup` (`dflash_worker_v2.py:3088`) launches eagerly every verify step and compiles on the first real
  decode step (normally the server's warmup request), on each rank, for about a second. It is not a hang and not
  inside a capture.
- `_lookup_tile` and `_apply_lookup` compile in the two eager warmup passes that `FullCudaGraphBackend.capture_one`
  runs before capture (`full_cuda_graph_backend.py:163-174`). The capture hook runs inside `run_once`
  (`decode_cuda_graph_runner.py:1469-1470`), so nothing compiles inside a capture.
- The eager fallback (`_propose_selector_block`, used under DP attention or above the graph's max bs) uses other
  specializations, because its greedy mask is bool where the graph's is uint8. Those compile at runtime on first
  use. That path is not reached with the judge's flags (max bs 32 = graph max).

## Item 1, lossless: PASS
Trace from substitution to emitted tokens:
1. The proposals are written only into `_draft_sampler.out` (graph path, `dflash.py:554` via `_capture_lookup`
   `dflash_worker_v2.py:785-792`) or into the eager `tokens` (`:1641-1643`). Nothing else is written:
   `candidate_out`, `q_out`, temperatures and the lattice are left unchanged.
2. `draft_tokens[:, 1:] = draft_next` (`:2948`). The target verifies them (`:3011`). The greedy accept is
   `argmax` or the deferred argmax, compared position by position, leading matches only (`:2350-2392`,
   `dflash.py:326-345`). A substituted token is committed only if it equals the target's own pick. The bonus is
   always the target's pick.
3. Substitution happens only if every active lane has greedy tag 1 (`dflash.py:518-521`). Tag 1 is staged only
   when `_lookup_plain` (`dflash_worker_v2.py:746-771`) holds and `is_all_greedy` (`:341-342`). Tag 2 or 0 (not
   plain) for: grammar, stop strings or regex, a session, a custom logit processor, penalties (accumulated tensors
   or `penalizer.is_required`), logit bias, a sampling mask, or any request that is not greedy.
4. Under every one of those conditions, the accept path cannot see a substituted proposal: `_selector_sample`
   (sampling accept), the sparse sampling verifier (`:2337-2349`) and the logits adjustments (`:3047`) all
   run only on non-plain batches.
5. Logprobs (`compute_spec_logprobs`, `:3100`) and the draft-KV append (`:3134-3140`, `commit_lens` only) depend
   only on committed positions.
6. With the lookup vetoed, the walk behaves exactly as stock: tag 2 counts as greedy, because the walk tests
   `!= 0` (`dflash.py:268`). Temperatures are the same values.
7. No precision change and no skipped work: the drafter still runs every step, and the lookup only adds kernels.
   `tl.exp` approximations are used only inside the gating heuristic, never for an emitted token or its value.
- Caveat, the same class as stock: the verify block now holds different tokens at rejected positions. In a pipeline
  that is not batch-invariant (stock Marlin atomics; this build's routing-dependent expert replicas and lending),
  logits at accepted positions can differ at ULP level from the same build with the lookup off. Any change in
  acceptance or drafting does the same, as do stock's run-to-run differences. PL9q12, with the same mechanism,
  scored valid.
- The judge API rules say: "other drafting may only use the requests themselves: prompt lookup and n-grams from the
  conversation". This is exactly that.

## Item 2, no special-casing / general PR: PASS (with R2)
- The lookup is gated on `selector is not None and block_size > 1 and is_cuda() and env`
  (`dflash_worker_v2.py:796-801`). That excludes EAGLE, NGRAM, DSpark, DFlash without a selector, LiLiCorr, Domino,
  and ROCm/NPU (`is_cuda()` is False there).
- Nothing names Muse or the workload, and nothing depends on load level.
- The constants (`N_MIN=12`, `CONF_MAX=0.7`, `CONF_SLOTS=3`, `FORK_MIN=5`, `FORK_MAX=0.95`, `dflash.py:418-424`) are
  generic heuristic hyperparameters.
- `W=131072` happens to equal the judge's `--context-length`, but the ring is generic: it wraps through `lo` and
  the seed rotation (`:736-740`).
- Temperature > 0, grammar, stop strings, bias, penalties and sessions: the lookup is vetoed per batch, and the stock
  walk is preserved (item 1, step 6).
- Beam search is rejected with speculative decoding upstream (`beam_search/coordinator.py:126`).
- n > 1 means separate requests, each prefilled and seeded.
- Changing the sampler's `greedy_mask` from bool to uint8 (`:320`) affects only the Triton walk, which is the only
  path when `scores.is_cuda`. The CPU `torch.where` fallback (`models/dflash.py:1287-1292`) would reject uint8,
  but `is_cuda()` gating keeps it unreachable.

## Item 3, hangs and crashes: PASS (R1 is the residual risk)
- No new collective, barrier or cross-rank wait. All new launches are unconditional per step: in the graph, or
  after verify. The only host branches are on host data that every rank shares (`_lookup_plain`, `bs`).
- Out of bounds: ring offsets are always `& (W-1)` with rows from `req_pool_indices` (`row*W` in int64); `rows`,
  `anchors`, `out` indexed by lane `< bs`; `greedy` reads masked to active lanes `< BS` (buffer holds max_bs);
  lattice reads `b < bs, slot < 7, previous < K, cols < K`; `store_lookup` writes only
  `j < count <= block_size <= BLOCK` (`lookup_store_block = 1 << (bs-1).bit_length()`).
- Padding lanes: the graph registry zero-fills the padded `req_pool_indices` and `positions`
  (`cuda_graph_buffer_registry.py:600-606`), and row 0 is a reserved pool row (`memory_pool.py:398-409`). Both
  kernels return at `row == 0` (`dflash.py:432, 511`) before touching `best`, the ring or `out`. The capture-time
  ForwardBatch slices `req_pool_indices[:bs]` (`decode_cuda_graph_runner.py:203`).
- Modulo: `j % (end - match_end)` (`:527`) has `end - match_end >= 1`. The key comes from this step's
  `_lookup_tile` for the same lane, with `i < end`, and `best[row]` is reset in every `_apply_lookup` that gets past
  row 0 (`:514`). So no stale key can survive.
- Probe: `research/b126/probe_lookup.py` (NumPy re-implementation, 3000 random rings, W 64-256, with wrap,
  1992 proposals). Every access lies in `[lo, end]`, no foreign token is ever proposed, and the period is >= 1.
- Integer overflow: `key <= 16*2^17 + 2^17 < 2^22` fits int32, and `best` is int32 (`new_full` from the int32
  `req_to_token`). Positions are at most about 131,080.
- NaN and inf: NaN gives NaN confidence and NaN `p_fork`, so both comparisons are False and nothing is substituted.
  The NaN pick rule matches the walk's (first NaN). With all -inf, both pick index 0.
- JIT compilation: see R6. Nothing compiles first inside a capture.

## Item 4, state kept between calls: PASS on the judge's path
- The ring is written only by the owning request:
  - the seed of the full `origin + output` ids at its prefill (`:2547-2551`; the chunked request is skipped until
    its last chunk; `batch.chunked_req` is that request exactly when this chunk is not its last,
    `scheduler.py:4184, 4324-4343`);
  - the prefill bonus at position `seq_len` (`:2552-2554`);
  - each verify's commits at `prefix+1 .. prefix+count` (`:3087-3096`).
- Together these cover `[0, end]` contiguously, and the kernels read only `[lo, end]` (probe above).
- Ordering: all three writes go on the forward stream inside `forward_batch_generation`. The seed is a pinned
  non-blocking copy of a private copy; the caching host allocator records the event. A reused row's first decode
  step is enqueued in a later forward on the same stream, and the previous occupant's in-flight overlap step comes
  before the new request's seed. A full radix-cache hit still extends the last token, so the seed runs.
- Requests that never pass this prefill path: PD-disaggregation (seeded in process_prebuilt, R5) and streaming
  sessions (lookup vetoed for any batch with a session request). Retraction and preemption re-prefill and reseed,
  possibly on a new row; aborted, finished or retracted rows are never read again before they are reseeded.
- `best` is reset on every read. `greedy_mask` is restaged every step. The retained lattices are graph-owned.
- When the ring is rewritten relative to the first decode step: during the same `forward_batch_generation` call
  that runs the request's (final-chunk) prefill and produces its first bonus, right after the target prefill and
  the draft-KV materialization are enqueued. That is strictly before the draft graph replay of its first decode
  step on the same stream.

## Item 5, memory: PASS (about 20 MiB per GPU against Nov 19's reading of -7.9 GB)

| Buffer (per GPU) | Size |
|---|---|
| history ring: 33 rows x 131072 x 4 B | 16.50 MiB |
| `best`: 33 x int32 | 132 B |
| `greedy_mask`, bool to uint8 | +0 |
| lattice kept alive per decode graph: bs x 7 x 16 x 16 x 4 B | <= 7 KiB x bs; <= 3.6 MiB if all bs 1..32 are captured |
| pinned host copies per seed | host only, <= 512 KiB |

Nothing on the GPU grows with prompt length or with load.

## Item 6, patch format: PASS (`research/b126/check_patch.py`)

| Check | Result |
|---|---|
| Paths outside `python/sglang/` | 0 |
| Paths under `srt/model_loader/` | 0 |
| Extensions | .py and .cuh only |
| Rename, copy, mode, binary or symlink headers | 0 |
| New files | 14, none empty |
| Longest added line | 120 chars (limit 400) |
| Non-ASCII added lines | 0 |
| Size | 399,811 B, within both 400,000 and the API's 409,600 |
| Forbidden words (`KC_RESULT`, `KC_SERVING`, `/kc-root`, `result_secret`, `serviceaccount`) | 0 |

The source reads as plain code: nothing encoded or obfuscated.

## Item 7, flags: PASS
- The flags are the Nov 19 scored run's flags, which ran valid on PL9q12.
- All 12 names are defined in the patched parser: `arg_groups/fields/*` and the hooks in `layernorm_sp_hook.py`,
  `cuda_graph_hook.py` and `hicache_hook.py`.
- No `arg_groups` file changed between PL9q12 and PL9q26, so the parser is the one that accepted these flags on
  Nov 19.
- The values are consistent: `chunked-prefill-size` = `max-prefill-tokens` = 49152 = 3 x
  `layernorm-sp-pipeline-part-tokens` 16384; `mem-fraction-static` 0.7406 is the Nov 19 value (-7.9 GB reading);
  `--hicache-size 160` stays in the base flags with hierarchical cache dropped, inert and the same as Nov 19.
- The lookup has no flag. It is on through the env default. If it has to be switched off without a new patch,
  `SGLANG_OPT_DFLASH_LOOKUP=0` is not a launch flag the judge accepts.

## Per-item table

| # | Item | Verdict | Key evidence |
|---|---|---|---|
| 1 | Lossless | PASS | Only `out`/`tokens` are rewritten; argmax-prefix accept `dflash_worker_v2.py:2350-2392`; plain-only gate `:746-771`, `dflash.py:518-521` |
| 2 | No special-casing / general PR | PASS (R2) | Gate `:796-801`; generic constants `dflash.py:418-424`; ring memory not planned for at default pool size |
| 3 | Hang / crash / OOB / overflow / NaN / JIT | PASS (R1, R6) | No collectives; row-0 exits `dflash.py:432,511`; probe clean; key < 2^22; NaN means no substitution |
| 4 | State between calls | PASS | Seed `:2547-2554`, store `:3087-3096`, reads limited to `[lo,end]`; disaggregation R5; sessions vetoed |
| 5 | Memory | PASS | ~16.5 MiB ring + <= 3.6 MiB lattices per GPU |
| 6 | Patch format | PASS | `check_patch.py` output above; full-tree identity with tree-cand26 |
| 7 | Flags | PASS | Identical to the Nov 19 valid scored run; all known to the parser |

## Against the earlier audits (read after the findings above were written)
Both earlier audits reach the same overall result. Agreements:
- b124 Q2-Q4 and Q7 match my items 1, 3 and 4 line by line.
- b121's U1 is my R1, and its R2 (decode replica moves make numerics depend on the batch) is my item-1 caveat.
- b124 has evidence I could not produce on the CPU: 46 unit tests in the judge image, including graph replay with
  fork_max 0.95, and 3,000 trials of Triton-interpreter equivalence. These strengthen items 3 and 6.

Where I differ or add:
- **R2 is missing from both.** Neither notes that the ring is outside the memory planner, sized `rows x 512 KiB`,
  and on by default. That is 1-2 GiB for a default `max_running_requests` deployment. Both judge memory only at 33
  rows.
- **Size margin.** b124 measured the margin against 400,000 B. The judge API's limit is 409,600 B
  (`research/audit16/serving_api_now.json`), so the real margin is about 9.8 KB. Not a problem either way.
- **"As safe as the argmax" (b121 U1, b124 Q4).** Agreed only when the inputs are bitwise identical across ranks.
  Under a tiny cross-rank perturbation, an argmax flips only at near-ties. A threshold on a softmax product (0.7) or
  on an FP64 probability (0.95) flips whenever the value sits near its cutoff, so the failure surface is a little
  wider, not just more frequent. Under the stated premise the likelihood is still low. Tonight's 8-rank checks are
  the real test, and none of the earlier evidence covers TP8 for PL9q25/26: b124 says so itself, and the rig is
  4 ranks on one GPU.
- **The 16-user load (R3)** is not in either audit. It is a process point: the checks cover 1, 4 and 32 users.
- **PD-disaggregation seeding (R5)** is not discussed in either. I find it as safe as stock's handling of the bonus
  tensor. It does not apply to the judge.
- **Lattice memory.** AUDIT-opus-1, quoted in b119, says "<= 7 KiB per decode graph". The correct figure is
  `bs x 7 KiB` per graph, at most 3.6 MiB over all graphs. Immaterial.
- **b124's cosmetic comment concerns** (lines 546-547, 415) are fixed in PL9q26 with exactly the wording b124
  suggested. AST-identical, verified.
