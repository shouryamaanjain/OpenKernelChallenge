# Audit: PL9q9 candidate (`research/b95/patch-PL9q9-cand.diff`), Nov 17

Auditor: fresh read-only subagent. I read `RULES.md` in full, the q6->q9 delta, the full new `_sorted_bf16_experts`
and its callers, and stock's BF16 Triton path at 297e54fd. I formed the verdicts below before reading the earlier audits.
I did not use the GPU, run `okc`, or touch docker. Line numbers refer to `wt-pl9q9/python/sglang/...`.

Mechanical checks:
- `git diff HEAD` in `wt-pl9q9` is byte-identical to `patch-PL9q9-cand.diff` (`cmp`), and nothing is unstaged.
  `git apply --check` onto clean `rig/upstream/base-wt` (HEAD 297e54fd) passes.
- `diff -ruN wt-pl9q6 wt-pl9q9` reproduces `pl9q9-delta-from-q6.diff` exactly. `wt-pl9q6`'s own `git diff HEAD` equals
  `patch-PL9q6-cand.diff`, so the delta base is the tree that was audited.
- Claims 2-4 hold under an AST comparison with docstrings stripped. `environ.py`, `muse_spark_expert_lending.py` and
  `muse_spark_expert_replicas.py` are AST-equal to q6. In `layernorm_sp.py` the only code changes are
  `_timed_exchanges` -> `_timed_exchange` and `prepare_pull_transport`; `warm_up_collectives` changed only its docstring.
  In `muse_spark.py` the only code changes are `_SP_SORTED_BF16_BLOCK` and `_sorted_bf16_experts`.

## A. Lossless: OK, with one low RISK (a short last finalize slice)

Stock on the judge's H200: `_trtllm_bf16_moe_supported` is SM10x only (`srt/layers/muse_spark/muse_spark_bf16_moe.py:60-62`),
so `use_triton` is True (`:191-195`). Stock then runs `_forward_triton` (`:506-544`): `fused_experts` with
`no_combine=True` and `gate_up_interleaved=False` (`:212-227`), `filter_expert=True` (256 != 32,
`srt/layers/moe/moe_runner/triton_utils/fused_moe.py:328-331`), then one `fused_post_expert_norm_weighted_sum` call.

Step by step, new path (`srt/models/muse_spark.py:1165-1234`) against stock:
- Gather: `index_select(expert_input, 0, order[...] // top_k)` (`:1199-1200`) is an exact copy. Stock's kernel reads the
  same row `offs_token // top_k`.
- GEMM1 / GEMM2: `torch.mm(rows, W[e].t())` on the un-shuffled `[2I, H]` / `[H, I]` weights (TRT-LLM shuffling is
  excluded because `use_triton` is required, `:1128`). Both are bf16 in, fp32 accumulation, rounded once to bf16, the same
  as stock's Triton (`fp32 acc -> .to(compute_type)`). The toggle `allow_bf16_reduced_precision_reduction=False`
  (`:1192-1213`) makes cuBLAS reduce any split-K partials in fp32 as well. Neither path multiplies the routing weight
  in GEMM2 (stock: `MUL_ROUTED_WEIGHT` is False under `no_combine`, `fused_moe.py:932-933`).
  The only difference is the K-summation order (cuBLAS vs Triton tiles), so precision is the same. It also depends on
  where a block cuts an expert, because the M of a cuBLAS call can change its kernel. That is the same class of
  difference as the rest of the SP patch.
- Activation: the same JIT module (`activation_module(dtype)`, fast-math) and the same element op.
  `run_activation` (unfiltered) differs from stock's `run_activation_filtered` only in the early return for id -1
  (`kernels/jit/csrc/elementwise/activation.cuh:87-117,253-260`). Placement is right: `silu_and_mul(gate_up[:size],
  hidden[:size])` runs after every gate_up GEMM of the block and before its down GEMMs (`:1201-1211`). Both slices are
  contiguous leading rows, as the kernel's flat indexing needs.
- Non-local routes: stock gives `-1` routes their own block (the "+1 bucket" convention,
  `moe_align_block_size.py:135`). The down kernel writes **exact bf16 zeros** there (`kernels/ops/moe/fused_moe_triton_kernels.py:458-478`).
  The new path gathers `down[total]`, which is set to 0. These are the same finalize inputs. A zero slot gives
  `0 * rsqrt(0 + 1e-8) * s = 0` (`post_norm_eps` 1e-8, so no NaN).
- Finalize: the same stock kernel, with the same `_finalize_norm_params`, `apply_norm` and fp32 scores. The Triton kernel
  is strictly per row: grid `(tokens,)`, and each program reads only its own `TOPK` slots and scores and writes its own
  row (`kernels/ops/moe/muse_spark_post_expert_finalize_triton.py:11-61`). The launch constants depend only on `H`.
  So running it on slices is bit-identical to one call over all rows, **as long as each slice has at least 32 rows**
  (see the RISK below).

Index logic. I checked it with a numpy model that runs the exact loops: histogram as the CUDA kernel computes it, a
stable argsort, the block loop, the slot table and the sliced finalize, comparing (row, expert) tags.
- Blocks 4/8/16/32 and the real 8,192. Rows 8 to 10,928. Ranks 0/3/7. Uniform, skewed (one expert x200), all-local and
  none-local routing. 336 small cases plus the real-size cases.
- Result: every local route is written to `down` exactly once, by its own expert. `down[total]` and everything past it
  are never written by a GEMM. Every finalize slot gets its own route's row or the zero row. The score slices line up row
  for row, and `cat` restores row order.
- Edge cases: `total == 0` (no block, all slots -> zero row), `total` an exact multiple of the block (the last block is
  full), experts with zero routes (`a >= b`, skipped), and one expert larger than a block (split over 2-3 blocks).
- `down` has `max(total, 2*rows) + 1 > total` rows, so `down[total]` is always inside it. It is zeroed at `:1219`,
  stream-ordered after all GEMMs, and nothing writes `down` afterwards.
- `step = 4096*8` is a multiple of `top_k`, so the slot slice and `topk_scores[start//8 : (start+step)//8]` cover the same
  rows, including the shorter last slice.

Counts vs sort: both come from the same tensor. `_gather_sp_routes` makes `topk_ids` contiguous once and passes that object to
`count_routes` and into `_SpRoutes` (`:1155-1162`). The histogram counts `0 <= id < 256`
(`kernels/jit/csrc/muse_spark/expert_lending.cuh:73-86`), and the sort keeps `first <= id < first+32`. So the counts agree
by construction. EPLB is refused with the flag, and BF16 layers have no replica ids. If they ever disagreed the output
would be silently wrong: too few counts drop routes and shift the expert segments, too many pull non-local routes onto
the last expert's weights. There is no guard, and none is possible without a sync. Unchanged from q6.

**RISK (low, new in the sliced finalize of q8/q9).** `fused_post_expert_norm_weighted_sum` switches to a **torch fallback**
for `tokens < 32` (`muse_spark_post_expert_finalize_triton.py:7,85-101`). It reduces in a different order (`pow(2).mean`,
`sum(dim=1)`). Gathered rows are multiples of 8 (`layernorm_sp.py:166`). So any pass with `rows % 4096 in {8, 16, 24}`
(about 0.6% of sizes) has a last slice of 8-24 rows that does not take the Triton kernel. Stock's single call, and every
other slice, does take it.
- Examples: a lone 12,300-token pass (12,304 rows), or an 8,200-row tail.
- Effect: possible 1-bf16-step differences on those rows. It is fp32 and it is stock's own code, so it does not breach the
  rule. But it is a branch your benches (16,384 / 8,192 / 10,928 rows) never ran.
- Cheapest fix (about +30 B, fits the 453 B margin): equal slices,
  `step = -(-rows // -(-rows // (block // 2))) * top_k`. I checked every rows value that is a multiple of 8 in
  [8,192, 131,072]: the smallest slice is 2,732 rows and the largest 4,096, so the scratch does not grow.
- Cheapest test instead: the in-server or bench comparison at 12,304 rows.

## B. No special-casing: OK
- `_SP_SORTED_BF16_MIN_TOKENS = 8192` and `_SP_SORTED_BF16_BLOCK = 8192` (`:137-141`) are generic sizes. The threshold
  is on a pass's gathered rows; the block is commented as arbitrary.
- The other gates are the flag, `isinstance`, `use_triton` and the capture check (`:1123-1131`). Nothing reads prompt
  content, user count or load level, and every load sees the same rule.

## C. Hang risks: OK
- `_sorted_bf16_experts` has no collective, no barrier and no `hand_over`. Its only host wait is `read_counts`, a D2H copy
  on the router side stream behind the histogram event. That is unchanged from q6 and parallels PL9q1's judge-run lending
  read. The q6 audit's note still applies: with pipeline parts sharing the side stream this can cost time, but it cannot
  hang, because every device wait already queued is on an event its peer has already recorded.
- `ends`, `total` and the block loop are host ints, with no `.item()` or `nonzero`.
- Ranks differ only in `total`, which changes local launch counts only. Every rank returns `[rows, H]` into the same
  `sp_reduce_scatter` (`:1279`).
- Load time (`layernorm_sp.py:209-272`):
  - `usable` is agreed by an `all_gather_object` (`layernorm_sp_pipeline.py:226-230`), so either every rank calls
    `_timed_exchange` or none does.
  - Each call is now 2 x (gloo barrier, part-0 exchange, synchronize), down from 4. Every rank does the same, so
    `_sent[0]` stays in lockstep. It ends at 2 instead of 4, and the runtime slot parity (`sent % 2`, `_SLOTS = 2`) is the
    same as before.
  - `_min_over_ranks([t])[0]` is one more `all_gather_object` (`:489-495`). Every rank compares the same minimum with the
    same `limit`, so the usable / unusable decision is identical everywhere.
  - The measured quantity, the second full-outbox exchange from `start` to after synchronize, equals the old `millis[0]`.
    The log format has 3 specifiers and 3 arguments.

## D. State kept between calls: OK
- The toggle is saved, set and restored in `finally` (`:1192-1213`), so it is exception-safe. The try block holds only
  `index_select`, `mm` and `silu_and_mul`.
- Pipeline parts are threads, but they pass a semaphore baton (`layernorm_sp_pipeline.py:76-90`). With no `hand_over`
  inside the window, no other part can launch a GEMM under the toggle.
- I found no other thread that issues BF16 GEMMs. If one did, its result would be more precise, not less.
- Stock's own test saves and restores the flag the same way (`multimodal_gen/test/unit/test_numerics_policy.py`).
- All buffers are locals freed at return, before the reduce-scatter's hand-over. Nothing new is cached;
  `_finalize_norm_params` caching is stock behaviour.

## E. Memory: OK
Shapes: expert H 4096, gate_up 8192, I 4096, top_k 8, 32 local experts. Fixed per call: `selected` / `gate_up` /
`hidden` [8192, ·] = 64 + 128 + 64 = **256 MiB**, plus one finalize gather of 32,768 x 4096 bf16 = **256 MiB** (only one
alive at a time). Variable: `down` (max(T, 2R)+1) x 8 KiB, partials + `cat` 2 x R x 8 KiB, `slot` / `order` about 16 B per route.

| rows R | new, T <= 2R | new, T = 8R (all local) | q6, T <= 2R | stock fused (256-320 KiB/row) |
|---|---|---|---|---|
| 8,192 | 705 MiB (88 KiB/row) | 1.06 GiB | 1.19 GiB | 2.06-2.56 GiB |
| 10,928 | 769 MiB (72 KiB/row) | 1.25 GiB | 1.58 GiB | 2.75-3.42 GiB |
| 16,384 | 898 MiB (56 KiB/row) | 1.63 GiB | 2.38 GiB | 4.13-5.13 GiB |

This matches the brief's 64-78 KiB/row; the "a fifth of the fused path at 16,384 rows" docstring holds (0.17-0.21).
- Only `down` grows with something other than rows: this rank's route count T (at most 8R, with routing skew). Nothing
  grows with context length, batch composition or time.
- The worst case is still below the fused path. Odd `down` sizes under skew can leave a few allocator segments; small.
- Observation, not a q9 change: BF16 passes of 4,096-8,191 rows still take the fused path. At 8,191 rows that is
  2.1-2.6 GiB, more than this path at 16,384, so the BF16-layer peak now sits just below the threshold.
- I cannot verify the judge's full-run peak. Your replay of the predecessor q8 read +9.00 / +9.16 GiB, and q9 should be
  equal or lower.

## F. Patch rules: OK (thin margin)
- 399,547 B: **453 B** under 400,000.
- 30 files, all `python/sglang/...` (`.py`, `.cuh`), none under `srt/model_loader/`.
- No rename, binary, deletion or mode lines.
- Longest added line 120 chars; ASCII only.
- All six changed `.py` files parse (`ast.parse`). Any edit must be re-measured.

## G. Other: OK (nits)
- No leftover `_timed_exchanges` anywhere (grep). `time` is still used. `silu_and_mul`
  (`kernels/ops/activation/activation.py:228`) and `fused_post_expert_norm_weighted_sum` exist with the signatures used.
- The condensed comments I read are still true: environ, the lending and replicas docstrings, the warm-up docstring and
  `_WARM_UP_SHARD_ELEMENTS` (hidden 8192, 2048 rows), "Twice the mean rank's routes", "half a block of rows".
- Help text (`srt/arg_groups/fields/parallel.py:274-283`): accurate in substance. Two nits:
  - "one GEMM pair per expert" is two pairs when a block boundary cuts an expert.
  - It applies only on the Triton BF16 path, which the leading "Hopper" clause implies.
- I cannot verify the constant comment (`:137-138`: x0.73 at 8,192, x0.61 at 16,384). The log's q8 bench read x0.764 at
  16,384. Keep the comment consistent with the q9 bench you cite.
- Style points an SGLang reviewer would likely raise:
  - It mutates a process-global torch flag in a forward; a scoped helper would be better.
  - It reaches into the experts' protected `_finalize_norm_params` and weight layout; this belongs on
    `MuseSpark1xBf16Experts`.
  - The `for source, weights, out ...: if out is gate_up` loop is clever where two plain loops would read better.
  - `size` names both a width (in the generator) and a block length.
  - It has a host-bound Python loop of about 70 cuBLAS launches.
  - It has no unit test.
  None of these is a rules issue.

## What I could not verify
- Torch 2.14's flag getter and setter semantics (there is no torch on the host).
- cuBLAS kernel choice on the H200.
- Greedy-token agreement on real weights.
- The judge's memory peak and H200 timing.
- That the < 32-row tail ever occurred in your rig runs.

## Overall verdict: **GO WITH RISKS**
No blocker:
- Every route is computed exactly once on its own expert's weights, at the same precision as stock.
- The zero row equals stock's zero-filled slots. Finalize slicing is exact for slices of 32 rows or more.
- No new collective or host-sync hazard. The load-time change keeps the ranks in lockstep.
- Scratch drops to 56-88 KiB/row.

Remaining risks, all low:
1. A last finalize slice of 8-24 rows on about 0.6% of pass sizes goes through stock's torch fallback. Fix with the
   one-line equal-slices `step` (+30 B) or test at 12,304 rows.
2. The exact flag-gated configuration (lending flag, real BF16 layers 0 / 61, 32 experts per rank) has only rig evidence.
3. The size margin is 453 B.
