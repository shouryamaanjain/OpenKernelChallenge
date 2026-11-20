# b121 audit: can an emitted token depend on the proposals or the block alignment? (Nov 19, read-only)

Tree read: `research/b119/tree-cand/python/sglang` (paths below are relative to it). Judge setting assumed:
TP8 + EP, CUDA graphs for draft and verify, all-greedy requests, flags of the task, hierarchical cache off,
`SGLANG_SPEC_TP_SYNC` at its default `rng`, `SGLANG_SIMULATE_ACC_LEN` unset.
The earlier audit (`research/b119/AUDIT-opus-1.md`) was read only after this one was drafted.

## Verdict

**No systematic dependence found.** Nothing I read lets the token emitted at a position depend on (a) the
proposals at later rows of its verify block, (b) the earlier rows beyond their being equal to the committed tokens,
or (c) which row the position happened to be, other than through rounding.

The rounding-level channels are not all last-bit fp32, though, so they are listed separately (R1-R4). None of them
can favour the proposed token: they perturb logits by rounding noise, and they can flip only a near-tie. On the
real model none of them can produce a 2.3- or 5.6-nat swing at an identical prefix.

There is one hard assumption, with no runtime guard behind it: every TP rank must hold bit-identical proposals (U1).
If that ever failed, the emitted tokens would depend on the proposals grossly (a garbage bonus token and diverging
ranks), not just at the rounding level.

There is also nothing end-of-turn-specific anywhere in the serving path. With `ignore_eos`, `<|eot|>` (200008) is an
ordinary token. Without it, the stop is located per token inside the accepted run.

## Table

| # | Item | file:line | Verdict | Reason |
|---|---|---|---|---|
| 1.1 | Verify input ids | `srt/speculative/dflash_worker_v2.py:2946-2948, 2959-2967`; `srt/speculative/dflash_info.py:81, 105-112` | INDEPENDENT | Row 0 is the anchor (the previous bonus) and rows 1-7 are `draft_next`. The ids go into the verify only as each row's own input token. |
| 1.2 | Positions / slots of the block | `kernels/ops/speculative/dflash.py:166-193`; `dflash_worker_v2.py:2649-2703`; `srt/model_executor/forward_batch_info.py:1223` | INDEPENDENT | Per row: position = prefix + r, and slot = `req_to_token[req, prefix + r]`. Both are functions of the committed length only, never of the tokens. |
| 1.3 | KV allocation with overlap lag | `srt/speculative/dflash_info_v2.py:147-208` | INDEPENDENT | `reserve = 2 * block` covers a host that is one step behind (device prefix <= host + 8, so prefix + 8 is allocated). The 8 rows of a request get 8 distinct slots, and different requests never share slots. |
| 1.4 | Rejected rows' KV | `verify_attention.cuh:659-674, 789-798`; FA3 path `flashattention_backend.py:1059-1061` | INDEPENDENT | Rejected rows sit at positions >= the new prefix. The next block covers positions new_prefix .. new_prefix+7, which contains every rejected position (max prefix+7 <= new_prefix+6). Every layer rewrites those positions before any row reads them. Cached reads are only `kp < s` (s = committed prefix). |
| 1.5 | When committed KV is written | `verify_attention.cuh:552-562` (writer CTA, rows' own `cache_loc`) | INDEPENDENT (+R1) | A position's final KV is the one written in the step where it was committed, as row r <= accept_len, from rows 0..r, which are all committed tokens. Later blocks start beyond it. |
| 1.6 | SWA eviction vs. block start | `srt/managers/schedule_batch.py:4063-4099`; `srt/mem_cache/common.py:108-138`; `dflash_info_v2.py:129` | INDEPENDENT | It frees positions < (host seqlen - 1) - window. The host value lags (it is <= the device prefix s), so the freed range stays below s - 2047, the first key of row 0 (`key_range` lo = s - window + 1 with window = 2048). |
| 1.7 | Overlap: next batch prepared before the result is processed | `dflash_info_v2.py:114-220`; worker reads device `batch.seq_lens` / bonus through the FutureMap (`dflash_worker_v2.py:2612-2618, 2645-2660`) | INDEPENDENT | The host-side lag only makes eviction more conservative and allocation larger. Slots freed or reused on the host are written only by forwards that are stream-ordered later. |
| 1.8 | Graph padding lanes | `srt/model_executor/cuda_graph_buffer_registry.py:646-653` (req_pool_indices ZERO), `:296-297`; `srt/model_executor/runner/decode_cuda_graph_runner.py:513, 1469` | INDEPENDENT | Padded lanes get req_pool_idx 0 on every replay. They write the dummy slot, and the lookup kernels skip row 0, so a stale lane cannot alias a live request row in the draft or the verify graph. |
| 2.1 | Verify attention: causal mask inside the block | `kernels/jit/csrc/muse_spark/verify_attention.cuh:796` | INDEPENDENT | `ok = kp >= p0 && kp < p1 && kp <= s + j && (window == 0 \|\| kp > s + j - window)`, with j the query row. The masked score is -inf before the running max, so later rows affect neither max nor sum. The unmasked fast tiles (`safe_lo` / `safe_hi`, :710-711, 789) are proven inside every row's range. |
| 2.2 | Sliding layers: window per row | `verify_attention.cuh:567-578, 796`; `srt/models/muse_spark.py:401-403` (window = sliding_window + 1 = 2048 keys incl. self) | INDEPENDENT | The key range is built once per block from row 0's start (lo = s - 2047) to s + 8. The mask then applies each row's own window (kp >= s + j - 2047), so row j sees exactly [s+j-2047, s+j]. |
| 2.3 | In-block keys vs cached keys | `verify_attention.cuh:552-562, 663-670, 715-727` | INDEPENDENT (+R1) | In-block K/V come from smem `newkv`, which holds the same e4m3 bytes it writes to the cache. A key therefore has identical values whether it is in the block or in the cache, the same as stock FA3, which also reads its fresh fp8 rows. |
| 2.4 | Full (NoPE) layers | `verify_attention.cuh:568-572, 796` | INDEPENDENT (+R1) | Keys are [0, s+8), masked `kp <= s+j`. The cross-CTA merge is per query row. |
| 2.5 | Stock fallback (FA3) | `srt/layers/attention/flashattention_backend.py:1059-1080` (eager), `:3170-3192` (replay) | INDEPENDENT | `cache_seqlens = seq_lens + 8`, causal bottom-right with a per-query window. The eager page-table width is host seqlen + 16, which is >= s + 8 even with a one-step host lag (`dflash_worker_v2.py:2977-2981`, FA :902-906). |
| 3.1 | Router / top-k | `srt/models/muse_spark.py:927-963`, `:222-225` | INDEPENDENT | Per-row GEMM and top-8. The router kernel choice depends on the token count (8 x bs), not on token values. |
| 3.2 | SP / lending / pipeline pull / sorted BF16 in verify | `srt/layers/layernorm_sp.py:111-126` (`runs_sp`: EXTEND only); `muse_spark.py:1092-1108` (>= 5,120 / 4,096 rows) | INDEPENDENT | None of them runs in TARGET_VERIFY (at most 256 rows), so per-pass lending plans never see verify rows. |
| 3.3 | Decode replica rows (patch) | `kernels/ops/moe/muse_spark_nvfp4_experts.py:297-300`; `kernels/jit/csrc/muse_spark/nvfp4_experts.cuh:256-299`; `srt/layers/muse_spark/muse_spark_fp4_moe.py:579-593`; reduce `muse_spark.py:862-872` | DEPENDS (rounding only, R2) | In calls of <= 1,024 tokens, a route moves from its owner to a replica host depending on how many distinct experts every rank has routed over **all** rows of the call, including rows 1-7 of every request. The route's value is the same (same kernel, same weights). What changes is which rank's bf16 partial it is summed into before the all-reduce. Stock fixes the route-to-rank mapping, so this channel is new with PL9q12. |
| 3.4 | Expert GEMM itself | `muse_spark_fp4_moe.py:618-621`; `muse_spark_nvfp4_experts.py:110-116` (variant by token count) | INDEPENDENT (+R3) | No capacity, no drop, no shared activation scale: activations go in as bf16 (W4A16, `hidden_states` bf16), and the post-norm and the weighted sum are per route and per token. The kernel variant and work split depend on the token count and the routing load (accumulation order). I did not read the 2,071-line kernel's inner loop. |
| 3.5 | Projections (`gemm_ag`, pre/post expert proj, qkv, o) | `muse_spark.py:873-885, 976-988` | INDEPENDENT | Column-split GEMMs with an all-gather or all-reduce: each output element is a dot product of its own row. |
| 4.1 | Deferred per-shard argmax | `srt/layers/logits_processor.py:1014-1018, 1103-1118`; `kernels/ops/sampling/softcap_row_argmax.py:40-56` | INDEPENDENT | One program per row computes (max, first index + col_offset) over the softcapped shard. The cross-rank argmax picks the lowest rank on ties, and since shards are in vocab order that is the lowest vocab index, the same answer as `torch.argmax` over the gathered row. Indices are exact in fp32 (< 2^24 asserted). NaN rows: not checked (stock-equivalent corner). |
| 4.2 | Logits path choice | `dflash_worker_v2.py:665-683, 3022-3034` | INDEPENDENT | The skip/gather choice is per batch, and both paths are per row. Logprob requests take the full gather path. |
| 4.3 | `apply_dflash_verify_logits_adjustments` | `srt/speculative/dflash_utils.py:201-260`; called `dflash_worker_v2.py:3046-3051` | INDEPENDENT for plain greedy | A no-op with no processor, penalty, bias or mask. With penalties or min-tokens it applies one request state to all 8 rows, so the token becomes block-dependent. That is stock behaviour, and `_lookup_plain` (:746-771) vetoes those batches. |
| 4.4 | Accept rule (Triton) | `kernels/ops/speculative/dflash.py:8-62` | INDEPENDENT | accept = leading count of `cand[r+1] == top1[r]`, bonus = `top1[accept]`. The committed tokens are `top1[0..accept]` whatever the proposals were. |
| 4.5 | Eager fallbacks | `dflash.py:326-401`; `dflash_worker_v2.py:212-219, 2374-2392` | INDEPENDENT | Same rule. For BLOCK = 8, the masked lane 7 makes `min` return 7 on a full match. |
| 4.6 | `_commit_accept` / out_tokens tail | `dflash_worker_v2.py:212-219`; `dflash.py:58-61` | INDEPENDENT | `out_tokens` beyond `commit_len` still hold rejected proposals, but every consumer slices by `commit_lens` (5.x). |
| 4.7 | Rank sync | `srt/speculative/spec_tp_sync.py:43-52, 135-138`; `srt/environ.py:1593`; worker `:2354, 2485` | UNRESOLVED (U1) | With the default `rng` preset, greedy `target_predict` (site 15) and the proposals are **not** broadcast. Rank agreement rests on bitwise determinism of the drafter, the lattice, the confidence gate and the lookup on every rank (see U1). |
| 5.1 | Result processor | `srt/managers/scheduler_components/batch_result_processor.py:815-846, 1046-1049` | INDEPENDENT | It takes `next_token_ids[i*stride : i*stride + accept_lens[i]]` (accept_lens = commit_lens), and nothing reads the tail. |
| 5.2 | EOS / stop inside an accepted run | `srt/managers/schedule_batch.py:1856-1878, 2007-2047` | INDEPENDENT | With `ignore_eos` the token check returns False: eot is an ordinary token and nothing in the serving path special-cases it. Without it, the first stop in the run sets `finished_len` at that token. The emitted ids through the stop do not depend on the split; the session prompt overshoot is stock and vetoed (prior audit). |
| 5.3 | Length cap mid-block | `schedule_batch.py:1995-2005, 2038-2043` | INDEPENDENT | `finished_len = max_new_tokens`, and the stop-beyond-cap is demoted. |
| 5.4 | Logprobs | `srt/layers/logprob_processor.py:386-432`; processor `:1159-1175` | INDEPENDENT (+R1-R3 in values) | A per-row log_softmax, and only the accepted entries are appended. The VALUES carry the alignment rounding R1-R3, so ON/OFF logprobs cannot be bit-equal when blocks differ. |
| 5.5 | Draft KV / drafter context | `dflash_worker_v2.py:3123-3140` | INDEPENDENT | Only committed rows (`commit_lens`) of target hidden go into the separate draft pool. The proposals are never fed back to the drafter, and the target never reads the draft pool. |
| 5.6 | Simulated acceptance | `dflash_worker_v2.py:2393-2408` | INDEPENDENT only if `SGLANG_SIMULATE_ACC_LEN` unset | When set, it forces acceptance of proposals (tokens no longer come from the target). Make sure no rig run used for the ON/OFF comparison inherited it. `rig/launch.sh` defaults it ON (4.05) unless `ACC_LEN=""`. |
| 6.1 | `_lookup_tile` | `dflash.py:410-439` | INDEPENDENT | Read-only on `history[row]`. Its only write is `atomic_max(best[row])`, and row 0 returns first. Re-derived: lo = max(0, end+1-W); candidates i in [lo+2, end), with every address `& (W-1)`. suffix[d] = ring[end-d] (-1 below lo), length = first mismatching depth (<= 16), key = len*W + (i-lo) < 17*2^17 (int32 safe), and it never reads a position > end. |
| 6.2 | `_apply_lookup` | `dflash.py:461-509` | INDEPENDENT | It resets `best[row]`, gates (key >= 12*W, every active lane tag 1, confidence < 0.7, all 7 ids >= 0), then writes only `out[b*7 + j]`, j < 7. match_end = lo + (key & (W-1)) = i < end, so `end - match_end` >= 1 (no %0) and the copied positions are in [i+1, end], all written by this request. `out` is contiguous `[bs, 7]` in both paths (`dflash_worker_v2.py:787`, `dflash.py:306`). |
| 6.3 | `store_lookup` | `dflash.py:552-569`; call `dflash_worker_v2.py:3087-3097` | INDEPENDENT | It writes only `history[rows[b], (prefix+1+j) & (W-1)]` for j < commit_len, with raw bs and real rows, and int64 ids are narrowed to int32 (< vocab). |
| 6.4 | Prefill seeding | `dflash_worker_v2.py:734-744, 2547-2554` | INDEPENDENT | It writes `history` only. The rotation for len > W puts token p at slot `p & (W-1)` (checked). |
| 6.5 | What a later verify reads from the piece | worker 2867-2870 / 2889-2898 -> 2948 | INDEPENDENT | Only `out` -> `draft_tokens[:, 1:]`, i.e. rows 1-7 of the next verify's input. `history` and `best` are never read by the target, the accept, the KV writes, the scheduler or the drafter's KV. |

## Rounding-level channels (not last-bit fp32, not systematic)

- **R1, attention partition by block start (stock-equivalent).** The tile partition and the online-softmax order are
  set by s, the block's first position (`key_range` :574-577, `reordered` :628). The P matrix is rounded to e4m3
  against the running max (:816-836), so a position computed as row j of the block starting at s rounds differently
  from the same position as row 0. The size is that of e4m3 rounding of P (3 mantissa bits), not fp32 last-bit. FA3's
  FP8 path does the same. The committed KV of a position inherits it (prior audit F4).
- **R2, decode replica moves (new with PL9q12, item 3.3).** Row r's MoE partial grouping depends on the routing of
  every row of the call, including later proposals and other requests, which means bf16 rounding of per-rank
  partials. This is also why L1d-type comparisons can show nonzero |dlogprob| with correct causality.
- **R3, batch-shape-dependent kernels.** The expert kernel variant and work split come from the token count / load
  (`muse_spark_nvfp4_experts.py:110-116`). The QK-norm lane count depends on bs
  (`muse_spark_verify_attention.py:89-93`). The full-layer plan in eager mode depends on the page-table width, i.e.
  max_context (:117-141, `muse_spark.py:486`). These depend on bs and graph bucket, not on token values (except
  routing load, which is R2/R3).
- **R4, router precision by token count** (`muse_spark.py:222-225, 927-932`). Prefill and verify can pick different
  routers. That can flip a near-tie expert choice, and it is per row.

## UNRESOLVED

- **U1: rank agreement of the proposals is assumed, not enforced.** It holds if every rank runs bit-identical drafter
  and lattice math. I traced the history ring and found it rank-identical: host-seeded, the prefill token broadcast
  (DFLASH_TARGET is in the `rng` preset), the appends from all-gathered argmax.
  - What breaks if the drafter math differs: the vocab-parallel embedding all-reduce mixes two token ids into
    garbage at the first differing row. The ranks then accept different lengths, the committed tokens and lengths
    diverge, and wrong tokens follow, with a hang risk once the schedulers diverge.
  - The lookup adds one more rank-local decision, the fp32 confidence compare (`dflash.py:495-498`). It is as safe
    as the stock walk's own argmax, which already must agree.
  - The ladder's L1b (every rank's draft block at every step) is the right check. I could not prove determinism by
    reading (drafter kernels not read).
- **U2: nvfp4 experts kernel inner accumulation.** I did not read whether a token's K-reduction or partial
  ("dynamic pool", `nvfp4_experts.cuh:170`) order depends on co-routed tokens. If it does, that is still R3
  (rounding).

## On the rig observation (single GPU, so U1 cannot be the cause)

Nothing above can turn an identical prefix into a 2.3- or 5.6-nat swing toward the proposed token. Before
suspecting the piece, check three things on the existing records:

1. ON's own logprob for its emitted token at the divergence position. If ON was confident in it while OFF was
   confident in another token, the two contexts were already different.
2. max |dlogprob| ON vs OFF over the positions before the divergence. If it was already far above about 1e-2, the
   prefill or KV noise had already drifted the context. Post-eot, under `ignore_eos`, is out of distribution, and
   margins there are fragile to context drift.
3. That the rig run did not inherit `SGLANG_SIMULATE_ACC_LEN`, or a hicache tier the judge does not have
   (`rig/launch.sh` turns hierarchical cache ON unless `NO_HICACHE=1`).

The decisive test is `research/b121/row_independence_test.md`. Its section E gives the single-GPU variant that
replays the exact lookup proposals behind a shared cached prefix.
