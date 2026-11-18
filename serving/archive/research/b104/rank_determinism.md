# b104: is every rank's greedy `target_predict` bit-identical to rank 0's? (snap-PL9q12a, read-only audit)

Paths are relative to `snap-PL9q12a/python/sglang/`. Judge configuration assumed: TP 8 / EP 8, no DP attention, no CP,
no `--enable-symm-mem` / mscclpp / flashinfer-AR flags, SM90, Muse fp32 logits with softcap 20, DFlash2 draft (has a
`candidate_selector`, `selector_rank 256`, `top_k 16`).

## Verdict

**Yes, by construction, and it does not depend on the ranks' hidden states being equal.** `target_predict` is a
deterministic function of bytes that every rank receives through an all-gather, which only copies. Each vocab shard is
computed by one rank and copied to the others. Even if two ranks held different hidden states, they would still agree
on `target_predict`. Their agreed value could be wrong, but the ranks would not diverge.

The "rng" change also adds **no new dependency** for the draft tokens. Under "all", DFlash greedy never broadcast the
draft tokens either: `DFLASH_SELECTOR` fires only when `_selector_sample` is set, which happens only on non-greedy
batches (worker 2203-2213, 2742-2756, 1520). Every judge run so far has therefore already relied on the draft tokens agreeing
by construction.

## 1. Where `target_predict` comes from (verified by reading)

- Only the default changes: `environ.py:1592` (`"rng"`). `spec_tp_sync.py:45-61`: "rng" = `_INIT | _RNG`. It still
  includes `DFLASH_TARGET` (the prefill next token, worker 2363), `DFLASH_SELECTOR` and `DFLASH_ACCEPT_SAMPLE`. It
  drops only `DFLASH_ACCEPT_GREEDY` (worker 2232) and the DSpark sites, which this run does not use. All ranks take the
  same env value, so all of them skip the same collective.
- The lm head is a vocab-parallel `ParallelLMHead` (`muse_spark.py:1760-1771`). `MuseSpark1xLogitsProcessor`
  produces fp32 logits (`muse_spark.py:153-191`), and `logit_scale` multiplies each shard before any gather
  (`logits_processor.py:1008-1009`).
- At verify, `defer_verify_gather` is set (worker 621-630). `_can_gather_softcap_fused` holds because the logits are
  fp32 2-D contiguous, softcap is 20 and there is no DP attention or all-to-all (`logits_processor.py:1074-1094`). So
  `_get_logits` returns the **local shard** (`logits_processor.py:1013-1018`), and `is_deferred_shard` holds because
  25,256 < 202,048 (1096-1097).
- Greedy without logprob, grammar or penalties (worker 632-651, 2888-2897) takes `deferred_argmax`
  (`logits_processor.py:1103-1119`):
  - `softcap_row_argmax` (`kernels/ops/sampling/softcap_row_argmax.py:10-38`) computes the per-shard
    `(max, first index + col_offset)` as fp32 pairs. Ties go to the left within a block (`tie_break_left`); across
    blocks a strict `>` keeps the earlier block. Indices are exact because offset + width < 2^24 (assert at 44).
  - `group.all_gather_into_tensor(gathered, local)` (1117) → `_all_gather_into_tensor`
    (`parallel_state.py:1289-1341`). On CUDA this is pynccl `ncclAllGather` on the current stream (`pynccl.py:146-148`)
    or `all_gather_single`, both pure copies. The AITER path is HIP-only and mscclpp is off.
  - `gathered[...,0].argmax(dim=0)` and then `gather` (1118-1119) run on identical `[8, N, 2]` bytes on every rank.
    `torch.argmax` returns the first maximum, so a tie goes to the lowest rank, which is the lowest vocab id. This is
    deterministic and the same on every rank.
- The other branches are also gather-based:
  - With logprob, grammar or penalties, `finish_deferred_gather` → `_gather_softcap_fused` (1121-1139) does an
    all-gather (copy), then the `gathered_softcap_logits` elementwise kernel, then `torch.argmax` (worker 2230).
  - If logits were not deferred, `_logits_gatherer` (`MultimemAllGatherer`, `multimem.st` copy,
    `triton_symm_mem_ag.py:41-48,289`; NCCL fallback 519-521) runs inside `_get_logits`.
  - The branch choice depends only on replicated batch state (`return_logprob`, `has_grammar`, `sampling_info`) and on
    shapes.
- Accept: `_compute_dflash_accept_bonus_triton_unchecked` and the eager fallback do integer comparisons on
  (`candidates`, `target_predict`) only (worker 2233-2275). `SIMULATE_ACC_LEN` is off on the judge.
- Our patch touches none of this. `logits_processor.py` and `softcap_row_argmax.py` are stock, and the only worker hunk
  is `set_dflash_tap_projection` (worker 442-444).
- Skew and hang: the removed NCCL broadcast came right after the `deferred_argmax` all-gather on the same stream
  (worker 2894 → 2931 → 2232). Ranks therefore still meet at a full-group collective at the same point every step.
  Removing the broadcast removes no barrier that anything relied on.

## 2. The hidden state entering the lm head, and the decode/verify collectives (not needed for `target_predict`)

- `runs_sp` is EXTEND only (`layernorm_sp.py:113-130`), so verify and decode are plain TP.
- The last ops before the lm head: the decoder layer FFN boundary (`all_gather_norm_residual` or
  `_fused_ffn_boundary`, `muse_spark.py:1384-1405`), then the final `self.norm` (`muse_spark.py:1645`, a replicated
  op).
- Custom AR v2 (`dispatch_custom_allreduce` → `CustomAllReduceV2`). SM90 world-8 thresholds
  (`configs/custom_all_reduce_v2.py:307-313`): graph mode uses 1shot_push up to 128 KB, MC 2shot_pull from 512 KB, and
  2shot_pull otherwise. These are clipped at 16 MiB (`custom_all_reduce_v2.py:74,148,189,385-399`), and a verify step
  at bs 32 x 8 rows x 8192 x bf16 is 4 MiB. So **NCCL all-reduce is not on the decode/verify path.** Each algorithm
  gives identical bits on every rank:
  - **1shot_push** (`custom_all_reduce.cuh:140-210`). Each rank pushes the same `vec` (with -0 mapped to +0) to every
    peer (164-176). Every rank reads `poll_ptrs[i] = slot(dst=r, src=i)` (180-183) and sums with
    `reduce_vec(vec)` (201). The sum is fp32 in order i = 0..7 (`vec.cuh:141-161`). The bytes and the order are the
    same everywhere.
  - **2shot_push** (219-320). Only the owner reduces its chunk, then fans it out. The comment at 292 ("remap before
    the local store too, so every rank holds identical bits") covers the owner's own copy.
  - **1shot_pull** (324-349) sums `m_data[i]` in rank order (`LoadStoreImpl` 75-101). The graph pointer table is in
    rank order: `peer_ptrs[i] = [ptrs_per_rank[rank][i] for rank in range(world)]` (`custom_all_reduce_v2.py:539-541`).
    This algorithm is disabled at world 8 anyway (thresholds equal).
  - **2shot_pull and its MC variant** (353-383). Rank r reduces only its own shard (in rank order, or by one
    `multimem.ld_reduce`) and stores the result to all ranks (`store_multi` / `st_multimem`, 102-131). Each element is
    computed once.
- MoE finalize + AR fusion (`muse_spark_moe_finalize_all_reduce_cutedsl.py`). `push_token` sends the same `packed`
  bf16 to every peer, or multicasts it (137-165). `reduce_token` waits for all slots, then sums
  "in the original order", `src = 0..world-1`, in fp32 (252-256).
- Copy-only gathers: `gemm_ag` (rank column slice + `muse_spark/all_gather.cuh:82` `st_multimem`, with elementwise
  `b`/`c` after), `all_gather_norm_residual` (`all_gather_norm_residual.cuh:56-65` multicasts the local slice, then
  runs a fixed-config norm on identical inputs), and the split-fc `MultimemAllGatherer` (`dflash.py:790-796,880-882`).
- Confirmed: **every decode boundary sum is in fixed rank order on every rank, or is computed once and copied.**
  Embedding AR: one nonzero contribution per element.

## 3. Replicated per-step values

| Value | How it is made the same on every rank | Reaches `target_predict` / draft tokens? |
|---|---|---|
| Router logits | `router_gemm.cuh`: split-K partials; the atomic only elects the last CTA; final sum in fixed order (`:149-158`, header 1-13) | No. Routing only selects each rank's own expert work, which is summed by the finalize AR. If ranks disagreed, the result would be wrong but still identical on every rank |
| Top-k, replica moves | `replica_moves` (`nvfp4_experts.cuh:290-318`): a lane-ordered ballot loop over the identical table and routing. The table is filled once from gathered routes by host numpy (`muse_spark_expert_replicas.py:177-206`). No peer memory is read in the expert kernel (grep: none) | No (local partials). Expert-kernel atomics (`:426,870,1238,1678`) only touch scheduling and counters; the partial sums are local |
| Lending plans | Prefill only (`sp_active`, `muse_spark.py:982,1248-1268`); planned from gathered counts | No (prefill; `DFLASH_TARGET` is still broadcast) |
| Pre/post-expert projections | `gemm_ag` (column slice + copy) or a replicated GEMM that feeds experts only | No |
| Norms, residual adds | Fixed-config kernels on identical inputs | Only through the drafter (below) |
| Draft context (split fc) | Column slice + multimem copy, then `hidden_norm`. The rows feed only per-rank KV heads (`fused_kv_materialize.py:322-323`), which `o_proj`'s AR sums | No |
| Draft candidates | `candidate_topk` (`dflash.py:113-160`): local radix top-16, all-gather vals/ids (copy), then `torch.topk` over `[N,128]` | Identical if `torch.topk` is deterministic (assumed) |
| Draft scores | `build_lattice`: `hidden_projection(h_draft)` (`dflash.py:1237`), a **replicated** nn.Linear on the replicated draft hidden, then `_score_edges` (compiled; bmm via cuBLAS, and the rest is gathers and elementwise ops) | **Yes.** This is the one path where replicated compute decides a token |
| Draft walk (greedy) | `_selector_walk_kernel` (`kernels/ops/speculative/dflash.py:268-282`): the first max, with NaN handling, no RNG. The in-graph `uniforms` are ignored for greedy rows | Deterministic |
| DFlash2 conv | `kernel_projection` (replicated GEMM) and `_grouped_conv` (`dflash.py:526-539`, pointwise only, no reduction) | Part of the draft residual stream |

The draft residual stream runs: the embedding (target `VocabParallelEmbedding`, masked lookup + AR); per layer, norm →
conv prepare → per-rank heads → `o_proj` AR → conv finish → residual; MLP → `down_proj` AR → conv finish; then the final
norm (`dflash.py:634-676,897-925`). Every rank-local quantity enters it only through an AR, and the AR output is
identical on all ranks. Between ARs, only replicated ops on identical inputs run.

## 4. Where rank-dependent bits could reach `target_predict` or the draft tokens

- **`target_predict`: none.** The chain is: per-shard values computed once by their owner → copy all-gather →
  deterministic argmax. Verified by reading. The only assumption is that NCCL all-gather delivers the sender's bytes
  unchanged, which is its contract.
- **Draft tokens: no rank-dependent source found.** These pieces are assumed rather than verified:
  - (a) cuBLAS picks the same algorithm and gives bitwise-equal results on all 8 ranks for the replicated GEMMs
    `hidden_projection` (8192→256), `kernel_projection` and the `_score_edges` bmm. cuBLAS documents this for the same
    architecture and SM count with a single active stream. The draft graph is captured per rank.
  - (b) `torch.topk` over 128 columns and the RMSNorm kernels have no order-dependent atomics.
  - (c) Inductor autotuning cannot give ranks different reduction orders here. `_grouped_conv` is pointwise. The
    `_score_edges` einsum lowers to an external bmm; inductor's mm-decomposition pass is off by default and needs a
    batch of at least 10,240.
  - If any of these failed, it would already have broken the "all" runs, because the draft tokens were never synced.
- No order-dependent float atomics, rank-dependent shapes or branches, or unordered peer reads feed any replicated
  value on the verify or draft path.
- **Residual risks not caused by this change:** env set per rank (all ranks share the launcher env); the exception
  fallback at worker 2252 (same values, eager path); NaN logits (deterministic on every rank, though the tie rule
  differs from a full argmax only for NaN, in stock code).
- **Recommended empirical cross-check (already queued):** `research/b104/queue/queue_pl95.sh all` runs
  `RIG_SPEC_SYNC_CHECK` (a bitwise compare of each site and a digest of the drafter proposals). With "rng", the fixed
  prompts should give the same answers as with "all".
