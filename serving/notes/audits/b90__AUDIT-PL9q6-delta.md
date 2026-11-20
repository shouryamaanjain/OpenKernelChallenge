# Audit: PL9q6 delta (PL9q1 + sorted BF16 experts), Nov 17

Auditor: fresh read-only subagent. Read: `RULES.md`; `research/b95/pl9q6-delta.diff`; the full candidate patch
(applied to a stock copy); `wt-pl9q6` sources; stock sources in `rig/upstream/base-wt` (297e54fd). I did not use
the GPU or run any `okc` command. All line numbers refer to `wt-pl9q6/python/sglang/...`.

Mechanical checks done first:
- I regenerated `diff -ruN snap-PL9q1 wt-pl9q6`. Its hunks are byte-identical to `pl9q6-delta.diff`, and it touches 10 files.
- `git apply` of `patch-PL9q6-cand.diff` onto a stock copy reproduces all 30 `wt-pl9q6` files byte for byte.
  `diff -rq stock wt-pl9q6` lists exactly those 30 files. So the patch is the tree.

## 1. Lossless: OK (one hardening note)

Stock path on the judge's H200. `_trtllm_bf16_moe_supported` is SM10x only (`srt/layers/muse_spark/muse_spark_bf16_moe.py:60-61`),
so `use_triton=True` (`:191-195`) and SP passes run `_forward_triton` (`:506-544`). That calls `fused_experts`
with `no_combine=True` and `gate_up_interleaved=False` (`:212-227`). `filter_expert` is True because 256 != 32
(`srt/layers/moe/moe_runner/triton_utils/fused_moe.py:328-331`). Stock's rounding points:
- GEMM1: Triton accumulates in fp32 and rounds once to bf16 into `intermediate_cache1` (`kernels/ops/moe/fused_moe_triton_kernels.py:555,611,634`).
- Activation: `silu_and_mul(..., expert_ids=topk_ids)` (`fused_moe.py:809-812`) reads bf16, computes in fp32 and writes bf16.
- GEMM2: fp32 accumulate, then bf16. The routed weight is **not** multiplied in, because `MUL_ROUTED_WEIGHT = not apply_on_input and
  (not no_combine or keep)` is False (`fused_moe.py:932-933`). The result is written straight into `out_hidden_states [rows, 8, 4096]` (`:612-618`).
- Non-local routes: `moe_align_block_size` gives their blocks expert id -1, and the kernel calls `write_zeros_to_output` without
  computing anything (`fused_moe_triton_kernels.py:458-478`; `c_sorted` is False because the H200 `E=32,N=4096` configs
  have no `USE_TMA`). So stock's contribution for other ranks' routes is **exact zeros** in the `[rows, 8, H]` tensor.
- Finalize: `fused_post_expert_norm_weighted_sum` (stock, unchanged). It does an fp32 RMSNorm per slot, multiplies by the fp32
  score and sums over k in slot order. A zero slot gives `0*rsqrt(0+eps)*s = 0` exactly.

New path (`srt/models/muse_spark.py:1163-1224`), step by step:
- Gather: `index_select` is an exact copy.
- GEMM1: `torch.mm(x, W13[e].t())` computes the same `x @ W1ᵀ` on the same un-shuffled `[2I, H]` weights (gate first, as in
  `weight_loader` `:168-171`). It runs with `allow_bf16_reduced_precision_reduction=False`, so cuBLAS reduces any
  split-K partials in fp32 and rounds once to bf16.
- Activation: the same JIT module (`activation_module(dtype)`, fast-math) and the same `apply_activation_f32<kSiLU>` element op.
  The only difference is the unfiltered launch: `run_activation` vs `run_activation_filtered` (`kernels/jit/csrc/elementwise/activation.cuh:74-120,260-292`).
- GEMM2: same pattern as GEMM1, with no routed weight.
- Scatter: `new_zeros` + `index_copy_` puts the computed values in the local slots and exact zeros elsewhere, which equals stock's layout.
- Finalize: the same call with the same `_finalize_norm_params(post_expert_norm)` (stock helper) and the same `apply_norm`. Scores are the
  same fp32 values: contiguous here, and stock calls `.contiguous()` itself. The trailing `.to(dtype)` is the same.

The only numeric difference is the summation order inside the fp32 GEMM accumulations. Precision is the same, but the
results are not bit-identical. The log reports the real-shape bench at ≤1 bf16 ulp on about 36% of elements, and
`rig/logs/queue_pl51.log` reads 0 ulp on rig shapes. This is the same class of difference as the rest of the SP patch.

Edge cases:
- Duplicate ids in a row: each (row,k) is its own route in both the histogram and the sort, so each is computed separately (same as stock).
- Rows with no local routes: all slots zero, so the row is 0 (same as stock).
- Experts with zero count: skipped (`:1201`).
- `total == 0`: `index_select` and `index_copy_` accept empty indices. `silu_and_mul` on 0 rows works: `view(-1, 8192)` of
  a `(0, 8192)` tensor is fine, and the launcher returns at `num_tokens == 0` (`activation.cuh:217`). No mm is issued, and the output is all zeros.

Counts vs sort agreement: both read the **same** tensor. `_gather_sp_routes` makes `topk_ids` contiguous once and passes that object
both to `count_routes` and into `_SpRoutes` (`:1153-1160`). The histogram counts an id iff `0 <= id < num_experts`
(`kernels/jit/csrc/muse_spark/expert_lending.cuh:72-86`), per (expert, row % 8) unit. `sum(axis=1)` sums the units, which is the correct axis.
The sort keeps an id iff `first <= id < first+local` (`:1178-1180`). Since `first+local <= 256`, the two counts are equal by construction.
The readback is not stale: the event is recorded right behind this pass's histogram on the same stream (`srt/layers/muse_spark/muse_spark_expert_lending.py:161-174`).
`--enable-eplb` is refused with the flag (`srt/arg_groups/layernorm_sp_hook.py:81-97`), so physical ids equal global ids.

If the counts ever disagreed, the output would be **silently wrong**, with no error. Too few counts drop the tail and
shift the per-expert segments onto the wrong weights. Too many pull in non-local routes (key = `local`), compute them with the last
expert's weights and write them into non-local slots. I see no way for this to happen in the current code. There is no cheap guard without a second sync.

Generality nit (not a rule issue): the toggle only covers bf16. An fp16 model would run `torch.mm` under the default
`allow_fp16_reduced_precision_reduction=True`. Muse is bf16, so this does not matter for the judge.

## 2. No special-casing: OK
- `_SP_SORTED_BF16_MIN_TOKENS = 8192` (`muse_spark.py:136-139`) is a size threshold on the gathered rows of a pass, padding
  included. Its comment cites H100 timings, and the bench numbers in `rig/RESEARCH_LOG.md:5394-5401` back it.
- Other gates: the flag, `isinstance`, `use_triton` and the capture check. Nothing reads prompt content, request counts, users or load level.
- Note: the threshold was measured on an H100. On the H200 the host-bound launch floor (64 cuBLAS calls, ~2.2 ms, `RESEARCH_LOG:5406`)
  weighs more at 8K rows, so the gain near the threshold may be smaller. That is a performance question, not a rules one.

## 3. Hang risks: OK (one perf RISK)
- The new path adds no collective. Every rank takes the same branch: `rows` is identical after the gather, and the flag, layer type,
  `use_triton` (same hardware) and capture state are the same everywhere. Both branches end in the same `sp_reduce_scatter(partial)`
  with the same shape (`:1269`), so even a divergence could not desynchronise later collectives.
- `read_counts(pending, readback=self._side_stream())` waits only on device work already issued: the event after the histogram,
  which sits behind the routes gather. It then does a synchronous D2H copy. It sits at the same point as PL9q1's lending read
  (`:1243-1246`), after the `expert_input` gather has been issued (`:1232`).
  - Eager mode: every rank has issued both gathers before blocking.
  - Pull/pipelined mode: `exchange()` posts and hands over, then host-polls the peers' counts. The poll has a 300 s timeout and then raises
    (`srt/layers/layernorm_sp_pipeline.py:270-292`). Device waits are issued only on events already recorded.
  - So the blocked host waits only for work that can complete. No cycle exists.
- **Perf RISK (low):** PL9q1 reads counts on a dedicated stream "without waiting for later main-stream work"
  (`muse_spark_expert_lending.py:126-127`). The new path reads them on the layer's router side stream, which all pipeline parts share.
  At the `expert_input` hand-over, a later part can queue its layer-0/61 router there. That router waits for main up to the
  later part's attention. The host then blocks longer while holding the baton, and the GPU may run dry during the ~64 launches that follow.
  Cost is at most about 1 ms per BF16 layer per part, which is <1% of a pass. Cheapest fix: read back on a dedicated
  per-device stream (for example a `functools.cache` stream like `_scratch().readback`). Not a hang.
- Enumeration. Define lends = `sp_lends_experts ∧ rows≥5120 ∧ ¬capture`, where `sp_lends_experts` requires an NVFP4 layer with the
  experts kernel (`muse_spark.py:1528-1532`). Define sorts = `flag ∧ Bf16Experts ∧ use_triton ∧ rows≥8192 ∧ ¬capture`. The two are mutually exclusive.

  | Layer / case | Branch |
  |---|---|
  | NVFP4 + lends | counts present, lending branch |
  | NVFP4, other | counts None, stock call |
  | BF16-triton + sorts | counts present, `sp_lends_experts` False, `_sorted_bf16_experts` |
  | BF16 below 8192 rows, capturing, flag off, TRT-LLM (SM100) or loop | counts None, stock |
  | MegaMoE | returns earlier (`:1083-1092`) |
  | A2A path | never gathers routes |

  `_sorted_bf16_experts` can only be reached with a BF16-triton module, and the lending branch never runs with `counts` missing (`:1233`).

## 4. State between calls: OK
- The global toggle is saved, set and restored in `finally` (`:1191-1211`). Pipeline parts are threads, but they pass a baton
  through semaphores, so only one part runs body code at a time (`layernorm_sp_pipeline.py:76-90,100-149`).
  `_sorted_bf16_experts` contains no exchange or `hand_over`, so no other part can launch a GEMM inside the toggle window.
- The flag is read on the host at launch, so kernels already queued are unaffected.
- Other threads in the scheduler process: the HiCache controller threads are off with these flags, and `async_d2h_copy_worker`
  only copies. I found no other thread that issues BF16 GEMMs. If one did, its GEMMs would be *more* precise than stock, not less.
- SGLang's LLM path never sets this flag (it is only set in `multimodal_gen`), so the default `True` is restored exactly.
  I could not read the judge image's torch 2.14 source (no torch on the host). If the getter returned a bool while the state held a
  non-default split-K sub-setting, restoring could normalise it, but nothing in the tree sets it.
- No new persistent buffers. `_finalize_norm_params` caches (stock behaviour). The side stream existed before.

## 5. Memory: OK with a low RISK in the worst case
Shapes come from `rig/hf/target/config.json`: H_e = 4096, I = 4096, so gate_up is 8192 wide. top_k = 8, and there are 32 local experts per rank.
- **Stock fused, per row:** cache1 128 KiB + cache2 64 + out 64 = **256 KiB** live at the peak. cache3 adds 64, unused under no_combine (`fused_moe.py:874`).
  That is 320 KiB if cache3 cannot reuse cache1's freed block. Finalize output adds 8 KiB.
- **New path:** S = max(T, 2R), where T is this rank's routes and R the rows. Per S-row: selected 8 + gate_up 16 + hidden 8 + down 8 = 40 KiB.
  The zeroed `[R*8, H]` output adds 64 KiB/row, all live together, plus 8 KiB finalize and about 0.2 KiB/row of ids, sort and `order`.
  - When T ≤ 2R (recorded routing peaks at T ≈ 1.2-1.4R, `RESEARCH_LOG:5443-5444`): **152 KiB/row**.
  - When T > 2R: 40·T/R + 72 KiB/row. That is 192 at 3R, 232 at 4R, 256 at 4.8R (break-even with stock's 256) and **392 at 8R**.

  | R | Stock fused | New, T ≤ 2R | New, T = 8R |
  |---|---|---|---|
  | 10,928 (part size) | 2.75-3.42 GiB | 1.59 GiB | 4.09 GiB |
  | 32,768 (unpipelined) | 8.25-10.25 GiB | 4.75 GiB | 12.25 GiB |

- Failure scenario: a pass where one rank owns more than ~60% of all layer-0/61 routes. An example is a very long run of one
  token whose top-8 experts sit mostly on one rank. The path then allocates more than stock's fused path did, at a new block size
  the allocator cannot reuse (new segments). At part size that is up to about +0.7-1.3 GiB over PL9q1.
- Your own replay of the fixed tree (`queue_pl51.log` pl51-2: peak reserved +10.15 fresh-32 / +10.73 ladder) gives about **-4.5 / -3.9 GB**
  over stock at mem-fraction 0.744 with the calibration formula. That margin of about 6 GB absorbs even the T = 8R case. Low risk.
- Scratch is freed before any hand-over, so it does not multiply by the number of parts.

## 6. Patch rules: OK (thin size margin)
- 399,869 B ≤ 400,000, a margin of **131 B**. Any later edit must be re-measured.
- 30 files, all `a/python/sglang/… b/python/sglang/…`, 0 under `model_loader`, all `.py` or `.cuh`.
- No rename, binary or mode lines (only `new file mode 100644`).
- Longest added line is 120 chars, and none exceed 400.
- ASCII only, no forbidden words, no `RIG_` shims in the patch.

## 7. Other delta findings: OK (doc nits)
- Claim (c) verified. An AST comparison with docstrings stripped shows all 8 changed `.py` files other than `muse_spark.py` equal to PL9q1.
  `staged_write_back.cuh` is byte-identical to stock, so it is absent from the patch; it is only used by `kernels/ops/kvcache/hicache.py`.
- I read every condensed comment. None became false; some lost minor rationale (for example "the largest default --chunked-prefill-size").
- Imports exist with the signatures used:
  - `sglang.kernels.ops.activation.activation.silu_and_mul(input, out=None, …)` (`:228`). It is unconditional at module top. Stock
    `muse_spark.py` already imports sibling `sglang.kernels.ops.*` JIT modules at top, so this adds no new platform risk.
  - `…moe.muse_spark_post_expert_finalize_triton.fused_post_expert_norm_weighted_sum` is stock and is already imported by `muse_spark_bf16_moe.py:22`.
- Nits:
  - The `--layernorm-sp-lend-experts` help text (`srt/arg_groups/fields/parallel.py:274-283`) still describes only NVFP4 lending,
    although the flag now also switches the BF16 layers' SP expert path. Fix it if bytes allow.
  - The "a third of the scratch" comment (`muse_spark.py:138`) fits only the 80 KiB buffers against 256 KiB. With the 64 KiB
    output included it is about 0.55-0.6×.
- **Validation gap (not a code defect).** The rig never finished a clean run of the *exact* production gate (lending flag on, BF16
  layers, 32 experts per rank):
  - pl50/pl51 forced the path with the `RIG_SORT_BF16` shim, which replaces `_sp_pass_sorts` (`rig/shim/sitecustomize.py:1902-1908`).
  - The flag-gated run (`rig/logs/shape-wt-pl9q6-q6s1r`, model e128b2, 19:41) reached `_sorted_bf16_experts` through the real
    `elif not self.sp_lends_experts` dispatch, which is good. It then died with an OOM inside the shim's `RIG_BF16_RANDOM` fp32 `randn`
    (shared H100), not inside the tree.
  - No real-weights end-to-end greedy comparison was done for layers 0/61.

## What I could not verify
- The torch 2.14 implementation of the reduced-precision flag (no host torch). I relied on cuBLAS/PyTorch documented semantics and on your bench.
- H200 timing.
- Greedy-token agreement on the real model.
- The judge's actual memory peak.

## Cheapest tests / fixes before the scored run
1. Re-run the flag-gated rig run without `RIG_BF16_RANDOM`, or seed the random weights in bf16 chunks.
   Pass: clean rungs, the sort check ≤ 2 ulp, no tracebacks.
2. Optional, a few bytes: give the read-back a dedicated per-device stream instead of `self._side_stream()`.
3. If bytes allow, add one sentence about BF16 layers to the flag's help text.

## Overall verdict: **GO WITH RISKS**
No blocker. The path matches stock's operands, activation, zero-fill and finalize, with fp32 accumulation guaranteed by the toggle.
It adds no collective and no new deadlock. It lowers typical scratch from 256-320 to 152 KiB/row.
Remaining risks, all low:
- Worst-case memory under extreme per-rank routing skew (within the measured margin).
- Side-stream read-back stall (performance only).
- The exact flag-gated configuration has not yet completed a clean rig run.
- A 131 B size margin.
