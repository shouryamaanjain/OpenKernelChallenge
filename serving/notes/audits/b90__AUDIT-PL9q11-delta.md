# AUDIT PL9q11 delta (PL9q9 cc88331d -> candidate wt-pl9w), Nov 18 ~12:10 UTC

**VERDICT: GO WITH RISKS.** Ranked risks:
1. **MEDIUM, upstream quality only, no effect on the judge:** a regression for drafters with **one** context feature
   at TP > 1 (`dflash.py:863-868`). See section 2.4. Fix it with one line (about 45 B; the patch has 223 B to spare).
2. **MEDIUM, memory / KV:** the drafter's whole `fc` is back on every rank. That is +587,202,560 B (560 MiB) per GPU
   at load against PL9q9, the same as stock.
   - At a fixed `mem-fraction-static` this comes out of the KV pool.
   - If the fraction is raised to win it back, the reading rises by the same amount.
   - The peak-time savings (up to about 4.6 GiB per 49,152-row pass) are real allocations removed. They only lower the
     reading as far as the soft pass bound and the caching allocator let them, so measure them on the rig before
     counting on them.
3. **LOW:** SP rows' drafter context is not guaranteed bit-identical to PL9q9's (different GEMM shape).
   - The precision is the same as stock's: stock runs exactly this operation, `nn.Linear` with the whole weight.
   - It only feeds draft proposals, which the target verifies. Served tokens cannot change.
4. **LOW:** the `hidden_size % tp_size` check that `ColumnParallelLinear` did is gone. Not reachable on the judge
   (8192 / 8).
5. **INFO:** the multimem fc gatherer is still built at 49,152 rows (768 MiB at peak, outside torch's allocator), even
   though SP passes no longer use it. An optional saving is listed in section 5.

**Audited state:** `patch-PL9q11.diff` sha256 `425f47e3...` (399,777 B, 223 B under the 400,000 B limit), mtime
12:05:56 UTC.
- Applied with `git apply` to a `git archive 297e54f` export, it equals the `wt-pl9w/python/sglang` tree at 12:08 UTC
  byte for byte.
- The reference `snap-PL9q9` equals stock + `patch-PL9q9.diff` (cc88331d) byte for byte.
- During the audit the patch changed once: 11:54 (sha c5368956, 399,774 B) -> 12:05. The only change is the
  placeholder comment at `muse_spark.py:137-138` ("xT.TT ... xS.SS" -> "time x0.91 / x0.73, peak memory x0.49 / x0.29").
  It is AST-equal, so it is covered here.

## 1. Is the delta only what the builder says? YES

Commands (frozen copies in `/tmp/audq11`, scripts in `/tmp/audq11/scripts`):
```
diff -ruq -x __pycache__ snap-PL9q9/python/sglang wt-pl9w/python/sglang          # 18 files, no added/removed files
python3 -I scripts/astcmp.py ref/<f> cand/<f>      # ast.dump after stripping docstrings and bare string statements
gcc -fpreprocessed -dD -E -P -x c++ <f.cuh> | tr -s ' \t\n' ' '   # comment-stripped, whitespace-normalised, then cmp
python3 -I scripts/strip_src.py <f>                # source minus comments/docstrings, then diff (code-token hunks)
```
Results:
- **13 Python files are AST-equal (prose only):**
  - `kernels/ops/attention/muse_spark_qk_norm_rope_store.py`, `muse_spark_verify_attention.py`;
  - `kernels/ops/moe/muse_spark_expert_lending.py`, `muse_spark_nvfp4_experts.py`;
  - `srt/arg_groups/layernorm_sp_hook.py`, `srt/entrypoints/engine.py`, `srt/environ.py`;
  - `srt/layers/layernorm_sp.py`, `layernorm_sp_pipeline.py`;
  - `srt/layers/muse_spark/muse_spark_expert_lending.py`, `muse_spark_expert_replicas.py`, `muse_spark_fp4_moe.py`;
  - `srt/model_executor/runner/base_cuda_graph_runner.py`.
- **2 `.cuh` files are equal after comment stripping:** `expert_lending.cuh` and `verify_attention.cuh`.
  - `verify_attention.cuh` keeps its line count (1958).
  - `expert_lending.cuh` loses 2 lines. That only shifts the host-side `CHECK_HOST` source location (line 212).
    Device code is unchanged.
  - Rerun `hazard_full.py` on the PL9q11 build anyway, as the standing rule says. Nothing in device code changed.
- **Code-token hunks:** all of them belong to 6b or to the threshold.
  - `srt/models/dflash.py`:
    - `+import get_group_rank_size` (24);
    - split-fc branch: `ColumnParallelLinear(...)` -> `nn.Linear(5H, H)` plus `_fc_columns = slice(rank*H//size, (rank+1)*H//size)` (786-792);
    - early return for projected rows (863-868);
    - replicated route `F.linear(target_hidden, self.fc.weight[self._fc_columns])` -> gatherer (878-881), the
      non-split `else` reordered (882-885);
    - new `shard_projection()` (888-893);
    - `load_weights`: the split-fc shape branch is removed, so stock's `param.shape == loaded.shape` check applies.
  - `srt/models/muse_spark.py`:
    - `_SP_SORTED_BF16_MIN_TOKENS` 8192 -> 4096 (139);
    - `self.tap_projection = None` (1579);
    - new `packed_taps()` (1661-1664);
    - pipelined gather uses `self.packed_taps` (1704);
    - non-pipelined exit gather wraps `packed_taps` (1803);
    - new `set_dflash_tap_projection()` (1840-1841).
  - `srt/speculative/dflash_worker_v2.py` (new to the patch; stock in PL9q9): 3 lines (442-444) call
    `target_model.set_dflash_tap_projection(self.draft_model.shard_projection())` if the target has the method.
- No other code changes. All three code files compile (`py_compile`).

## 2. Lossless

### 2.1 6b: SP rows
- **Before:** every rank computed `F.linear(all N rows [N,5H], W[cols_r])` -> `[N, H/8]`. The gather rebuilt `[N, H]`,
  then `hidden_norm` ran on all N rows (ref `dflash.py`, `ColumnParallelLinear` -> `UnquantizedLinearMethod.apply`).
  On SM90 `--bf16-gemm-backend auto` resolves to `F.linear` (`unquant.py:597-614`).
- **Now:** each rank runs `hidden_norm(F.linear(shard [N/8, 5H], W))` (893), and the target gathers `[N, H]`.
  `project_target_hidden` returns those rows unchanged (863-868). So `hidden_norm` is applied exactly once, and its
  only change is where it runs (before the gather instead of after).
- **The norm is row-local:**
  - `RMSNorm.forward_cuda` -> `sgl_kernel.rmsnorm` -> flashinfer 0.7.2 `rmsnorm_cute` on SM90.
  - It compiles per `(dtype, H, weight_bias, pdl, sm, contiguous)` with a symbolic M
    (`flashinfer/norm/kernels/rmsnorm.py:1137-1166, 1320-1360`, `@functools.cache`).
  - So per-row results do not depend on the row count, and applying it before the gather is the same per row.
- **Weights:** the same weights (default loader, full tensor, as stock). The precision is identical: bf16 in, fp32
  accumulation, bf16 out, the global cuBLAS flags as in stock.
- **GEMM order:** M and N change, so cuBLAS may pick another tile shape and the fp32 K-sum order. Bit-identity with
  PL9q9 is therefore not guaranteed. Stock does exactly this operation (`nn.Linear` with the whole weight, stock
  `dflash.py:772-774, 842-845`), so it is no lower than stock.
- **No served token can change:** the context only feeds the drafter's KV. Drafts are verified by the target.
- **Each real row is projected once**, on its owner rank:
  - Entry-scatter padding rows are projected too. They are row-local and trimmed by `[:num_tokens]`
    (`layernorm_sp.py:362`, `muse_spark.py:1712`).
  - No row is skipped: every row lies in some rank's shard.
- **Aliasing:** `ctx_hidden` now aliases `logits_output.hidden_states`. It is only read (`kv_proj_only`,
  `dflash_worker_v2.py:1968-1975`), and the worker drops the alias right after (`:2419`).

### 2.2 Rows that take the old route are bit-identical to PL9q9
- **Which rows:** decode appends (TARGET_VERIFY, `runs_sp` needs EXTEND, `layernorm_sp.py:125`), replicated prefill
  (< 4,096 rows, or SP off), and CUDA-graph prefill (<= 2,048 < 4,096, so never SP).
- **Why identical:** they reach the drafter raw (5H wide) and run `F.linear(x, W[cols])` -> the same gatherer ->
  `hidden_norm`. That is the same operation, shapes and dtype as PL9q9's `ColumnParallelLinear.apply`.
- **Weight slice:** `W[cols]` is a contiguous row-slice view. Its offset is rank x 83,886,080 B, which is 256 B
  aligned. Its values equal the old `weight_loader` shard: same group `get_parallel().tp_group` (`linear.py:111-137`
  vs `dflash.py:789`), built inside the same `draft_tp_context` (`dflash_worker_v2.py:430`).

### 2.3 Cases
- **SP, one part (not pipelined):** `forward` packs, checks `is_sharded` on the raw shard, then
  `sp_exit_gather(packed_taps(..))` (1800-1805).
- **Pipelined:** each part gathers `packed_taps` (1704). The output block is allocated from the first part's width
  (1687), and every part has the same width.
- **No double projection:** `pack_aux_hidden_states(tensor)` is the identity (`aux_hidden_states.py:98-99`), and
  `is_sharded([N,H], N)` is False (`layernorm_sp.py:461`).
- **Under the SP threshold:** raw rows, old route.
- **Drafter without a gatherer** (quantizable fc, TP 1, an overriding `project_target_hidden` such as Laguna, env off):
  `shard_projection()` returns None (891). The guard on line 864 is False, so stock / old behaviour.
- **Projection unset** (another target model, a wrapped target, a server without speculative decoding): raw rows,
  old route.

### 2.4 `num_context_features == 1`: BUG (risk 1)
- `shard_projection` returns None, so rows arrive raw, and raw width = 1 x H = `fc.out_features`.
- With a gatherer (TP > 1, `SGLANG_OPT_DFLASH_SPLIT_FC` default True, `environ.py:1577`), line 864-868 therefore returns
  the **raw** target hidden for every row. It skips `fc` and `hidden_norm`.
- A one-layer DFlash drafter without explicit ids gets exactly one feature (`dflash_utils.py:370-371`).
- Effect: wrong draft context, so acceptance collapses. Outputs stay exact.
- This is a regression against PL9q9 and stock for that config. Muse has 5 features, so the judge is unaffected.
- Fix (either):
  - `and self.num_context_features != 1` on line 864;
  - or `and int(target_hidden.shape[-1]) != expected`.

### 2.5 `_SP_SORTED_BF16_MIN_TOKENS` 4096
- **What it covers:** only BF16 expert layers (`_sp_pass_sorts`, 1120-1128). Lending is limited to NVFP4 layers
  (1534-1537), so those layers take `_sorted_bf16_experts` (1247).
- **No new code:** PL9q9-D §1 audited this path as lossless (fp32 GEMM reduction 1190, stock `silu_and_mul` and
  finalize). The change only extends it to rows 4,096-8,191.
- **Slices:** `step` (1218) gives n = ceil(rows/4096), 1 or 2 here.
  - n=1 -> one slice of `rows` rows.
  - n=2 -> two slices of rows/2 (rows is a multiple of 8, so a multiple of 4).
  - Every slice is even and >= 2,048 rows. The finalize's < 32-row torch fallback (`_MIN_TOKENS_FOR_FUSED`,
    `muse_spark_post_expert_finalize_triton.py:87`) is never reached. That kernel works per row.
- **Buffers:** `down` = (max(total, 2·rows)+1) x 4096 (1186); `down[total]` is in range. Block buffers stay 8,192 rows.
  With total < 8,192, the loop runs once with `size = total` and every slice is `[:size]`. With total = 0 it is skipped.
- **Uniform:** rows (all-gathered), flags and `is_current_stream_capturing` are the same on every rank. No collective
  inside.

## 3. Special-casing: none
- 6b keys on the stock SP decision and on tensor width.
- 4,096 is a row-count crossover equal to the SP minimum (`_SP_GATHERED_EXPERTS_MIN_TOKENS`). It applies to every
  prompt at every load.
- No user counts, rungs, prompt contents or token ids are read.

## 4. State between calls
- **What is stored:** `tap_projection` is a closure over the drafter module, set once in `DFlashWorkerV2.__init__`
  (443-444) and never reset. It resolves `self.fc` / `self.hidden_norm` when called, so a weight reload stays in step.
- **Load order:**
  - The target's graphs are captured before the drafter exists.
  - SP never occurs in graphs here (prefill graphs end at 2,048 rows, SP needs 4,096; `pipelines_pass` excludes
    capture, `layernorm_sp.py:381`).
  - Any SP pass before the hook is set yields raw taps, which the drafter still handles. So nothing depends on order,
    except through the bug in 2.4.
- **Server without speculative decoding:** no taps (`layers_to_capture` empty), `tap_projection` None.
- **First use:** the CuTe norm kernel is cached and first compiled by the warm-up's old-route call. `cublas` handles
  already exist on the part threads.

## 5. Memory (Muse: H = 8192, 5 features, `fc.weight` [8192, 40960] bf16)

| Item | Change per GPU | Counts at |
|---|---|---|
| Whole `fc` on every rank (PL9q9: an 80 MiB row block) | **+587,202,560 B (560 MiB)**, equal to stock | Load. The KV pool is resized after the draft worker exists (`scheduler.py:1171-1180`, `kv_pool_runtime.py:61-77`), so at a fixed fraction it shrinks the KV pool. Raising the fraction by +0.0043 to win it back adds about 0.59 GB to the reading (137.3 GB x Δf). |
| Gathered taps block (pipelined, `muse_spark.py:1687`, or `sp_exit_gather`) | 81,920 -> 16,384 B/row: **-3.0 GiB at 49,152 rows** | Peak, alive from part 0's end to the drafter |
| Drafter side for SP rows: `[N,1024]` + gathered `[N,8192]` + norm `[N,8192]` | **-34 KiB/row (-1.6 GiB at 49,152)** | Peak, after the pass |
| New: per-part projection and norm outputs `[2,048, 8,192]` x 2 | +64 MiB per part, transient | Peak |
| Multimem gatherer (`dflash.py:794`, `recommended_max_tokens` = 49,152 x 8,192 bf16) | Unchanged, **768 MiB** | Built lazily at the first eager old-route call (warm-up / first decode append), after KV sizing, outside torch's allocator, so it counts at peak |
| By-expert BF16 at 4,096-8,191 rows (layers 0 and 61) | Replaces the 320 KiB/row Triton path (PL9q9-D table: <= 2.5 GiB for such last parts). Builder measured peak x0.49 at 4,096. | Peak, lower |

- **Optional saving (not required):** with 6b, rows above the SP minimum never reach the gatherer. Building it with
  `max_tokens` capped at the SP minimum when layernorm SP is on would save about 704 MiB at peak. Larger calls already
  fall back to NCCL (`triton_symm_mem_ag.py:507`).
- **Reading forecast:** start from the PL9q9-D model. Add Δfraction x 137.3 GB plus the replica rows' bank only if the
  fraction is raised to absorb it (R x 1.70 GB at load, otherwise it shrinks KV). Subtract the dynamic savings only
  after a rig allocation replay (memory-calibration method). The pass bound (`layernorm_sp.py:418-455`) is soft.

## 6. Hangs / divergence: none new
- **No new collective, wait or lazily built buffer.** The projection is a local GEMM plus norm inside a part's turn,
  with no hand-over.
- **Same exchange count per part** (one taps gather), so the baton sequence of PL9q9-D §3 is unchanged.
- **Same transport:** the taps payload drops from 168 MB to 33.5 MB per part. Both fit the 335.5 MB pull capacity, so
  `_pulls` still chooses CUDA IPC (`layernorm_sp.py:272-278`), the same on every rank.
- **Same route on every rank:** the projected-vs-raw choice comes from flags, the drafter config and shapes, which all
  ranks share. So all ranks call the gatherer (a collective) or none do.

## 7. Other models / GPUs / configs
- **Other targets:** unaffected (no hook).
- **Other DFlash drafts:** all subclass `DFlashDraftModel` (`dflash.py:1105, 1312, 1353, 1357, 1361`), so all have
  `shard_projection`.
- **Without the split** (quantizable fc, overriding projections, TP 1, env off): stock behaviour.
- **No layernorm SP:** PL9q9 behaviour.
- **AMD / NPU:** the old route now always uses `F.linear` instead of `quant_method.apply`, i.e. stock's `nn.Linear`
  operation. The multimem / NCCL fallback is unchanged.
- **Divisibility:** the slice no longer asserts `H % tp == 0` (risk 4).
- **Prose:** `shard_projection`'s docstring says "a fifth of the bytes", which is Muse-specific (cosmetic).

## Re-audit needed if anything changes after sha 425f47e3
- **Always:**
  - re-run `git apply` equivalence and the AST / comment-stripped diff against this patch;
  - check the size stays < 400,000 B (223 B margin);
  - any code token beyond the item below needs a fresh delta audit.
- **`_PASS_BYTES_PER_ROW` (`layernorm_sp.py:418`, used only at 436 and 454):** I need to see:
  - the hunk changing only that constant and its "Measured" comment;
  - a rig measurement with this exact build of the per-row peak (reserved minus live at pass start) for 49,152-row
    passes, as 3 x 16,384 parts with lending, pull, the planned replica rows (1-3) and the 4,096 threshold. The new
    value must sit above it with margin (about 15 % or more). Expect about 197 - 64 = 133 KB/row from 6b;
  - the trim count per pass before and after, plus a throughput check. Too low a value only adds
    `synchronize` + `empty_cache` at every gather (slower, no hang: PL9q9-D §3);
  - the reading forecast redone from the replay, not from the constant.
- **The final comment line:** already re-read at 12:05 (filled numbers, AST-equal). Any further prose edit needs only
  the equivalence, AST and size checks.
