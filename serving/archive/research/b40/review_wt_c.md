# Review: block-cyclic SP layout, wt-c (Batch 40)

**Reviewed** (V = read; M-here = run on this box's CPU with wt-c's real functions):
- `wt-c/python/sglang/srt/layers/layernorm_sp.py`, all of the row-layout section through the two linear call sites;
- `wt-c/python/sglang/srt/models/muse_spark.py` (`configure_sp(... pipelined_row_bytes=...)`,
  `_forward_sp_experts_gathered`);
- every caller of the SP helpers in wt-c (`models/muse_spark.py`, `layers/logits_processor.py`,
  `layers/layer_boundary/*`, `eplb/expert_distribution.py`, `lora/`).

**Layout check:** `check_layout.py` (+ log) runs `sp_entry_scatter`, `_padding_multiple` and `_sp_parts` for
tp = 8 with `get_parallel` stubbed. It simulates the sub-block all-gather exactly as `_all_gather_into` slices it.

## Must fix before a judge run
**Nothing.** For the judge's configuration, every site of one forward computes the same part count and padding, and
every shard round-trips. Details below:
- Muse, Marlin SP, eager SP forwards because prefill graphs stop at 2,048 rows, default threshold 4,096;
- chunks up to 16,384 rows, later-turn batches of 6-9K rows.

**One thing to change in your own pair test before trusting it:** "hidden-state dumps compared per shard".
- With parts > 1 (8K and 16K chunks), a wt-c shard and a snap-N1 shard of the same rank hold **different tokens**:
  block-cyclic against contiguous.
- Compare after a token-order gather (or un-permute the wt-c shard), not shard against shard. Otherwise the
  8K / 16K cases fail, or pass vacuously if the tool already gathers.
- The tolerance is still needed. Block-cyclic changes most tokens' owning rank, so the ring reduce-scatter adds a
  token's partials in another rank order (b38 `design.md`). wt-c cannot be bit-identical to patch-N in hidden
  states at parts > 1. It should be bit-identical at parts = 1 (forwards under 8,192 rows: only the padding multiple
  changed).

## Fix before a pull request (not judge blockers)
**1. `sp_entry_scatter` no longer returns a contiguous shard for a non-contiguous input**, on the default config of
other models too (M-here, `check_layout.log`).
- With parts = 1, `hidden_states.reshape(1, tp, -1, ...)[:, rank].reshape(n, ...)` returns a strided **view** of the
  caller's tensor. Two inputs that trigger it:
  - a column slice of a wider tensor;
  - a 3-D tensor sliced on its last dim.
- The old `tensor_split(tp)[rank].contiguous()` returned a contiguous copy. Values are equal.
- **Risks:**
  - kernels that assume dense rows (the JIT norm-residual boundaries take `data_ptr` and a row length);
  - in-place residual updates now write into the caller's tensor (an `input_embeds` buffer, for example).
- Muse's own entry input (embedding + embed norm) is contiguous, so the judge is not affected. Qwen3's generic entry
  (`layer_boundary/stage.py:401`) and Muse's omni path (`input_embeds`) can be.
- **Fix:** end with `.contiguous()`. It is a no-op for the contiguous view at parts = 1 and for the copy at parts > 1.

**2. The per-token expert-distribution recorder loses alignment.**
- `--expert-distribution-recorder-mode per_token` (`_DetailSinglePassGatherer`, `eplb/expert_distribution.py:489-530`)
  stores `forward_batch.input_ids` and `positions` in token order. It then writes each layer's `topk_ids` rows in the
  order they arrive.
- `_record_expert_load(topk_ids)` now receives them in rank-major block-cyclic order (`sp_gather_shards`), so for
  parts > 1 the ids no longer belong to the token in the same row. That is a silently wrong dump.
- The `stat` mode the rebalancer uses only counts and is fine.
- **Fix:** record from a token-order gather, or reject `per_token` with the pipelined layout.

**3. Generic layer-boundary helpers still assume contiguous shards** (`layer_boundary/ops.py:84-95, 408`,
`prepare.py:531, 620`, `adapters/attention.py:173`: `tensor_split(tp)[rank]`).
- Muse does not route SP through `layer_boundary` (V: its own entry at `muse_spark.py:1497` and its own fused
  boundaries). Qwen3 keeps `pipelined_row_bytes = 0`. So today nothing mixes the two layouts.
- A maintainer will ask for a guard: an assertion where the `SEQUENCE_PARALLEL` variant starts (`stage.py:394-401`)
  that the contiguous layout is in force. Otherwise a future model that turns the pipeline on through layer
  boundaries silently mixes layouts.

**4. LoRA.** Nothing under `lora/` knows about SP (V: no `sp_active` / `layernorm_sp` there), and the hook does not
reject LoRA with layernorm SP. Reject LoRA when the block-cyclic layout is on.

**5. `pipelined_row_bytes = config.hidden_size * torch.finfo(config.dtype).bits // 8`** (`muse_spark.py:1433-1435`).
- Correct for Muse, where `config.dtype` is the operator dtype (V: `operator_dtype = config.dtype`). But the part
  thresholds then follow the checkpoint config, not the tensors that move.
- Clearer: a boolean "block-cyclic" switch in `_SPModelConfig`, with `_sp_parts` taking the forward's row bytes from
  the entry's hidden tensor.
- Today the int is both the layout switch and the sizing constant ("nonzero selects the block-cyclic row layout").

## Checked and sound (V unless marked)
**Part count and padding agree at every site of one forward.**
- `_sp_parts` depends only on the padded row count and a process-wide constant.
- Every site derives the padded count from the tensor it holds:
  - entry `ceil_align(M, _padding_multiple(tp))`;
  - `sp_exit_gather` `shard_rows * tp`;
  - `sp_reduce_scatter` `partial.shape[0]`;
  - the column path `input_parallel.shape[0] * tp`;
  - the row path `ceil_align(x.shape[0], _padding_multiple(tp))`, where `x` has the real row count because qkv's
    output is narrowed to `sp_num_tokens()`.
- The DFlash aux taps (5 x 8,192 wide) and the routes (16 int32) use the same part count as the hidden state,
  because the count does not depend on a tensor's width.
- Graph replay: every eager break receives `parts` as a capture-time int, and the captured body's shapes are the
  bucket's. `maybe_exit_gather` outside the graph takes the part count from the graph output's shape, not from
  `input_ids`, so it agrees with the captured entry.
- **Pre-existing, not new:** if `--layernorm-sp-min-tokens` falls between a request's real row count and its graph
  bucket, `runs_sp(input_ids.shape[0])` outside the graph can disagree with the captured body.

**Thresholds** (M-here, `check_layout.log`; M = 1 ... 32,768 at tp 8):
- padding multiple 32;
- parts 1 below 8,192 padded rows, 2 at 8,192-16,383, 4 from 16,384 (e.g. M 8,161 -> 8,192 rows, 2 parts;
  M 16,353 -> 16,384, 4 parts);
- **parts always divides a shard**: the padding multiple is tp x 4 and parts is a power of two <= 4;
- deterministic mode makes both 1 (same env read at every site);
- token-order round trip exact, rank-major gather + inverse exact, for every M tried.

**Padding position in the expert path.**
- In rank-major order the last rank's shard ends with the sequence's last n tokens. The padding is < tp x 4 <= n
  whenever parts > 1, so it still sits at the end of the gathered expert input.
- For parts = 1 the layout is contiguous.
- Padding rows' expert outputs stay 0: zero input, no expert bias.
- Padding counts in the expert-load statistics, as before.

**Expert path in shard order.**
- The experts compute per token. Earlier batches' dumps were bit-identical across launch boundaries, builds and
  route-row slots (b29 D2, b21/b25: I), so a permutation of the token rows should not change any token's output.
- The routes are gathered in the same rank-major order as the input. The route table (`logical_to_physical_expert`)
  is row-wise. The rebalancer's `stat` recorder counts.
- **Not proven:** a direct permutation test (test 2 below).

**Default config (other models).** `pipelined_row_bytes = 0` gives padding multiple tp and parts 1. `sp_entry_scatter`
then gives the old values (M-here, contiguous, non-contiguous and 3-D inputs), except for contiguity (fix 1).
`_all_gather_into` / `_reduce_scatter_into` with parts 1 issue the same single collective.

**Streams.** `_gather_matmul_into` / `_matmul_reduce_scatter_into` keep Batch 38's ordering. The new `gathered` buffer
is allocated after `side.wait_stream(main)`, and the last arrival / final join precede any reuse. The high-priority
side stream is cached per device.

**Positions, masks, KV writes.** All of them happen in attention on the gathered token-order rows (`positions`,
`out_cache_loc`). Nothing in Muse's SP path indexes shard rows by token. The experts capturer keeps its token-order
gather (`muse_spark.py:1065`).

## What a maintainer would object to
- **One process-wide layout constant** set by a model (`_sp_config.pipelined_row_bytes`) that changes the meaning of
  generic helpers:
  - `sp_exit_gather` and `sp_reduce_scatter` now take a parts argument implicitly;
  - `_all_gather_into(..., parts)` returns token order only if `parts` is the forward's count.
  - A misuse (passing 1) silently permutes. Hence fix 3's guard, and a docstring on `_all_gather_into` saying so.
- **The int doubling as switch and size** (fix 5), and "Arbitrary" constants that now have a measured basis
  (Batch 38's model).
- **`sp_gather_shards` / `sp_reduce_scatter_shards` as public names for a layout-agnostic pair.** They are right for
  the experts, but their order guarantee ("ranks end to end") should be in the name or the docstring (it is in the
  docstring). OK.
- **No tests.** The layout is an invariant across five call sites and two models; it needs a unit test.

## Rig tests I would add to yours
1. **Layout unit test** (CPU, like `check_layout.py`): tp 4 and 8; M around tp x 4 and both byte thresholds; 3-D and
   non-contiguous inputs, contiguous result; equality with the old split for the default config; deterministic mode
   giving parts 1.
2. **Expert permutation invariance** (one GPU): `muse_spark_nvfp4_experts` on the same 8,192- and 16,384-row token
   set and routes, in sequence order and in rank-major block-cyclic order. Un-permute and compare bit-identically,
   all four builds. This is the experts' "order does not matter" claim.
3. **Token-order comparison in your pair test** (above), plus an explicit bit-identity check at parts = 1 (300, 1300,
   6000-row prompts) against snap-N1.
4. **Graph-replayed 16,384-row bucket** (default prefill graphs, no `--cuda-graph-max-bs-prefill`). Yours covers
   8,192 replayed only, and 16K is where parts = 4 runs inside a graph.
5. **Thresholds:** prompts of exactly 8,191 / 8,192 / 8,193 / 16,383 / 16,384 / 16,385 tokens, and a 40K prompt in
   chunks of 16,384, 16,384 and 7K (parts 4, 4, 1 within one request).
6. **TP4 / EP4 pair:** the other allowed SP shape; padding multiple 16.
7. **`--enable-deterministic-inference`:** wt-c must equal snap-N1 bit for bit (layout off).
8. **Omni `input_embeds` prefill at 9K and 17K rows** with a non-contiguous `input_embeds` (after fix 1).
9. **`per_token` recorder dump** at 9K rows: input ids against topk rows (fails today: fix 2).
