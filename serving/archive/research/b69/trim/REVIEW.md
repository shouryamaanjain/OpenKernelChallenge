# Review: trimming the pipelined SP collectives out of layernorm_sp.py

Everything here lives in `/home/ubuntu/okc-work/serving/research/b69/trim/`.

| File | What it is |
|---|---|
| `layernorm_sp.trim2.py` | The proposed file: your b68 trim with 3 small changes (section 0) |
| `trim.diff` | Unified git diff, snap-V7 to trim2, path `python/sglang/srt/layers/layernorm_sp.py` |
| `layernorm_sp.trim2.W.py`, `trimW.diff` | The same trim for the W line (snap-W5 to trim2.W), section (d) |
| `test_trim_equiv.py`, `test_trim_equiv.out` | CPU equivalence test and its output (section 3) |
| `grep_proof.sh`, `grep_proof.out` | The grep evidence for (a), (c) and (d), section numbers `§1`..`§9` |
| `measure.py`, `measure.out` | Patch byte counts (section 4) |

Line numbers like `V7:173` are lines of `snap-V7/python/sglang/srt/layers/layernorm_sp.py`.
Lines like `W5:509` are lines of the same file in snap-W5.

## 0. Changes to your trimmed file (`research/b68/size3/layernorm_sp.trim.py`)

Your file was correct. The test passes it too (section 3). trim2 makes three changes:

1. **`ruff format` failed.** There were 3 blank lines before `sp_gather_shards` and 1 before `warm_up_collectives`.
   Both are now 2.
2. **`_zero_output(output, _: torch.Tensor)` is now `_zero_output(output, *_)`.** This is V7's own line, so it drops
   out of `trim.diff` and is 11 B shorter against base. The W line also needs it: W5 routes the 3-argument
   `_all_to_all_matmul_into(output, x, full_weight)` through `eager_on_graph(capture_stub=_zero_output)`. The
   wrapper calls the stub with the same positional args, so the 2-parameter stub would raise `TypeError` when a
   breakable prefill graph captures the replicated o_proj.
3. **`sp_exit_gather` keeps base's two lines.** Those are `tp_group = get_parallel().tp_group` and
   `tp_size = tp_group.world_size`. V7 and your file folded them into one line. With base's lines kept, that hunk
   leaves the patch.

Result against base: 7,302 B with your file, 7,153 B with trim2 (normalized headers).

## (a) Every name removed or changed

**How the module is reached from outside.** `grep_proof.out` §1 to §4 lists every route, in both snap-V7/python and
snap-W5/python:

- **§1, imports.** The module is imported in 9 places. Seven use `from sglang.srt.layers import layernorm_sp`.
  Two are from-imports.
- **§2, attribute uses.** Only these names: `column_parallel_g_matmul`, `configure_sp`, `layernorm_sp_enabled`,
  `maybe_exit_gather`, `row_parallel_gbar_matmul`, `runs_sp`, `sp_entry_scatter`, `sp_exit_gather`,
  `sp_gather_shards`, `sp_num_tokens`, `sp_reduce_scatter_shards` and `warm_up_collectives`. W5 adds
  `sp_all_to_all_matmul`.
- **§3, from-imports.** Only `SP_SUPPORTED_ARCHITECTURES`, `is_muse_spark_architecture` and
  `initialize_layernorm_sp`.
- **§4, dynamic access.** Only `patch.object(layernorm_sp, "layernorm_sp_enabled", ...)` in
  `sglang/test/boundary_fixtures.py:254`.
- **§5, removed names.** A word-match grep for every removed or changed name, over all files of both trees outside
  the module, returns nothing.

trim2 keeps every name in that list with the same signature. The one exception is `configure_sp`, which loses a
keyword nobody passes (§6).

**Why the removed paths are dead.** `_SPModelConfig.pipelined_row_bytes` is set only by `configure_sp`'s keyword.
The only callers are V7 `muse_spark.py:1480` and W5 `muse_spark.py:1419` (§6). Both pass only `min_tokens`,
`fused_collectives` and `eager_collectives`. The field is therefore always 0, which gives:

- `_pipelined_row_bytes()` returns 0.
- `_padding_multiple(tp)` returns `tp * 1`.
- `_sp_parts(p)` returns 1, because `num_bytes = p * 0` and `0 >= 2 * parts * 64 MiB` is false.
- `_pipelines(...)` is `_sp_parts(...) > 1 and ...`, which is False.

The section-numbered line lists for each name are in §7.

| Name (V7 line) | Kind | Uses inside the module (V7 lines) | Uses outside the module | Why it can go |
|---|---|---|---|---|
| `import functools` (38) | import | 404 `@functools.cache` | none | Only user is `_collective_stream` |
| `from sglang.srt.environ import envs` (44) | import | 171 | none | Only user is `_pipelined_row_bytes` |
| `_SPModelConfig.pipelined_row_bytes` (93) | struct field | 112 (write), 173 (read) | none (§5: `_sp_config`/`_SPModelConfig` 0 hits) | Always 0 |
| `configure_sp(..., pipelined_row_bytes=0)` (104) and `assert eager_collectives or not pipelined_row_bytes` (106) | parameter, assert | 112 | V7:1480 and W5:1419 never pass it | The assert is vacuous at 0 |
| `_PIPELINE_MIN_PART_BYTES` (163) | constant | 189 (`_sp_parts`) | none | `_sp_parts` is gone |
| `_PIPELINE_MAX_PARTS` (164) | constant | 178 (only when `_pipelined_row_bytes()`), 188 | none | Same |
| `_pipelined_row_bytes()` (167) | function | 178, 185 | none | Returns 0 |
| `_padding_multiple(tp)` (176) | function | 208 `sp_entry_scatter`, 528 `row_parallel_gbar_matmul` | V7: none. W5: `W5:509` (`sp_all_to_all_matmul`), see (d) | `== tp`, replaced by `tp_size` |
| `_sp_parts(padded)` (181) | function | 214, 292, 300, 401, 510, 556 | V7: none. W5: `W5:513`, see (d) | `== 1`, replaced by the literal |
| `_gather(shard, parts)` (262) | function | 293 `sp_exit_gather`, 307 `sp_gather_shards` | none (§2: no `layernorm_sp._gather`) | Body inlined into `sp_exit_gather` (base's shape) |
| `_scatter(partial, parts)` (274) | function | 300 `sp_reduce_scatter`, 312 `sp_reduce_scatter_shards` | none | Body inlined into `sp_reduce_scatter` |
| `_is_plain_half_linear(linear)` (383) | function | 380 `sp_fused_matmul_eligible`, 401 `_pipelines` | none | Inlined back into `sp_fused_matmul_eligible` |
| `_pipelines(linear, padded)` (400) | function | 507, 554 | none | Always False |
| `_collective_stream(device_index)` (405) | cached function | 325 `warm_up_collectives`, 422, 446 | none | Feeds only the pipelined helpers |
| `_gather_matmul_into` (411) | function | 465 (wrapped) | none | Reached only via `_eager_gather_matmul_into` |
| `_matmul_reduce_scatter_into` (439) | function | 468 (wrapped) | none | Reached only via `_eager_matmul_reduce_scatter_into` |
| `_eager_gather_matmul_into` (464) | eager wrapper | 510, inside `if _pipelines(...)` | none | Dead branch |
| `_eager_matmul_reduce_scatter_into` (467) | eager wrapper | 556, inside `if tp_size > 1 and _pipelines(...)` | none | Dead branch |
| `quant_method.apply_into` call (436) | call | inside `_gather_matmul_into` | n/a | Upstream method, untouched (§9) |
| `_all_gather_into(output, shard, parts)` (220) | **changed**: `parts` dropped | 256 (wrapped), 270 | none | Called only with `parts == 1` |
| `_reduce_scatter_into(output, partial, parts)` (233) | **changed**: `parts` dropped | 258 (wrapped), 282 | none | Same |
| `_eager_all_gather_into` / `_eager_reduce_scatter_into` (256/257) | **changed**: same decorator and stub, inner signature without `parts` | 268 / 280 | none | Same |

Not changed in trim2:

- `_zero_output(output, *_)` keeps V7's form. Your b68 file had changed it.
- `maybe_exit_gather`, `runs_sp`, `initialize_layernorm_sp`, `_SPForwardState` and the fused CUTLASS / symm-mem
  branches are byte-identical. They appear in no hunk of `trim.diff`.

## (b) The kept functions that change: V7 at `_sp_parts == 1`, padding multiple `== tp`

**`sp_entry_scatter`** (local, no collective).

- *V7:* it sets `set_sp_num_tokens(M)` and returns early at tp 1. Otherwise it pads M to `P = ceil_align(M, tp)`
  with zero rows. Then `blocks = hs.reshape(1, tp, P/tp, *rest)` and the result is
  `blocks[:, r].reshape(P/tp, *rest).contiguous()`. That is rows `r*P/tp .. (r+1)*P/tp - 1` of the padded tensor.
- *trim2:* this is base's code. It runs the same `set_sp_num_tokens`, the same early return and the same padding,
  then `hs.tensor_split(tp)[r].contiguous()`. Since tp divides P, the chunks are equal and it returns the same rows.
- *Aliasing:* the same in both. Without padding and with a contiguous input, both return a view of the input.
  Otherwise both return a fresh tensor.
- *M = 0:* identical. Under torch 2.14.1, V7's `reshape(1, tp, -1, h)` resolves -1 to 0, and both return a
  `[0, h]` shard.
- *The only difference, unreachable in V7:* a non-contiguous input with M == tp, which gives a 1-row shard. V7's
  reshape yields stride `(h, 1)`. trim2's `.contiguous()` sees a contiguous tensor and keeps the input's row stride,
  e.g. `(h + 3, 1)`. This is base's own behaviour.
  - Both are `is_contiguous()`, and no element is addressed through the stride of a size-1 dim.
  - The dense sweep (M = 1..20,000, tp 8/4/2, contiguous and non-contiguous input) found it only at
    (tp, M) = (8, 8), (4, 4) and (2, 2), and only for non-contiguous input.
  - V7's inputs are the embedding output or `input_embeds`, which are contiguous. Also, the Marlin path's
    `min_tokens` is 4096.

**`_all_gather_into` / `_reduce_scatter_into` at `parts = 1`.**

- *All-gather:* `rows = shard.shape[0]` and `block = rows * tp = output.shape[0]`. That is one
  `all_gather_into_tensor(output[0:block], shard[0:rows])`. Both arguments are full-range basic slices: the same
  data pointer, shape and strides as `(output, shard)`, which is exactly what trim2 passes.
- *Reduce-scatter:* `rows = output.shape[0]` and `block = rows * tp`. That is one
  `reduce_scatter_tensor(output[0:rows], partial[0:block])`. Here `block == partial.shape[0]` whenever the partial
  rows are a multiple of tp. That is `sp_reduce_scatter`'s contract, and both callers meet it:
  - `row_parallel_gbar_matmul` pads to a multiple of tp.
  - The experts output passed to `sp_reduce_scatter_shards` has `sp_gather_shards` rows, which is `shard_rows * tp`.
- *Out of contract,* with partial rows not a multiple of tp: V7 silently reduces only the first `block` rows.
  trim2 passes the whole tensor and the collective rejects it. Section 3 shows both.

**`_gather` / `_scatter` against `sp_exit_gather` / `sp_reduce_scatter`.**

- *`sp_exit_gather`:* in V7 with tp > 1 this is `_gather(hs, 1)[:num_tokens]`. That means `.contiguous()`, then
  `new_empty((rows * tp, *rest))`, then the eager or plain `_all_gather_into(output, hs, 1)`, then
  `[:num_tokens]`. trim2's `sp_exit_gather` runs the same four steps in the same order, with the same arguments.
  At tp 1, both return `hidden_states[:num_tokens]`.
- *`sp_reduce_scatter`:* V7 runs `_scatter(partial, 1)`. trim2 inlines the same body: `.contiguous()`, then
  `new_empty((P // tp, *rest))`, then the eager or plain reduce-scatter.
- *Under a breakable graph:* both go through the same `eager_on_graph` wrapper. The capture stub zeroes the same
  output buffer, and replay calls the inner function with the captured args, so it runs the same collective. The
  test covers this with the real `eager_on_graph`.

**`sp_gather_shards`.**

- *tp > 1:* V7 runs `_gather(shard, 1)`. trim2 runs `sp_exit_gather(shard, num_tokens=rows * tp)`, which is the
  same steps plus `[:rows * tp]`. That slice is a full-range view with the same shape, stride and offset.
- *tp == 1:* V7 still issues a 1-rank all-gather into a fresh buffer. trim2 returns the input with no collective.
  This is unreachable: `validate_layernorm_sp` rejects `--enable-layernorm-sp` at `tp_size <= 1`
  (`arg_groups/layernorm_sp_hook.py`), and `linear.py` enters SP only with `tp_size > 1`.

**`sp_reduce_scatter_shards`.** V7 runs `_scatter(partial, 1)`, which equals V7's
`sp_reduce_scatter(partial) = _scatter(partial, _sp_parts(P)) = _scatter(partial, 1)`. That equals trim2 at every tp.

**`column_parallel_g_matmul`.**

- *Fused branch:* identical.
- *V7's extra lines:* `padded = input_parallel.shape[0] * tp` and `if _pipelines(linear, padded)`. The
  `_sp_parts(padded) > 1` check is False, so the `and` short-circuits before `_is_plain_half_linear`: no attribute
  reads, no import.
- *Tail:* identical in both, `gathered = sp_exit_gather(input_parallel, num_tokens=sp_num_tokens())` then
  `quant_method.apply(linear, gathered, bias)`.

**`row_parallel_gbar_matmul`.**

- *Padding:* `ceil_align(M, _padding_multiple(tp))` equals `ceil_align(M, tp)`, with the same zero-row pad.
- *Fused branch:* identical.
- *V7's extra test:* `if tp_size > 1 and _pipelines(...)` is False.
- *Tail:* identical in both, `sp_reduce_scatter(quant_method.apply(linear, x, bias))`.

**`configure_sp`.** It builds the same struct, minus the always-0 field. V7's assert is vacuous at 0. The default
`_SPModelConfig()` is identical in the remaining fields. trim2 rejects `pipelined_row_bytes=` with a `TypeError`,
and no caller passes it.

**`warm_up_collectives`.**

- *Same:* the same early return (`not eager_collectives or world_size == 1`) and the same two collectives. Those are
  an all-gather of 1024 bf16 into `1024 * tp`, and a reduce-scatter back.
- *Dropped:* V7's last line, `_collective_stream(shard.device.index)`. It pre-creates, once per process (cached), a
  priority -1 CUDA stream that only the pipelined helpers use. trim2 creates no idle stream: no collective or
  allocation changes.

**`sp_fused_matmul_eligible`.**

- *V7:* `if not fused or not (HAS or cutlass): return False`, then `_is_plain_half_linear`, which checks the bias,
  imports, runs the `isinstance` check, then checks the dtype.
- *trim2:* one `if` with the same three clauses in the same order, then the same import, `isinstance` and dtype
  check. This is base's shape plus the `fused_collectives` line.
- *Test:* across 144 combinations, the decisions and the order of attribute reads are identical.

**`maybe_exit_gather`.** Unchanged. It calls `sp_exit_gather`, which is covered above.

## (c) What else in V7 exists only for pipelining

- **Only `layernorm_sp.py`.** §8 greps the 34 other files that V7 changes against base for layout or pipelining wording
  and `_sp_parts`. Nothing outside the module is pipelining code. No server argument, env var or hook selects it:
  - V7's `environ.py` adds only `SGLANG_OPT_MUSE_SPARK_NVFP4_EXPERTS_KERNEL`,
    `SGLANG_OPT_MUSE_SPARK_VERIFY_ATTENTION` and `SGLANG_OPT_DFLASH_SPLIT_FC`.
  - `arg_groups` adds only `layernorm_sp_min_tokens`, `layernorm_sp_lend_experts`,
    `expert_distribution_recorder_min_tokens` and help text.
- **`apply_into`** is upstream (§9: base `quantization/unquant.py:635`, used by base `linear.py:1790` and
  `kimi_k3.py:373`). V7's only extra use is `layernorm_sp.py:436`, which is removed. Nothing to remove elsewhere.
- **`_collective_stream`** appears only at V7:405 (definition), 422 and 446 (the pipelined helpers) and 325
  (warm-up). All are removed.
- **Sub-block / block-cyclic comments** exist only in this file:
  - Removed: the "row layout" banner (155-160), the comments of `_pipelined_row_bytes` (168-170) and
    `_padding_multiple` (177), the `_sp_parts`, `_all_gather_into` and `_reduce_scatter_into` docstrings, and the
    pipelined banner (393-397).
  - Reworded back to base's text: "the layout's multiple" in the `sp_entry_scatter` and `row_parallel_gbar_matmul`
    docstrings, and the `sp_reduce_scatter` and `sp_gather_shards` docstrings.
- **The `pipelined_row_bytes` parameter of `configure_sp`** is removed, with no caller (§6).
- **The `envs` import** is removed. Deterministic mode is unaffected: `GroupCoordinator.reduce_scatter_tensor` still
  reads `SGLANG_ENABLE_DETERMINISTIC_INFERENCE` on every call.
- **The `functools` import** is removed.
- **Wording motivated by the block-cyclic layout that stays true, left unchanged (optional):**
  - `muse_spark.py:138`, the `_SpRoutes` docstring: "... every rank's rows, shard order."
  - `muse_spark.py:1209`: "... stay in shard order, which the experts do not depend on."
  - With the contiguous layout, shard order is token order with the padding rows last, so both stay correct. W5 has
    the same lines at 129 and 1149.
- **The `sp_gather_shards` / `sp_reduce_scatter_shards` pair** exists because, with the block-cyclic layout, "shards
  end to end" is not token order. After the trim they are thin wrappers, 462 B of the patch. Calling
  `sp_exit_gather` / `sp_reduce_scatter` directly at the 3 call sites in `muse_spark.py` would save most of that,
  but would touch `muse_spark.py`. Not done.

## (d) The W line (snap-W5)

**What W5 adds.** W5's `layernorm_sp.py` is V7's plus one block, W5:472-516:

- `_all_to_all_matmul_into(output, x, full_weight, parts)`
- `_eager_all_to_all_matmul_into`, which is `eager_on_graph(capture_stub=_zero_output)`
- `sp_all_to_all_matmul(x, full_weight)`

W5 `muse_spark.py:586` calls `sp_all_to_all_matmul` for the attention o_proj when `o_proj_full_weight` is set and
SP is active (`--layernorm-sp-replicate-o-proj`).

**What it uses that the trim removes.**

- **`_padding_multiple(tp_size)` (W5:509).** At 0 it is `tp_size`.
- **`_sp_parts(padded)` (W5:513).** At 1, the regrouping
  `x.view(parts, tp, rows // parts, width).transpose(0, 1).reshape(tp * rows, width)` is the identity on `x`: a view
  with the same strides, and `empty_like` of it equals `empty_like(x)`. So `parts`, the regroup lines and its
  comment go, and `x` is used directly.
- **`_zero_output` with a 3-argument inner function.** This needs V7's `*_` signature, which trim2 keeps. With your
  b68 file, the W line would raise `TypeError` at breakable-graph capture.

Nothing else W5 calls differs from V7: `configure_sp` with the same 3 keywords (§6), `warm_up_collectives` and the
SP entry points. W5's `muse_spark.py` needs no change.

**Delivered:**

- `layernorm_sp.trim2.W.py`: trim2 plus the specialised block, placed before `column_parallel_g_matmul` as in W5.
- `trimW.diff`: W5 to trim2.W. The block's own hunk is −3 lines, `parts` removed.

Against base, trim2.W is 9,373 B and W5 is 19,878 B. The test shows `sp_all_to_all_matmul` is bit-identical
between W5 and trim2.W, and so is the rest of the suite (section 3).

## 3. Equivalence test

`test_trim_equiv.py` runs in the okc-serve container on CPU:

```
docker exec -e CUDA_VISIBLE_DEVICES= okc-serve nice -n 19 python3 -I -B /work/serving/research/b69/trim/test_trim_equiv.py
```

It imports the module files unchanged: V7, W5, trim2, trim2.W and your b68 trim. Around them it sets up:

- **Stub sglang modules.** These cover the runtime context (`get_parallel` / `get_forward` per rank thread,
  `get_flags`), `envs` (a toggle for `SGLANG_ENABLE_DETERMINISTIC_INFERENCE`), `ForwardMode` and
  `UnquantizedLinearMethod`.
- **Real code from V7:** `ceil_div` / `ceil_align` are exec'd from V7's `utils/common.py`. `eager_on_graph` is the
  real decorator, loaded from V7's `breakable_cuda_graph.py`.
- **A TP group of 8, 4 or 2 ranks.** There is one thread per rank, in lockstep. Each collective is an in-memory
  exchange between barriers, with NCCL's flat-buffer semantics: dense buffers are asserted, and numel ratios are
  asserted.
- **A per-rank log of every call.** Each entry records the name, shape, dtype, stride and storage offset of both
  operands, plus graph-segment ends and begins and `forward.set` writes.

Outputs are compared bit for bit, along with shape, dtype, contiguity, stride (see below) and aliasing of the
input. Bit-identical outputs also need deterministic GEMMs, so `torch.set_num_threads(1)`.

The test cases:

- The premise: `_sp_parts == 1` and `_padding_multiple(tp) == tp`.
- `configure_sp` / `runs_sp` / `sp_fused_matmul_eligible` decisions.
- A dense `sp_entry_scatter` sweep over M = 1..20,000.
- The full chain, with each function given different inputs per rank:
  - entry scatter, then exit gather (contiguous and non-contiguous), `sp_gather_shards` (bf16/fp32 and int32
    routes) and `sp_reduce_scatter[_shards]`
  - `column_parallel_g_matmul`, then `row_parallel_gbar_matmul` (fake linear, `apply` = `x @ w.T`), then exit
    gather
  - `maybe_exit_gather` on EXTEND (with and without `hidden_states_before_norm`, without `input_ids`) and DECODE
- The chain runs under four configs:
  - `default`: no `configure_sp`, the non-Marlin path.
  - `marlin`: eager, not fused, the judged path.
  - `marlin_min`: `min_tokens` 97.
  - `plain`.
- It runs both eagerly and under an emulated breakable capture followed by replay.
- `warm_up_collectives`: call sequence only.
- The W-line `sp_all_to_all_matmul`.
- Negative controls.

Row counts: every M in 1..300 at tp 8 (1..136 at tp 4 and 2). On top of that come the powers of two from 512 to
16384 at offsets -1/0/+1/+3/+7/+31, then 12345, 19993, 19999, 20000 and 40 seeded random values in 301..20000.

**Results: `RESULT: PASS`** (`test_trim_equiv.out`, 691 s):

- **Premise.** `_sp_parts == 1` at all 160,072 (padded 0..20008, config, deterministic env on/off) points, and
  `_padding_multiple(tp) == tp`.
- **Decisions.** 368 identical, including the attribute-read order of `sp_fused_matmul_eligible`. trim2's
  `configure_sp` rejects `pipelined_row_bytes`.
- **`sp_entry_scatter`, dense sweep.** 560,000 (tp, M, rank, contiguous or not) shards identical, plus M = 0. The
  stride of the size-1 dim differs only at (tp, M) = (8, 8), (4, 4) and (2, 2) with a non-contiguous input (see (b)).
- **V7 against trim2.** 8,800 cases (tp 8/4/2 x 4 configs x bf16/fp32 x eager and capture+replay): 863,360 tensors
  bit-identical, and 576,776 collective calls plus 221,920 other events (segment breaks, replays, `forward.set`) in
  the same order, with the same shapes, dtypes, strides and offsets.
- **V7 against your b68 file.** 930 cases, all identical. It has the same size-1 stride note.
- **`warm_up_collectives`.** Identical collective sequences. V7's only extra event is the one side-stream creation
  per process.
- **W line.** `sp_all_to_all_matmul` in W5 against trim2.W: 1,280 cases, 7,040 tensors bit-identical, 7,040
  `all_to_all_single` calls in the same order. The rest of the suite in W5 against trim2.W: 738 cases, identical.
- **Negative controls.**
  - V7 with `pipelined_row_bytes` > 0 gives 4 parts, and the harness flags it (the shard shape changes).
  - Under the deterministic env, V7's own guard keeps 1 part.
  - At tp 1, `sp_gather_shards` gives equal values. V7 makes a 1-rank all-gather copy, while trim2 makes no
    collective and returns the input.
  - A partial whose rows are not a multiple of tp: V7 silently reduces only the first `block` rows, while trim2's
    collective rejects it.
  - Both of the last two are unreachable in V7 (see (b)).

**Lint.** ruff 0.15.1 is not on PATH or in the container. It was found in the uv cache at
`/home/ubuntu/.cache/uv/archive-v0/7v8mOmJJ-Ao7mfy3/ruff-0.15.1.data/scripts/ruff`.

- trim2 and trim2.W pass `ruff check --select=F401,F821,F823,UP037` (the pre-commit selection), plain
  `ruff check` and `ruff format --check`.
- Your b68 file fails `ruff format --check` (the blank lines).
- isort with the repo's `.isort.cfg` passes. Note it is version 8.0.1 in the container, while pre-commit pins 7.0.0.

**Call-style notes.**

- The touched calls into eager wrappers stay positional, as in V7. `eager_on_graph` forwards the call's args to the
  `_zero_output(output, *_)` stub, which takes no keywords.
- `ceil_align(num_tokens, tp_size)` is base's own line.

## 4. Patch size

`measure.out` uses git diff `-U3`, with headers rewritten to the in-repo path:

| Diff | Bytes |
|---|---|
| base to V7 | 17,613 |
| base to your trim (b68) | 7,302 |
| **base to trim2** | **7,153** (-10,460 B, -59%) |
| base to W5 | 19,878 |
| **base to trim2.W** | **9,373** (-10,505 B) |
| V7 to trim2 (`trim.diff`) | 16,187 |

The numbers in your brief, 17,671 and 7,342, include the snap-V7/... and research/b68/... paths in the headers.
Run from `/home/ubuntu/okc-work/serving` with relative paths, I reproduce exactly those two numbers.

## Housekeeping

My first test run executed as root in the container and wrote 3 bytecode caches into the snap trees, in
directories that did not exist before:

- `snap-V7/python/sglang/srt/layers/__pycache__/layernorm_sp.cpython-312.pyc`
- `snap-W5/python/sglang/srt/layers/__pycache__/layernorm_sp.cpython-312.pyc`
- `snap-V7/python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/__pycache__/breakable_cuda_graph.cpython-312.pyc`

I removed those 3 `__pycache__` directories, each of which held only my file. The trees are back to their state
before the run: `git diff --no-index --name-only` from base to snap-V7 lists 35 files again, with no `.pyc`. The
test now sets `sys.dont_write_bytecode` and runs with `-B`, and the final run wrote no `.pyc` anywhere.

I did not touch the older root-owned `multimodal/inkling/__pycache__` directories in snap-V7 (Nov 16 04:41) and
snap-N1 (Nov 15).
