# Review of wt-d: replicated o_proj under SP ("B2") (Batch 43, job 1)

**Read:** `git -C wt-d diff` (87 lines, 5 files), plus everything it calls:
- `layers/layernorm_sp.py` (`_padding_multiple`, `_sp_parts`, `row_parallel_gbar_matmul`, `_reduce_scatter_into`,
  `eager_on_graph`);
- `layers/linear.py`, `RowParallelLinear.forward`;
- `distributed/parallel_state.py` (`all_to_all_single`, `all_gather_into_tensor`, PyNccl);
- `model_loader/loader.py` (every `post_load_weights` path);
- `model_executor/.../weight_updater.py`, `startup_weight_load.py`;
- `runtime_context.py` (`ParallelContext`, `ForwardFlags`);
- `arg_groups/layernorm_sp_hook.py`.

V = read in code; E = estimate.

## Must fix before a judge check
1. **Run it with `--mem-fraction-static 0.79` (0.783 is the minimum), not the scored 0.73.**
   - The full weights add 62 x 134 MB = **8.32 GB per GPU** on top of the kept shards.
   - The KV pool is sized from the fraction after weights load, so at 0.73 it falls from 19.68 GB to about 11.4 GB.
     That is about 2.1M tokens, below the about 2.75M tokens 32 users hold (Batch 40). That load would spill to
     HiCache and hide or reverse the gain.
   - At 0.79, over-stock moves from -9.3 to about -0.9 GB, under the +2 GB gate.
2. **Warm the all-to-all at load time.**
   - The SP collectives so far are all-gathers and reduce-scatters. `all_to_all_single` is the first point-to-point
     traffic on the TP communicator.
   - The eager path goes through `torch.distributed.all_to_all_single(..., group=device_group)` (V: PyNccl is disabled
     outside capture, `parallel_state.py:1203-1209`).
   - NCCL >= 2.22 connects peers lazily at first use (`NCCL_RUNTIME_CONNECT=1`, documented; NCCL 2.30.7 on the judge).
     So the first SP prefill pays the 7-peer P2P setup inside a measured TTFT, and allocates its buffers with
     `cudaMalloc` after the KV pool was sized: estimated tens to a few hundred MB per GPU, counted in the memory peak.
   - **Fix:** at the end of `_replicate_o_proj`, one small `tp_group.all_to_all_single` (e.g. tp x 16 elements), so the
     connection and its memory exist before the pool is sized. A one-line insurance for a one-shot check.

**Nothing else in the diff can break or hang the judge configuration:**
- Muse NVFP4 Marlin, TP8/EP8, eager SP;
- prefill graphs up to 2,048 rows, below SP's 4,096, so no SP forward is captured;
- serial weight load;
- no LoRA;
- DFLASH (V, details below).

## Fix before a PR (not judge blockers)
3. **`@torch.no_grad()` moved off `post_load_weights`.** The diff inserted `_replicate_o_proj` between the decorator and
   `post_load_weights` (snap: `@torch.no_grad()` was directly above `def post_load_weights`). Today every callee guards
   itself (`precompute_coefficients` uses `with torch.no_grad()`; `precompute_effective_weight` and
   `prepare_trtllm_weights` are decorated), so behaviour is unchanged. But a later in-place write in
   `post_load_weights` would hit autograd. Put the decorator back on both.
4. **Rebinding instead of copying.** `_replicate_o_proj` binds a new tensor to `o_proj_full_weight` on every call.
   - It runs again after weight updates through `load_weights`.
   - It also runs twice under `--startup-weight-load-mode overlap`: once on sentinel values in
     `prepare_model_for_capture` (`loader.py:870-871`), and again at `commit_model_weights`.
   - A CUDA graph captured in between keeps the *old* tensor. The eager break holds weak references to its arguments
     (`breakable_cuda_graph.py:296-298`), and the module no longer holds the old buffer, so replay reads freed memory.
   - This only matters once SP forwards are captured: prefill graphs reaching SP sizes, or overlap mode.
   - **Fix:** allocate once, then `copy_` into it on every later call. Or reject overlap mode with the flag.
5. **Rejections the flag needs** (`handle_layernorm_sp` checks only SP + Muse + Marlin):
   - **LoRA:** the full weight carries no adapter, and this path bypasses `self.o_proj` entirely;
   - **a quantized or non-bf16 o_proj:** the path uses `.weight` with `torch.mm` and skips `quant_method.apply`. Assert
     `UnquantizedLinearMethod` and weight dtype == activation dtype. Muse builds it with `quant_config=None` today;
   - **`attn_tp_size != tp_size`:** the gather and the all-to-all use `get_parallel().tp_group`, while o_proj is built
     on `attn_tp` (`muse_spark.py:342`). Attention DP is already rejected by `validate_layernorm_sp`, so they are equal
     today. Use the linear's own `o_proj.tp_group`, as `RowParallelLinear`'s SP branch does;
   - **`load_format="direct"` weight updates** (`weight_updater.py:373, 438-441`): they write parameters without
     `post_load_weights`, which leaves a stale full weight;
   - **context parallel:** not rejected by the SP hook either; pre-existing.
6. **`assert _sp_config.eager_collectives` fires at the first SP forward**, not at startup. Muse + Marlin always
   configures eager collectives (`muse_spark.py:1437`), so it cannot fire today. Validate it in the hook instead.
7. **CPU CI.** A new server flag needs a row in the server-args docs, or `test_server_args_docs_coverage` fails (the
   Batch 34 finding for patch-M's flags).
8. **No in-tree test.** The indexing check lives in `rig/tests/sp_a2a_indexing.py`; it belongs under `test/registered`
   with the 1 / 2 / 4-part and padding cases.

## Checked and sound (V)
**Weight gather (`_replicate_o_proj`):**
- **Every load path reaches it once the real weights are in:**
  - the default loader, via `load_weights` (`muse_spark.py:1937`);
  - dummy (`loader.py:1519`), sharded state, remote, etc., via `loader.post_load_weights`;
  - weight updates via `load_weights`, or `end_weight_update(run_post_load=True)`;
  - except `direct` (fix 5).
- **Distributed state:** it runs after distributed init, on every rank in the same order (62 all-gathers, layer
  order). It uses `torch.distributed.all_gather_into_tensor` on `device_group`: PyNccl is disabled outside capture,
  `parallel_state.py:1334-1342`. The stacked `[tp, N, K]` output form is supported.
- **The DFLASH draft model** is another class and never calls it.
- **A rank still loading:** the others wait in the all-gather up to the process-group timeout. Same exposure as the
  post-load collectives that already exist (startup was 321 s on the judge).
- **Stream and allocator:** default stream, PyTorch caching allocator, before KV sizing.
- **Peak during the loop:** the full weights built so far, plus one `[8, 8192, 1024]` gather buffer (134 MB), plus one
  permute copy (134 MB). About 8.6 GB at the end; the free 134 MB block stays in the allocator's cache.
  - At that point the judge has 20-30 GB free per GPU by your figure (at most about 70 GB = 141 - 70.3 GB of target
    weights, before the draft model and graphs). The 8.6 GB peak fits either way, so there is no OOM risk at load.
  - The pool shrink is must-fix 1.
- **Layout:** `RowParallelLinear` stores `[output=8192, input_per_partition=1024]`, with rank r owning input columns
  `[r*1024, (r+1)*1024)` of `num_heads * head_dim` (attn_tp rank = TP rank, no DP).
  - `permute(1, 0, 2).reshape(N, tp*K)` puts rank r's shard in columns `r*K..`. That matches `features`' rank-major
    column order.
  - `use_o_gate` only changes what feeds o_proj (`_fused_o_norm_gate` runs before), not the shape.
  - A presharded checkpoint loads the same per-rank slice.

**Forward:**
- **The only o_proj caller under SP is the new branch.** The verify call (`:552`) is decode-mode, where `sp_active`
  is False. `sp_active` is a declared ForwardFlag defaulting to False, so the direct attribute read is safe.
- **Padding and parts** use the same `_padding_multiple(tp)` / `_sp_parts(padded)` as `row_parallel_gbar_matmul`:
  - the shard row order matches `_reduce_scatter_into`'s block-cyclic order: part-major, rank r's n rows per part;
  - the coordinator's CPU test and my reading of the views agree;
  - deterministic mode gives parts 1 and padding tp on both paths.
- **Views and copies:**
  - `outgoing` is a copy for parts > 1 (the transpose is not viewable). For parts 1 it is a contiguous view of `x`,
    which NCCL only reads.
  - `features.reshape` copies.
  - `torch.mm(..., full_weight.t(), out=output)` gets a contiguous `[rows, 8192]` out, and the weight as a transposed
    view: the same "TN" GEMM as `F.linear`.
  - Transient memory at 16K rows: about 4 x 32 MiB.
- **What the linear did that this path skips:** nothing relevant to Muse.
  - Bias is False and there is no `skip_bias_add`. The SP branch of `RowParallelLinear` already ignores
    `reduce_results`, and `use_dp_attention_reduce` only matters outside SP.
  - The consumer, `_fused_attn_boundary`, takes the same `[padded/tp, 8192]` shard either way.
- **Graph capture:** under capture the eager break zeroes `output` and replays the real exchange, like the other SP
  helpers. In the judge configuration no SP forward is captured.

**Rank and size consistency:**
- Every rank holds the identical gathered weight, sends equal splits and runs the same GEMM shape. No rank-dependent
  branch exists: the condition is `o_proj_full_weight is not None and sp_active`, both rank-uniform. So no hang and no
  cross-rank difference.
- **6K (1 part) vs 16K (4 parts):** each token's row is the same full-K GEMM row. The only difference is cuBLAS's
  kernel choice for M = 768 vs 2,048 rows per rank, which may change the K-accumulation order: rounding-level, as for
  any GEMM path today.
- **Against stock / patch-Q:** one fp32 accumulation over K = 8192 instead of eight bf16 partials summed in a ring.
  That is more precise, so lossless, but not bit-comparable. Pair tests need a tolerance (Batch 40).

## What a maintainer would object to
- **8.3 GB of duplicated weights per GPU** behind a model-specific flag, for a prefill-only gain. The memory flag must
  move with it.
- **A collective inside `post_load_weights`** (unusual for model hooks), a non-parameter tensor that loaders,
  `torch_memory_saver`, LoRA, quantization and weight-update APIs do not know about, and rebinding on reload
  (fixes 3-5).
- **Numerics differ from the reduce-scatter path,** so the change is not drop-in. It needs a documented tolerance and
  a test.
- **The help text's "1 / tp of a reduce-scatter's bytes"** holds only when `num_heads * head_dim == hidden_size` (true
  for Muse). Say so.

## Rig tests beyond the 4-rank pair at tolerance and the soak
1. **Exact exchange check at 4 ranks, no tolerance:** each rank's `sp_all_to_all_matmul` output against `torch.mm` of
   the all-gathered inputs with the full weight on one rank. Same GEMM shape, so bit-identical is expected.
   - Row counts 4,096 / 8,192 / 16,384 and three unaligned counts (padding); parts 1, 2 and 4; deterministic mode.
2. **Precision vs the reduce-scatter path:** dump o_proj outputs of both paths and an fp64 reference for one layer
   with real weights (`rig/real`). B2's error should be no larger than patch-Q's. That is the honest argument for the
   gate.
3. **Memory:** startup KV tokens at 0.73 and 0.79, and `nvidia-smi` before and after the first SP prefill, with and
   without the warm-up of must-fix 2.
4. **Weight update round trip:** `update_weights_from_tensor` on o_proj refreshes the full weight; `direct` must be
   refused.
5. **Captured SP:** one run with default prefill graphs (bucket 8,192 replayed), and one with
   `--startup-weight-load-mode overlap`, to show fix 4 matters or is handled.
6. **Startup cost:** time `_replicate_o_proj` (62 gathers of 16.8 MB at 4 ranks) and the first SP prefill's TTFT with
   and without the warm-up.
