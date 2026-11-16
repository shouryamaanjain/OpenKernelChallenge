# Batch 72 job 1: V9's delta read against the judge's launch

**V9** = d4282a69e70e7973, snap-V9 / wt-w. Against V8 it changes four files: the routing JIT `load_kernels`,
`FusedQKNorm.warm_up`, the model's `prepare_before_cuda_graph_capture`, and `warm_up_collectives`.

**The judge's launch:** TP8 / EP8, the real config at `/opt/dlami/nvme/okc/muse/config.json`:
- 62 layers, all `mlp_layer_types` "sparse";
- 46 sliding layers (rope theta 500,000) and 16 full layers (theta 0, so no rope);
- 128 query heads, 16 KV heads, head_dim 64; 256 experts, top-8;
- `hf_quant_config` excludes `layers.0.`, `layers.61.` and `self_attn`, so those two layers' experts are BF16.

The draft (DFlash2, qwen3-type, 5 layers) uses no `FusedQKNorm`.

## (a) `warm_up_collectives` at load (`layernorm_sp.py` L320-335, called first in `post_load_weights`)

**Transport (V; `distributed/parallel_state.py` `all_reduce` L673-780):**
- **The TP group's custom all-reduce is v2** (`SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2` default True), capped at 16 MB
  (`SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB` = 16 × 1024).
- **1,024 elements (2 KB):** `should_custom_ar` holds, so it takes custom all-reduce v2 on its eager plan. That plan
  uses the pull / push buffers created with the communicator at model-parallel init, before weight loading. Nothing
  from graph capture is needed: outside capture `_graph_mode_allowed` is False and the eager plan applies.
- **33.5 MB:** above the cap, so `inplace_all_reduce` runs `torch.distributed.all_reduce` on the device group. pynccl
  is disabled outside capture, flashinfer all-reduce is off (no workspace hint), and symmetric memory and mscclpp are
  not configured. That is the same communicator and path the 2,049-4,095-row replicated passes take at runtime
  (33-67 MB). The all-gather and reduce-scatter go through `torch.distributed` on the same device group.

**Set up on every rank:** yes.
- The device group, the custom all-reduce v2 and its IPC buffers exist since `init_model_parallel_group`.
- `post_load_weights` runs on every rank after its weights, in the same order relative to the other load-time
  collectives (lending's `all_gather_object` on the CPU group happens earlier, inside weight packing).
- A slower rank only makes the others wait: in the custom all-reduce kernel (2 KB) or in NCCL.

**No rank can take a different branch.**
- `_sp_config.eager_collectives` and the world size are identical on every rank.
- The all-reduce dispatch depends only on the size, dtype, contiguity and the communicators' `disabled` flags, which
  are set identically at init.

**Memory before the KV pool is sized:**
- **Temporaries:** the shard and gathered tensors (33.5 + 268 MB) die at return, and the allocator's cached blocks are
  released because KV sizing reads free memory through `get_available_gpu_memory(..., empty_cache=True)`
  (`utils/common.py` L428-446).
- **What stays:** NCCL's runtime-connect buffers for the protocols these sizes select (ring / tree; NVLS is off
  because SGLang sets `NCCL_NVLS_ENABLE=0` unless asked). They land before the pool is sized, so the pool absorbs them
  instead of the peak rising at the first prefill.

**Verdict:** sound.

## (b) The `prepare_before_cuda_graph_capture` hook on the real config

**When it runs:** in each graph runner's warmup (`base_runner.py` L271-276), once per model runner thanks to
`_kernel_warmed_up`. That is after the KV pool, before capture. The draft model has no such hook and is skipped.

**Routers:**
- All 62 layers have `layer.is_moe_layer` True and a `MuseSpark1xMoE` with `_routing_op`, including the BF16-expert
  layers 0 and 61. The gate always registers the buffer `e_score_correction_bias` (zeros, shape [256]), so
  `expert_bias` is never None.
- `top_k` = 8. `router_score_normalization` defaults to "sigmoid".
- **One key: (256, 8, "sigmoid"),** which builds `muse_spark_routing_8_8_0_1` and `_8_8_0_4` (with PDL).
- Calling `_routing_op()` early only creates the cached op the first forward would create. Its bias is final after
  loading.

**qk-norm:**
- `use_qk_norm` is always True, so `_fused_qk_norm` is never None.
- `rotary_emb` is None exactly on the 16 full layers (`use_rope = layer_rope_theta > 0`); `get_rope` objects carry
  `cos_sin_cache`.
- **Two signatures:** (16, 2, 64, rope) for the 46 sliding layers, and (16, 2, 64, no rope) for the 16 full layers.
  No attribute the hook touches can be missing or None on the judge.

**Row counts at TP8, with a defect.** heads = 16 + 2 = 18 rows per token without a KV store.
- `warm_up` aims at 2 × 8,192 and 2 × 65,536 rows (BLOCK_M 16 and 32), and should take one count whose `n_rows` is
  16-divisible and one that is not.
- **My loop only ever adds the non-divisible one when the first count is already non-divisible.** At TP8 it picks
  911 (16,398 rows) and 7,282 (131,076 rows): both non-divisible.
- **So the 16-divisible BLOCK_M 32 and BLOCK_M 16 variants are not warmed.** See (d).

**PDL on zero tensors outside a graph:** harmless.
- `_forward_triton` launches with `USE_PDL` / `launch_pdl` exactly as at runtime, so the warmed specialisation is the
  runtime one.
- `griddepcontrol.wait` returns once the previous grid has finished.
- A zero input gives 0 / sqrt(eps): no NaN.
- About 60 MB of temporaries, freed.

## (c) Startup on the judge (E)

**Triton:**
- Each of the 8 rank processes compiles its own copy of the 4 (with the fix, 8) qk-norm specialisations, about 1-2 s
  each, in parallel on the pod's CPUs.
- The cache writes are atomic renames (Triton's file cache), so identical builds from different ranks race safely:
  the last rename wins, with identical content.
- There is no lock and so no lock timeout.

**load_jit (routing):**
- A blocking `fcntl.flock` per build scope (`loader.py` L251-264): one rank builds, the others wait, then all load
  the cached `.so`. No timeout on the lock; ninja has 1,800 s.
- One build of the 4-warp variant, about 15-40 s. The 1-warp variant would have been built during capture anyway.

**Total:** about +20-50 s to ready, all moved off the first long prefill. The rig agrees: V9 cold reached ready in
307 s against V7's 324 s, and its first rungs got shorter.

## (d) The two qk-norm variants V9 still builds at 1 user

**What they are (V, TTIR of the V9 cold home):** both are `_qk_rms_norm_fwd_kernel` with BLOCK_M 32 and
`n_rows` **16-divisible**. The rope and the NoPE layer each produce one. 12 qk-norm variants were in the cache at ready.

**Where they come from:**
- **Not the DFlash draft:** `dflash.py` has no `FusedQKNorm`.
- **The target's 16K passes:** `n_rows` = 16,384 × 18 = 294,912 is divisible by 16, and the warm-up missed that
  parity because of the defect in (b).
- **The same gap at 4 users:** BLOCK_M 16 with a 16-divisible count (an eager replicated pass whose T is a multiple of
  8, about 1 in 8) is also unwarmed, but the rig's 4-user rung happened not to hit it.

**The fix is a few lines.** `fix/warmup_parity.wt-w.diff` (applies to wt-w; ruff clean) picks
`even = next(n for n in window if n * heads % 16 == 0)` and `odd = next((n for n in window if n * heads % 16), None)`
and warms both.

Checked for heads 18 / 10 / 16 / 9 / 20:
- 18 heads → 912 / 911 (BLOCK_M 16) and 7,288 / 7,282 (BLOCK_M 32);
- 16 heads → one count only, since every count is then 16-divisible.

Same file, about 7 lines changed.
