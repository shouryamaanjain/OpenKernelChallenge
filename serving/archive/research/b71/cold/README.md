# Batch 71 job 1: what the cold ladder builds mid-run, and a load-time warm-up draft

**Inputs:**
- `rig/logs/shape-snap-V7-cold/cache-{ready,c1,c4}.txt`, compared with `LC_ALL=C sort` + `comm`. The new files are in
  `new_c1.txt` (64) and `new_c4.txt` (80).
- The Triton metadata and TTIR in the cold home (`/tmp/coldhome-shape-snap-V7-cold`), read with `triton_sig3.py`.

**SGLang already watches for this.** `srt/utils/triton_load_watch.py` warns on every Triton kernel device-loaded after
serving started. The cold `server.log` has eight "Triton kernel '_qk_rms_norm_fwd_kernel' device-loaded after serving
started (free device mem: 0.12 GiB)" lines (L334-341). Its docstring names the other risk, a CUDA OOM in
`cuModuleLoadData` when free memory is low. Setting `SGLANG_CRASH_ON_TRITON_LOAD_AFTER_READY=1` makes every late load
raise, which turns the rig chain into a coverage check.

## Every mid-run build, mapped to code and first shape

| Rung | Build | Code | What selects the variant | First reached by | Stock at that moment? |
|---|---|---|---|---|---|
| c1 | `_qk_rms_norm_fwd_kernel` ×4: BLOCK_M 32; `n_rows` divisible by 16 and not; rope and NoPE layers | `kernels/ops/attention/muse_spark_qk_norm_rope_store.py` `_forward_triton`, called from Muse attention on **eager** prefill (no KV store: `_fused_kv_store` returns None outside decode / verify) | `qk_norm_triton_config(n_rows)`: 4 below 1,024, 8 below 8,192, 16 below 65,536, 32 above. Triton specialises integer `n_rows` on divisibility by 16 (stride and capacity args are always 16-divisible) | the first eager pass of 16,384 rows (n_rows = T × (q + kv heads per rank) > 65,536), and the first one whose `n_rows` is not 16-divisible (the 8,624-row tail) | **No.** Stock captures prefill graphs up to 16,384 rows, so these BLOCK_M 32 variants are built at capture. Ours stop at 2,048 rows. |
| c4 | `_qk_rms_norm_fwd_kernel` ×2: BLOCK_M 16, both parities | same | same | eager replicated passes of 2,049-4,095 rows (n_rows 20K-41K): the 4-user signature from R1 | **No**, same reason |
| c1 | JIT `sgl_kernel_jit_muse_spark_routing_8_4_0_4_true` | `kernels/ops/moe/muse_spark_routing_jit.py` `_jit_module(topk, experts_per_lane, norm, warps_per_block)`: base code | `_warps_per_block(num_tokens)` = 4 above `_LARGE_BATCH_TOKENS` (2,048), else 1. On the rig, 128 experts give experts_per_lane 4; on the judge (256) it is `8_8_0_4` | the first router call on more than 2,048 tokens, i.e. the first eager prefill pass | **No.** In stock the first such call is during the 16K prefill-graph capture. |
| c1 | `_fused_norm_rope_kernel_stacked` ×1 (another integer specialisation; its strides and `total_ctx` are 16-divisible) | DFlash draft, `kernels/ops/speculative/fused_kv_materialize.py` | integer divisibility of the context arguments | the draft's first long-context materialise | yes (stock DFlash path) |
| c1 | `write_req_to_token_pool_triton`, `assign_req_to_token_pool` | `srt/mem_cache/allocation.py`, `kernels/ops/memory/common.py` | constexpr batch shape: `assign_req_to_token_pool` shapes `32x1` at ready, `32x2` / `32x4` at c4 | the first extend of 2 and of 4 requests | yes (stock) |
| c4 | `_small_copy_kernel` ×3 | `kernels/ops/memory/small_copy.py` | sizes | first 4-user batches | yes (stock) |
| c4 | `get_and_clear_swa_pages_kernel` | `kernels/ops/memory/allocator.py` (SWA) | integer specialisation of `num_pages` | the first SWA eviction at 4 users | yes (stock) |
| c4 | `_gathered_softcap_logits_kernel` | `kernels/ops/activation/softcap.py` | `num_tokens` not 16-divisible | the first logits gather with such a count | yes (stock) |

**Our config's own share:** 6 qk-norm variants plus the routing CTA shape. Every one exists because prefill graphs stop
at 2,048 rows, so passes that stock replays from captured graphs run eagerly for us. Everything else is stock
behaviour at the same moment.

**The cost on the rig** (cold run, `load-c1.out`): the first request's TTFT was **152.5 s, against 78.7 s warm**
(`shape-snap-U1` c1). The first 16K chunk alone took 62 s (07:25:52 → 07:26:54 in `server.log`). On the judge this
lands on the first long prefill of the pod's life: the tests or the 1-user rung's first conversation.

## Judge-shaped 4- and 16-user rungs: how many more (E, R1's pass sizes)

**4 users:** the BLOCK_M 16 qk-norm pair (eager replicated passes of 2,049-4,095 rows, about 24 per slot), plus stock
batch-shape variants:
- `assign_req_to_token_pool` for batch classes 2 and 4;
- small copies;
- SWA pages;
- softcap.

That is about 8-10 builds, matching the rig's c4 list.

**16 users:** few new qk-norm variants. Its passes are 8,161-16,383 rows (BLOCK_M 32, already built at 1 user) or
4,096-8,160 rows (BLOCK_M 16, built at 4 users if the ladder runs load by load). Stock-path variants for batch classes
8 and 16 come on top: about +3-6 builds.

**32 users:** about +2-4 more (batch class 32, ...).

If the judge runs rep by rep, the same builds land at the first slot of each load instead.

## Draft: build them at engine init (`warmup.wt-u.diff`, 4,843 B; `git apply --check` clean on wt-u; ruff clean)

1. **`muse_spark_routing_jit.load_kernels(*, num_experts, topk, router_score_normalization)`** builds the module for
   both CTA shapes (`_warps_per_block` of 1 and of 2,049 tokens). `load_jit` compiles the variant and dlopens it.
   Under V8's eager loading the module's kernels load at that point; without EAGER, the first launch still loads it.
2. **`FusedQKNorm.warm_up(*, device, cos_sin_cache=None)`** runs `_forward_triton` once, on zero tensors, for row
   counts in the BLOCK_M 16 and 32 configs, each with a 16-divisible `n_rows` and one that is not. That builds and
   loads exactly the specialisations an eager prefill reaches, with the runtime dtypes and alignment and no KV store.
   It uses no private Triton API. Triton 3.8 has `JITFunction.warmup`, but loading the module would then need
   `CompiledKernel._init_handles`, which is private.
3. **`MuseSparkForConditionalGeneration.prepare_before_cuda_graph_capture(model_runner)`** is the existing runner hook
   (`model_executor/runner/base_runner.py` L271-276, before graph capture). It calls 1. once per distinct router and
   2. once per distinct attention signature: rope layers and NoPE layers.

**Not covered:** the stock-path builds (batch-class `assign_req_to_token_pool`, small copy, SWA pages, softcap, the
DFlash materialise variant). Stock pays for them too.

**Startup cost (E):**
- the routing module: one nvcc build, about 15-40 s, shared by the ranks through `load_jit`'s lock. Today it is paid
  inside the first long prefill;
- six Triton specialisations: about 1-2 s each, in parallel per rank;
- the launches themselves: negligible.

Net: about +20-55 s to ready, and the same amount less on the first long prefill.

**Verify it on the rig:** rerun the cold ladder with `SGLANG_CRASH_ON_TRITON_LOAD_AFTER_READY=1`, or count the
"device-loaded after serving started" lines. The six qk-norm lines and the routing build should be gone. The stock
ones remain.

**Is it worth it?**
- **For the hang hypothesis: moderately.** These are the only mid-run module loads specific to our config, and they
  happen exactly in the eager passes that run beside collectives and the persistent kernel. Removing them makes V8's
  EAGER complete for our own code.
- **For score: little.** It moves 20-55 s of build time from the pod's first long prefill to startup. The judge
  appears to absorb that in its tests: M's 1-user TTFT p90 was 4.3 s.

I would include it in the next tree that is rig-tested anyway, not as a tree of its own.
