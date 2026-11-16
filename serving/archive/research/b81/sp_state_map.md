# SP eager prefill: per-pass state, syncs and exchanges, for two interleaved micro-batches

Tree: `/home/ubuntu/okc-work/serving/wt-ce/python/sglang/` (patched v0.5.23, base 297e54fd). All paths below are
relative to that directory unless absolute. Read-only study, Nov 16 2026. Nothing was run on a GPU.

Scope: EXTEND pass with `sp_active` True, Marlin runner with the persistent NVFP4 expert kernel on SM90
(`use_experts_kernel`), FA3 backend, DFlash target. Decode, target-verify, Blackwell/CUTLASS/FlashInfer-A2A/MegaMoE
branches are named only where they share state.

Notation: M = rows of the (micro-)pass, P = M rounded up to a multiple of 8 (tp), S = P/8 rows per rank (the shard),
H = 8192 (hidden), E = 4096 (expert hidden). Per rank: 16 q heads, 2 KV heads, head_dim 64, so qkv output width
1024 + 128 + 128 + 1024 (o_gate) = 2304, o_proj input width 1024. 62 layers, all MoE; layers 0 and 61 have BF16
experts (Triton `fused_experts`), the other 60 NVFP4 experts (persistent kernel, lending-capable). 16 full-attention
layers (1, 5, ..., 61), 46 sliding (window 2048, `sliding_window_size` 2047). DFlash taps layers [1, 16, 30, 44, 59]
(5 x 8192 = 40960 bf16 per row). (Model facts READ from `/opt/dlami/nvme/okc/muse/config.json` and
`/opt/dlami/nvme/okc/dflash2/config.json`.)

Marks: **[read]** = read in the code; **[inferred]** = my deduction, not verified by reading or running.

## 0. Headline findings

1. Only four pieces of per-pass state actually need handling for correctness on ONE stream:
   `FlashAttentionBackend.forward_metadata`, `layernorm_sp._sp_state.num_tokens`, the process-global
   `sp_active` flag, and the pulled-gather outbox (`_pulled_gather`, only with `--layernorm-sp-pull-gather`).
   Everything else (expert-kernel scratch, lending scratch, shared side streams, replica banks) is safe because
   it is ordered by the single stream, as long as no switch happens inside the few functions named below.
2. **On one stream there is no overlap to gain [read + memory note].** Every SP exchange is a blocking c10d NCCL
   call on the calling stream (`torch.distributed.all_gather_single / reduce_scatter_single / all_to_all_single`
   on `device_group`; torch 2.14 runs a blocking collective on the calling stream, measured Nov 15, see memory
   `okc-serving-sp-pipelining-facts`). Whatever the c10d variant, later work on the calling stream is ordered
   after the collective, so B's GEMMs queued behind A's all-gather wait for it. The interleaving only pays once
   one micro-batch's collectives (or compute) go to a second stream, and then the "safe by stream order"
   arguments in this report must be redone (section 7, last part).
3. `greenlet` is NOT importable in the judge image (`docker exec okc-serve python3 -c "import greenlet"` ->
   `ModuleNotFoundError`; Python 3.12.16, torch 2.14.1+cu130; only jedi's typeshed stubs exist; gevent/eventlet
   absent; not on the host Python either). Threads are the stdlib option and carry thread-local state that the
   scheduler thread sets (stream, device, grad mode): section 6.
4. Silent-corruption trap in the KV write: `KVWriteLoc.__post_init__` (`srt/mem_cache/memory_pool.py:1946-1955`)
   cuts a too-long `swa_loc` to its PREFIX. A half-B batch that slices `out_cache_loc` but keeps the whole pass's
   `swa_out_cache_loc` (or a `kv_loc_plan` without `kv_loc_cols`) writes its sliding-window KV into half A's
   slots, with no error.
5. Upstream two-batch overlap already builds exactly the two batches needed ("two-chunk" split of a request at a
   token index): `TboForwardBatchPreparer.filter_batch` + `derive_fields_related_to_seq_len_for_two_chunk`
   (`srt/batch_overlap/two_batch_overlap.py:601-879`), with per-child attention backends
   (`srt/layers/attention/tbo_backend.py:17-48,155-162`) and a per-stage `forward_context` swap
   (`srt/batch_overlap/operations.py:74-90,137-161`).

---

## 1. State outside the arguments, written or read during one SP pass

Grouped by where it lives. "Interleave" = what happens if A and B run the unchanged code alternately on one
stream.

### 1a. Process-global flags and module state

| # | Where | What it holds | Written | Read | Interleave |
|---|---|---|---|---|---|
| G1 | `srt/layers/layernorm_sp.py:127-146` `_SPForwardState`, `_sp_state = _SPForwardState()` | `num_tokens`: real (unpadded) rows of the current SP pass, a plain module-level instance attribute | `sp_entry_scatter` (`layernorm_sp.py:157`), once per pass, before layer 0 | `column_parallel_g_matmul` (`:652`, every layer, slices the qkv output `[:num_tokens]` at `:667,675,681` and passes it to `sp_exit_gather` at `:682`); routed-expert capture gather (`srt/models/muse_spark.py:1039`); replica fill source window (`muse_spark.py:1173`) | **Corrupts if the halves differ in M.** After B's entry scatter, A's next layer reads B's count. Identical halves (same M) make it harmless. Handling: save/restore at every switch, or split into equal halves. |
| G2 | `srt/runtime_context.py:671-800` `ForwardFlags`; `sp_active` default `:702`, in `_GRAPH_VISIBLE` `:713-725`, so it is a **plain dict slot** (`_plain`), not a ContextVar; `set()` `:769-775`; `get_forward()` returns `_CONTEXT.forward`, one per process (`:1301-1302`, built `:989`) | `sp_active` bool for the pass | `MuseSpark1xModel.forward` (`muse_spark.py:1506-1509`, from `runs_sp(mode, rows)` of ITS rows); set False by `maybe_exit_gather` (`layernorm_sp.py:559`) and by the omni `input_ids=None` path (`muse_spark.py:1623`) | `ColumnParallelLinear.forward` (`srt/layers/linear.py:619`), `RowParallelLinear.forward` (`linear.py:1769`), o_proj all-to-all switch (`muse_spark.py:592`), finalize-AR gate (`:844,862`, Blackwell only), `_reduce_and_unpool` (`:883,892`), `_forward_experts` (`:951,1026`), SP expert dispatch (`:1042`) | Shared by both. **Breaks** if (a) one half has fewer than `min_tokens` rows (then `runs_sp` is False for it and it sets the flag False under the other), or (b) one micro-batch reaches its exit gather (sets False) while the other still has layers. It must be False again before the DFlash draft runs: the draft `fc` is a `ColumnParallelLinear` (`srt/models/dflash.py`, patched) and would take the SP g path. Handling: decide SP once for the whole pass (both halves must pass `runs_sp`), set it in the parent, do not run the exit gathers per micro-batch (section 5), reset False after the merge. |
| G3 | `layernorm_sp.py:336-351` `_PulledGather` (`outboxes`, `pulls`, `in_flight`, `fence`, `fenced`, `released`), module global `_pulled_gather` | One outbox per rank (`rows = ceil(max(chunked_prefill_size, max_prefill_tokens)/8)` x 8192 bf16 = 2048 x 8192 x 2 = 32 MiB at 16K), CUDA-IPC views of the 7 peers' outboxes, 7 pull streams, fence buffers, `released` flag | Built at load (`prepare_pulled_gather`, `:367-424`, from `post_load_weights`, `muse_spark.py:1971-1984`). Per pass: `_pulled_gather_matmul` writes `outboxes[rank]` (`:491`), all-gathers the fence (`:493`), sets `released=False` (`:496`); `_release_outboxes()` (`:354-356`) sets True from `_all_gather_into` (`:172`), `_reduce_scatter_into` (`:177`), `_all_to_all_matmul_into` (`:611`) | `_pulls_gather` (`:520-535`) checks `released`, size, no capture | **HIGH if a switch can happen inside `_pulled_gather_matmul`** (the fence at `:493` is a collective): B sees `released` still True, writes its shard into the SAME outbox, and peers' pulls for A (issued after A's fence) read B's rows. If the switch is only at the function boundary it is correct: A pulls, sets `released=False`, B then falls back to the plain all-gather (which releases), so B never pulls (consistent on all ranks, no deadlock, just asymmetric). Handling: treat `column_parallel_g_matmul` as one atomic exchange (switch before it, never inside), or give each micro-batch its own `_PulledGather` (second 32 MiB outbox + IPC map + own flag), or run without the flag (CE5's "plain" flags have it off). |
| G4 | `layernorm_sp.py:85-107` `_sp_config` (`min_tokens`, `fused_collectives`, `eager_collectives`) | Load-time constants; Marlin sets `min_tokens` = `--layernorm-sp-min-tokens` or 4096, `fused_collectives=False`, `eager_collectives=True` (`muse_spark.py:1431-1443`) | load | `runs_sp` (`:110-124`), every collective helper | No action, but `min_tokens` decides SP per micro-batch from ITS row count (see G2). |
| G5 | `srt/model_executor/forward_context.py:50` `_current` (module global, docstring `:19-23` says explicitly it is not thread-local) | `ForwardContext(attn_backend, moe_num_token_non_padded)` | `_forward_raw` (`srt/model_executor/model_runner.py:1973-1985`) and `_execute_extend` (`srt/model_executor/runner/eager_runner.py:351`) around the model forward | `get_attn_backend()` / `get_token_to_kv_pool()` in `RadixAttention.forward` (`srt/layers/radix_attention.py:182`), `_fused_kv_store` (`muse_spark.py:524-525`) | Fine with one backend. If each micro-batch gets its own backend instance (TBO style), swap `_current` at every switch (`with forward_context(child_ctx)`, as `_StageExecutor.next` does, `srt/batch_overlap/operations.py:152-161`). |
| G6 | ContextVar-backed flags: `ForwardFlags` non-graph flags (`multi_stream`, `moe_output_buffer`, `runtime_context.py:741-749`), `prefill_graph._current` (`srt/model_executor/runner_utils/prefill_graph.py:16`), breakable-graph capture vars (`.../breakable_cuda_graph/breakable_cuda_graph.py:64-72`), `forward_batch._current_batch` (`.../runner_utils/forward_batch.py:28`) | All at their defaults (None/False) in an eager SP pass [read: `eager_on_graph` calls the body directly when no capture, `breakable_cuda_graph.py:270-275`] | not on this path | `eager_on_graph` wrappers of the SP collectives (`layernorm_sp.py:188-191,618-620`), `RadixAttention.forward` graph-scope checks (`radix_attention.py:133-140`) | No action for greenlets/threads as long as the defaults stay right. A new thread starts with an EMPTY context in Python 3.12 [inferred from CPython semantics]: same defaults, so harmless; to be exact, run the worker under `contextvars.copy_context()` of the scheduler thread. |

### 1b. Attention backend and KV pool

| # | Where | What | Written | Read | Interleave |
|---|---|---|---|---|---|
| A1 | `srt/layers/attention/flashattention_backend.py:178` `self.forward_metadata` | `FlashAttentionMetadata` of the pass: `cache_seqlens_int32`, `cu_seqlens_q/k`, `max_seq_len_q/k`, `page_table`, `swa_page_table`, `swa_out_cache_loc` | `init_forward_metadata` (`:890-1371`, assigned `:1371`), called once by `EagerRunner._execute_extend` (`eager_runner.py:328`) | `forward_extend`: the KV write's SWA location (`:1543`) and all FA3 inputs (`:1552`, page table choice `:1673-1685`, kernel `:1789-1807`) | **HIGH. Must be per micro-batch.** Handling: keep the three metadata objects (whole pass, A, B) and assign `backend.forward_metadata` at every switch, or use two extra backend instances and swap G5. |
| A2 | `flashattention_backend.py:1320-1331` `self.strided_indices` | page-size>1 column picker | each `init_forward_metadata` when `page_size > 1` | only inside init | N/A at page size 1 [inferred: the verify-attention kernel requires `page_size == 1`, `muse_spark.py:449`, and the memory notes say "FP8 page-size-1 cache"]. |
| A3 | `flashattention_backend.py:257-276,1224-1235` `_pa_swa_prefill_lens`, `_pa_swa_max_prefill_len` | prefill-aware SWA ratchet | init (EXTEND) | decode | N/A: Muse does not define `is_prefill_aware_swa` (`model_runner.py:1357-1360`). |
| A4 | `flashattention_backend.py:180` `forward_metadata_spec_decode_expand` | cascade/topk>1 | decode/verify only | cascade only | N/A for EXTEND. |
| A5 | KV pool `layer_transfer_counter` (HiCache layer-wise prefix load): `srt/mem_cache/swa_memory_pool.py:165-167,232-238`; `srt/managers/cache_controller.py:84-109` | per-layer load events of the current batch (`consumer_index` set by the scheduler before the forward) | scheduler, before the forward | `get_kv_buffer(layer)` -> `wait_until` -> `current_stream().wait_event(...)` | Device-side and idempotent: both halves waiting is fine. Thread trap: it waits on the CALLING thread's current stream. Only active with `--enable-hierarchical-cache` (judge default on; CE5's flags drop it). |
| A6 | `KVLocPlan._write_ids` memo (`srt/mem_cache/kv_loc_plan.py:148,207-209`) | the pass's write ids per sub-pool (SWA translated once) | first `write_ids(...)` call per sub-pool (FA3 init `:1272-1276` via `kv_index_translator.write_ids`, `srt/mem_cache/kv_index_translator.py:244-258`) | same | Benign memo; children sharing the plan with a `TokenSpan` `kv_loc_cols` take views (`kv_loc_plan.py:228-238`). |

### 1c. MoE / expert state

| # | Where | What | Written | Read | Interleave |
|---|---|---|---|---|---|
| X1 | `kernels/ops/moe/muse_spark_nvfp4_experts.py:76-116` `muse_spark_nvfp4_experts_scratch` (`cache_once` per device, 1.06 GB): `inter`, `zbuf` (sentinel rows), `token_tiles`, `inter_tiles`, `prev_routes`, `ctrl` (control counters), `no_replicas` | Persistent-kernel scratch shared by every layer; docstring: "calls on a device must be serialized" | Every kernel call (`:291-358`). Device side: two counter sets alternate by call generation, each call restores the previous call's sentinel rows and records its pair count in `ctrl[C_PREVN + copy]` (`kernels/jit/csrc/muse_spark/nvfp4_experts.cuh:107-112,142-144,221,1096-1097,1999,2163-2167`) | the next call | Safe while ALL expert-kernel calls (A own, A borrowed, B own, B borrowed) are on one stream in issue order, whichever micro-batch issues them. **Corrupts if two calls can run concurrently** (two streams, or a worker thread on the wrong current stream). |
| X2 | `srt/layers/muse_spark/muse_spark_expert_lending.py:125-156` `_scratch` (`functools.cache` keyed by (device, w13 shape, w2 shape): ONE for all 60 NVFP4 layers): `w13`, `w2`, `w13_scale`, `w2_scale`, streams `readback`, `pull` | Borrowed experts' packed weights (slot j = loan j) and scales; readback and pull streams | `_pull` (`:248-265`): `pull.wait_stream(current)` then IPC copies on `pull`; scale writes on the current stream (`:262-264`) | borrowed kernel call on the current stream after `wait_event(arrived)` (`:338-349`); `read_counts` uses `readback` (`:174-177`) | Safe on one stream: B's `_pull` waits for the main stream, which already holds A's borrowed call. `run_experts` contains no exchange, so no switch can split it. Aside [inferred from shapes]: the scratch has `experts_w13.shape[0]` = 32 slots (~0.9 GB: 32 x 28.3 MB) although at most `MAX_BORROWED_EXPERTS` = 2 are used. |
| X3 | `muse_spark.py:776,792-795` `MuseSpark1xMoE.side_stream`; ONE stream for all MoE layers (`muse_spark.py:1361,1372`) | router branch stream | `_forward_experts`: `side.wait_stream(main)` (`:963-964`), router + routing op on `side` (`:967-979`), `main.wait_stream(side)` (`:984,1022`), `record_stream` (`:1023-1031`) | same | Safe: B's router queues on `side` behind A's; A's later `main.wait_stream(side)` also waits for B's router (a harmless false dependency). The lending route gather (`:981-987`) is an exchange INSIDE `_forward_experts`; switching there is fine (A's router tensors stay referenced by A's frame). |
| X4 | `layernorm_sp.py:341,498-509` `_PulledGather.pulls` | pull streams | each pulled gather waits `main` first | same | Safe (each use waits the main stream). |
| X5 | `srt/layers/muse_spark/muse_spark_expert_replicas.py:37-46,192-222` `ExpertReplicas` per layer (`w13`/`w2` banks with 1-4 spare rows, `w13_scale`/`w2_scale`, `table`, `filled`) on `experts.replicas` (`muse_spark_fp4_moe.py:209`) | replica rows and the kernel's replica table | `fill` at the layer's first lending pass (`muse_spark.py:1171-1177`): IPC copies into spare rows, then `table[:n] = torch.tensor(...)` (`replicas.py:221`), `filled = True` | the kernel, only in calls of <= 1024 tokens (`MAX_REPLICA_TOKENS`, `muse_spark_nvfp4_experts.py:73`), i.e. decode/verify | Low: correct, but the table is chosen from the FIRST micro-batch's routing (last `SOURCE_ROWS` = 8192 rows of A, window from G1). Deterministic across ranks. |
| X6 | `muse_spark.py:257-271` router `_split2_hi/_lo/_key`; `:797-813` `_fused_routing_op`; `muse_spark_fp4_moe.py:565-571,610-611` `set_post_expert_norm` rebinding; `muse_spark_bf16_moe.py:546-568` `_finalize_norm_cache` | lazy per-module caches | first call (key-checked) | every call | No action (built at warm-up or the first pass, identical inputs). |
| X7 | `MuseSpark1xMoE.sp_lends_experts`, `sp_gathers_expert_input`, `o_proj_full_weight`, `experts_w13_peers`, `experts_*_scale_all`, `use_experts_kernel` | load-time | load | every pass | No action. Note `_sp_pass_lends(rows)` (`muse_spark.py:1112-1118`) uses the micro-batch's P: lending only if each half has P >= 5120 (`_SP_LENDING_MIN_TOKENS`, `:131`). |

### 1d. Batch / runner / capture buffers

| # | Where | What | Interleave |
|---|---|---|---|
| R1 | `eager_runner.py:132-150,180-208` `_eager_registry` (built by `build_eager_registry`, `srt/model_executor/cuda_graph_buffer_registry.py:1076-1116` -> slots `:632-680`) | fixed-max static buffers: `input_ids`, `positions`, `out_cache_loc`, `req_pool_indices`, `seq_lens`, `seq_lens_cpu`, `mrope_positions`; the loaded ForwardBatch's fields are VIEWS into them | **Never call `load_batch` per micro-batch** (it overwrites the buffers A still reads). Slice the already-loaded ForwardBatch. |
| R2 | Routed-expert capturer (`get_global_experts_capturer()`, `srt/state_capturer/routed_experts.py:109-128,150-157`; `base.py:48-50`: `buffer[:batch, layer_id, :] = topk_indices`) | per-pass device cache written from row 0 | B overwrites A's rows. Only with `--enable-return-routed-experts` (off on the judge [inferred]). Handling: disable, or write at the micro-batch's row offset. |
| R3 | `LogitsProcessor._aux_hidden_states_checked` etc. (`srt/layers/logits_processor.py:509-514`) | once-per-process checks | No action (logits run once on the merged pass, section 5). |
| R4 | `layernorm_sp._load_times` (`:234`) | load log lines | target-verify only. |
| R5 | Router GEMM `_workspaces` (`kernels/ops/gemm/muse_spark_router_gemm.py:25-58`), verify-attention workspace (`muse_spark.py:424-428`), `reserve_projection_workspace` (`muse_spark.py:704-712`), `sp_collective_gemm_workspace` (`layernorm_sp.py:658-666`), Marlin workspace | size-keyed workspaces | Not on this path (decode <= 8 tokens, target-verify, non-SP gemm-AG, CUTLASS fused SP, Marlin chain respectively). |

Fresh-per-call (no state): `FusedQKNorm` outputs (`kernels/ops/attention/muse_spark_qk_norm_rope_store.py:352-358`),
`FusedRMSNormGate`, `FusedPostNormResidualPreNorm`, `FusedMuseSparkRouting`, `bf16_gemm_dispatch`, route-table
scratch of the expert kernel (`muse_spark_nvfp4_experts.py:344-346`), lending histogram/mask/pack outputs
(`kernels/ops/moe/muse_spark_expert_lending.py:51-107`), Triton `fused_experts` intermediates
(`srt/layers/moe/moe_runner/triton_utils/fused_moe.py:658-713`).

---

## 2. Host synchronisation points inside the layer loop

| # | Where | Stage | What blocks | Value used for |
|---|---|---|---|---|
| H1 | `muse_spark_expert_lending.py:174-177` `read_counts`: `readback.wait_event(ready)`; `pending.counts.cpu().numpy()` on the readback stream; called at `muse_spark.py:1167-1170` | MoE, after the expert-input all-gather is issued, before the experts; every NVFP4 layer of a lending pass (P >= 5120 and `--layernorm-sp-lend-experts`) | host waits until the route histogram (`count_routes`, `:164-171`, recorded right after the routes all-gather) is done on the GPU; later main-stream work is not waited for (event + side stream) | `[256, 8]` int32 routes per expert and row unit -> `plan_loans` (host greedy, `:55-122`) -> which experts to pull/mask/borrow |
| H2 | `muse_spark.py:1177` `source.cpu().numpy()` (replica fill) | MoE, same place as H1, only at the layer's FIRST lending pass (60 times per process) | full sync of the calling stream up to that point (default-stream-ordered D2H) | replica plan (`plan_replicas`, numpy) |
| H2b | `muse_spark_expert_replicas.py:221` `replicas.table[:n] = torch.tensor(entries, dtype=int32)` | same, first pass only | H2D from pageable memory, synchronous [inferred from PyTorch `copy_` non_blocking=False semantics] | replica table |
| H3 | `muse_spark.py:1023,1117`, `layernorm_sp.py:533` `torch.cuda.is_current_stream_capturing()`; `layernorm_sp.py:534` `torch.compiler.is_compiling()` | MoE and qkv g | host query only, no GPU wait | branch choice |
| - | Attention (qkv g, QK-norm, KV write, FA3, o-gate, o_proj g-bar): **none found** [read: `flashattention_backend.py:1476-1807`, FA3 wrapper `kernels/ops/attention/flash_attention_v3.py` has no `.item()/.cpu()`; `max_seqlen_q` etc. are host values computed in `init_forward_metadata`] | | | |
| - | `_pulled_gather_matmul`: none (the fence is a device collective) | | | |
| - | Lending `_pull` scale writes (`muse_spark_expert_lending.py:262-264`) index a CUDA tensor with a Python int and assign a 0-d CUDA tensor: device copy, no sync [read]. `_borrowed_outputs` bounds its slots by `sum(loan.routes)` on the host precisely to avoid a readback (`:280-283,346`). | | | |
| - | BF16 layers 0 and 61: Triton `fused_experts` path (`muse_spark_bf16_moe.py:398-401,506-544`; chosen because `_trtllm_bf16_moe_supported` is SM10x only, `:57-88,182-193`): none found by scan. The PyTorch fallback loop with `nonzero` per expert (`:409-424`) is not taken on H100 [read]. | | | |
| - | CPU-group `torch.distributed` calls (`all_gather_object`, `barrier`) in the forward: **none**. They exist only at load (`layernorm_sp.py:243,325,396,466`; `muse_spark_expert_lending.py:211`) and in the input-logprob chunking after the layers (`srt/layers/logprob_processor.py:574-579`, only with `return_logprob`). | | | |

Once per pass, outside the loop: FA3 metadata init reads `seq_lens_cpu.max().item()` on a CPU tensor
(`flashattention_backend.py:901-906`, no GPU sync) and `max(extend_seq_lens_cpu)` (host list).

---

## 3. Cross-rank exchanges, in execution order

All collectives below are `GroupCoordinator` calls on the TP group (`srt/distributed/parallel_state.py`):
`all_gather_into_tensor` (`:1363`) -> custom op -> `_all_gather_into_tensor` (`:1289`) -> PyNccl only if enabled,
else `torch.distributed.all_gather_single(group=device_group)` (`srt/distributed/utils.py:20-30`);
`reduce_scatter_tensor` (`:1134-1151`) -> `reduce_scatter_single`; `all_to_all_single` (`:1203-1215`) ->
`torch.distributed.all_to_all_single`. PyNccl is disabled outside graph capture [memory note; consistent with
`pynccl_comm.disabled` checks], so in an eager SP pass all are c10d NCCL on `device_group`, issued on the CALLING
stream (the scheduler's `forward_stream`, `srt/managers/scheduler.py:1712,4671`). The SP wrappers
`_eager_all_gather_into` / `_eager_reduce_scatter_into` / `_eager_all_to_all_matmul_into`
(`layernorm_sp.py:188-191,618-620`) call the body directly outside graph capture. No custom all-reduce (`ca_comm`)
is used inside the SP region.

### Once per pass, before the layers
| Step | Where | Collective | Shape |
|---|---|---|---|
| P0 | Embedding: `MuseSparkForConditionalGeneration.forward` (`srt/models/muse_spark_omni.py:265-275`) -> `_NormalizedEmbedding` -> `VocabParallelEmbedding.forward` (`srt/layers/vocab_parallel_embedding.py:515-534`) | `tensor_model_parallel_all_reduce` -> NCCL all-reduce (custom AR only below its ~16-18 MB cap) | `[M, 8192]` bf16, replicated (before SP). Also runs the `torch.compile`d `get_masked_input_and_mask` (`:138`). |
| P1 | `sp_entry_scatter` (`layernorm_sp.py:150-167`, called `muse_spark.py:1510-1511`) | none (local slice of the replicated rows, pads to P) | `[M, 8192]` -> `[S, 8192]`; sets G1 |

### Per layer (attention, then MoE)
| # | Where | Collective / transfer | Stream | Shape (per rank) | Flag variants |
|---|---|---|---|---|---|
| E1 | qkv g: `ColumnParallelLinear.forward` (`linear.py:619-620`) -> `column_parallel_g_matmul` (`layernorm_sp.py:642-683`) -> `sp_exit_gather` (`:194-209`) -> `_all_gather_into` (`:170-172`) | all-gather | calling | in `[S, 8192]` bf16, out `[P, 8192]`, then GEMM -> `[M, 2304]` | `--layernorm-sp-pull-gather N` (`:676-681`, `_pulled_gather_matmul` `:481-517`): outbox write `[S*8192]` bf16 on main; fence all-gather `[1]` -> `[8]` bf16 on main; 7 CUDA-IPC copies `[S, 8192]` from peer outboxes on `pulls[(step-1) % N]`; 8 GEMMs `[S,8192]x[8192,2304]^T` on main. Fused CUTLASS/symm-mem paths (`:653-675`) are off for Marlin (`fused_collectives=False`). |
| - | QK-norm (+RoPE on sliding layers), KV write, FA3, o-norm-gate (`muse_spark.py:569-591`) | none | calling | `[M, ...]` | - |
| E2 | o_proj g-bar: `RowParallelLinear.forward` (`linear.py:1744-1776`, SP branch `:1764-1776`) -> `row_parallel_gbar_matmul` (`layernorm_sp.py:686-724`) -> `sp_reduce_scatter` (`:212-223`) -> `_reduce_scatter_into` (`:175-177`) | reduce-scatter | calling | GEMM `[P, 1024]x[8192,1024]^T` -> `[P, 8192]` bf16 -> `[S, 8192]` | `--layernorm-sp-replicate-o-proj` (`muse_spark.py:592-593` -> `sp_all_to_all_matmul`, `layernorm_sp.py:599-639`): all-to-all of `[P*1024]` bf16 (flat), then GEMM `[S, 8*1024] x [8192, 8192]^T` -> `[S, 8192]` |
| - | attention boundary (fused post-norm + residual + pre-norm, `muse_spark.py:1291-1296`) | none | calling | `[S, 8192]` | - |
| - | router on `side_stream` (split2 fp32 GEMMs, `muse_spark.py:941-979`) | none | side | `[S, 256]` fp32 -> top-8 | - |
| E3 | routes gather `_gather_sp_routes` (`muse_spark.py:1120-1149`) -> `sp_gather_shards` (`layernorm_sp.py:226-230`) | all-gather | calling (after `main.wait_stream(side)`) | `[S, 16]` int32 (8 fp32 scores bit-cast + 8 ids) -> `[P, 16]` | **Position depends on lending:** a lending pass (P >= 5120, `--layernorm-sp-lend-experts`, NVFP4 layers) issues it in `_forward_experts` BEFORE the pre-expert projection (`:981-987`) and starts the route histogram on the device (`:1141-1148`); otherwise it is issued in `_forward_sp_experts` AFTER projection + pre-expert norm (`:1092-1096`). |
| - | pre-expert projection `[S, 8192] -> [S, 4096]` (`:989-1006`), pre-expert norm (`:1080-1081`) | none | calling | | |
| E4 | (only with `--enable-return-routed-experts`) capture gather (`muse_spark.py:1033-1041`) | all-gather | calling | topk ids `[S, 8]` -> `[P, 8][:M]` | - |
| E5 | expert-input gather `sp_gather_shards(expert_input)` (`muse_spark.py:1158`) | all-gather | calling | `[S, 4096]` bf16 -> `[P, 4096]` | - |
| H1 | lending host plan (section 2) | - | - | - | lending only |
| E5r | replica fill, first lending pass of a layer only (`muse_spark_expert_replicas.py:211-217`) | CUDA-IPC copies from owners' packed tables into this rank's spare rows | calling | <= 4 experts x 28.3 MB | `--layernorm-sp-expert-replicas R` (needs lending) |
| E5l | lending pull (`muse_spark_expert_lending.py:248-265`), borrower ranks only | CUDA-IPC copies of up to 2 borrowed experts (w13 `[512,32,1152]` u8 + w2 `[256,32,1152]` u8 = 28.3 MB each) | `scratch.pull` (waits the calling stream first) | | lending only. One-sided; the plan is the same on every rank. |
| - | experts: own (`run_experts` `:304-351` or `_forward_experts_kernel`, `muse_spark_fp4_moe.py:573-593`), borrowed call + `index_add_` | none | calling | `[P, 4096]` partial sums | - |
| E6 | expert output g-bar `sp_reduce_scatter(partial)` (`muse_spark.py:1188`) | reduce-scatter | calling | `[P, 4096]` bf16 -> `[S, 4096]` | - |
| - | post-expert projection `[S, 4096] -> [S, 8192]` (`_reduce_and_unpool`, `:876-900`; gemm-AG paths skipped under SP), FFN boundary -> next layer's attention input (`:1314-1317`) | none | calling | | - |

BF16 layers 0 and 61: E1, E2, E3 (non-lending position), E5, E6; no lending (`sp_lends_experts` needs
`nvfp4_checkpoint`, `muse_spark.py:1447-1451`).

So a lending NVFP4 layer has 5 collectives (E1 qkv AG, E2 o_proj RS, E3 routes AG, E5 input AG, E6 output RS)
plus one host sync (H1); with pull-gather E1 becomes fence AG + IPC pulls; with replicate-o-proj E2 becomes an
all-to-all.

### Once per pass, after the layers
| Step | Where | Collective | Shape |
|---|---|---|---|
| Q1 | DFlash taps: `pack_aux_hidden_states` then `sp_exit_gather` (`muse_spark.py:1604-1614`) | all-gather | `[S, 40960]` bf16 -> `[M, 40960]` |
| Q2 | final hidden: `LogitsProcessor.forward` -> `maybe_exit_gather` (`logits_processor.py:564-569`; `layernorm_sp.py:538-560`, then sets `sp_active` False) | all-gather | `[S, 8192]` bf16 -> `[M, 8192]` |
| Q3 | LM head vocab gather on pruned rows (`logits_processor.py:953-995`) | TP all-gather (or symm-mem `MultimemAllGatherer`) | `[bs, vocab/8]` -> `[bs, vocab]` |
| Q4 | input-logprob chunking (only `return_logprob`) | CPU-group all-reduce (`logprob_processor.py:574-579`) | small |
| Q5 | after the target forward, in the DFlash worker: `_tp_sync.sync(DFLASH_TARGET, next_token_ids)` and the draft `fc` gather (`MultimemAllGatherer`, `srt/models/dflash.py` patch) | | |

Load-time exchanges (not per pass): `warm_up_collectives` (`layernorm_sp.py:265-304`), `_replicate_o_proj`
(`muse_spark.py:1946-1962`), `prepare_pulled_gather` (`layernorm_sp.py:367-424`), lending `prepare`
(`muse_spark_expert_lending.py:186-245`).

### Launch flags of the SP path (`srt/arg_groups/fields/parallel.py`, validation `srt/arg_groups/layernorm_sp_hook.py:15-204`)
| Flag | Default | Switches |
|---|---|---|
| `--enable-layernorm-sp` | False | SP itself; with Marlin: `configure_sp(min_tokens, fused_collectives=False, eager_collectives=True)` (`muse_spark.py:1431-1451`); also sets `CUDA_MODULE_LOADING=EAGER` (`srt/entrypoints/engine.py` patch: lazy kernel loading beside a waiting collective can deadlock). FULL prefill graphs are refused with Marlin (`layernorm_sp_hook.py:186-196`); SP passes run eagerly when above `--cuda-graph-max-bs-prefill` (2048 in the flags in use). |
| `--layernorm-sp-min-tokens` | None -> 4096 for Muse+Marlin (`_SP_GATHERED_EXPERTS_MIN_TOKENS`, `muse_spark.py:127`) | prefill passes with fewer rows run replicated (`runs_sp`) |
| `--layernorm-sp-replicate-o-proj` | False | E2 as all-to-all + one GEMM on the full o_proj weight (`o_proj_full_weight`, built at load) |
| `--layernorm-sp-pull-gather N` | 0 | E1 as CUDA-IPC pulls, N copies in flight (1..7) |
| `--layernorm-sp-lend-experts` | False | per-pass expert lending in NVFP4 layers when P >= 5120 (`_SP_LENDING_MIN_TOKENS`); moves E3 before the projection and adds H1 + E5l |
| `--layernorm-sp-expert-replicas R` | 0 | 1..4 spare rows per layer, filled at the first lending pass (E5r, H2); used only by calls of <= 1024 tokens |
| `--enable-megamoe-for-layernorm-sp` | False | MegaMoE path (out of scope) |
| env `SGLANG_OPT_MUSE_SPARK_NVFP4_EXPERTS_KERNEL` | True | persistent expert kernel instead of the Marlin chain (lending requires it) |

---

## 4. How an EXTEND ForwardBatch describes a chunk, and how to build the two halves

### 4a. Fields read on this path
- Outer forward (`muse_spark_omni.py:235-275`): `input_ids`, `forward_mode`, `contains_mm_inputs()`.
- `MuseSparkTextForCausalLM.forward` (`muse_spark.py:1585-1626`): `input_ids.shape[0]` (for `runs_sp`), `forward_mode`;
  the whole batch goes to the logits processor.
- `MuseSpark1xModel.forward` (`:1492-1524`): `forward_mode` (target-verify check, `runs_sp`); `positions` comes as an
  argument (= `forward_batch.positions`).
- Attention (`:551-595`): `forward_mode` (verify kernel gate, `:438-442`; `_fused_kv_store` returns None for any
  non-TRTLLM backend before reading other fields, `:517-541`); `positions` (RoPE inside `FusedQKNorm`).
- `RadixAttention.forward` (`radix_attention.py:114-184`): `forward_mode.is_extend()` (graph-scope test only) and
  `global_num_token_non_padded_cpu` via `padded_extend_real_tokens` (`srt/layers/attention/graph_utils.py:146-158`):
  if `0 < value < q.shape[0]` attention runs on the first `value` rows only. `ForwardBatch.init_new` sets it to
  `len(input_ids)` (`srt/model_executor/forward_batch_info.py:1364-1382`). **A half batch must carry its own row
  count or None** (TBO sets the child's count, `two_batch_overlap.py:829`).
- `FlashAttentionBackend.forward_extend` (`:1476-1807`): `out_cache_loc`, `out_cache_loc_is_physical`
  (`KVWriteLoc.for_batch`, `memory_pool.py:1911-1944`), `forward_mode`, `batch_size` (only for `k_descale`, unused:
  `k_scale` is None), `_attn_output` (None in eager), `is_cp_active` inputs (no CP), `spec_algorithm` (cascade
  only), `extend_num_tokens` (embedding-skip path only).
- `init_forward_metadata`, EXTEND branch (`:890-906,1181-1222,1268-1299,1371`): `seq_lens`, `seq_lens_cpu`,
  `batch_size`, `forward_mode`, `req_pool_indices`, `extend_prefix_lens_cpu`, `extend_seq_lens_cpu`,
  `extend_seq_lens`, `encoder_lens` (None), and for the SWA write ids `kv_loc_plan`, `kv_loc_cols`,
  `out_cache_loc` (`kv_index_translator.write_ids`, `kv_index_translator.py:244-258`).
- MoE: receives the batch but under SP reads nothing from it (`muse_spark.py:815-874`; the finalize-AR workspace is
  None on Hopper, `:1379-1430`).
- Logits processor (`logits_processor.py:361-422`, whole pass): `forward_mode`, `return_logprob`,
  `top_logprobs_nums`, `token_ids_logprobs`, `extend_seq_lens(_cpu)`, `extend_logprob_start_lens_cpu`,
  `capture_hidden_mode` (FULL for the DFlash target prefill), `next_token_logits_buffer`,
  `extend_input_logprob_token_ids_gpu`, `is_prefill_only`, `attn_tp_sequence_sharded`, DP fields,
  `mm_input_embeds`, `multi_item_delimiter_indices`, `token_indices_to_pool`, `_original_forward_mode`.

### 4b. FA3 EXTEND metadata (`flashattention_backend.py:890-1371`) [read]
```
eager_max_k            = seq_lens_cpu.max().item()  (CPU tensor; else max_context_len)          :901-906
cache_seqlens_int32    = seq_lens.to(int32)                                                       :1184
max_seq_len_k          = eager_max_k            (only used to cut the page table)                :1185
cu_seqlens_k           = pad(cumsum(seq_lens), (1,0))                                             :1186-1188
page_table             = req_to_token[req_pool_indices, :max_seq_len_k]  (fresh gather)          :1190-1192
if any(extend_prefix_lens_cpu):                                                                   :1208-1213
    max_seq_len_q = max(extend_seq_lens_cpu); cu_seqlens_q = pad(cumsum(extend_seq_lens), (1,0))
else:                                                                                             :1214-1218
    max_seq_len_q = max(extend_seq_lens_cpu); cu_seqlens_q = cu_seqlens_k
local attention: none (Llama4 only, configs/model_config.py:2549-2550)                            :1220-1222
SWA pool (SWAKVPool, not translating):                                                            :1272-1299
    swa_out_cache_loc = translator.write_ids(fb, SLIDING_WINDOW)
                      = plan.write_ids(kind=SWA, cols=fb.kv_loc_cols) padded with the sink to len(out_cache_loc)
    swa_page_table    = token_to_kv_pool.translate_loc_from_full_to_swa(page_table).to(int32)  (a gather)
page_size > 1: strided page table (N/A at page size 1)                                            :1318-1331
self.forward_metadata = metadata                                                                  :1371
```
At run time (`forward_extend`): full layers use `page_table`, sliding layers `swa_page_table` (`:1673-1685`);
`flash_attn_with_kvcache(q fp8, paged k/v fp8, page_table, cache_seqlens, cu_seqlens_q, cu_seqlens_k_new=cu_seqlens_k,
max_seqlen_q, causal=True, window_size=(2047, 0) on sliding layers else (-1,-1))` (`:1567-1571,1789-1807`). Query
`i` of a request with `q_len` queries and `cache_seqlens = k_len` sees keys `<= k_len - q_len + i` (FA bottom-right
causal alignment [inferred, standard FA3 semantics]); `cu_seqlens_k_new` has no effect without new K/V
[inferred].

### 4c. Recipe for "first half" and "second half" as two consecutive chunks
Split at global row `h` of the pass (choose `h` a multiple of 8 so A has no SP pad rows; both `h` and `M - h` must
be `>= min_tokens` for SP, and `>= 5120` to keep lending). Let request `r` hold rows `[s_r, s_r + L_r)` with prefix
`p_r`, and `a = h - s_r` of its rows fall in A (`0 < a < L_r` when it straddles).

| Field | Half A | Half B |
|---|---|---|
| rows | `[0, h)` | `[h, M)` |
| requests | `0..r` (`bs = r + 1`) | `r..n-1` (`bs = n - r`) |
| `input_ids`, `positions`, `out_cache_loc`, `out_cache_loc_virtual` | `[:h]` | `[h:]` |
| `kv_loc_plan` | parent's | parent's |
| `kv_loc_cols` | `plan.cols_slice(parent_cols, slice(0, h))` -> `TokenSpan(0, h)` (`kv_loc_plan.py:240-260`) | `TokenSpan(h, M)` |
| `req_pool_indices(_cpu)` | `[0:r+1]` | `[r:n]` |
| `extend_seq_lens(_cpu)` | `[L_0, ..., L_{r-1}, a]` | `[L_r - a, L_{r+1}, ...]` |
| `extend_prefix_lens(_cpu)` | `[p_0, ..., p_r]` | `[p_r + a, p_{r+1}, ...]` |
| `seq_lens(_cpu)` | `[p_i + L_i]_{i<r} + [p_r + a]` | parent's `[r:n]` (unchanged) |
| `extend_num_tokens` | `h` | `M - h` |
| `global_num_token_non_padded_cpu` | `h` (or None) | `M - h` (or None) |
| FA3 `cache_seqlens_int32` | `seq_lens_A` | parent's `[r:]` |
| FA3 `cu_seqlens_q`, `max_seq_len_q` | from `extend_seq_lens_A` | from `extend_seq_lens_B` |
| FA3 `page_table`, `swa_page_table` | parent's rows `[0:r+1]` (columns cover `max_seq_len_k`) | parent's rows `[r:n]` |
| FA3 `swa_out_cache_loc` | parent's `[:h]` | parent's `[h:]` |

Typical SP pass (one request's 16K chunk, prefix `p`): A = `bs 1, ext [h], prefix [p], seq_lens [p + h]`;
B = `bs 1, ext [M - h], prefix [p + h], seq_lens [p + M]`.

Two ways to get it, both safe:
- **Build the batches with TBO's helpers** and call `init_forward_metadata` on each: `filter_batch`
  (`two_batch_overlap.py:665-879`: slices exactly the fields above, sets the `TokenSpan` cols, the child's
  `global_num_token_non_padded_cpu`, clears per-pass extras) then `derive_fields_related_to_seq_len_for_two_chunk`
  (`:601-663`: fixes A's last `extend_seq_lens`/`seq_lens`, B's first `extend_prefix_lens`, B's `extend_start_loc`).
  Do not call `prepare_raw`: it asserts the backend is a `TboAttnBackend` (`:555-558`). `filter_batch` raises on
  any non-None ForwardBatch field it does not know (`:870-877`); a DFlash target batch may carry one (test on the
  rig).
- **Slice the whole-pass metadata** (table above): no new `req_to_token` reads, no translation.

Is calling `init_forward_metadata` three times (whole, A, B) safe? **Yes for the pools [read]:** it allocates no KV
slots and mutates no pool or translator; it gathers `req_to_token`, runs cumsums and the full->SWA gather
(`swa_memory_pool.py:248-251`), memoizes the plan's SWA write ids (benign, A6), and OVERWRITES
`self.forward_metadata` (and `strided_indices` at page size > 1). Keep each returned object yourself. The
prefill "shared-read-done" fast path is not active for FA3 EXTEND (`shared_read_ends` returns UNKNOWN,
`base_attn_backend.py:195-233`; `maybe_publish_prefill_shared_read_done` returns unless PRE_REPLAY,
`srt/model_executor/runner_utils/shared_read_event.py:25-48`), so the scheduler keeps the coarse whole-forward
barrier and reading `req_to_token` later in the pass is safe.

### 4d. Where the KV is written
Per layer, inside `FlashAttentionBackend.forward_extend`, BEFORE the FA3 call, on the calling stream
(`flashattention_backend.py:1507-1549`): `token_to_kv_pool.set_kv_buffer(layer, KVWriteLoc.for_layer(fb, layer,
swa_loc=self.forward_metadata.swa_out_cache_loc), k, v, None, None)` -> `SWAKVPool.set_kv_buffer`
(`swa_memory_pool.py:253-283`):
- full layers: full sub-pool at `loc = forward_batch.out_cache_loc`;
- sliding layers: SWA sub-pool at `swa_loc = forward_metadata.swa_out_cache_loc`;
-> `MHATokenToKVPool.set_kv_buffer` (`memory_pool.py:2891-2984`): cast k/v to fp8 e4m3, view as the store dtype,
`_store_kv_layer` (store kernel), no alt stream. The fused QK-norm+KV-store path (`_fused_kv_store`) is TRTLLM-MHA
decode/verify only, so the attention call has `save_kv_cache=True` (`muse_spark.py:576-590`).
**Trap:** `KVWriteLoc.__post_init__` (`memory_pool.py:1946-1955`) silently cuts a longer `swa_loc` to its prefix,
so B must carry B's own `swa_out_cache_loc` (`[h:]`) in the metadata installed when B runs.
Ordering: A's layer-L KV write is enqueued before B's layer-L attention as long as A runs each stage first. In
lockstep (A issues E1, B issues E1, A runs attention L and issues E2, B runs attention L and issues E2, ...) B
resumes after its E1 only once A has suspended at its E2, so A's KV write for layer L is already on the stream.
If B ever got ahead of A by a stage it would read stale KV.

---

## 5. Where the outputs go, and what the merged output must be

- `MuseSpark1xModel.forward` returns `(hidden [S, 8192] bf16 still SHARDED, aux list of 5 x [S, 8192] bf16)`
  (`muse_spark.py:1514-1524`). The final norm is applied, the exit gather is NOT.
- `MuseSparkTextForCausalLM.forward` (`:1595-1626`): packs aux to `[S, 40960]` and all-gathers it to `[M, 40960]`
  (Q1) when `runs_sp(mode, len(input_ids))`, then calls the logits processor with `input_ids`, sharded hidden,
  `forward_batch`, aux.
- `LogitsProcessor.forward` (`logits_processor.py:539-665`): `maybe_exit_gather` all-gathers hidden to `[M, 8192]`
  (Q2) **keyed on `runs_sp(mode, input_ids.shape[0])`, not on `sp_active`**, and sets `sp_active` False. EXTEND
  without logprobs uses only the rows `cumsum(extend_seq_lens) - 1` (one per request) for the LM head (`:717-733`);
  with `return_logprob`, rows from `extend_logprob_start_lens_cpu` onwards (`:734-842`). `capture_hidden_mode` is
  FULL for the DFlash target prefill (`srt/speculative/dflash_worker_v2.py:2348-2353`), so `hidden_states` of the
  output = the packed aux, ALL M rows in token order (`:866-872`). `input_ids` is used only by `maybe_exit_gather`
  and the setwise/multi-item scoring paths (`:564-596`).
- DFlash worker (`dflash_worker_v2.py:2345-2422`): writes every prompt row of the aux taps into the draft KV
  (`_append_target_hidden_to_draft_kv_by_loc(target_hidden=logits_output.hidden_states, cache_loc=draft write ids
  of the pass, positions of all M rows, extend_lens)`), needs all M rows in token order; samples the bonus token
  from the last-row logits; syncs `next_token_ids` across TP.
- Per-pass captures: routed-expert capturer (R2, off by default); EPLB recorder is not called by the Muse router
  (it bypasses `topk.select_experts`) [read]; no hidden-state dumps on this path.

**Merged output required:** the logits stage must see the whole pass once, with the ORIGINAL batch: final hidden
`[M, 8192]` and aux `[M, 40960]` in token order. Each micro-batch's shards are in its own layout (rank `q` holds
rows `[q*S_X, (q+1)*S_X)` of half X), so concatenating per-rank shards is not the whole pass's layout. Simplest:
per micro-batch, all-gather its final hidden (`sp_exit_gather(h_X, num_tokens=M_X)`) and its packed aux, `cat`
A then B, set `sp_active` False, and call `logits_processor(None, hidden_full, lm_head, original_fb, aux_full)`.
Passing `input_ids=None` makes `maybe_exit_gather` a no-op (`layernorm_sp.py:551-552`); with the real `input_ids`
it would gather a second time. Same bytes as today (two half gathers instead of one). Do not run
`MuseSparkTextForCausalLM.forward` or the logits processor per micro-batch: A's "last row" of a straddling
request is not a real last token, and A's exit gather would clear `sp_active` under B.
Run the embedding (P0) once in the parent and pass `input_embeds[:h]` / `[h:]` to `MuseSpark1xModel.forward`
(it accepts `input_embeds` and then skips its own embedding, `:1499-1503`).

---

## 6. greenlet and thread affinity

- `greenlet`: **not importable** in the judge image (container `okc-serve`): `ModuleNotFoundError: No module named
  'greenlet'` (Python 3.12.16, torch 2.14.1+cu130, sglang 0.5.23). Only `jedi/third_party/typeshed/stubs/greenlet`
  exists. gevent and eventlet are absent. The host Python and `/home/ubuntu/okc-tools/.venv` lack it too. A patch
  is a source diff, so a C extension cannot ship with it [inferred].
- Alternatives: (a) baton-passing threads (stdlib); (b) an explicit stage split of `MuseSpark1xDecoderLayer.forward`
  + `_forward_experts` + `_forward_sp_experts_gathered` into generators that `yield` at E1..E6, driven like
  `execute_overlapped_operations` (`operations.py:38-71`) - no thread state issues, but the code is no longer
  "unchanged".

Thread-affine state a worker thread must re-establish [PyTorch/CUDA semantics, inferred unless noted]:
1. **Current CUDA stream** (thread-local per device; a new thread starts on the default stream). The forward runs
   under `with self.forward_stream_ctx` (`scheduler.py:1712,4671,4903,5052`) [read]. Every
   `torch.cuda.current_stream()` on this path depends on it: `_forward_experts` main (`muse_spark.py:961`),
   `_pulled_gather_matmul` (`layernorm_sp.py:497`), `count_routes` event (`muse_spark_expert_lending.py:170`),
   `_pull` (`:255`), borrowed join (`:338`), HiCache layer waits (A5), and every kernel/collective. A worker on the
   default stream would run its expert-kernel calls concurrently with the other's (X1 corruption) and its
   collectives on a different stream. Enter `torch.cuda.stream(<the scheduler thread's current stream>)`.
2. **Current device** (CUDA runtime current device is per host thread). The runner calls `set_device(gpu_id)` once
   in the scheduler thread (`model_runner.py:455`) [read]; a new thread defaults to device 0, so
   `torch.cuda.current_stream()`, `torch.cuda.Event`, `torch.cuda.Stream()`, `device="cuda"` allocations would
   target GPU 0. Call `torch.cuda.set_device(gpu_id)` in each worker.
3. **Grad / inference mode** (thread-local). The event loop is decorated `@DynamicGradMode()`
   (`scheduler.py:2025`), which is `torch.no_grad` by default (`SGLANG_ENABLE_TORCH_INFERENCE_MODE` False,
   `srt/environ.py:280`; `srt/utils/common.py:1491-1535`) [read]. Wrap the worker body in `torch.no_grad()` (or
   `torch.inference_mode()` if that env is set, else in-place ops on inference tensors raise).
4. **Autocast**: thread-local, unused on this path [read: no autocast found].
5. **ContextVars**: empty context in a new thread (G6); harmless defaults, or use `copy_context().run`.
6. **cuBLAS / cuBLASLt handles and workspaces** are per (thread, device) in PyTorch; a new thread creates a handle
   and allocates a new workspace at its first GEMM (tens of MiB, counts toward the 2 GB memory cap, and the first
   creation costs time). Warm the worker threads up at load.
7. **torch.compile'd functions on the path**: `get_masked_input_and_mask` (embedding, P0,
   `vocab_parallel_embedding.py:138`) - keep the embedding in the parent thread; `moe_sum_reduce_torch_compile` and
   friends (`fused_moe.py:404-436`) only at <= 32 tokens (not reached at SP sizes, `:159-160,1006`); the RoPE
   `_apply_rotary_emb_wrapped` (`srt/layers/rotary_embedding/base.py:161`) is not reached (RoPE is fused into
   `FusedQKNorm`, `muse_spark.py:575-585`). `BaseFusedOp.forward_torch_compile` only if a backend is forced to
   TORCH_COMPILE (`kernels/fused_op.py:409-412`). Dynamo state is per thread, compiled code is shared.
8. **`threading.local` in sglang on this path**: none. The ones that exist are in multimodal processors, HTTP
   sessions, tracing presets, disaggregation, HiCache storage and the host-pool lease state
   (grep of `threading.local`) [read].
9. **c10d**: with a strict baton only one thread issues collectives at a time and the issue order is the same on
   every rank. A worker exception must be re-raised in the scheduler thread; a rank that silently stops issuing
   collectives hangs the node until the judge's 70-minute limit.
10. **Switch cost**: futex wake + GIL handoff per switch, about 10-50 us [inferred]; 5 exchanges x 62 layers x 2
    micro-batches ~ 600-750 switches per pass, ~10-40 ms of host time per pass. Mostly hidden while the GPU queue
    is ahead, but exposed right after each H1 (the host has just drained to the histogram).

---

## 7. Hazards for two interleaved micro-batches (ranked)

| Sev | Hazard | Handling |
|---|---|---|
| 1 (silent corruption) | **FA3 `forward_metadata` (A1)** is one per backend; B would attend with A's (or the whole pass's) metadata and write its sliding KV to A's slots via the `swa_loc` prefix cut (section 4d). | Per micro-batch: build A and B metadata (TBO helpers or slicing, 4c) and **swap `backend.forward_metadata` at every switch** (or per-child backend instances + swap `forward_context._current`, G5). |
| 1 | **Pulled-gather outbox (G3)**, only with `--layernorm-sp-pull-gather`: a switch at the fence inside `_pulled_gather_matmul` lets B overwrite the single outbox before peers pull A's shard. | Never switch inside `_pulled_gather_matmul` (switch around `column_parallel_g_matmul` as one unit), or **make it per micro-batch** (second outbox, 32 MiB, own `released`), or run with the flag off. |
| 1 | **Expert-kernel scratch (X1)** if two expert-kernel calls can overlap: any second stream, or a worker thread on the wrong current stream. | Keep every expert-kernel call on the one forward stream (thread: enter the scheduler's stream). With two streams, chain the calls with events or give B its own scratch (+1.06 GB, over the memory cap with the rest). |
| 2 (wrong rows / mismatch) | **`_sp_state.num_tokens` (G1)** is overwritten by B's entry scatter and read by A's later layers. | **Swap at switch**, or use equal halves (then the value is identical). |
| 2 | **`sp_active` (G2)**: one global; a half under `min_tokens` disagrees; a per-micro-batch exit gather clears it under the other; it must be False before the DFlash draft. | Decide SP for the whole pass (split only if both halves pass `runs_sp`, and >= 5120 for lending), set once, no per-micro-batch exit gather, reset False after the merge. |
| 2 | **Eager registry views (R1)**: calling `load_batch` per micro-batch overwrites the static input buffers. | Slice the loaded ForwardBatch; never re-load. |
| 2 | **Half-batch FB fields**: missing `kv_loc_cols` (SWA write ids of the whole window), unchanged `global_num_token_non_padded_cpu`, wrong `seq_lens`/`extend_prefix_lens` for the straddling request. | Use `filter_batch` + `derive_fields_related_to_seq_len_for_two_chunk` (4c); test field coverage on the rig. |
| 2 | **Lockstep order**: B's layer-L attention must come after A's layer-L KV write; all ranks must issue the same collective order. | Fixed A-then-B alternation at every exchange, no timing-dependent scheduling. |
| 2 | **Thread-local state (section 6)**: stream, device, grad mode; exceptions in workers. | Set them in every worker; warm the threads up (cuBLAS handles) at load; propagate exceptions. |
| 3 (cost / behaviour) | No comm/compute overlap on one stream (headline 2). | Accept for a correctness-first step; overlap needs a second stream, which reopens X1, X2, X3, G3 and the release logic of G3 (all argued here by single-stream order). |
| 3 | Lending per half: threshold 5120 per half; two plans and two pulls per layer; H1 twice per layer. Expert kernel: two route-row calls per layer, each "streams a pass of each expert it touches" (`muse_spark_nvfp4_experts.py:34-37`): up to one extra 128-route weight pass per touched expert per layer [inferred: <= ~0.9 GB/rank/layer, <= ~0.3 ms at 3 TB/s]. | Measure on the rig before the judge. |
| 3 | Replica table (X5) chosen from half A's routing at the first lending pass. | No action (deterministic), or fill from the merged routes. |
| 3 | Routed-expert capturer (R2) overwrites rows. | Off on the judge [inferred]; else offset the write. |
| 4 (no action) | Shared `side_stream` (X3), lending scratch/streams (X2), pull streams (X4), lazy module caches (X6), HiCache layer waits (A5), plan memo (A6), load-time config (G4, X7). | None on one stream. |

Minimal swap set at each switch (one stream, pull-gather off or atomic): `backend.forward_metadata`,
`layernorm_sp._sp_state.num_tokens` (or equal halves), and nothing else, provided SP is decided once and the
exit gathers + logits run once on the merged output (section 5).
