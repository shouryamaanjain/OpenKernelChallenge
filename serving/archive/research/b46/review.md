# Batch 46: adversarial review of wt-g's lending with the CUDA IPC pull

**Tree:** `wt-g`, `git diff --cached 297e54fd -- python/sglang` plus `git diff` (the would-be patch-S), read on
Nov 15 at about 10:45.

**Labels:**
- V = verified in source (wt-g; torch 2.14.1 at 5c48869 in `b46/ext_torch/`; NCCL notes from Batch 45);
- R = published or secondary;
- E = estimate;
- M = measured (CPU, recorded routing).

## Short version
- **Nothing found that breaks on the judge at startup or gives silent wrong outputs in the judge configuration.**
  The judge configuration is 8 x H200, `--moe-runner-backend marlin`, default allocator, speculative decoding (so
  no weight cache), no EPLB, no CPU offload.
  - The load path is collective-safe (V). The exported blocks are never freed while serving (V).
  - `copy_` is one `cudaMemcpyAsync` on the pull stream (V).
  - The stream ordering is sound (V).
  - The scale round trip is exact (V).
- **What the rig cannot show, ranked:**
  1. **Copy engine.** A peer-source `cudaMemcpyAsync` runs on a copy engine (R, high: NVIDIA staff, and TensorRT-LLM
     DWDP uses this exact pattern). A same-GPU D2D copy (the rig, where every "peer" is the same H100) runs as an SM
     kernel.
     - So the rig's pull timing and overlap are not representative. Expect the rig to serialize the pull against the
       persistent kernel; the judge should not. Confirm once on the judge (section d).
  2. cost of 868 cross-GPU legacy IPC mappings. The open creates no peer context (R, medium-high) and no count
     limit is documented; startup time is unmeasured (section c);
  3. NVLink contention between pulls and the SP collectives;
  4. the 0.9 GB scratch and the KV it costs (it was already in wt-e).
- **One real latent bug (V):** `mask_lent_routes` silently keeps only the first two lent experts. If
  `_MAX_LENT_PER_RANK` is ever raised (job 3 says it should be), routes get computed twice and the outputs are wrong.
  Fix it before touching the constants.
- **Lending refuses `--enable-eplb`** (validator, V). It cannot stack with the Nov 16 rebalancer.
- **Job 3 (M):**
  - The current constants (4 loans, 2 per donor, 512 / 512) reach busiest / mean 1.102.
  - 8 loans with min_moved 256 and P 256 reach 1.079 (-2.1%).
  - Allowing 3 per donor (needs the mask fix) reaches 1.053-1.057 (-4.1..-4.5%).
  - P matters little (±0.5%) as long as it is not far above the true cost. Use 256.

## Job 1: what can break on the judge

### a. Is `prepare` collective-safe on every loader path the judge can take? Yes (V)
- **Judge loader:** the judge log shows "Using ModelOptModelLoader ... Model is already quantized, loading
  directly".
  - `ModelOptModelLoader.load_model` (loader.py:3814) calls `DefaultModelLoader.load_model`, then
    `load_weights_and_postprocess`.
  - That runs `load_weights_only` (the model's `load_weights` ends in `post_load_weights`), then `postprocess_weights`.
  - `postprocess_weights` calls `process_weights_after_loading` for each module of `model.named_modules()` with a
    `quant_method` (loader.py:324, 1076).
- **Same order on every rank:** the module tree is identical on all 8 ranks (EP8, 32 local experts each).
  - `use_experts_kernel` depends only on args, capability and shapes (fp4_moe.py:160).
  - So `_process_weights_for_experts_kernel` and `prepare` run once per MoE layer, in the same order on every rank.
    That makes 62 gloo `all_gather_object` calls.
- **Skips are all-rank:**
  - `postprocess_weights` returns early only in the RL reload scenario (`is_reload_scenario`: needs
    `flash_rl_initial_load_complete`), which is all-rank and not the judge's.
  - Weight-cache mode is refused together with speculative decoding (model_path_hook.py:281), so the judge cannot
    take the IPC weight-cache path.
  - Lazy or paged experts (`paged_experts_*`) are a rig-only path.
  - The DFlash draft has no expert layers.
- **`stage_module_for_post_load` wraps the hook and restores tensors afterwards** (post_load.py:109-245). On the
  judge every tensor's origin is the GPU, so:
  - new or rebound tensors go back to the same device;
  - `_copy_data_to_device` returns the same tensor (`data.device == device`);
  - the pointers `prepare` exported inside the hook stay the live storage.
  - **Latent:** with CPU offload, the hook's new tensors would be moved after `prepare` exported them, leaving
    dangling peer pointers. Reject `--cpu-offload-gb` (and any offloader) together with lending in the validator.
- **Reload paths** (`update_weights_from_disk`, restore):
  - `copy_or_rebind_param` copies in place when shape and dtype match (layers/utils/common.py:58). The data
    pointer is stable, and the re-run `prepare` re-uses the cached handles.
  - It rebinds only on a shape change, which would leave peers reading a freed block. Not on the judge; worth an
    assert in `prepare` that any existing peer list matches the current pointers.

### b. Can torch free or split the exported block while a peer has it mapped? No, in serving (V)
- **What is exported:** `IPCManager.get_handle` exports the whole `cudaMalloc` segment containing the table
  (`cuMemGetAddressRange` base plus offset, ipc.cuh:35-42 and 130-150). The packed tables are live Parameters for
  the process lifetime.
- **`empty_cache()`** in each packing hook (and anywhere else) releases only completely free segments. A segment
  holding a live block is never `cudaFree`d.
  - Other blocks of the same segment can be reused for other tensors. Peers only read the table's byte range, so
    that is harmless.
- **The real hazard is reuse, not `cudaFree`:** if a table were ever freed (rebind, model teardown), the caching
  allocator would hand its bytes to a new tensor, and peers would silently read it. Nothing in serving frees them.
  - The rebalancer would write `expert_weights()` in place, but lending refuses EPLB.
- **Exporter `cudaFree` while mapped:** undefined behaviour per the runtime docs ("Calling cudaFree on an exported
  memory region before calling cudaIpcCloseMemHandle in the importing context will result in undefined behavior";
  R, high). There is no keep-alive. It only matters at teardown (the processes exit together) or after a rebind,
  which the judge path never does.
- **IPCManager handle cache:**
  - The exporter does not cache handles across calls. `batch_get_handles` clears its pointer cache per call, with a
    comment about exactly this allocator-reuse hazard (ipc.cuh:96-103).
  - The importer caches opened handles by handle bytes (ipc.cuh:152-165). A table pair sharing a segment, or two
    layers sharing one, opens once.

### c. Cross-device `cudaIpcOpenMemHandle(..., LazyEnablePeerAccess)`: memory, limits, time
- **Probably already exercised on the judge (E; it depends on the captured all-reduce sizes falling in the pull
  algorithms' range):** custom AR v2 registers its CUDA-graph inputs through the same
  `IPCManager` / `cudaIpcOpenMemHandle` path whenever the allocator is not VMM (custom_all_reduce_v2.py:512-543).
  The judge runs AR v2 in graph mode (startup log: "All Reduce config: ... pull = True").
  - So cross-GPU legacy IPC with lazy peer access already works in every current build, and whatever per-peer setup
    it costs is already paid.
  - Lending adds mappings, not a new mechanism.
- **Mapping count and VA:** 2 tables x 62 layers x 7 peers = 868 opens per process (fewer if tables share
  segments), about 392 GB of peer VA per process.
  - Hopper's GPU VA is far larger.
  - Page tables at 2 MB granularity: about 200K PTEs, a few MB (E).
- **Startup:** 62 gloo `all_gather_object` plus 868 opens. Estimated 1-5 s (E). No published per-call latency
  exists for `cudaIpcOpenMemHandle`; two processes on the H100 can time it.
- **Web findings (R):**
  - **No context on the peer GPU from the IPC open itself** (medium-high confidence).
    - The runtime docs say it "can open handles to devices that may not be visible in the process calling the API".
    - UCX's legacy open retains only the local device's primary context, then calls
      `cuIpcOpenMemHandle(..., LAZY_ENABLE_PEER_ACCESS)`.
    - NVIDIA staff on the forum: lazy IPC "only requires peer access for the allocation for which a mem handle is
      extracted". The docs' "as if cudaDeviceEnablePeerAccess" wording was filed as misleading.
    - By contrast, `cudaDeviceEnablePeerAccess` uses the peer's primary context and slows `cudaMalloc` a lot (16x
      measured on an H100 HGX). **Do not add an explicit peer-enable** (torch's cross-device `copy_` would do one;
      the same-device view avoids it).
  - **No documented limit on the number of legacy IPC mappings** (medium). The only documented limit is 8 peer
    connections per device on non-NVSwitch systems.
    - TensorRT-LLM's DWDP reports about 928 NVLink fabric routing entries per GPU on GB200. Those are fabric handles,
      a different mechanism, but close to our 868, so watch for `cudaErrorTooManyPeers` / out-of-resources at load.
  - **Page tables:** about 1.6 MB at 2 MB pages for ~392 GB mapped (E). Not documented.

### d. `copy_` between a local tensor and the peer view (V for torch; driver evidence below)
- `tensor_from_pointer` builds a non-owning storage on the **local** device (cuda_vmm_utils.py:72-85). So
  `scratch.w13[0].copy_(peer_view)` is a same-device copy.
- **torch 2.14.1:**
  - `copy_kernel_cuda`: `copy_requires_temporaries` is false for contiguous same-dtype tensors (Copy.cu:361);
  - `copy_device_to_device`: `memcpy_eligible` (Copy.cu:274), on `getCurrentCUDAStream(src_device)`, which is the
    pull stream inside `torch.cuda.stream(scratch.pull)`;
  - `CUDACachingAllocator::memcpyAsync`: `srcDevice == dstDevice` gives `cudaMemcpyAsync(dst, src, count,
    cudaMemcpyDeviceToDevice, stream)` (CUDACachingAllocator.cpp:5166-5171).
  - **Result: one `cudaMemcpyAsync` per table, two per loan, no extra synchronization.**
- **Copy engine or SMs (R):**
  - **Peer source (the judge): copy engine** (high confidence).
    - NVIDIA staff (forum, Apr 2026): "the CUDA driver assigns copy engines to different directions (H2D, D2H, and
      P2P). Copy engines are not designed to scale to device memory bandwidth so kernels are used for D2D."
    - TensorRT-LLM DWDP does exactly this pattern (legacy IPC open, then `cudaMemcpyAsync(DeviceToDevice)` from the
      mapped pointer) and calls it "copy-engine-based cudaMemcpyAsync, which does not consume SM resources".
    - cuda-samples' p2p test uses the copy engine by default, with `--sm_copy` as the kernel option.
  - **Same-GPU D2D (the rig): an SM kernel** (medium-high confidence, same staff answer).
  - **So the rig measurement now running is not representative.**
    - On the shared H100, every "peer" is the same device. The pull is a driver copy kernel, which needs SMs that the
      persistent expert kernel holds.
    - Expect the rig to show the pull serialized with, or stalling, the main call. That would not happen on the judge.
    - Conversely, a clean overlap on the rig would be a pleasant surprise, not evidence about the judge.
  - **The judge-side check:** nsys or a per-layer event comparison. The main call's time with and without the pull
    should match within noise, and the pull should show as a peer memcpy row, not a kernel.
- **Reported pitfalls from DWDP (R; GB200, so magnitudes do not transfer):**
  - many-to-one contention at the source GPU's copy engine when several borrowers pull from one donor. Their fix:
    1 MB slices round-robin across destinations, +8%. Relevant if `_MAX_LENT_PER_RANK` rises to 3.
  - power: copies plus compute exceeded TDP and triggered clock drops. Our duty cycle is small (about 0.1 ms of pulls
    per 3-5 ms layer), so this is unlikely to matter at 1-4 pulls per layer (E).

### e. Stream and event ordering (V)
**Within a layer:**
- The pull stream waits on `released`, then runs the two copies and records `arrived`.
- The scale writes into `scratch.w13_scale[0]` are issued on the main stream before the main call, so they come after
  the previous borrowed call in stream order.
- The main stream waits on `arrived` before the borrowed call.
- `released` is re-recorded on the main stream after the borrowed call (the kernel's last launch). `index_add_` only
  touches `partial`.

**Across layers and forwards:**
- One scratch is shared by all layers (`functools.cache` by shape). Layer L+1's pull waits on the event after
  layer L's borrowed call; a layer without a borrow leaves the older event, which is still correct.
- Decode steps, CUDA-graph replays and graph capture never touch the scratch or the pull stream. Lending is off under
  capture and below 8,192 rows, above the 2,048-row prefill graphs.
- The expert kernel's own workspace (`prev_routes` / `ctrl` parity state) only needs calls serialized on a device.
  The main and borrowed calls are both on the main stream.

**Readback stream:** `.cpu()` is a blocking D2H of the `bincount` result, so the block is not reused before the
copy ends.

**Exceptions mid-pass:** if Python raises after `_pull` but before `released` is re-recorded, a later pull may
overwrite the scratch under the aborted pass's borrowed kernel. Only the discarded pass's output is affected, and
the scheduler dies on forward exceptions anyway.
- Hardening, PR-level: record `released` in a `finally`.

**No transient allocations are shared across streams:** the scratch is persistent and allocated at load, and the
peer views are non-owning.

### f. Scales (V)
- **Exact:** float32 to Python float (binary64) to float32 is exact for every finite value, signed zero and
  infinities. Denormals are kept unless flush-denormal is on (default off).
- **Same dtype and device as before:** `scale.new_tensor(list)` gives float32 on the scale's device, shape
  [8 x 32] ordered by rank then local slot. That is the physical id under the contiguous placement lending requires,
  the same as `_ship`'s `all_gather_into_tensor` result.
- It costs one blocking H2D at load per layer. Harmless.

## Job 2: PR-quality review (most important first)
1. **[must] `kernels/ops/moe/muse_spark_expert_lending.py:40`:** `(lent + [(_NO_EXPERT, 0)])[:2]` drops any third
   lent expert silently.
   - The donor would keep running those routes while the borrower runs them too: double-counted output.
   - Raise on `len(lent) > 2`, or generalise the kernel to a small array (needed for job 3's `max_lent = 3`).
     Mirror the limit next to `_MAX_LENT_PER_RANK`.
2. **[should] `muse_spark_expert_lending.py:171`:** `is_vmm_pointer` checks only `experts_w13`. Check both tables.
   - Also reject in the validator: CPU offload and offloaders (the pointers are exported inside the post-load staging
     context), `--enable-memory-saver`, and the `cudaMallocAsync` allocator backend (its pool memory has no legacy
     IPC handle).
   - Raise a clear error instead of a deep `cudaIpcGetMemHandle` failure.
3. **[should, memory] `_scratch`:** allocates full 32-expert tables, about 0.9 GB per GPU, before KV sizing, and
   only slot 0 is used.
   - The kernel's `TensorMatcher({NEXP, ...})` forces the full shape (nvfp4_experts_launch.cuh:39-41).
   - Either accept a 1-slot (or 2-slot) table in the launcher, or state the cost in the flag help.
4. **[should] Tests:** the two new registered kernels and `plan_loans` have no tests in the tree. The plan
   invariants exist only in `rig/tests/lending_plan_check.py`.
   - Add a derived-property test: mask plus pack partition every route exactly once for any split, against a torch
     reference.
   - Add the plan invariants (lend ≤ cap, host ≤ 1, busiest never rises).
5. **[should] Comments that are now stale:**
   - `_SP_LENDING_MIN_TOKENS` says lending "costs a transfer". The transfer is off the critical path now; say the
     threshold covers the host plan and readback (about 80-130 us per layer, M) plus the borrowed call.
   - `_MIN_MOVED_ROUTES`' comment "copies 28 MB" is fine, but the 28 MB is model-specific. Say "one expert's packed
     tables".
6. **[style] Keyword arguments for 2+-argument calls:**
   - `lending_ops.mask_lent_routes(ids, lent)`;
   - `read_counts(pending, readback)` and `count_routes(topk_ids, self.num_experts)` in muse_spark.py;
   - `tensor_from_pointer(pointer, nbytes, ...)`.
7. **[style] Typing:** `prepare(experts)`, `scratch_for(experts)`, `_pull(..., experts, ...)` and
   `run_experts(experts=...)` are untyped. Type `experts` as `MuseSpark1xFp4Experts` under `TYPE_CHECKING`.
8. **[style] Attributes:**
   - `experts_w13_peers` / `experts_w2_peers` are set from a different module (`prepare` writes onto the layer).
     Prefer returning them, or a `LendingTables` struct the layer holds. That follows "pass what you need" and
     "prefer stateless".
   - The same applies to the scale buffers.
9. **[ok] Rules checked:**
   - no dataclasses (msgspec `Loan`, `_Scratch`, `PendingCounts`);
   - no defensive `getattr` in the new code;
   - `.cuh` is ASCII and uses Doxygen on the exported entities;
   - the magic numbers state their origin ("Arbitrary; no measurement").
10. **[ok] Organisers' "nothing special-cased to the workload":**
    - decisions come only from the pass's own route counts;
    - the constants are generic and labelled arbitrary;
    - the feature is gated by model, kernel and flags, not by request content.
    - **Borderline:** `_SP_LENDING_MIN_TOKENS = 8192` is exactly half the judge's chunk size. Its comment says it is
      arbitrary; keep it that way, or derive it from the cost formula.

## Job 3: plan constants (M, `plan_grid.py` + log, `plan_time.py` + log)
**Setup:**
- The rule is wt-g's `plan_loans` with the constants as parameters.
- The evaluation moves the routes `row % 8 < split` really moves.
- Each borrower is charged a true extra-call cost c routes; the table is at c = 256 (about 52 us at 205 ns per route).
- 7,320 layer-passes. Without lending: 1.526.

| max_loans | max_lent | min_moved | P | c=0 | c=256 | c=512 | loans/layer | donors with ≥2 |
|---|---|---|---|---|---|---|---|---|
| **4** | **2** | **512** | **512** (current) | 1.100 | **1.102** | 1.104 | 3.77 | 0.81 |
| 4 | 2 | 256 | 256 | 1.095 | 1.098 | 1.104 | 3.95 | 0.86 |
| 6 | 2 | 256 | 256 | 1.077 | 1.079 | 1.088 | 4.97 | 1.28 |
| 8 | 2 | 256 | 256 | 1.076 | **1.079** | 1.088 | 5.01 | 1.30 |
| 8 | 2 | 128 | 128 | 1.070 | 1.077 | 1.088 | 5.64 | 1.58 |
| 6 | 3 | 256 | 256 | 1.053 | **1.057** | 1.069 | 5.06 | 1.23 |
| 8 | 3 | 256 | 256 | 1.052 | 1.056 | 1.067 | 5.12 | 1.25 |
| 8 | 3 | 128 | 128 | 1.044 | 1.053 | 1.068 | 5.81 | 1.52 |

- **Harm:** zero layers where the busiest rises, in every cell.
- **`_BORROWED_CALL_ROUTES` (P):** it only needs to be near the true cost. P = 512 against a true 128-256 loses about
  0.6%; P = 0 against a true 512 loses about 0.2%. **Use 256** until the borrowed call is timed on the judge.
- **`_MAX_LOANS`:**
  - **6 is enough:** 6 and 8 are within 0.001. Each rank still hosts at most one, so at most 7 loans are possible.
  - At 16K rows: 1.102 -> 1.079 is about -0.08 ms per layer, about -5 ms per 16K pass, about +0.5% score (E, H100
    per-route cost).
- **`_MAX_LENT_PER_RANK = 3`:** 1.102 -> 1.057, about -0.15 ms per layer (-9 ms per 16K pass, about +0.9% score,
  E).
  - It needs item 1's kernel fix.
  - It puts up to 3 pulls on one donor's NVLink egress: about 85 MB, about 0.2 ms, still hidden behind a 3 ms main
    call at 16K.
- **`_MIN_MOVED_ROUTES`:** 256 is slightly better than 512 (0.1-0.4%), and 128 better again when P is low.
- **Host cost** (M, this box's CPU): 81 us per layer now, 118 us for (8, 2, 256, 256), 133 us for (8, 3, 128, 128).
  That is 5-8 ms per pass of host time. It is hidden only while the gather keeps the GPU busy; check the per-layer
  gap on the judge before going above 6 loans.
- **By pass size** (c = 256): 16K passes 1.517 -> 1.100 now, 1.052 best; 4K-16K remainders 1.550 -> 1.106 / 1.056.
  - The ratios hold for smaller passes. With the transfer off the critical path, `_SP_LENDING_MIN_TOKENS` could drop
    toward 4,096 if the host plan stays hidden (E; measure first).

**Recommendation:**
1. Fix item 1.
2. Then use `_MAX_LOANS = 6`, `_MAX_LENT_PER_RANK = 3`, `_MIN_MOVED_ROUTES = 256`, `_BORROWED_CALL_ROUTES = 256`.
3. Without the kernel fix, use (6, 2, 256, 256): 1.079.

## Sources (web, untrusted; read by a helper agent and spot-checked only through the quotes above)
- CUDA Runtime API, device management and IPC: https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html
- CUDA Driver API, peer access: https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PEER__ACCESS.html
- NVIDIA forum, peer access and IPC: https://forums.developer.nvidia.com/t/cudamalloc-performance-issue-after-p2p-access-is-enabled/294521
- NVIDIA forum, copy engines for P2P versus kernels for D2D: https://forums.developer.nvidia.com/t/365145
- CUDA Programming Guide, multi-GPU: https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html
- TensorRT-LLM DWDP blog: https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog19_DWDP_Distributed_Weight_Data_Parallelism_for_High_Performance_LLM_Inference_on_NVL72.html
- DWDP paper: https://arxiv.org/html/2604.01621v1
- UCX cuda_ipc cache: https://github.com/openucx/ucx/blob/master/src/uct/cuda/cuda_ipc/cuda_ipc_cache.c
- NCCL p2p transport: https://github.com/NVIDIA/nccl/blob/master/src/transport/p2p.cc
