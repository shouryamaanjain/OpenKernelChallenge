# Online EPLB: what goes wrong in practice, our tree, symptom checklist (2026-11-14)

Tags: VERIFIED = read in a fetched PR/issue body or in our tree; CLAIMED = stated by a reporter or recalled, not
re-checked; INFERRED = my reasoning.

## 1. Upstream findings

### Stall per rebalance
- VERIFIED sglang#45282 (open, 2026-10-20): "An EPLB rebalance stops serving for as long as it runs: 1.44-2.15 s
  per rebalance on a DEP2 DeepSeek-V4.1-Flash decode (GB300, MegaMoE), and 3.7-4.5 s per rebalance on the MI355X
  prefill EP8". On `--eplb-rebalance-layers-per-chunk`: "The total GPU time is unchanged, split into 40/N pauses";
  the placement is computed whole before the first chunk; the transfers wait on the current forward and the next
  forward waits on them; "The default single-chunk mode also wraps all of it in two `synchronize()` calls".
- VERIFIED sglang#43754 (open): DeepSeek-V4-Pro, MI355X EP8, rebalance every 200 passes: "stalls 3.7-4.5 s each
  time (up to 15.5 s), every 3-4 min, for ~66 s per hour". Balancedness went 0.711 -> 0.973 after the 1st rebalance
  and 0.983 after the 2nd. Freezing after K=1 or 3 rebalances kept the prefill gain "within 0.6% of unlimited".
  Adds `--eplb-max-rebalance-count` (not in our tree).
- VERIFIED vllm#38986: a sync rearrangement during profiling took 3.80 s. VERIFIED vllm#60455: a dummy
  rearrangement took 0.93 s.
- VERIFIED sglang#7956: `NCCL_P2P_DISABLE=1` cures a P2P hang but makes rebalancing "2-3x" slower.
- VERIFIED sglang#14175 (closed): temp-buffer allocation on every update, copy views, and the `mask_update` metadata
  write cost real time at `layers_per_chunk=1`. Fix proposed: reuse the buffers, assign layers directly.

### Recorder overhead
- VERIFIED sglang#18587: `per_pass`/`per_token` do a device-to-host copy on every pass (`input_ids.cpu().tolist()`,
  `topk_ids...clone().cpu()`), and their host memory has no bound. VERIFIED sglang#48403: EPLB with
  `per_pass`/`per_token` asserts at the first rebalance. Only `stat`/`stat_approx` work with EPLB.

### CUDA graphs and speculative decoding
- VERIFIED sglang#48603 / #47922: the target and draft runners share one recorder. A draft forward appends an
  EMPTY record ("a 200-entry slice held 100 target records and 100 empty draft records"). The fix enters
  `disable_this_region()` before `with_forward_pass`, and it also covers "drafts executing a `TARGET_VERIFY`
  forward".
- VERIFIED sglang#32105: the recorder pass boundary inside draft graph capture gives
  `cudaErrorStreamCaptureUnsupported`. VERIFIED sglang#34974 (open): EPLB + DSpark crashes in draft graph capture
  (`layer_idx=None`). VERIFIED vllm#60455: EPLB + MTP leads to OOM retries during the async move, then the engine
  dies.
- INFERRED from our code: graphs do not need recapture. The weights and maps are rewritten in place
  (see section 2).

### Memory transients
- VERIFIED vllm#60455: OOM retries asking for 1.29 GB with about 0.85 GiB free. VERIFIED sglang#18587: unbounded
  host records. VERIFIED vllm#22179: the async design pre-allocates the transfer buffer.

### Hangs and divergence
- VERIFIED sglang#7956: all 32 ranks stuck in `batch_isend_irecv` -> `_coalescing_manager`.
- VERIFIED sglang#30829 (merged): one `batch_isend_irecv` over hundreds of ops "can hang GPU-side". The fix chunks
  the P2P ops with `SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE` (default 32).
- VERIFIED sglang#45282: a side-stream NCCL transfer deadlocked the MoE kernels, which need the whole grid
  ("Grid sync timeout").
- VERIFIED vllm#32478 (hangs with several all2all backends), #38986 (a sync rearrange deadlocked after the first
  load-triggered rebalance; `No available shared memory broadcast block found in 60 seconds` repeated for 11 min),
  #57883 (async EPLB silently stopped: the step counter went negative forever and the server stayed healthy),
  #64485 (the window credited load to pre-commit rows), #33176 (a separate communicator avoids hangs with
  NCCL all2all).
- CLAIMED (PyTorch docs, from memory): if `batch_isend_irecv` is the first collective in a group, every rank must
  take part. In our tree this is satisfied, because the dump's `all_reduce` runs first.

## 2. Our tree (wt-next, read-only)

**Trigger**
- Each target forward ends with `on_forward_pass_end()` (model_runner.py:1897-1898), but only if
  `should_advance_eplb_counter` is true (expert_distribution.py:122-131). Under swap that means
  `_is_large_prefill`: a non-verify extend with `extend_num_tokens >= 4096` (81-91, 98-102). The threshold is
  DEFAULT_MIN_RECORDED_TOKENS (swap.py:18).
- The same filter decides what is recorded (106-108, muse_spark.py:1140-1148).
- `extend_num_tokens` excludes prefix-cache hits (INFERRED), so cached agentic turns do not count.
- The generator rebalances on counted pass N+1 (eplb_manager.py:89-94).
- Defaults: N = `eplb_rebalance_num_iterations` = 1000 (arg_groups/fields/exec_.py:924-926). The buffer size
  defaults to N (arg_groups/parallel_hook.py:816-821). The utilization threshold is 1.0, which means always
  rebalance (exec_.py:931-934).
- There is no EPLB manager on the draft worker (model_runner.py:788-798). But `with_forward_pass` wraps draft passes
  too (1855-1858). DFlash draft passes are `TARGET_VERIFY` (dflash_worker_v2.py:2640), so swap's filter excludes
  them. With min-tokens 0 they would add empty records (the #48603 bug is not fixed here).

**Logs (exact strings)**
- `[EPLBManager] system started, will rebalance per {N} iterations.` (eplb_manager.py:66-68)
- `[EPLBManager] rebalance start` (115). It is logged before the threshold check.
- `[EPLBManager] Skipped ep rebalancing: current GPU utilization X > minimum rebalance threshold Y` (235-237)
- `[EPLBManager] rebalance end time={s:.3f}s` (182-187). `time=` is printed only when `layers_per_chunk` is None.
- `Resetting ExpertDistributionRecorder...` at every dump (expert_distribution.py:366, 391-395).
- With `SGLANG_LOG_EXPERT_LOCATION_METADATA=1`: `rebalance layout before/target/diff/after` (eplb_manager.py:258-306).
- With `SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS=1`: `[ExpertLocationUpdater] ... nbytes ...`
  (expert_location_updater.py:588-620).

**Movement**
- The dump runs a world `all_reduce` of the logical counts (expert_distribution.py:1023). The first dump calls
  `empty_cache` (1019-1021).
- Swap runs on the GPU and does at most 16 swaps per layer. A swap must gain at least 2% of the mean rank load
  (swap.py:22-24, 133).
- It raises `ValueError` if redundant experts exist, and it raises AT REBALANCE TIME (swap.py:156-157).
- Only layers that changed move (eplb_manager.py:242-256). Each chunk is one `update()` call, run serially on the
  forward thread.
- Temp buffers are `empty_like` of one full layer's expert tensors. The tensors are w13, w2, both weight scales and
  both input scales (muse_spark_fp4_moe.py:554-564). The buffers are allocated on every update call
  (expert_location_updater.py:148-150).
- `batch_isend_irecv` runs on the default group in batches of 32 experts, and each batch is waited on (483-505).
  Then come `copy_` calls on the compute stream (507-515).
- The routing maps are rewritten in place with `torch.where` (expert_location.py:326-354). The dispatch info holds
  views of them (expert_location_dispatch.py:48-70). So captured graphs see the new placement without recapture.
- Only the packed-NVFP4 expert-kernel layers can move (muse_spark.py:1656-1667).

**Synchronous points**
- `synchronize()` around the whole rebalance (eplb_manager.py:120, 184).
- The world `all_reduce`, plus a `broadcast` and `.item()` when the threshold is below 1.0 (expert_distribution.py:1041-1064).
- A per-pass `reduce` when balancedness reporting is on (855).
- `bool(enough.any())` per swap round.

**Recorder cost**
- Decode cost is zero, because no capture-time hook fires below 4096 rows.
- Per large prefill pass: one `scatter_add_` per layer (643-655) and one [L,E] int32 buffer write (1003).

## 3. Symptom checklist

| Symptom | Diagnosis | Knob |
|---|---|---|
| Median metrics fine, but `ttft_p99`/max and low `tok_s_per_user_p*` tails worse than without EPLB; damage grows in high-`per_rung` (c16/c32) rungs; `tok_s_per_gpu` loss about count x `time=` / duration; log shows many `rebalance end time=` lines >= 0.3 s | stall-dominated | raise `eplb-rebalance-num-iterations` (freeze after 1-2 rebalances); `layers-per-chunk` only splits the stall (and hides `time=`) |
| No `rebalance start` line in the log tail | fewer than N+1 passes of >= 4096 uncached tokens; rebalance never triggered | lower `eplb-rebalance-num-iterations` (the buffer follows it) or `--expert-distribution-recorder-min-tokens` |
| `start` then `end time=0.0xx`, with an empty layout diff | no swap gained >= 2%; imbalance unchanged | `algorithm`, `_MIN_GAIN_PERMILLE` |
| `start` then `Skipped` | the utilization threshold blocked it | `eplb-min-rebalancing-utilization-threshold` = 1.0 |
| Rebalances too frequent, or a diluted window | min-tokens 0 or a non-swap algorithm counts decode and draft passes | `expert-distribution-recorder-buffer-size` / min-tokens |
| `start` with no `end`; later rungs missing from `per_rung`; NCCL watchdog timeout or judge timeout | hang in P2P or in the dump `all_reduce` (rank divergence in counting) | `SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE`; disable EPLB |
| Agreement fields drop after the first `end` | weights and map disagree | reproduce locally with `SGLANG_EXPERT_LOCATION_UPDATER_CANARY=1` |
| Crash with `ValueError` "does not place redundant experts" in the middle of the run | swap with `ep-num-redundant-experts > 0` | set redundant experts to 0 |
