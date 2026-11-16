# Batch 80 job A: CE4 / CE5 delta review

**Tree:** snap-CE5 = wt-ce (`patch-CE5.diff` 983726a2e89344d4, 395,277 B). CE4 is deleted; CE5 = CE4 + the chained
all-reduce line. `sp.py` = `python/sglang/srt/layers/layernorm_sp.py`, `mm.py` = `python/sglang/srt/models/muse_spark.py`
(snap-CE5).

## CE5's load-line forms

- The per-rank load lines end "(least of 8 ranks)" and all carry the same minima.
- The judge's log view merges those lines into one line ending "(×8)".
- The late rank-0 repeat can be glued after a tqdm progress bar on the same physical line (seen in the rig's
  `sppair-tp4-e128h64-plCE4/server-a.log:219`).
- CE5 puts the late rank-0 block after the first verify-capture line of the startup log.
- CE5 adds a "TP all-reduce of … B, 64 back to back: … us each" line.

## Review of the delta

### `repeat_load_times()` at the verify forward (`mm.py:1504-1505`, `sp.py:252-257`)

**Capture and replay:** it only logs and pops a Python list, and issues no CUDA work.
- During verify-graph capture it runs once, at the first warm-up forward, and is a no-op afterwards (the list is
  empty).
- At replay no Python runs.
- On ranks 1-7 the list is always empty. No rank-dependent device work, so it cannot desynchronize ranks or captures.

**Placement:** it runs on target-verify forwards only.
- The draft model is a separate class; the decode / prefill graphs never call it.
- If verify graphs were disabled, the first verify forward would come after the first request. The lines would then
  leave the startup log, but nothing breaks.
- Under `torch.compile` tracing of the model forward, the logging call would graph-break. That is off in this
  configuration.

**Where the late lines land on the judge (M, measured on the judge's own saved logs):**
- In every judge run with prefill graphs capped at 2,048 rows (all of Nov 14-16: 2a1c4831, 407a8f9c, 724b81b5,
  a3aa8c49, b1e617ef, b85da425, da946602, e4fc66f2, fe6bf0cd), the first "Capture target verify CUDA graph begin"
  line is 17.4-19.0 KB before the cut.
- The kept tail is 24.0-24.4 KB, so the margin is 5.2-6.7 KB.
- In the older runs with prefill graphs to 16K the margin was 0-210 B. Any configuration that captures more prefill
  graphs must be rechecked.
- With T (no host tier) about 2-3 KB of host-tier lines after verify capture disappear, which only grows the margin.
- The repeated block adds ~1.1 KB after the verify-begin line, still inside.

### Per-measurement `all_gather_object` on `cpu_group` (`sp.py:237-243`)

- **Calls, in a fixed order on every rank:** 5 per process (2 SP collectives + 1 TP all-reduce + 2 SP g with the pull
  flag), from `post_load_weights` (`mm.py:1964-1981`).
- **Order there:** `warm_up_collectives` (NCCL on the device group + the gloo minima) → `_replicate_o_proj` (device-group
  all-gathers + the all-to-all probe) → `prepare_pulled_gather` (gloo handle exchange, barriers, minima).
- Lending's `prepare` handshake (gloo `all_gather_object`) runs earlier, while the weights load, also on every rank in
  layer order.
- Every condition on these paths is rank-symmetric: SP config, world size, flags. So the gloo calls pair up across
  ranks. **No finding.**

### `_chained_all_reduce_micros()` (`sp.py:313-333`)

**Same kernel as the decode graph? At 1 request, yes.**
- `tp_group.all_reduce` dispatches to custom all-reduce v2 (`distributed/parallel_state.py:746-781`, `:949-965`).
- The SM90, 8-rank config has graph thresholds (1shot_push ≤ 128 KiB, 1shot_pull ≤ 128 KiB, 2shot_pull ≤ 32 MiB,
  multicast 512 KiB-128 MiB) and eager thresholds (128 KiB, 128 KiB, 128 MiB, multicast 0-128 MiB)
  (`distributed/device_communicators/configs/custom_all_reduce_v2.py:307-311`).
- 8 × 8,192 bf16 = 131,072 B = exactly 128 KiB, so it takes **1shot_push in both eager and captured mode**.
- Push needs no graph pointer table and no eager pull-buffer staging. The same `module.all_reduce(obj, input,
  "1shot_push", …)` kernel runs (`custom_all_reduce_v2.py:456-466`).
- What differs from a graph: the eager call is out-of-place (allocates a 128 KiB output per call) and goes through
  Python dispatch per call. Neither is inside the timed device interval.
- **Caveats:**
  - The size sits on the push threshold itself: one more row would switch the algorithm.
  - It represents only 1-request decode. At 2 requests (256 KiB) the graph uses 2shot_pull with the pointer table
    while eager uses multicast. From 4 requests (512 KiB) up both use multicast 2shot_pull.
  - On the rig, custom all-reduce is disabled (PCIe-only detection), so the rig's number is NCCL's.
  - **Suggestion:** add the backend / algorithm to the line, e.g. `"... (ca 1shot_push, least of 8 ranks)"`, so a
    judge line can't be misread if the dispatch differs there.

**Is back-to-back a fair picture of a graph's chain?** It is a floor.
- In a decode graph each all-reduce follows compute that differs per rank (the decode expert imbalance, 1.6x busiest /
  mean at 1 request). So the graph's all-reduce also absorbs the slowest rank's lateness.
- Back to back, the skew is absorbed by the first call and the rest measure the synchronization + transfer latency
  alone. Read it as the all-reduce's own cost, not the decode step's collective time.

**Can the three GEMMs fail to cover the host's enqueue?**
- Three 8,192³ bf16 GEMMs are ~1.1 TFLOP each, ~1.6-1.9 ms each at the cap: ~5 ms in all.
- 64 eager calls at ~20-40 us of host time each (Python dispatch + output allocation) are ~1.3-2.6 ms. Covered with
  about 2x margin.
- A busy host at startup (8 rank processes loading) could thin that. Uncovered enqueue would show as a larger "us
  each", an overestimate.
- **Cheap guard:** record the host time of the 64 enqueues and log it next to the GEMM time. Or use 4 GEMMs.
- The zero-valued GEMMs draw less power than real data. That does not matter for the all-reduce interval.

**Transients:** `square` is 128 MiB, and each `torch.mm` returns another 128 MiB (freed and reused). That is ~256 MiB at
`post_load_weights`, before KV sizing. `get_available_gpu_memory(..., empty_cache=True)` returns it before the pool is
sized, so there is no effect on the pool or on the peak.

### Other
- The rig `RIG_LOG_PULL` counter is now at the `if _pulls_gather(...)` call site. The load loop no longer counts.
- The `empty_cache` comment is reworded.
- **Nothing else found in the delta.**
