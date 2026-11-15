# Batch 56 job 1: the host KV tier on this workload (source: snap-S2 `srt/mem_cache/`, `managers/cache_controller.py`, `kernels/jit/csrc/kvcacheio/staged_write_back.cuh`)

Labels: V = verified in source or in the judge JSON; M = measured earlier (rig); E = estimate.

## Recommendation for a Nov 17 check: `--no enable-hierarchical-cache` (and drop our `--hicache-size 80`)
- The tier never holds live data on this workload at any of the judge's KV pool sizes (section c).
- It costs about 1.5-2% of every prefill in copies (section a): M on the 20-layer rank rig, -1.4..-1.9% with the tier
  off.
- No policy in this tree removes the copy while keeping a free safety net (section b).
- **Predicted:** +0.6..+1.5% at 32 users, +0.4..+1% at 1 / 4 users. About +0.3..+0.8% score (E, with the usual
  transfer discount).
- **Gates:** no GPU memory change, `cache_hit` stays 0.92, TTFT later unchanged or lower. Startup is about 35 s
  shorter: the three host pools took 04:39:14 -> 04:39:49 in the scored run's log (V).

## (a) What a write costs, per policy (one rank, one 16,384-row chunk)
**Policies in this tree (V):** `write_through` (default), `write_through_selective`, `write_back`
(`--hicache-write-policy` choices).
- **Layouts:** `layer_first`, `page_first` (default), `page_first_direct`, `page_first_kv_split`, `page_head`.
- **IO backends:** `kernel` (default), `direct`, `kernel_ascend`.
- **The judge runs** `write_through` + `page_first` + `kernel` + the staged JIT write path, i.e. our run-copy backport.

**When it fires (V):**
- Every chunk ends with an insert of the request's prefix (`cache_unfinished_req`). Under `write_through` the new leaf
  is backed up at once (`write_through_threshold = 1`, `unified_radix_cache.py:558`;
  `_inc_hit_count_and_check`, `unified_tree_core.py:1104`).
- `HiCacheController.write()` -> `start_writing()` (`cache_controller.py:864-920`) runs on the scheduler thread right
  after the chunk's result is processed.
  - The device-to-host stream first waits for `write_fence_stream`, the forward stream (the copy may read KV a forward
    is still writing). Under overlap scheduling the copies therefore start behind the next chunk's forward and overlap
    the one after.
- Acks are polled every scheduler iteration (`writing_check`). That includes a CPU all-reduce of the ready count
  across the TP ranks (`unified_radix_cache.py:3494-3504`).

**Bytes per token per rank** (host pool sizes in the startup log, V):
- full KV 4,096 B (16 full layers x 256 B);
- draft KV about 2,560 B;
- SWA 11,776 B, but only for the nodes within one sliding window of the backed node (`swa.py:125-145`), i.e. ≤ 2,048
  tokens per write.
- **A 16K chunk: about 67 + 42 + ≤ 24 MB = 110-135 MB to host.**

**How it is copied (V, `kernels/ops/kvcache/hicache.py:410-455`, `staged_write_back.cuh:380-404`, `pool_host/base.py:30`):**
- The page_first staged path loops in Python over the write in rounds of `_WRITE_BACK_STAGING_PAGE_CHUNK = 64` pages.
  With page size 1 that is 64 tokens per round.
- Each round slices four tensors, then launches one relayout kernel (gathers 64 tokens x all layers into a staging
  buffer) and one batched / run-merged D2H copy.
- **One 16K write is 256 rounds per host pool (full and draft; SWA ≤ 32): about 550 kernel launches + 550 copies per
  chunk.**

**Cost (E, against the M total):**
- **Host:** about 25-40 us per round -> about 14-22 ms per chunk on the scheduler thread.
  - It overlaps the next chunk's forward under overlap scheduling.
  - It is serial before the first token on a request's last chunk (the insert precedes `stream_output`).
- **GPU:** about 550 tiny relayout kernels (about 64 blocks, a few us each) slot in between the forward's kernels on
  the device-to-host stream: about 2-5 ms of SM time and launch interleaving per chunk.
- **PCIe DMA:** 110-135 MB at about 40 GB/s = about 3 ms on the copy engine, overlapped.
- **Measured total (M, Nov 13, after the backport):** about 60-80 ms per 74K prompt on the 20-layer rank rig, about
  13-18 ms per chunk, i.e. -1.4..-1.9% of prefill with the tier off.
- **On the judge (E):** about the same per chunk against 641 ms, i.e. 1.5-2.5%.
  - The host loop is the same per token.
  - The DMA is 3x the rig's (62 layers vs 20), still hidden on the copy engine.

**`write_through_selective`** (threshold 2):
- A node is backed up at its second use: the insert walk of a later request that passes through it,
  `unified_tree_core.py:1373`.
- Every turn's prefix is reused by the next turn, so nearly every token is still copied, one turn later. It saves
  only each conversation's last turn: about 1%.

**`write_back`** (threshold unused, `_inc_hit_count_and_check` returns False): no copy at insert. See (b).

## (b) A copy-only-on-eviction policy, and whether the safety net is free
**`write_back` copies a node only when it is evicted, and that copy BLOCKS** (V, `unified_radix_cache.py:1028-1040`
and `writing_check(write_back=True)`, 3480-3492):
- the eviction loop submits the D->H backup;
- then synchronizes on every outstanding write ack (`ack.finish_event.synchronize()`) before demoting the node.
- The scheduler thread therefore waits for:
  - the fence (the forward in flight);
  - plus 86K tokens x about 8.4 KB = about 0.72 GB per rank per evicted conversation, about 15-30 ms of PCIe;
  - inside the allocation that triggered it.

**On this workload evictions are continuous from the 16-user rung on.**
- One server runs every rung; the 1-, 4- and 16-user rungs leave about 126 finished conversations (about 10.8M tokens)
  against a 3.0-3.6M pool.
- So each new first turn evicts about one finished conversation.
- Under `write_back` the same bytes as `write_through` move, but blocking: at the 32-user rung about 32 stalls of
  ≥ 15-30 ms (plus fence waits) inside the first wave. That is worse than today.

**No setting in this tree removes the per-token copy and keeps the safety net for free:**
- `write_through_selective`: same volume, one turn later.
- `write_back`: blocking copies at eviction.
- `--hicache-io-backend direct` with page_first: resolves to `page_first_direct`, per-page copies at page size 1. That
  is the pre-backport 445K-copies-per-prompt problem.
- `--hicache-mem-layout layer_first`: write_through through `jit_transfer_hicache_all_layer`, one zero-copy kernel per
  pool per write storing straight into pinned host memory.
  - It removes the 256-round Python loop.
  - But that kernel holds its SMs for the whole PCIe-bound write (about 3 ms per chunk). A persistent expert kernel
    launched meanwhile starts some CTAs late, and its static per-CTA schedule makes the layer wait for them.
  - Unmeasured; the protocol below includes it (config `lf`). It is the only candidate for "tier kept, loop gone".

## (c) With the tier off: what is evicted, and can a live conversation lose its prefix
**Eviction (V):**
- `UnifiedRadixCache.evict_for_alloc` walks device leaves by LRU (`radix_eviction_policy = lru`).
- It skips locked nodes: those matched by a queued or running request.
- An unbacked leaf is deleted outright (`evict_device_leaf`, `unified_tree_core.py:1789-1812`).
- The full KV and the draft KV share token indices, so they go together.
- The SWA part of a node is tombstoned separately, under SWA-pool pressure.

**Which conversations go first.**
- Everything from earlier rungs and reps was last touched before anything of the current rung, so LRU removes all of
  it first.
- A live conversation can lose its prefix only if the current rung's own conversations, live and finished, exceed the
  pool.

**32 users** (1 conversation per slot, 32 x about 86K at the end = 2.75M tokens, M):

| Tree | Full-token pool | Margin over 2.75M | Live prefix at risk? |
|---|---|---|---|
| M (0.73) | 3,604,554 (V, startup log) | +31% | no |
| S2 (scratch -0.86 GB) | about 3.43M (coordinator) | +25% | no |
| U / W (0.78) | about 3.0M (coordinator) | +9% (about 250K = about 3 conversations) | no, as long as the pool really holds ≥ about 2.8M |

- **In flight:** one prefill batch (≤ 16K) + 32 x ≤ 320 decode tokens, about 26K.
- **SWA pool:** 540,683 tokens at 0.15 (V; about 450K under U) against a peak demand of about 160K (2.7K per running
  request + 2.1K per idle conversation + one mid-chunk prompt): no tombstoning of live windows.

**16 users:** 2 conversations per slot. At most 16 live (1.38M), plus this rep's finished ones; a rep in total is
2.75M. No risk. Same at 1 and 4 users.

**What a miss would cost.**
- **Without the tier:** re-prefill of about 80K tokens = 5 chunks x 0.64 s = about 3.2 s of node time (about 2.2% of
  the 32-user wall per miss), plus that turn's TTFT.
- **With the tier:** a load-back of about 0.67 GB per rank, about 20-30 ms.
- So the tier is insurance against a pool that turns out smaller than about 2.8M tokens. Check `max_total_num_tokens`
  in the startup log of the U / W runs.

## (d) Fixed or not
**Fixed** (`serving/flags`): only `--hicache-storage-*`.

**Free:** `--enable-hierarchical-cache`, `--hicache-size`, `--hicache-ratio`, `--hicache-write-policy`,
`--hicache-io-backend`, `--hicache-mem-layout`.

**A `--no enable-hierarchical-cache` line** (CLI: `--flag 'no enable-hierarchical-cache'`; the flags file's
`--no name` form) drops the judge's switch.
- The judge's `--hicache-size 160` (or our 80) stays in argv but is inert: host pools are built only with the tier, or
  for a disaggregated decode server (`kv_cache_builder.py:228-260`, V).
- `_handle_hicache_ratio_default` still writes `hicache_ratio = 2.0` into the resolved args. Cosmetic.
- Drop our `--hicache-size 80` too, to keep the settings diff clean.
- The judge JSON's settings list should then show `enable_hierarchical_cache: true -> false`.
- The device memory gate is unchanged: the staging buffers are 64 tokens.

## (e) Rig protocol
**Script:** `research/b56/hicache_ab.sh TREE "on off lf"`.
- Run it on snap-U1 (or V3 / W), about 35-45 min; add `wb p90` for the optional rows, about 25 min more.
- **Rig:** the one-rank 20-layer `-rank32` model at TP1 (per-chunk forward about 0.75 s, close to a judge rank's
  0.64 s).
- **Flags:** chunk 16,384, prefill graphs to 2,048, `--swa-full-tokens-ratio 0.15 --min-free-slots-delay 12`, host
  tier 40 GB.
- **Pool:** capped at 1.09 x the working set (2.77M tokens for 32 x 6 turns of 74,160 + 973 per turn), the judge's U
  margin.

**Per config:**
1. `bench/later_turn_anatomy.py --contexts 74160,74160,74160 --turns 3`: warm first-turn TTFT (2nd and 3rd prompt)
   and later-turn TTFT with server stamps.
2. `agentic_load.py`, 32 conversations x 6 turns, 74,160-id first turns: wall, output throughput, failed requests.
3. Server log: totals of `#new-token` and `#cached-token` over all prefill batches.

**Pass / fail:**

| Compare | Pass | Fail |
|---|---|---|
| off vs on, warm 74K TTFT (mean of 2nd / 3rd) | off ≤ 0.99 x on (expected 0.98-0.985) | off > 0.995 x on: drop the idea |
| off vs on, 32-user wall | off ≤ 0.99 x on | off > 0.995 x on |
| off vs on, `#cached-token` total | equal within 0.1%, `#new-token` equal within 0.1% | any loss means a live prefix was evicted: the margin is not enough |
| off, failures | 0 failed requests, 0 tracebacks, output tokens equal to on | |
| lf vs on / off (optional decision) | lf within 0.3% of off: layer_first keeps the tier at no cost; prefer it | lf ≥ on: the zero-copy kernel stalls the persistent kernels as feared |
| wb (optional) | expected ≥ on; only informative | |
| p90 (optional) | measures the miss cost: extra `#new-token` x 0.04 ms per row is the judge-time price | |

**Then:** if `off` passes, use `--no enable-hierarchical-cache` on Nov 17 (one check, against the same patch's
reference).
