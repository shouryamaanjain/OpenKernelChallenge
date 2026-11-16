# Batch 73 job 3: what the host KV tier does on the ladder, and T (no tier) per load

V = verified in snap-X10 source or a judge log; M = measured on the rig; E = estimate.

**The judge's settings:**
- `--enable-hierarchical-cache` with our `--hicache-size 80`;
- defaults `write_through` (threshold 1), `page_first` layout, `kernel` IO backend;
- no storage backend;
- device allocator `SWATokenToKVPoolAllocator` (no unified memory pool in the judge log).

## 1. What the tier does when nothing is ever evicted or reloaded

### Per prefill chunk (and per finished turn), on every rank (V)
1. **The insert queues a backup.** The batch result calls `checkpoint_kv_cache`; finished requests call
   `release_kv_cache(checkpoint=True)`. Either inserts the prefix (`checkpoint_into_tree`). Under write_through the new
   leaf is backed up at once (`_execute_kv_backup`, `unified_radix_cache.py` L1737-1762).
   - It allocates host slots in three host pools: full, SWA (only within one window of the node) and draft.
   - It queues the transfer with `flush=False`.
2. **The flush issues the copies.**
   - **Where it runs:** after `process_batch_result_*` (`scheduler.py` L5106), so after `stream_output`, and again at
     the top of the next `check_hicache_events`.
   - **Python loop:** `start_writing` merges the queue and submits through `L2TransferEngine` on its device-to-host
     stream. The page_first staged path then loops in Python over rounds of 64 tokens
     (`_WRITE_BACK_STAGING_PAGE_CHUNK`, page size 1). Each round launches one relayout kernel (64 tokens x all layers
     into a staging buffer) and one batched, run-merged D2H copy (our `staged_write_back.cuh` backport).
   - **For a 16K chunk:** about 256 rounds each for the full and draft pools, plus at most 32 for SWA. That is about 550
     kernels and 550 copies, about 14-22 ms of scheduler-thread time (E, from b56).
3. **Bytes per token per rank** (V, judge startup log host pools):
   - full KV 4,096 B;
   - draft KV about 2,560 B;
   - SWA 11,776 B, but only for the last window.
   - So about 110-135 MB per 16K chunk goes over PCIe. At about 40 GB/s that is about 3 ms on a copy engine (E).
4. **Fence.** Before submitting, the D2H stream waits on `write_fence_stream`, the forward stream
   (`cache_controller.py` L893-901). Under overlap scheduling the next chunk's forward is already enqueued, so the copies
   run one forward later, beside the chunk after it.
5. **Acks:** see the per-iteration poll below. A finished ack marks the node backed up (bookkeeping only).

**At the end of a turn:** the insert of the turn's new tokens (about 753 + 220) queues a backup of about 1K tokens.
That is about 16 rounds per pool, about 1 ms of host time.

### Per decode step / every scheduler iteration (V)
`get_next_batch_to_run` calls `_process_hicache_events` → `check_hicache_events` (`unified_radix_cache.py`
L3651-3690):
- `flush_pending_backups` (a no-op when nothing is queued);
- `_count_ready_acks`: one `event.query()` per outstanding ack;
- **one gloo all-reduce on the TP CPU group** (`_sync_hicache_ready_counts`, L3412-3470: a 4-int64 tensor of write
  acks, load acks and the write_back digest pair), every iteration on every rank;
- then `writing_check` / `loading_check` with the agreed counts.

This runs **before the next batch is scheduled**, so it is on the scheduler's critical path each iteration. Under
overlap scheduling it is hidden while the GPU is busy. It is also one more per-iteration rank rendezvous, beside the
request broadcast.

**Measured** (M, `b73/bench/gloo_ar.py`: the same 4 x int64 MIN all-reduce on a gloo group, CPU only):

| Processes | p50 | p90 | p99 |
|---|---|---|---|
| 8 | 0.93-1.0 ms | 1.0-1.2 ms | up to 4 ms |
| 2 | 0.28 ms | 0.32 ms | 0.37 ms |

- **Conditions:** this 16-core host at load about 6, with the rig server running.
- **E for the judge** (8 ranks, many more cores): about 0.3-0.6 ms per iteration.
- **Against a step:** a 1-4-request decode step takes about 6-10 ms, so this is 3-10% of the step's CPU budget. It
  costs time only where the scheduler is the bottleneck.
- **The rig A/Bs could not see it:** they ran one rank (TP1), where `_all_reduce` does nothing.

Nothing else happens per decode step. Decode tokens are inserted only when the request finishes.

### Threads, streams, memory, first-use kernels (V)
- **Threads: none.** The prefetch / backup threads start only with a storage backend (`_start_storage_threads` asserts
  `enable_storage`).
- **Streams:** two CUDA streams per rank (`L2TransferEngine` device-to-host and host-to-device). On the judge only the
  D2H stream is ever used, by the relayout kernels and copies.
- **GPU-side ordering: none for this allocator.** `set_hicache_transfer_done_event` is a no-op in the base allocator
  that `SWATokenToKVPoolAllocator` uses. Only `MultiEndedAllocator` (the unified memory pool, not used here) makes frees
  wait on copies.
- **Pinned host memory, per rank, from the judge log (b1e617ef):**
  - full pool 13,646,284 tokens = 55.9 GB;
  - SWA pool 2,046,945 tokens = 24.1 GB;
  - draft pool 34.9 GB.
  - Total 115 GB per rank, about 920 GB per node, allocated 02:04:56 → 02:05:31+: **about 35-45 s of startup**.
- **First-use kernels: none mid-run.**
  - The staged write-back and hicache JIT modules are built at startup by `can_use_write_back_jit_kernel` /
    `can_use_*` (`kernels/ops/kvcache/hicache.py`). They are in the rig's cold cache at ready
    (`jit/sm90a/sgl_kernel_jit_hicache_staged_{128,512}_4_2_1024`).
  - **But their kernels' first launch is mid-run:** the first backup, i.e. the first prefill chunk after ready.
    - Under lazy module loading, that launch is a module load on the D2H stream beside spinning NCCL / persistent
      kernels: the E69-4 mechanism.
    - V9 / X10 set `CUDA_MODULE_LOADING=EAGER` under SP, which covers it.
    - With T the D2H stream is never used at all.
- **Copy engines:** the tier's D2H copies (about 550 per chunk) and lending's CUDA IPC pulls (NVLink, about 28 MB per
  loan) are both copy-engine work. If the driver puts them on the same engine, a pull can queue behind a D2H batch (E).
  Not measured; T removes the question.

### What sits on the critical path
- **Host loop: off the first token.** The flush runs after `stream_output`, so the first token is never behind it.
  Under overlap scheduling it runs while the GPU executes the next batch. It costs time only when the scheduler is the
  bottleneck.
- **GPU work beside the forward:** about 550 tiny relayout kernels (about 64 CTAs each) per chunk land among the
  forward's kernels, and the PCIe DMA runs behind them.
  - The persistent expert kernel and the eager SP collectives can start some CTAs late while a relayout kernel holds
    SMs.
  - This is the likely main cost: the rig numbers below exceed what a hidden host loop could explain.
- **The per-iteration gloo all-reduce:** small, but it runs every iteration and before scheduling.

## 2. T's effect per load

**Rig A/Bs** (V, `rig/RESEARCH_LOG.md`):
- **Nov 13**, 20-layer rank rig, after the run-copy backport: tier off is -1.4..-1.9% of prefill time (60-80 ms per
  74K prompt, 13-18 ms per chunk).
- **Nov 15**, `tests/hicache_ab.sh snap-S2 "on off"`, one TP8 rank's shapes, 20 layers, 12 conversations x 6 turns,
  pool above the working set:
  - 74K first-turn TTFT 2,815 / 2,826 → 2,745 / 2,749 ms (**-2.6%**);
  - wall 45.6 → 43.8 s (**-3.9%**);
  - output 341.9 → 355.6 tok/s (**+4.0%**);
  - cached and new tokens equal.
  - Caveat: the rig rank carries the draft's bf16 KV, about 9.5 KB per token, so it copies more bytes per token than a
    judge rank (about 6.7 KB plus the SWA window). But the round count, and so the kernel count, is the same per token.

**Per load (E).** The prefill gain is 1.4-2.6%, applied to the prefill share of GPU time (first- plus later-turn
prefill, from the Nov 12 workload model):

| Load | Prefill share | T, low | T, high | Also |
|---|---|---|---|---|
| 1 user | 34% | +0.5% | +0.9% | ≤ +0.1%: no per-iteration all-reduce in decode |
| 4 users | 60% | +0.8% | +1.6% | |
| 16 users | 77% | +1.1% | +2.0% | |
| 32 users | 83% | +1.2% | +2.2% | |

- **Score** (geometric mean): **about +0.9..+1.7%**, before the usual rig-to-judge discount. Expect the lower half: the
  judge's per-chunk forward is 0.64 s against the rig's 0.75 s, but there are 8 ranks of copies per node.
- **Startup:** -35-45 s (no 115 GB-per-rank pinned host pools).
- **TTFT gates:** no risk. The first token does not move, and later-turn TTFT only gains while nothing is reloaded.

## 3. Without the tier at 32 users: pool about 3.3M against 2.75M live

**What happens when the pool is full** (V, `UnifiedRadixCache` / `unified_tree_core`):
- **Eviction is device-only LRU** (`radix_eviction_policy = lru`).
  - It walks unlocked leaves and deletes them (`evict_device_leaf`). Full KV and draft KV share indices and go
    together; the SWA part is tombstoned under SWA pressure.
  - It never touches locked nodes, i.e. prefixes matched by queued or running requests.
- **Which data goes first:**
  - The ladder runs on one server, so everything from the 1-, 4- and 16-user rungs is older than anything in the 32-user
    rung, and goes first: about 126 finished conversations (b56), never reused.
  - Next would be current-rung conversations idle between turns. They are unlocked from the reply until the next turn
    arrives, but they are the most recently used, so they go last.
- **Admission and decode:**
  - Prefill admission counts available plus evictable tokens and the decode reservation (`min-free-slots-delay=12`). A
    request that does not fit waits; nothing fails.
  - Decode retraction (re-queue plus re-prefill) happens only if running requests alone exceed the pool.

**Margin:** 3.3M - 2.75M = about 550K tokens, about 6 conversations of 86K.
- 2.75M is the end-of-run total (32 x (74,160 + 12 x 973)). The live peak is lower, since conversations are staggered.
- In flight: at most one 16K prefill chunk plus 32 decode reservations, about 26K.
- **So no live prefix is evicted at 32 users.** At 1, 4 and 16 users a rung's own data is at most 2.75M (16 users,
  one rep), also inside the pool.

**What could still go wrong:**
1. **A pool smaller than about 2.8M.** For example a mem-fraction slip, or replicas bought without raising the
   fraction. Then idle live conversations get evicted, and each miss re-prefills about 80K tokens: about 3.2 s of node
   time plus that turn's TTFT, against a 20-30 ms host reload with the tier.
   - **Gate:** `max_total_num_tokens` ≥ 2.8M in the startup log.
   - **Also check** that `cache_hit` stays at about 0.92 in the 32-user check JSON.
2. **SWA pool pressure** (independent of T): about 500K slots at 0.15 against a peak of about 160K. When the SWA pool
   runs out, replies come back truncated, but that is far away here.
3. **Stock is not a reference for the cache:** stock's pool is 1.89M and it reloads from host at 32 users. That is why
   the tier matters for stock and not for us.

**Verdict:** T is safe at every load while the pool holds at least about 2.8M tokens. Its gain is GPU-side interference
plus startup, not first-token latency.
