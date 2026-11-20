# Follow-up audit: PL9p with the host KV tier dropped (`--no enable-hierarchical-cache`, no `hicache-size=80`)

Scope: only what this flag change touches. Static reading of `snap-PL9p` plus the judge JSON e9e77289 startup log.
Same read-only terms as before: no GPU, no servers, no `okc`. Paths are relative to `snap-PL9p/python/sglang/`.

## VERDICT: GO WITH RISKS

Turning the tier off is a stock, supported configuration, and the rules allow dropping the flag. The patch has no
dependence on the tier. Turning it off removes threads, per-step TP CPU collectives and a GPU wait path, without adding
any. GPU memory is the same or slightly lower. The one real risk: with the tier off, any overflow of the device KV pool
becomes a recompute instead of a host reload. That shows up as a lower `cache_hit` and later-turn TTFT spikes at
32 users, where the pool margin is about 10%.

---

## 1. What changes, and whether the patch assumes the tier

- **Tree cache class: no change.** It is `UnifiedRadixCache` (RustUnifiedTreeCore) with components FULL + SWA in both
  cases.
  - `create_unified_radix_cache`, `srt/mem_cache/registry.py:142-190`.
  - The judge log shows "Init Unified Radix Cache. Components: FULL, SWA".
  - The tier only *attaches* a controller: `cache.init_hicache(...)` plus
    `tp_worker.register_hicache_layer_transfer_counter(...)` at `registry.py:191-197`. The judge log has
    `hicache_attached=True`; with the flag off the controller is None.
  - The device allocator and the KV pools (`SWAKVPool` full + SWA, the DFlash draft device pool) are unchanged.
- **Removed with the tier off:**
  - the host pools. Judge log per rank: full 55.90 GB, SWA 24.10 GB, draft 34.93 GB, all **host** memory;
  - write-through D2H traffic: default `hicache_write_policy=write_through` (`arg_groups/fields/memory.py:121-127`);
  - the GPU write-back staging buffers, prepared only if the tier is on: `kv_cache_builder.py:76-82`; sizing at
    `mem_cache/pool_host/mha.py:96-129`;
  - the draft host pool: `kv_cache_builder.py:455-468`;
  - scheduler hooks:
    - the controller fence streams, `managers/scheduler.py:616-627`;
    - `hicache_consumer_index = ready_to_load_host_cache()` per prefill batch, `scheduler.py:4351-4355`;
    - the idle checks on ongoing write-through / load-back, `scheduler.py:5391-5395`;
  - host-tier eviction and load-back in the tree: `UnifiedRadixCache.load_back` returns False at once with no
    controller (`unified_radix_cache.py:1827`); `evict_host` is a no-op (`:1448`).
- **Validation:** `handle_hicache` returns early when the tier is off (`arg_groups/hicache_hook.py:58-69`). The judge's
  base `--hicache-size 160` is then inert; the notes also record that it was accepted with the tier off. No other
  validator rejects the combination: `kv_cache_hook.py:393` only rejects tier + `disable-radix-cache`. The Muse hook
  has no hicache references.
- **Patch dependence: none.** I grepped every added line of the diff for hicache / hierarch / host_pool /
  layer_transfer / consumer_index / write_back / tree_cache / radix: no match except the edited file itself.
  - The only tier-related edit, `kernels/jit/csrc/kvcacheio/staged_write_back.cuh`, is reached only through
    `kernels/ops/kvcache/hicache.py:688` (the host write-back). With the tier off it is dead code. It was correct
    either way.
  - The pipelined parts swap FA3 `forward_metadata` and write their own rows into the **device** KV pool. They never
    touch host pools.
  - Turning the tier off removes the per-layer host-load wait. With the tier on, that wait would also apply inside
    pipelined parts if a load-back ever happened.
  - DFlash draft KV stays a separate device pool in both cases. The "fused draft" path needs `enable_unified_memory`,
    which is off (`mem_cache/kv_cache_configurator.py:1092-1105`).
  - Lending, the memory bound, the outboxes and the expert kernel are independent of the cache tier.
  - The patch has no tokenization or prompt cache.

## 2. Correctness and the lossless rule

- **Outputs:** the forward pass computes the same mathematics. The only change is where a prefix's KV comes from when
  it was evicted from the GPU: recomputed (tier off) instead of reloaded from host (tier on). A recomputed prefix goes
  through prefill again with a different batch and chunking, so its KV can differ in the last bits from the original.
  That is a summation-order difference, the same as stock with the tier off or on a host miss. It is not lossy and it
  skips no work.
- **Eviction:**
  - Only unlocked tree nodes are evictable. Running and mid-prefill requests hold lock refs on their path
    (`inc_lock_ref` / `dec_lock_ref`, `unified_radix_cache.py:1077-1106`; eviction, `:690-760`), so a running request
    cannot lose its KV to eviction.
  - With the tier **off**, an unlocked node is freed at once.
  - With the tier **on**, a node may have to wait for its write-through. So the tier off frees memory at least as fast.
  - `evict_for_alloc` is decorated with `@rank_consensus`, so the eviction decision is the same on every rank.
- **When nothing is evictable:** the behaviour is stock, and the tier does not change it.
  - Prefill admission waits: the request stays queued.
  - Decode runs `check_decode_mem`, and if that fails, `retract_decode` (`managers/schedule_batch.py:3432-3510`):
    retracted requests are re-prefilled later.
  - Neither path errors or hangs.
- **Known stock hazard, unchanged by this flag:** SWA-pool starvation returns truncated replies. The rig showed this at
  `swa-full-tokens-ratio 0.02`; it is in the notes' prefill/KV findings. The tier adds no device SWA capacity, so
  dropping it does not change that risk.
- **RISK (performance / TTFT rule, not lossless):**
  - The pool is about 3.03M tokens against an estimated peak of 2.75M at 32 users, a margin of about 1.10x. The rig's
    no-tier pressure test was at 1.35x: 0 of 240 later turns lost cache.
  - If a peak overshoots, LRU evicts a waiting conversation's prefix. Its next turn then recomputes up to about 86K
    tokens: several seconds of TTFT instead of about 0.2 s. With the tier on, stock would reload it from host.
  - Effects to expect if that happens: a lower `cache_hit`; the judge JSON carries `expected_cache_hit` 0.92,
    though RULES.md states no cache-hit rule. Later-turn p90 TTFT goes up. And the
    TTFT <= 2x stock rule applies at each load.
  - The pool size itself does not change: the tier is sized after `max_total_num_tokens` (judge log order), and the
    staging is tiny. So the 1.10x margin is the same with or without the tier; only the cost of an overflow changes.

## 3. Hang risks

- No code waits on a host-tier thread, queue or event when the tier is off:
  - the controller is never created;
  - no layer transfer counter is registered, so attention does not wait for per-layer load events;
  - `load_back` returns False at once;
  - the scheduler's hicache branches are all behind `self.enable_hierarchical_cache` (`scheduler.py:513, 616, 4351,
    5391, 5418, 5474`).
- The tier's own cross-rank agreement on finished write-through / load-back operations goes away. That removes per-step
  CPU collectives, so there are fewer hang points.
- Nothing becomes enabled at different times on different ranks: the tree's eviction is rank-consensus, and every
  decision depends on the replicated batch.

## 4. Memory (direction of the judge's reading)

- **GPU buffers the tier allocates:** only the write-back staging, before KV sizing. Per MHA pool it is
  64 tokens x layers x 2 KV heads x 64 x 1 B, for K and for V:
  - full pool, about 16 layers: about 0.26 MB;
  - SWA pool, 46 layers: about 0.75 MB.

  Removing it changes the KV pool by a few dozen tokens: negligible.
- **Host pools:** about 115 GB of pinned **host** memory per rank (full + SWA + draft), allocated after KV sizing. This
  is not GPU memory.
  - Pinning maps that memory into each GPU's address space. Driver page-table overhead *may* appear in NVML's used
    memory; I cannot quantify it by reading.
  - Dropping the tier removes it, so the effect points down.
- **`max_total_num_tokens`:** unchanged, about 3.03M (the KV budget is measured before the host pools exist).
- **Expected judge reading:** the same as with the tier, or slightly lower; nothing points up. The per-pass memory
  bound and the rest of R1 from the main audit are unaffected. The write-through IO kernels (`hicache_io_backend=kernel`)
  also stop competing for SMs and copy engines with the pipelined pass. That is a throughput effect, not memory.

## 5. Rules

- RULES.md "Launch flags": "Add, change or drop them in `flags` ... The ones `flags` lists as fixed can't be changed."
- `--enable-hierarchical-cache` is **not** on the fixed list in `/home/ubuntu/okc-work/serving/flags`. Only
  `--hicache-storage-*` and `--enable-cache-report` are fixed. Cache reporting stays on and still reports device prefix
  hits.
- The `flags` file's syntax for dropping a judge flag is `--no name`, i.e. `--no enable-hierarchical-cache`.
- It is a stock SGLang option that changes no model code. Choosing serving flags for a deployment is not
  special-casing. Nothing in the code becomes workload-specific.

## Checks I could not do by reading
- Whether the 32-user ladder actually overflows a 3.03M pool. Conversation lengths vary and the turns are staggered;
  only a 32-user judge check answers this. Read its `cache_hit` and `ttft_later_p90_s` against the run with the tier.
- NVML accounting of pinned-host mappings.
- No judge run has ever been made without the tier. The rig ran PL9p without it (`rig/logs/chain-pl.status`, pl25-1):
  two rungs, 1 and 4 users, at rig scale, clean.
