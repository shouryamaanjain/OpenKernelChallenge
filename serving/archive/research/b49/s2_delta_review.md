# Batch 49 job 2: review of the snap-S1 -> snap-S2 delta (load-time hazards on the judge)

**Delta read in source (V):**
- `prepare` now ends with a one-row read of every peer table, then `lending_ops.load_kernels()`;
- `__launch_bounds__` + `static_assert` on the pack kernels;
- `plan_loans` on plain ints.

**Verdict:** no startup deadlock, ordering bug or crash path found. Two notes.

## 1. The 868 one-row peer reads at load
**Shape:** `scratch.w13[0, 0, 0].copy_(w13[0, 0, 0])` is 1,152 B from each peer's view, plus the same for w2, per
MoE layer, so 2 x 7 x 62.
- Same-device copies of a peer-mapped address: `cudaMemcpyAsync` on the current (load) stream, a P2P copy-engine
  transfer (Batch 48).

**Ordering with a peer that is still loading: safe.**
- Before the gloo `all_gather_object`, each rank calls `experts_w13_scale.tolist()`, a blocking D2H on its current
  stream. That stream has already run the layer's packing kernels.
- So when any rank leaves the gather, every peer's packed tables for this layer are finished in memory.
- A peer packing a later layer writes other allocations. Its `empty_cache()` only frees fully free segments, and
  this layer's tables stay live.
- The read is only a touch: its data is never used, and it is overwritten by the first real pull.

**Failure modes:**
- A peer that dies before the gather leaves the others in gloo until the group timeout: a startup failure, the same
  as any rank dying at load.
- A peer that dies after the gather: the importer's mapping of freed memory is undefined (docs). The read can fault.
  The error surfaces at the next synchronizing call (the next layer's `.tolist()`), so the stack may point there.
  Still a load-time crash, not a runtime one: the intent ("a broken IPC copy fails the launch") holds.

**Cost:** 868 tiny copies plus the per-mapping lazy peer-access setup. ms-scale each at worst, so under about 1-5 s
of startup (E). Startup time counts against the 90-minute limit, not the score.

**Note:** the reads run on the default stream during load, and they are asynchronous. Peer-access failures (for
example too many mappings) raise at the next sync point with an unrelated-looking stack. For a clearer failure, add
`torch.cuda.current_stream().synchronize()` after the loop: about 62 syncs at load, negligible.

## 2. `load_kernels()` under 8 concurrent ranks
- It is called once per MoE layer. `cache_once` compiles on the first call; later calls are a dict hit.
- **Concurrency is handled by the loader (V, `jit/utils/compile/loader.py:148-183`):** a per-module `flock`. The
  first rank builds; the others block on the lock, then re-check and load the published build: "one compile plus
  N-1 cache hits".
  - Publication is an atomic rename, so no torn reads.
  - The lock is dropped by the kernel if its holder dies.
- **No deadlock:** the lock is taken after layer 1's gloo gather and released before the next one. It is never held
  across a collective, and nothing collective runs inside the compile.
- **Cost:** about 7.9 s (your cold measurement) once, inside the first MoE layer's `prepare`. All 8 ranks wait about
  that long there. Startup only.
- `SGLANG_CRASH_ON_JIT_COMPILE` is not set by the judge (startup log). If it were, the compile would raise at load,
  which is still better than at runtime.

## 3. `__launch_bounds__` / `static_assert`
Compile-time only. No runtime or startup effect beyond the 7.9 s build above.

## 4. `plan_loans` on plain ints
- `counts.reshape(R, -1).tolist()`: int64 to Python int, exact. The arithmetic is unchanged.
- Your 1,200 / 1,200 identical plans confirm it.
- **No cross-rank divergence risk:** every rank computes from identical gathered counts with the same integer code
  (no floats).

## Anything else that could deadlock startup
- **The per-layer collective `prepare` (62 gloo gathers):** a rank that skips a layer's packing hook would hang the
  rest. This is still impossible on the judge's path (Batch 46: identical module trees; the hook is reached through
  `named_modules()` on every rank). S2 does not change it.
- **Gloo timeouts:** the gathers carry a few hundred bytes. A rank lagging by the JIT compile (about 8 s) is far
  within any default timeout.
- **Nothing in the delta takes a GPU-side wait on a peer:** no stream memops, no NCCL in `prepare`. So no cross-rank
  GPU deadlock is possible at load.
