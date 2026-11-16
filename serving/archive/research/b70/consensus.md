# Batch 70 job 3: the rank-consensus checker (`SGLANG_ENABLE_RANK_CONSENSUS_CHECKER`)

Read in snap-V8: `srt/utils/rank_consensus_checker.py`, `environ.py` L361, `managers/scheduler.py` L737 / L2542-2550.

## What it compares

**Event strings, in call order, from every TP rank (and PP rank).**
- **`@rank_consensus` decorator:**
  - Records "called" and "returned" events.
  - Optional selectors: `same_params=True | [names / expressions]` and `same_results=True | [...]`. Each turns the
    selected values into a `repr` payload.
  - Without selectors it checks only that every rank called the function, in the same order.
- **`assert_same(fmt, *args)`:** records any string decision directly.

**Where it is used in the tree: only in the cache layer.**
- `mem_cache/unified_radix_cache.py`: 14 decorated methods (match, insert, evict, host hit length, ...).
- `mem_cache/allocator/unified_hybrid_swa.py`: 2 methods (alloc sizes and results).

It checks nothing in the model forward. That means no lending plans, SP sizes, replica tables or graph-vs-eager
choices, unless we add `assert_same` calls.

**Mechanism.**
- The scheduler thread formats each event eagerly and puts it on a queue.
- A daemon thread (`rank_consensus_checker`) does the comparing, over dedicated **gloo** groups (one per distinct
  rank set: the TP group, plus PP if any) created at `configure()`. Each round:
  1. it all-reduces MIN of the queue length, so every rank drains the same count;
  2. it hashes the drained events (SHA-1);
  3. it all-reduces MIN and MAX of the hash bytes.
- **On a mismatch** it logs `logger.critical("Found rank divergence ... events = [...]")` and calls `os._exit(1)`:
  the scheduler process dies, and the server stops with the divergent events in the log.

## Cost

- **Disabled:** zero; the decorator returns the raw function at import.
- **Enabled, per event:** a string format and a `repr` of the selected values, plus a queue put, on the scheduler
  thread. `same_params=True` on large objects can be slow. The tree's uses select small fields.
- **Enabled, per round:** about 3 gloo all-reduces of tiny tensors, on the daemon thread. These compete for the GIL
  with the scheduler thread; expect a few percent of CPU-side scheduling time and no GPU cost. Fine for a rig chain,
  not for a judge run.

## Under graphs

- It runs entirely in CPU Python in the scheduler thread. CUDA graphs neither affect nor hide it.
- Calls placed in model code run only on eager forwards, not on graph replays. That is fine for lending and the
  replica fill, which are eager-only.
- **`assert_same` must be called from the scheduler thread.** This tree runs the forward on the scheduler thread
  (`event_loop_overlap` is single-threaded; no forward thread exists), so model-side calls are allowed.

## Rig recipe: 1 → 4-user ladder with replicas, the checker as an extra guard

Environment (with the shape repro's usual `EXTRA_ENV`):

```
SGLANG_ENABLE_RANK_CONSENSUS_CHECKER=1 RIG_LOG_REPLICAS=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_ROUTES=1
```

Flags: the candidate's flags plus `--layernorm-sp-expert-replicas 4`. Mem-fraction or `KV` as the rig needs; the pool
is pinned on the rig.

Run it as `tests/judge_shape_repro.sh <tree> --layernorm-sp-expert-replicas 4` with the environment above.

**Pass criteria:**
- no "Found rank divergence" line;
- the server is alive after the rungs;
- every rank's "rig: replicas filled ... hash" line agrees for each layer (`RIG_LOG_REPLICAS` already prints a CRC of
  the table per rank).

**What it adds over the existing chain:**
- **Out of the box:** cache and allocator agreement. A rank that evicted, matched or allocated differently would run
  a different batch and desynchronise the collectives: exactly a hang source.
- **To cover our own decisions,** add rig-only `assert_same` lines through the shim (literal edits, like the others):
  - at `plan_loans`' return: `assert_same("loans %s", loans)`;
  - in `fill` after `plan_replicas`: `assert_same("replicas %s", plan)`;
  - in the SP entry: `assert_same("sp %d", num_tokens)`.

  Each is a short string per layer or pass, and turns a silent cross-rank mismatch into a logged stop.
