# Batch 66 job 3: experiment leftovers and stale comments in the four changed files (wt-j, 22:00 UTC)

**Files:**
- `nvfp4_experts.cuh`: 21:59, with ABCD.
- `nvfp4_experts_launch.cuh`: 18:21.
- `nvfp4_experts_routes.cuh`: 20:02.
- `ops/moe/muse_spark_nvfp4_experts.py`: 18:22.

## Leftovers of the batched-combine and far-prefetch experiments: none (V)

**No occurrence of** `COMBINE_AHEAD`, `COMBINE_BATCH`, `stage_routes` or `combine_token` in any of the four files.

**The only "prefetch" / "ahead" / "batch" hits predate the change** (all present in patch-V4's index copy):
- K:318: `cta_range`'s "runs cold ... ahead of the first weights";
- K:860: the loader's "4 slots ahead";
- K:1011: the helper's "batch of 32 candidates";
- K:1103: `load_b`'s "first try through L1 (prefetched)";
- K:2073: kernel-start `prefetch_l2(xb + o)` (V4:1996).

## Comments that no longer match the code

| Where | Text | Problem | Fix |
|---|---|---|---|
| P:3-5 (module docstring) | "a call above 1,024 tokens runs as launches of up to 8,192 local routes" | stale since route rows v2: launches hold up to 20,480 rows (`_MAX_ROWS_PER_LAUNCH`) | "... as launches of up to 20,480 local routes (one per row)" |
| K:1716-1717 (combine, ABCD) | "read from shared memory per route and per pass they were 4 LDS.128 each, 16-way bank conflicted (lane stride 64 B)" | (1) history in a comment ("they were"), which the tree's comment rules send to the commit message; (2) **inaccurate:** at a 64 B lane stride an `LDS.128` takes 16 passes instead of 4, i.e. a 4-way conflict, not 16-way | "this lane's 16 post-norm weights, in registers for the whole combine (from shared memory, a per-route LDS.128 at the 64 B lane stride takes 16 passes instead of 4)" |

**Checked and consistent:**
- The staging layout comments (K:1713 `[warp][route][2][32 lanes]`, and `stage_token`'s `[route][2][32 lanes]`) match
  `stage[r * 64 + h * 32 + lane]` (K:1762-1769, 1834).
- The `has_sent8` derivation: with x = ~w, `(x - 0x00010001) & ~x & 0x80008000` equals the helper's tested
  `(~w - 0x00010001) & w & 0x80008000`.
- "S.coff would be reloaded after every cp.async" (K:1727) states a live constraint.
- The first-route product comment (`o = cf * p + o`).
- The routes-file comments (Batch 61 / 65 reviews).
- The launcher's Doxygen.
- P:31's "route lists must fit in shared memory" (still true for the token builds' MAXM).
