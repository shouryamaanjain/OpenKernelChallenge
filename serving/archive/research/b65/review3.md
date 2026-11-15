# Batch 65 job 3: `route_starts_kernel` (per-chunk adds) and its launch, re-reviewed

**The version reviewed:** wt-j `nvfp4_experts_routes.cuh`, unchanged since 20:02:57 UTC (sha256 0d4890b2fd61...).
**This is the per-chunk-add rewrite, and it is the version Batch 61 reviewed** (`b61/review2.md`, kernel 3): I read it
after 20:03. The launcher (`nvfp4_experts_launch.cuh`, unchanged since 18:21) calls it at L:170:
`LaunchKernel(chunks, CHUNK_TOKENS, ...)(route_starts_kernel, ids, layout_tokens, layout_start, table)`. That is one
block of 256 threads per chunk, chunks = ceil(T / 256), after `route_chunks_kernel` and before
`route_experts_kernel` on the same stream.

Lines (R = routes.cuh): the kernel is R:157-202, the `static_assert` R:156.

**Threads past `num_tokens`** (the last chunk's tail):
- `local[k]` = -1, so `mine` = 0 (R:165-170). They take part in every `__ballot_sync` (R:171-174 and R:190) and reach
  the `__syncthreads` (R:192). There is no early return in this kernel.
- They skip the token block (R:178-189). So they write nothing per token: no `token_launch`, no atomicMin, no
  `token_rows`.
- Their `launch` stays at `first_launch` (R:177). The `early` ballot therefore counts them as "in the first launch",
  but their `routed` bits are 0, so they add nothing to `in_first` or `in_chunk`.

**The `early` ballot** (R:190-200):
- **Chunk entirely in one launch:** every lane ballots true, so `early[w]` is all ones and `in_first` = `in_chunk`.
  Only the first `atomicAdd` runs; the second is skipped by `in_chunk > in_first`.
- **Chunk straddling two launches:**
  - tokens with launch = `first_launch + 1` ballot false;
  - `in_first` counts exactly the routes of tokens in the first launch;
  - the remainder goes to `first_launch + 1`.
- A token's launch is `start / FILL`. Within a chunk, starts are non-decreasing in t, so the false lanes form a
  suffix. That does not matter anyway: the per-warp masks are ANDed bit by bit.

**`first_launch + 1` when the chunk's last tokens open a launch that no route falls in.** Take a zero-route token
whose start equals (first_launch + 1)·FILL, or later route-less tokens:
- its launch is `first_launch + 1`, it is excluded from `early`, and it has no routes;
- so `in_chunk - in_first` gets nothing from it, and if no routed token of the chunk is in that launch the second add
  is skipped.
- Its `atomicMin` (R:183, condition `start - launch·FILL` = 0 < TOPK) does set `launch_tokens[first_launch + 1]` = t.
  That launch then has tokens and no rows. The expert kernel runs it in full and writes zeros for those tokens.
  **Correct output, one wasted launch** (as noted in Batch 60). Rare: it needs a launch boundary to fall exactly
  behind the last routed token.
- **Index bound:** such a token has start ≤ n ≤ 8T - 1 when any token is route-less. So its launch is at most
  (8T - 1) / FILL < `num_launches`, and the atomicMin and add stay inside the arrays (`launch_tokens` has
  `num_launches + 1` entries; `launch_counts` has `num_launches × NEXP`).

**The `static_assert(CHUNK_TOKENS * TOPK < LAUNCH_FILL_ROWS)`** (R:156) is 2,048 < 20,473 in the route-row build.
- A chunk holds at most 2,048 routes, while a launch boundary repeats every 20,473 rows. So a chunk's tokens can lie in
  at most two consecutive launches, which is exactly what the two adds cover.
- The header is included only in the route-row build (`#if ROW_SLOTS_N == 1`, L:5-7). So the token builds' MAXM of
  1,024 never meets the assert.
- If MAXM were ever set below 2,056, the assert would fail at compile time, not silently.

**Result:** no finding beyond Batch 61's.
- Correct for valid input.
- Duplicate ids give wrong values but stay bounded (R1).
- A rare wasted launch for a route-less tail that opens a launch.
