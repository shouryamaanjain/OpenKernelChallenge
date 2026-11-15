# Batch 61 job 2: re-review of the five layout kernels (wt-j, `nvfp4_experts_routes.cuh` as of 20:03 UTC)

**Scope:**
- R = `nvfp4_experts_routes.cuh`, with per-chunk `launch_counts` adds (the 20:03 version);
- the launch sequence at `nvfp4_experts_launch.cuh:167-172`;
- `_route_table_ints` at `ops/moe/muse_spark_nvfp4_experts.py:266-276`;
- the helper's record at `nvfp4_experts.cuh:1001-1007`.

**Labels:** V = traced in source; I = inferred.

## Verdict

**No wrong-value, hang or out-of-bounds bug for valid input**, i.e. distinct local ids per token, with -1 for masked
routes.

Two robustness items:
- **R1:** duplicate ids give wrong values but stay bounded.
- **R2:** the helper's record drops its "is it local" test. Unreachable today; one line restores it.

## Kernel by kernel (V)

**1. `route_counts_kernel`** (R:66-119): one block per 256-token chunk, one thread per token.
- **Mask:** `mine` is the token's local-expert mask. Ids of -1 or any non-local value fail the unsigned range test.
- **Threads past `num_tokens`:**
  - they get `local[k]` = -1, so `mine` = 0;
  - they still take part in every ballot and in the `__syncthreads` at R:96;
  - they return only after it (R:105), and no barrier follows.
  - They also run the `row_ids` = -1 loop first (R:73-74). That grid-stride loop over `num_chunks × 256` threads covers
    all `num_launches × MAXM` rows.
- **`routed[warp][e]`** is written by lane e for each e (R:83-86), so all 32 entries per warp are written before the
  barrier.
- **`start`** is the token's exclusive route prefix inside the chunk (warp scan plus the earlier warps' totals after the
  barrier).
- **`earlier`** = popc(own warp's mask & lanes below) + the full masks of the earlier warps: the route's rank among the
  chunk's routes to that expert. A token contributes at most once per expert, so its own slots never count each other.
- **`chunk_expert[chunk][e]`** = the chunk's total for expert e (warp 0, lane e, after the barrier).

**2. `route_chunks_kernel`** (R:123-150): one warp, lane e.
- **In-place update:** each group of 8 chunk totals is loaded into registers before any element of the group is
  overwritten. Each element is read once, then written with the exclusive prefix (`before`). There is no
  read-after-write hazard across groups.
- **`chunk_start`** is lane 0's running sum of the warp-reduced totals. `num_chunks` not a multiple of 8 is handled by
  the bounds tests.
- **Initial values:** `launch_tokens[l]` = `num_tokens` for every l ≤ `num_launches` (the atomicMin seed and the end
  sentinel), and `launch_counts` = 0 (the atomicAdd seed). Stream order puts them before kernel 3.

**3. `route_starts_kernel`** (R:157-202): one block per chunk.
- **Start and launch:** start = `chunk_start` + chunk-local start, launch = start / FILL, written back in place by the
  same thread that read it.
- **Ranks:** `token_rows` gets the expert's chunk prefix added per local slot, which gives the route's rank over the
  whole call.

**The atomicMin condition `start - launch·FILL < TOPK` is correct (proof).**
- Let f be the first token of launch L ≥ 1, and p its predecessor. Since p belongs to an earlier launch,
  start[p] ≤ L·FILL - 1.
- p has at most TOPK = 8 local routes, so start[f] = start[p] + routes[p] ≤ L·FILL + 7. Hence
  start[f] - L·FILL ≤ 7 < TOPK.
- So the true first token always calls atomicMin. For L = 0: token 0 has start 0.
- Every caller belongs to launch L itself, so the minimum over callers is f.
- Zero-route tokens are covered: they share their successor's start and belong to the same launch.
- Launches cannot be skipped: a start advances by ≤ 8 and FILL = 20,473.

**Launches no token opens** keep `launch_tokens` = `num_tokens` and counts 0. They sit after the last used launch, give
empty token ranges, and return early in the expert kernel.

**`launch_counts` per chunk** (R:190-200):
- `early[warp]` is the ballot of tokens in the chunk's first launch. Threads past T count as in it but have no routes.
- `in_first` / `in_chunk` come from the masks.
- A chunk spans at most two launches: 256 × 8 = 2,048 < 20,473, and a `static_assert` checks it.
- `first_launch + 1` is only touched when it holds routes, so it is a real launch < `num_launches`.
- Integer adds, so the result does not depend on order.

**4. `route_experts_kernel`** (R:205-219): one warp.
- Per launch: an inclusive prefix over experts, `expert_first` = exclusive prefix - `before`, then `before += count`.
- `before` is expert e's routes in all earlier launches, and launches are contiguous token ranges.
- So row = `expert_first` + call-wide rank is the route's position inside its expert's range in its launch.

**5. `route_rows_kernel`** (R:222-242): the same slot order and the same local test as kernels 1 and 3.
- Ranks of an expert are dense (each token adds exactly one per expert), so each launch's rows [0, count) are written
  exactly once.
- `at` < `num_launches × MAXM`.

**Table** (R:37-54): 3n·MAXM + T·(TOPK+1) + (n+1) + 2n·NEXP + chunks·(NEXP+1). This matches the carve-up and Python
(P:266-276, `_LAYOUT_CHUNK_TOKENS` = 256 mirrors `CHUNK_TOKENS`). `num_launches × MAXM` is int: fine below about 260M
tokens.

**Launch sequence** (L:167-172): chunks × 256, then 1 × 32, then chunks × 256, then 1 × 32, then chunks × 256.
`route_rows_kernel`'s grid-stride loop covers T with `chunks` blocks.

## The helper's record with npairs = `S.off[NEXP]` (V)

**`S.off[NEXP]` is final when the helper reads it.** It is written by lane 31 of warp 0 in `build_order` (K:487),
inside `warp0_schedule`. That runs before the kernel-start `__syncthreads`, and the support warps enter `helper()`
only after it.

**Restores stay complete:**
- A launch writes only rows [0, `S.off[NEXP]`) plus the dump row `SCRATCH_PAIRS`, which is never read or restored.
- The record covers exactly those rows, and `ctrl[C_PREVN + c]` stores that count.
- The next non-empty launch is on the other copy and restores them before that copy is used again.
- Empty launches return before recording or flipping parity.
- Example: a route-row call of 2 launches (c, c^1) followed by a decode call (c). The second launch restored the first's
  rows; the decode call restores the second's.
- So no later launch can leave rows un-restored, in either parity.

## Robustness items

**R1. Duplicate local ids in one token** (the op forbids them; the comment at R:60-61 states it).
- Kernel 1 builds a mask, so a duplicate counts once in `start`, in `launch_counts` and in the ranks.
- Kernels 3 and 5 still walk the slots and give both duplicate slots the same rank, hence the same row.
- Result: the two routes share a row (last writer wins), the token's row list names it twice, and the combine
  double-counts one route and loses the other: **wrong values for that token**.
- Every row of every expert range is still written exactly once (ranks stay dense), all indices stay in bounds, and
  no poll waits on an unwritten row: **no hang, no OOB**.
- Lending's -1 mask and out-of-range garbage ids are simply non-local.
- Only a router producing duplicate ids could trigger it. Optional: a debug-mode `__trap()` in kernel 1 when the
  popcount of `mine` ≠ the count of local slots.

**R2. The helper's record** (K:1004) reads `e = ids[i] - local_start` with no range test, then `S.cnt[e]` when
`e < NEXP`.
- Every row < `S.off[NEXP]` is written with a local id, so e is in [0, 32): unreachable today.
- If a count / row mismatch ever appeared (any future layout bug), a stale -1 row would give e = -1 - local_start, i.e.
  a negative shared-memory index.
- The earlier version had `le < (unsigned)NEXP ? le : NEXP`. Restore it: one line, no cost.

**P1 (performance, minor).** Kernels 1 and 3 both reload the 8 ids and rebuild the per-warp masks.
- Kernel 1 could store `routed[8][32]` per chunk (1 KB per chunk, 64 KB at 16K) for kernel 3 to read back, saving one
  pass over the ids (about 512 KB per call).
- Worth a few us at most. Only if the layout's 174 us still matters after M1 / M2.
