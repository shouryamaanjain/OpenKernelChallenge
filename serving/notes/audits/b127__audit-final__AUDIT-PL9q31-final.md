# AUDIT PL9q31 (final, independent), helper audit-final, Nov 19 20:59-21:20 UTC

**VERDICT: SUBMITTABLE WITH RISKS.** I found no defect that breaks losslessness, rank identity, state hygiene,
graph capture, memory or hang safety in the PL9q30 -> PL9q31 delta. The risks are about speed and one inherited
assumption (the lattice scores are bitwise identical across TP ranks). None of them is new to PL9q31 except the
second search's latency.

Line numbers: `T/dflash.py` = `research/b125/q31/tree-cand31/python/sglang/kernels/ops/speculative/dflash.py`,
`T/worker` = `.../srt/speculative/dflash_worker_v2.py` in the same tree. SASS = `research/b127/nondet/asm31/`.

## 1. What differs (proved)

- Both patches touch the same 38 files (identical `diff --git` lists). `diff patch-PL9q30.diff patch-PL9q31.diff`
  only touches the `dflash.py` hunk (`@@ -399,3 +399,222` -> `+399,248`) and one line of `dflash_worker_v2.py`, plus
  the two `index` lines of those files.
- Tree = patch: `mkpatch.sh` writes its scratch repo under `research/b127/assembler/` (inside the serving root), so I
  ran a copy with the scratch in `/tmp` (`audit-final/mkpatch_tmp.sh`, a one-line change). Results: tree-cand31 ->
  399,971 B, sha256 ae3519153e7e10f3, `cmp`-identical to `patch-PL9q31.diff`. tree-cand30 -> 399,908 B, f1ebfc567293f986,
  identical to `patch-PL9q30.diff`.
- Format: 399,971 B, under 400,000 by 29 B. 14 new files with mode 100644, 24 modified files with 100644, no mode
  change, no rename, no binary. All 94 hunks of modified files open with 3 context lines (normal `-U3`, the rebuild
  uses git's default context). Longest added line is 120 chars, no non-ASCII, every path is under `python/sglang/`,
  nothing under `model_loader`. `git apply --check` passes on a pristine `git archive` of base-wt (297e54fd) in
  `/tmp/audit31base` (38 files, +8717 / -87).

Hunks that differ (inside `dflash.py`'s single new-block hunk, plus the worker line):

| # | where (q31) | change |
|---|---|---|
| 1 | dflash.py:404-409 | header comment shortened from 14 lines to 6 (comment only) |
| 2 | :416-417 | new constants `FORK_AGREE = 0.999`, `FORK_SPLIT = 0.5` |
| 3 | :421-430 | `_lookup_tile` signature, one argument per line, plus `bound=None` |
| 4 | :440-443 | with `bound`: `limit = bound[row]`, return if `limit < 0` |
| 5 | :457-460 | key kept as a vector; with `bound`, keys `>= limit` become -1 before the max (strictly-below search) |
| 6 | (old 382) | one comment removed in `_walk_confidence` |
| 7 | :492-495 | new `_chain` helper, the same formula as q30's inline chain (`i+1 + j % (end-i)`, `& (W-1)`) |
| 8 | :519-521 | `_apply_lookup`: `FORK_LIMIT` becomes the `LIMITS` tuple, plus `second=None`, `CONSENSUS=False` |
| 9 | :528-534 | `key2 = second[row]` loaded before the barrier; `second[row] = -1` stored after it |
| 10 | :544-546 | ids through `_chain`, a refactor (same addresses as q30's lines) |
| 11 | :554-562 | consensus cutoff: `ids2`, `g`, `has2`, `cutoff = has2 ? (g > a ? .999 : .5) : .95` |
| 12 | :565-570 | the walk-confidence condition becomes constexpr (`... or CONSENSUS or LIMITS[0] > 0`, SLOTS always: q30 passed SLOTS too since 0.95 > 0); FP64 `p < cutoff` |
| 13 | :589-602, 623-625 | `substitute_lookup`: new kwargs; a second search into `best[1]` with `bound=best` (`full_like` fallback for a 1-D best); passes the LIMITS tuple, `second`, `consensus` |
| 14 | worker:809 | `lookup_best = history.new_full((2, rows), -1)`, was `(rows,)` |

With `has2` false the cutoff is 0.95 and the kernel is q30's (the fuzz identity check in audit-bar shows 0
mismatches, and so does my reading of the code).

## 2. The lookup against RULES.md

- **Lossless.** `_apply_lookup` writes only the drafter's proposals `out[b, 0..6]` (dflash.py:549, 573). Verify,
  accept (`compute_dflash_correct_drafts_and_bonus`) and the committed tokens are not in the delta. FP64 / FP32 appear
  only in gate decisions. No precision change on the target path. Inherited caveat (true for stock DFlash and q30 as
  well): proposals change the verify batch's contents, so lossless also relies on the target's per-position results
  not depending on the other rows (MoE grouping). Nothing new in q31.
- **No special-casing.** The constants are generic heuristics (dflash.py:410-417). No load, user-count, prompt or
  model identifiers anywhere in the delta. The `W = 131072` ring equals the judge's context length, but it wraps for
  longer sequences and dates from q26.
- **Skipped work.** None. Every verify still checks all 8 positions, and the delta adds work (a second search).
- **Hang.** No collective, no host sync (`.item()`, `.cpu()`), no spin or wait in any kernel. The Python branches in
  `substitute_lookup` read only metadata: `best.ndim` and the constant compare `fork_agree != fork_max` (dflash.py:597-598).
  In the SASS, every `EXIT` before a `BAR.SYNC` depends on a value that no thread changes during the launch (details in §3).
- **State between calls.** Invariant: when `substitute_lookup` is entered, `best[0,r] = best[1,r] = -1` for every r.
  - Initial value -1 (worker:809).
  - `best[0]` is written only by search 1 (atomic max, dflash.py:462) and `best[1]` only by search 2.
  - Both are reset by `_apply_lookup` for every program with `row != 0`, unconditionally after the barrier and before
    every other return (dflash.py:532-534).
  - All three launches of one call take the same `rows` / `anchors` and are always issued together: eagerly at
    worker:1642, or captured together by the tail hook at worker:785-792.
  - Row 0 is never written: all kernels return at `row == 0` first (dflash.py:433, 525), and graph padding rows are
    zero (`cuda_graph_buffer_registry.py` ZERO policy, pool row 0 reserved at `memory_pool.py:398-409`).
  - Vetoed batches: in the graph path the tag is 2 (worker:331-332, 346), and apply returns at :540, after the
    resets. In the eager path `substitute_lookup` is not called at all (worker:1639-1642, 2897).
  - A new request on the same row: `best` is already -1, and the ring is reseeded at prefill (worker:2547-2554).
  - So a stale `best[1]` cannot change a proposal. GPU test (§5): proposals equal a fresh-`best` run for every batch,
    `best` is all -1 after every eager call and after each of 300 graph replays, and a veto leaves `out` unchanged.
- **Memory.** +4*rows bytes per rank (`best` row 1, rows = request pool size + 1), under 4 KB for any pool of fewer than
  1,000 rows. No new allocation in a graph pool. One
  extra kernel node per graph. The history ring is unchanged from q30.
- **Graph capture.** No data-dependent Python branch, no allocation in the captured path. `best[1]` is a view. The
  `torch.full_like` fallback (dflash.py:600-601) runs only when `best.ndim != 2`, and the only caller passes
  `self.lookup_best` (2-D, worker:779, 809), so it is unreachable. The new specializations JIT-compile in the warm-up
  `run_once` calls before capture (the hooks run inside `run_once`, `decode_cuda_graph_runner.py:1469`).

## 3. Rank identity: every load, store and atomic (SASS of the production specialization `_apply_lookup.2`, key `(0.95, 0.999, 0.5)`, CONSENSUS True, K=16, ROWS=128, COLS=8, num_warps=4)

`_apply_lookup`:

| op (q31 line) | executed by | cell also written in this launch? |
|---|---|---|
| `rows[b]` :524 (SASS 0x080) | all 128 threads | no |
| `best[0,row]` :527 (0x130), `best[1,row]` :529 (0x180) | all 128 threads | yes, by tid 0 at :532/:534 (0x1c0/0x1d0, `@!P0`, P0 = `(tid>>5 | tid&31) != 0`), **after `BAR.SYNC` 0x1a0**. So every warp holds the pre-reset value |
| `rows[lanes]`, `greedy[lanes]` :538-539 | 128 threads, 1 lane each | no |
| tag max :540 | REDUX, STS, `BAR.SYNC` 0x3b0, LDS: **the only cross-warp reduction** | input read-only. Before it, the only EXITs are `row == 0` (0x0b0) and `key < 0` (0x1f0), both block-uniform |
| `anchors`, `history` via `_chain` (ids :546, ids2 :556) | all threads | no (the ring is written only by `store_lookup` / seeding, in other launches) |
| `walk = out[b,j]` :550 (0x920, `@P1`, j != 7) | all 4 warps | yes, at :573 |
| `scores` :481 | all threads | no |
| `out[b,j]` store :573 (0x2b00) | **warp 0, lanes 0-6 only**: predicate `(tid & 0x78) == 0 && (tid & 7) != 7` (0x2ad0-0x2af0) | yes, see (a) |

- **(a) walk load / proposal store.** After the LDS at 0x3c0 the SASS has no STS, LDS, BAR or atomic, and the only
  STG is the final one, so warps exchange no data after the tag check.
  - The stored values depend only on warp 0's own registers.
  - Warp 0's lanes all load `walk` before the `SHFL.BFLY` reduction that computes `a` (0xa20 consumes the 0x920
    load), and that reduction comes before the store.
  - A slower warp 1-3 may load `walk` after warp 0 has stored. Its `a` then differs, but it stores nothing and sends
    nothing, so it cannot change the output.
  - **Safe.**
- **(b) the 8- and 16-lane reductions and the FP64 sum.** All are warp-local:
  - `SHFL.BFLY` with xor 4/2/1 (8 lanes) or 8/4/2/1 (16 lanes); the FP64 sum is at 0x2890-0x2970.
  - The PTX has exactly 2 `bar.sync` (`_apply_lookup.2.ptx`): the debug barrier and the tag reduction.
  - The butterfly gives every lane the same bits (each pairwise add is commutative).
  - `BRA.DIV` fallbacks compute the same thing. The warp is convergent anyway, since every earlier branch is uniform.
  - An early return in one warp therefore cannot corrupt another warp's result.
- **`_lookup_tile`** (SASS `.0` / `.1`):
  - EXITs before the first barrier: `row == 0`, `start >= end`, `limit < 0`. Their inputs (`rows`, `anchors`,
    `best[0]`) are not written in the launch, so the EXITs are uniform. Later EXITs depend on shared-memory
    reductions and are uniform too.
  - The only write is a single-thread `REDG.E.MAX.S32` at the end (`.1`: 0x2630, after `@P0 EXIT` on tid != 0) into
    `best[1,row]`. The bound is read from `best[0,row]` (param 0x238), a different cell.
  - Atomic max is order-free across the up-to-1024 tile blocks.
- **Search 2 reads `best` while writing `second`, inside one graph.** The launches are search 1, then search 2, then
  apply, on one stream, so they become chained kernel nodes. The cells are disjoint, and nothing uses PDL
  (`launch_pdl` is absent). No hazard.
- Distinct batch entries have distinct pool rows (padding = 0), so programs never share a `best`, `out` or ring cell.
- Edge arithmetic:
  - `key2 = -1` gives `key2 // W` = 0 under Triton's truncation (-1 under floor). Both differ from `m >= 3`, so
    `has2` is false.
  - `key >= 0` implies `end >= lo + 3`, so `_chain`'s `j % (end - i)` never divides by 0.
  - All ring addresses are `& (W-1)` inside the row.

## 4. Flags

- The candidate's flags equal, element by element (12/12, same order), the flags of the Nov 19 scored run
  (PL9q12 at mem-fraction 0.7406 with `layernorm-sp-expert-replicas=1`). Its judge record `judge-8fe555e7.json`
  scored 2.7543, status ok, and its launch settings agree.

## 5. My own GPU test (`audit-final/edge_test.py`, output `edge_test.out`: ALL OK, 8 s, about 25 MB)

Run at the production `W = 131072` with 40 pool rows; the earlier fuzz used W <= 256:

- streams of length 1, 2, 3, 5, 40, 300, 5000, W-1, W, W+1, W+2, W+777, 2W+5 and 3W-3 (ring wrap), periodic and
  copy-span streams, and 0.2% OOV -1 cells;
- 4 padding rows (row 0) per batch.

Results:

- **Keys.** `best[0]` / `best[1]` after the two searches equal a CPU brute force for every row (4 batches of 28),
  and row 0 is untouched.
- **State.** `best` is all -1 after every eager call. Proposals equal a run on a fresh `best` (6 batches, 63 rows
  substituted). A veto (tag 2) leaves `out` unchanged and `best` reset.
- **Graph.** One captured `substitute_lookup`, replayed 300 times while cycling 6 batches through the static
  buffers, matches the eager reference bit for bit, with `best` all -1 after every replay.

## 6. Risks (none blocks)

| # | risk | likelihood | cost |
|---|---|---|---|
| R1 | Inherited from q26/q30: the gates threshold softmax values of the drafter lattice, so ranks must have **bitwise** identical `scores`. This was never measured directly on 8 ranks: the cross-rank lattice digest slot S1 did not run (STATUS 20:11). Indirect evidence: rig multi-rank runs had "ranks identical" (L2r 750 steps). q31's 0.999 cutoff sits where draft pick probabilities are probably denser, which slightly raises the exposure *if* scores ever differ by an ulp. | low (the collectives are in a fixed order; this is the same assumption q30 carries) | a check fails correctness. If it shows only in the scored run, that run is invalid |
| R2 | New: the second search's latency. At bs 32 it is +21 us (sparse history) and +191 us (periodic worst case); total 48 / 307 us per step (ladder 20:50). The step gain is -0.44% steps against union on L1. | likely a small net cost, or a wash, on periodic-heavy turns | a lower score at 32 users |
| R3 | The q31 ladder is incomplete at 21:08: real weights (aab31) and L2x32 are pending. | - | if they are not green, keep q30 |
| R4 | Size margin of 29 B under 400,000 | - | any further edit, even a comment, must be re-measured |
| R5 | The inspected SASS is for `second` *not* 16 B aligned (`*i32 ''`). Production alignment depends on the pool's row count. The barrier and the store predicate are explicit in the code, not alignment-dependent, and L2r ran the server's own specialization. | very low | - |

No defects found. Nits that affect nothing: the `full_like` fallback (dflash.py:600-601) is dead code for the
worker. `tl.store(second+row, -1)` (:533-534) is keyed on `second is not None` rather than on `CONSENSUS`, which is
harmless.

## Not verified by me

- TP8 cross-rank identity of `scores` on H200s (R1).
- The judge-scale speed of q31.
- The pending ladder rungs (real weights, L2x32).
- The 36 files that q30 and q31 share: taken from the q26 full audit, not re-read.
- The `bar.sync` memory-ordering guarantee: taken from the PTX ISA, not from hardware tests. The skew tests in
  audit-bar / nondet support it.
