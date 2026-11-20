# AUDIT PL9q30 / PL9q31 (barrier fix of the lookup apply kernel), helper audit-bar, Nov 19 20:07-20:25 UTC

**PL9q30: SUBMITTABLE.** It is PL9q26 plus one `tl.debug_barrier()`. It closes the race completely, its outputs equal
PL9q26's wherever PL9q26 is race-free, and the barrier costs nothing measurable. It is strictly safer than PL9q26.

**PL9q31: SUBMITTABLE WITH RISKS.** The race is closed the same way, the straight-line consensus block equals the rule
text, and the mechanical checks pass. The remaining risks are the ones from the PL9q27 audit: the second search's
latency at 32 users, and a shorter end-to-end ladder than q26/q30.

Line numbers below are in `research/b125/q31/tree-cand31/.../dflash.py` (q31) and `research/b125/q30/tree-cand30/...`
(q30). The q30 numbers equal q26's plus 2 after line 513.

## 1. Race analysis and barrier: CONFIRMED, CLOSED in both candidates

Compiled code: Triton 3.8.0 in the judge image, the default constants and the identity setting, bs 1 and 32, K=16,
num_warps=4. Dumps and extracted event lists are in `ptx-q26/`, `ptx-q30/` and `ptx-q31/`.

- **q26 prologue** (`ptx-q26/apply_1.ptx:47-77`):
  - every thread loads `rows[b]` and `best[row]` (`ld.global.b32`, no predicate);
  - then `@%p3 st.global.b32 best[row], -1`, where `%p3 = ((tid&31)|(tid>>5)) == 0`, so thread 0 only;
  - there is no barrier in between, so a lagging warp can read the -1. The race analysis is right.
- **q30 / q31, all 6 compiled variants**: the key loads are followed by `bar.sync 0` and only then by the tid-0
  stores. For example, `ptx-q31/apply_2.ptx`: `ld best; ld second; bar.sync 0; @tid0 st best; @tid0 st second`.
  - `bar.sync` orders memory at CTA scope (PTX: same as `membar.cta`), so no store can be observed by a load issued
    before the barrier.
  - Every thread then holds the same `key` / `key2`, and every branch up to the walk load is block-uniform.

Every cell that is both read and written (in one launch, or written by one launch and read by a later one):

| Cell | Who reads / writes | Two warps or blocks see different values? |
|---|---|---|
| `best[0,row]` (q30: `best[row]`) | `_lookup_tile` pass 1: `atomic_max` only (up to 1024 tile blocks, order-free max). Pass 2 (q31): read as `bound`, never written there. `_apply_lookup` (later launch, same stream): all 128 threads load, tid 0 stores -1 (q31:527/531/532) | Before the fix: YES, the race. After: NO (barrier). Across blocks: one block per nonzero row; rows are unique `req_pool_indices`, padding is 0. |
| `best[1,row]` (q31 `second`) | Pass 2: `atomic_max` only. Apply: loaded only if CONSENSUS (q31:529), stored -1 by tid 0 if `second` is not None (q31:534) | Same as above. In the identity setting it is only stored (never read). |
| `out[b,0..6]` (walk / proposals) | Apply: all 4 warps load it (q31:550). Only warp 0, lanes 0-6, store it (q31:573); PTX predicate `(tid&120)==0 & j!=7` (`ptx-q30/apply_1.ptx`, near the end) | Warp 0's own walk values feed its `shfl.sync` reduction for `a` before its store, so the owner decides only on values read before its own store. Warps 1-3 have NO barrier after the ROWS reduction (no `bar.sync` after the `ld.shared`, all variants). A lagging warp may read the substituted row and take another path, but it has no store and no barrier left. **Harmless; tested below (skew@walk).** |
| shared scratch (16 B, ROWS reduction) | Each warp writes its partial, `bar.sync`, all read | The only cross-warp communication. It sits before the walk load, under uniform control after the barrier. In q26 it was the damage path: a warp that read -1 exits, and the barrier is released by the exit (PTX `exit` semantics). Warp 0 then reads that warp's stale slot, so `tag` max can be nonzero and the row is left unsubstituted, or, in a non-greedy batch, a veto can be missed. |
| `history[row,*]` | Read by search, `_chain` and `_chain` for chain2. Written only by `store_lookup` / seeding in other launches (unchanged since the q26 audit) | No in-launch writer. |
| `rows`, `anchors`, `greedy`, `scores` | Read-only in all four kernels | No. |

- **`row == 0` return before the barrier is safe**: one address, never written in the launch, so all threads agree.
  The PTX branch is uniform.
- **`tl.debug_barrier()` has no hazard of its own**: it lowers to `bar.sync 0`. The only threads that return before
  it are whole blocks. Even a partial exit could not hang, because exiting threads release a barrier that waits only
  on them.

## 2. q31's straight-line consensus: PASS

- **Dummy chain at `lo + 0` when `key2 < 0`** (q31:556): the address is `ring + (pos & (W-1))`, inside the row's ring.
  - `end - lo >= 3` whenever `key >= 0`: a tile with `start = lo + 2 + ... < end` must have run. So there is no
    modulo by 0.
  - For any `key2 >= 0`, `i2 < end`.
- **The dummy result is unused**: `ids2` and `g` reach `cutoff` only through `has2` (q31:558, 561).
  - Triton's integer `//` is `arith.divsi`, which truncates (`triton/language/semantic.py:325-326`). So
    `-1 // 131072 == 0`; Python's floor would give -1.
  - `m = key // W` is the match length, in 3..16, since `0 <= i - lo <= W - 2`. Either rounding gives `has2` False.
  - `key2` is only ever -1 or >= 3W: it is initialised and reset to -1, and the atomic is taken only when `key >= 0`.
- **Equivalence with the rule text**: the PL9q27 fuzz, re-run on the tree-cand31 kernel bodies with Triton's
  truncating `//` emulated (`fuzz31.py`, `lookup_cpu.py`, output `fuzz31-1500.out`):
  - 1,500 batches, 30,413 rows (agree 3,496 / split 5,256 / none 21,661), 10,416 substituted;
  - key mismatch 0, decision mismatch 0;
  - identity at fork 0.95 / 0.5 / 0 equals cand26: 0 mismatches.
- **Compile-time guard** (q31:565) against PL9q27's runtime `fork | (CONF_LIMIT < 1.0)`:
  - Guard False means CONF >= 1, not CONSENSUS and `LIMITS[0] <= 0`. Then cutoff <= 0, fork is False, and the
    runtime guard is False too.
  - Guard True while the runtime guard would be False means fork False and CONF >= 1. Then `armed` is unchanged, the
    fork block is skipped and the result is the same store. The only extra effect is in-bounds `scores` reads.
  - So the guards are equivalent:
    - Default (CONF 0.7): True in both.
    - Identity: same as cand26's `CONF_LIMIT < 1.0 or FORK_LIMIT > 0`.
    - All cutoffs 0: armed-only in both.

## 3. Determinism evidence

- **The main thread's stress**:
  - It is a valid detector for the consensus kernel. Same moment: q31 0/72,000 (`stress8-q31.out`) against the
    unfixed q27 251/72,000 (`stress8-ctl-q27.out`). Also q27+barrier 0/7,500 against control 147/7,500 (`q29/bar-*.out`).
  - It is NOT a detector for the single-cell kernel. The q26 control is also 0 (`q29/concurrent-q26.out`). So
    `stress7-q30.out` (0/40,500) shows only that q30 does no harm.
- **My test** (`skew_test.py`; outputs `skew-q30.out`, `skew-q31.out`, `skew-q31-s300.out`, `skew-q31-s3000.out`):
  - Instrumented copies: warps 1-3 sleep (PTX `nanosleep`, 20 us) right before the key load ("key") or right before
    the walk load ("walk").
  - A per-thread probe counts threads that read a cleared key.
  - Outputs are compared with the unmodified module. The inputs are stress8-style rings at bs 4 / 32, with the default
    and identity settings.

  | Variant | q30: wrong calls, cleared-key reads | q31: wrong calls, cleared-key reads |
  |---|---|---|
  | barrier, skew@key | **0 / 3,600, 0** | **0 / 1,800, 0** |
  | barrier, skew@walk | **0 / 3,600, 0** | **0 / 1,800, 0** |
  | no barrier, skew@key (control) | 633 / 3,600, 3,110,400 (every non-owner warp) | 599 / 1,800, 3,110,400 |
  | no barrier, skew@walk (natural key race) | 1 / 3,600, 4,448 | 1 / 1,800, 2,336 |

  - Shorter skews (q31, 100 iterations per cell):
    - 300 ns: barrier 0 / 1,200 calls and 0 cleared-key reads; control 401 / 1,200 calls and 2,073,600 reads.
    - 3,000 ns: barrier 0 / 1,200 and 0 reads; control 400 / 1,200 and 2,073,600 reads.
  - The "no barrier" q30 copy has a prologue that is instruction-identical to the real PL9q26 binary up to the store
    (PTX diff against `ptx-q30-nobar-walk.ptx`).
  - In it, the race fires on its own in about 0.14% of non-owner warps and changed 1 output.
  - The main thread's stress of the real q26 binary saw 0 changed outputs in about 600k rows. The rate depends on
    conditions, but it is not zero.

## 4. Lossless / ranks / state / memory / rules: PASS for both

- **Lossless**: unchanged. The proposals only are changed, and verify and accept are untouched.
- **Ranks**: improved. The q26 and q27 audits judged the apply kernel to be load-then-store on its own cells; that
  missed the cross-warp race.
  - With the race, each TP rank decides on its own. The greedy path broadcasts nothing (default
    `SGLANG_SPEC_TP_SYNC=rng`, `environ.py:1593`; `DFLASH_ACCEPT_GREEDY` is not in the preset).
  - So a rank-local skip makes the proposals differ across ranks, which can lead to divergent accept lengths and a
    possible hang or a flagged run.
  - With the barrier the kernel is deterministic.
- **State**: both planes are still reset for every row != 0 before any early exit. The reset is now after the barrier.
- **Memory**:
  - q30: +0.
  - q31: +4 x rows B (plane 1).
  - Shared memory is 16 B per block in all variants, unchanged.
  - The barrier adds one `bar.sync` to a one-block-per-request kernel: tens of ns.
- **JIT**: the new source hash recompiles at warm-up, outside capture, as in q26 R6.
- **Mechanical checks** (`mech/`):
  - Both patches `git apply` cleanly to `git -C rig/upstream/base-wt archive HEAD python/sglang`, and the results
    are byte-identical to tree-cand30 / tree-cand31.
  - Sizes and hashes:
    - q30: 399,908 B, sha f1ebfc567293f986.
    - q31: 399,971 B, sha ae3519153e7e10f3.
  - Each has 38 files, all under `python/sglang/`; the longest added line is 120 characters.
  - The interdiff against `patch-PL9q26.diff`:
    - q30: exactly the 2 lines;
    - q31: the consensus hunks and the barrier.

## 5. Recommendation

- **PL9q30 over PL9q26: YES.**
  - Same proposals: `equiv.py` 0/5,641 rows, and my barrier variants match the reference on every call.
  - It removes a race that this audit observed: with forced skew 633/3,600 calls are wrong; natural occurrence
    0.14% of warps.
  - The race's judge-side worst case is a rank divergence.
  - Say no only if chain30 shows a hang, different ranks, or any output that differs from q26.
- **PL9q31 over PL9q30: only if chain31 is fully GREEN.** That means multi-rank ranks identical, the live or
  real-weights replay exact, and the clean-slot bs=32 consensus-minus-union at most about 250 us.
  - The pytest gives +21 us sparse and +122 us periodic. The ladder measured q27 at 237 us periodic.
  - Its gain is small, about +0.4..0.5% score: `predictions/PREDICTIONS.md` has q26 2.791 against q27 2.806, and the
    q27 audit gives -0.87% steps on spans, about +0.4%.
  - Say no if any chain31 replay differs between ranks or from the reference, or if the bs=32 cost is over about
    250 us.
