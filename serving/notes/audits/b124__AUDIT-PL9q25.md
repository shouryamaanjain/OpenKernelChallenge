# b124 pre-submit audit: patch-PL9q25.diff (fork gate) - Nov 19 ~16:50-17:20 UTC, read-only

Auditor: fresh Opus subagent. Subject: `patch-PL9q25.diff` (399,681 B, sha256 18f14c6b9b8a5141...), tree
`research/b119/tree-cand25`. Line numbers are in
`research/b119/tree-cand25/python/sglang/kernels/ops/speculative/dflash.py` unless stated otherwise.

## Verdict: SUBMITTABLE

No FAIL. Two cosmetic CONCERNs about comments (Q6). One risk note (Q7/R1): the fork gate substitutes about 3x more
often than the armed gate, which scales the existing rounding-level exposure but adds no new channel.

| Q | Verdict | One line |
|---|---|---|
| 1 Diff scope and form | PASS | Only dflash.py differs. The patch applied to a pristine base reproduces tree-cand25 file by file. 399,681 B, ASCII, longest added line 120, 38 files all under python/sglang/, nothing under srt/model_loader/. |
| 2 Semantics | PASS | Matches the stated semantics and div_rule `rule_gate() OR rule_div(5,1,0.95,"eff")`. 0 mismatches in 3000 interpreter trials against a float64 reference (see the Q2 evidence). |
| 3 Lossless | PASS | Only `best[row]` (513) and `out[b, 0..6]` (553) are written. No other file changed, so no new consumer. |
| 4 Rank agreement | PASS | Deterministic, a pure function of inputs that are already rank-identical. Same kind as the armed gate. |
| 5 Workload neutrality | PASS (with a counter-argument) | Fixed constants applied to every request. No load or workload branch. |
| 6 Comment | CONCERN (cosmetic) | Line 546's sentence is literally wrong ("logits ... on opposite sides of 0.95"), and "the reference" is undefined in-tree. Line 415's "the walk's pick ... is below FORK_MAX" omits "probability". |
| 7 Crash/hang | PASS | No collectives, no waits, no allocation. Tuple return, scalar-condition `tl.where`, FP64 exp and graph capture with fork_max=0.95 are all exercised by the 46 tests in the judge image. |

## Q1 Diff scope

- `diff -rq research/b119/tree-cand23 research/b119/tree-cand25 -x __pycache__` lists only
  `python/sglang/kernels/ops/speculative/dflash.py`.
- I made a pristine copy of base 297e54fd (`git archive`) in `research/b124/base` and ran `git apply patch-PL9q25.diff`.
  It applied cleanly. Comparing that tree with `research/b119/tree-cand25`, with `diff -rq` excluding
  `__pycache__` and `.git`, gives an empty result over the whole tree, not only `python/sglang`.
- I split both patches per file. Only the dflash.py section differs from patch-PL9q23.diff, and the two file lists are
  identical.
- Form:
  - size 399,681 <= 400,000 (319 B of margin)
  - pure ASCII
  - the longest added line is 120 characters
  - 38 files, all under `python/sglang/` with `.py` / `.cuh` extensions
  - none under `srt/model_loader/`
  - no binary, rename, mode or delete entries
  - the context is the normal 3 lines (the dflash hunk header is `@@ -399,3 +399,219 @@`), so this is not a -U1 diff

## Q2 Semantics (line by line)

### Early returns and the `best` reset

- 509-511: `row == 0` returns before `best` or `out` is read. `_lookup_tile` (430-432) never writes `best[0]` either.
- 512-513: load `key`, then immediately store -1. Every later return comes after the reset, so `best[row]` is reset on
  every path that read it. The tests assert `(best == -1).all()` after every call.
- 514: `key < 0` returns (no match). `_lookup_tile` only ever writes `length >= 3`, so m is in 3..16 below.
- 516-520: any active lane (row id != 0) with tag != 1 returns. Padded lanes load `other=1`.
- 527-530: the chain is read, and a negative id in slots 0..6 returns.
- 531-533: the walk is read, and `a` = first j < 7 with `ids != walk`, else 7.
- 534-538: m and the precondition. The block returns if `a == 7` or if neither `m >= N_MIN` nor (FORK_LIMIT > 0 and
  `m + a >= FORK_MIN`) holds.
- 539-552: the gates.
- 553: the store.

All the listed cases match the stated order and conditions.

### What `out` holds when the kernel runs

**Graph path.** The capture hooks run in list order inside the captured region (`decode_cuda_graph_runner.py:1469-1470`).
- The sampler hook was appended first (`dflash_worker_v2.py:858-860`). It runs `_SelectorDraftSampler.__call__`, which
  writes `self.out[: tokens.numel()]` (`dflash_worker_v2.py:311`) with `tokens` of shape (graph_bs, 7). Every row
  b < bs is therefore overwritten in every replay before `_capture_lookup` (`:785-792`, appended at `:862-864`) reads
  `out[: bs*7]`.
- Padded lanes have req_pool_idx 0 (`cuda_graph_buffer_registry.py:603`, ZERO), so they return at 510 before `out` is
  read.

**Eager path.** `_propose_selector_block` (`:1632-1642`) passes the `tokens` it has just computed.

So `a` is always computed against this step's walk. A stale `out` row is unreachable.

### `_walk_confidence` (458-482)

- The loop length is `SLOTS if FORK_LIMIT > 0 else STEPS` (541). With fork on it walks all 7 slots along the stock
  path: first NaN, else first max, starting from parent 0. These are the same rows the stock walk reads.
- `if slot < STEPS` is a compile-time branch (static_range). The confidence product uses the identical op sequence to
  PL9q23 (`div_rn(1, sum(exp(x - peak)))`).
- `fork_scores = tl.where(slot == fork_slot, x, fork_scores)` broadcasts a scalar condition over [K]. It takes row a
  exactly once, because a is in 0..6 here and 7 returned at 537.

### Fork probability (548-550)

- `p = 1 / sum(exp(z - max z))` in FP64 is the T=1 probability of the max element, which is the walk's pick.
- NaN or +inf in the row gives NaN, so `NaN < 0.95` is false. A row that is all -inf gives NaN, so the gate is false. A
  partly -inf row is well defined. This is the same as the numpy reference and as `walk_probabilities` in the tests.

### Why FP64

The tests (`ASTRA_NOTES/test_lookup.py:909-916, 948-953`) construct logit gaps one FP32 ulp apart, around log(19). Their
exact probabilities lie on opposite sides of 0.95 but round to the same FP32 value. FP64 makes the decision agree with
the float64 offline rule at the threshold. It is not needed for losslessness: the gate only chooses proposals.

FP64 is higher precision, never lower, so it is allowed. Every CUDA GPU has FP64, at a reduced rate on consumer parts.
The kernel only runs on CUDA (`dflash_worker_v2.py:796-801`: selector drafter, block > 1, `is_cuda()`,
`SGLANG_OPT_DFLASH_LOOKUP`, default True at `environ.py:1578`). ROCm and other platforms never compile it, so it cannot
break other GPUs.

### Integers and `fork_max=0.0`

- `key <= 16*2^17 + 2^17 - 1`, which is int32-safe. `key // WIDTH` runs on key >= 0 only, so floor and trunc agree.
  `m + a <= 23`. There is no overflow.
- `fork_max=0.0` makes `FORK_LIMIT > 0` constexpr False, so fork is False. The loop then runs STEPS slots, the
  confidence is bit-identical, and `armed` is the PL9q23 test.
- The only behavioural difference from PL9q23 is that a chain equal to the walk on all 7 slots now returns instead of
  rewriting identical values. The outputs are equal.

**Evidence.** `research/b124/interp_equiv.py` runs on the CPU under the Triton interpreter in the judge image, with no
GPU. Each trial draws random rings, padding lanes, non-greedy tags, OOV -1 cells, random agreement prefixes, n_min in
{3,5,12}, conf in {0.3,0.7,0.95,1.0}, fork_min in {3,5,9} and fork_max in {0.5,0.95,0.99}. It covered 3000 trials and 15,285 live rows,
with 2,533 armed substitutions and 4,545 union substitutions, 2,012 of them fork-only. It found 0 bitwise mismatches
between PL9q23 and PL9q25(fork_max=0) on `out` and `best`, and 0 mismatches between PL9q25 and a float64 numpy union
reference. Results are in `research/b124/interp_equiv.log`.

The unit tests (`research/b124/unit_tests.log`): 46 passed in the judge image on the H100. They include
`test_union_kernel[cuda]` against `union_reference`, the FP32-tie boundary cases, nan/+inf/-inf at the fork, and CUDA
graph replay with fork_max in {0, 0.95}.

## Q3 Lossless

- Stores in `_apply_lookup`: only `best + row` (513) and `proposal` = `out[b, 0..6]` (553, masked j < 7).
- `_walk_confidence` only loads. `_lookup_tile` and `store_lookup` are unchanged.
- Only dflash.py changed. `substitute_lookup`'s signature gained two keyword arguments with defaults, and both call
  sites (`dflash_worker_v2.py:775-783`) are unchanged.
- No new consumer of the substituted proposals exists. The verify and the accept rule are untouched, and substitution
  only happens when every active row is plain greedy.

## Q4 Rank agreement

The decision is a pure function of `history`, `rows`, `anchors`, `out` (the walk), `greedy` and `scores` (the lattice
rows on the stock walk's path).
- Every one of these must already be bit-identical across TP ranks for the stock walk and PL9q23 to agree. This is the
  U1 premise of `research/b121/AUDIT-proposal-independence.md`.
- The kernel has no atomics other than the order-independent `atomic_max`, and no cross-program communication.
- The FP64 libdevice exp and the fixed-order `tl.sum` tree are deterministic for one compiled binary. Every rank
  compiles the same specialization: same shapes, same constexprs, caching-allocator alignment.

This is the same kind as the armed gate, whose FP32 `ex2.approx` exp sits at a threshold too. The difference is
quantitative only: the gate fires about 3x as often (div_rule2: sub 8.9% vs 3.0% of prompt steps, 18.6% vs 6.0% on
fresh1), so any hypothetical per-rank input difference would surface more often. It reads no lattice row the stock
walk does not already read.

## Q5 Workload neutrality

My reading is PASS.
- FORK_MIN and FORK_MAX are module constants next to N_MIN and CONF_MAX. They are applied identically to every
  request.
- Nothing reads the batch size, the load level, the prompt content, the model name or the request count.
- They have the same status as the n-gram worker's tuned defaults upstream.

The strongest counter-argument is that they were picked from a grid fitted on recordings of this challenge's agentic
coding traffic (research/b118/div_rule.py). In div_rule2.txt the gain is concentrated in the agentic group (+2.62 vs
armed), while the general group is flat (+0.12, CI [-0.21,+0.58]). With the fork, 7 of 16 general records are slower
than no lookup at all, against 0 of 16 with the armed gate alone.

A reviewer could therefore say that the fork constants are tuned to repetitive agentic text and slightly hurt general
text. That is a performance-tuning objection, not special-casing: no code path detects the workload, and outputs are
unchanged on every workload.

## Q6 The comment (404-416, plus 546-547)

**True:**
- 404-405: proposals only, like the n-gram worker.
- 405-407: the ring, and the OOV -1 cells that are never proposed (529).
- 409-410: verify and accept are untouched, and every emitted token is the target's greedy pick (greedy-only veto at
  516-520).
- 410-412: ring rewrite plus no read past the anchor. This is unchanged in substance and relies on the prior audit.
- 413-414: the armed gate.
- 416: W.

**Loose:**
- 407-409: "the 7 proposed tokens may become the ones that followed it". When the continuation is shorter than 7, the
  observed continuation is repeated periodically. Line 525 states this, so it is acceptable.
- 414-415: "the walk's pick where the two first differ is below FORK_MAX" should say "the walk's pick probability"
  (the T=1 softmax). "The two" (chain and walk) is only implicit.

**Inaccurate as written (546-547):** "Adjacent FP32 logits can lie on opposite sides of 0.95 but yield the same rounded
probability. Match the reference at this fork."
- The logits are near log(19) = 2.94, not 0.95. It is the exact probabilities of adjacent FP32 logit gaps that straddle
  0.95.
- "0.95" duplicates FORK_MAX and goes stale if the constant changes.
- "the reference" names nothing in the tree.

Suggested comment-only fix, if a rebuild is cheap: "Logit gaps one FP32 ulp apart can give probabilities on opposite
sides of FORK_LIMIT that round to the same FP32 value; compute this one in FP64 so the cutoff is exact." This is not a
blocker: nothing in the comment overstates safety or losslessness.

## Q7 Crash or hang at capture or first decode

- Tuple return from an `@triton.jit` helper: supported in Triton 3.8.0, the judge image's version. It is compiled and
  run by the tests on CUDA and in graphs.
- `fork` is reassigned inside the runtime `if` (550). Its type is int1 scalar in both branches, so it compiles. The
  graph test with fork_max=0.95 passes.
- Scalar-condition `tl.where`: broadcasts, and the tests pass.
- FP64 `tl.exp` in a CUDA graph: plain libdevice device code, with no host interaction.
- No new collective, wait, spin, host sync or allocation. `fork_scores` lives in registers. Memory is unchanged.
- The first compile happens at draft-graph capture (warmup), the same as PL9q23. The eager-path bool-mask variant (prior
  audit F1) is unchanged.
- The H200 is sm_90 like the H100, so the same compile is expected.

### Risk note R1 (not a rule finding)

More substitutions (about 3x) mean more steps whose verify blocks differ from stock. The rounding-level channels R1-R4
of the b121 audit (for example, decode replica routing that depends on all rows) can flip a near-tie only. The exposure
scales with the substitution rate, but the kind of exposure is unchanged.

## Could not verify

- A judge-scale TP8 run of PL9q25: rank agreement is argued, not measured. The 4-rank identical-proposal check was for
  PL9q23.
- The validation ladder results now running on the GPU. I did not touch them.
- Whether the H200 judge's Triton picks the same specialization as the H100 tests. It is the same sm_90, so very likely.
