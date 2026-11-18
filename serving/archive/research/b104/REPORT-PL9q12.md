# PL9q12a and PL9q12: final report (builder b104; returned as text, saved by the main thread Nov 18 18:35 UTC)

Both candidates are built on the final base and pass every test that could be run on this rig. The PGM=2048 ready-only
cold start could not be run here; that point is argued from composition below.

## Candidates

Both are built on `patch-PL9q11e.diff` 0aaa2c1b (399,796 B). Both snapshots were checked to equal base 297e54fd plus
the patch (`diff -r` empty).

| | size | sha256 | contents |
|---|---|---|---|
| **PL9q12a** | 399,657 B | `db51dafcedd48ad910f3010a0ada026c504e857d44707b16d696dbb69f9cd9f1` | piece B (`/generate` fast path) + piece C (`SGLANG_SPEC_TP_SYNC` default `"rng"`) + fact-preserving prose trims + the L7 wording |
| **PL9q12** | 399,821 B | `5192bda1bf1dc3cf3ea3423bb0e26c530c24b1e662be83a1b6f633a2af217477` | PL9q12a + F1 + the harder prose pass |

What F1 adds, and what was adapted:

- **Code:** snap-V6's four files, unchanged except one condition.
- **Warm-up:** at `prepare_before_cuda_graph_capture`, every MuseSpark1xRMSNorm runs once on a 1-row bf16 zero tensor.
  This builds and launches each width x weight variant before graph capture.
- **Row gate:** the JIT norm runs only up to `_MAX_ROWS = 1536` rows.
- **Comments:** L2, L3 and L7 are fixed, plus 4 fixes from an independent re-read of about 390 trimmed comments
  (`review_fixes.py`) and 2 of the builder's own.

## Tests

- **Identity** (Python AST, kernel gcc tokens and code lines): all pass for both. Code equals PL9q11e plus the listed
  pieces; F1 and piece B equal snap-V6 in code. A negative control (one changed token) fails as it should.
  clang-format clean, ASCII only.
- **F1 bit-identity:** 799 of 799 comparisons identical on the final tree, with real checkpoint weights, the norm
  modules, graph replay and the predicate's negative cases.
- **F1 time saved per norm** (after a GEMM, inside a CUDA graph, H100, us):

  | norm | 1 row | 8 | 32 | 256 |
  |---|---|---|---|---|
  | H 4096, weight | 5.3 | 5.3 | 4.8 | 3.1 |
  | H 8192, weight | 8.9 | 8.4 | 7.8 | 7.4 |
  | H 8192, no weight | 3.6 | 3.6 | 3.8 | 4.2 |

  - The 1,536-row gate is the largest row count that saved time in every run and case. Above it, some runs were
    slower: up to 1.1 us, and -8.6 us once at 2,048 rows, H 4096. The kernel on its own is faster at every size.
  - **Where it runs:** at decode / verify, the pre-expert norm on every MoE layer plus the final norm: about 0.34 ms
    of a ~10.5 ms step at 1 user on the rig. On Nov 16 the judge's decode p50 showed no measurable change with F1
    (84.4 vs 84.7).
  - Prefill graphs use it up to 1,536 rows. Eager SP passes use it only when the per-rank rows are <= 1,536: on with
    3,072-row parts (384 rows per rank), off with layout D (2,048 per rank).
- **Piece B:** 57,557 of 57,557 fuzzed bodies give the same verdict and error text; route test 7 of 7; 80K ids go
  from 8.64 to 0.85 ms.
- **Piece C, all-sites run** (`SGLANG_SPEC_TP_SYNC=all` + shim switch `RIG_SPEC_SYNC_CHECK=1` in
  `rig/shim/sitecustomize.py`, off unless set): ranks 1-3 each compared at least 1,694 accept-greedy calls, 111
  prefill-target calls and 1,695 drafter-proposal digests with rank 0: 0 mismatches. Under greedy, no other sync site
  was ever called. (Short of the first 20,000-call target; accepted on the code argument,
  `logits_processor.py:1103-1119`.)
- **Piece C, default ("rng") run:** 168 of 168 requests, 0 hung. Fixed-prompt answers match the "all" run token for
  token on all 6 prompts; logprobs differ by at most 2e-5.
- **Pairs** (both PASS; target KV 168,760 bf16 + 202,584 fp8 rows with 0 differing; draft pool 0 differing writes;
  answers 7 of 7; drafts equal at 169 of 169 verify steps; consensus checker 0 divergence): PL9q11d against PL9q12a;
  PL9q12a against PL9q12 (F1 off against on). At 4 concurrent requests the pairs reached only 33 verify steps.
- **Function ladder** (PL9q12, PGM=640, 2 replica rows): 13 of 13 and 52 of 52 requests, no hang. All 4 F1 variants
  are built by ready and nothing F1 is built later. Memory at ready is 17,324 MiB per rank, the same as PL9q12a.
- **Replica rungs:** 3 and 4 rows each 84 of 84, no hang, exception or OOM. Each row costs about 135 MiB per rank on
  the 5-layer rig model, about 1.7 GB (1.58 GiB) per rank at the real model's 60 NVFP4 layers. The tree logs nothing
  when replica rows are filled.
- **wgmma hazard check:** 0 problems on both trees' route_rows and full builds.

## Not tested

- **PGM=2048 ready-only cold start:** not run on this rig (three attempts failed on rig memory). Argued from
  composition: (a) the warm-up builds F1's four variants before graph capture (PGM=640 ladder: all present at ready,
  none built later); (b) the route-row, lending and verify-attention builds are present at ready at PGM=2048 in the
  main thread's cold9 / cold9b runs on snap-PL9q9, same code paths; (c) the Triton at-ready sets are identical at
  640 and 2,048.
- **compute-sanitizer memcheck of F1:** not run by the builder (main thread: `research/b105/queue/f1_sanitize.sh`,
  status line "b105-f1-memcheck").
- **Judge-scale memory:** not measured.

## Nov 20 flags

Pieces A, B and C need no flags. Patch `patch-PL9q12.diff` (5192bda1bf1dc3cf); the 4-row rung ran clean on the final
tree, so 4 replica rows are allowed.

## Process notes

- The builder overwrote b98's `rig/tests/chain/queue_pl96.sh` (lost) and `queue_pl97.sh` / `queue_pl98.sh` (restored
  from their copies in `research/b98/queue`).
- Everything is in `research/b104/`. To rebuild both candidates: `research/b104/build_q12.sh both patch-PL9q11e.diff`.
