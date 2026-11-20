# AUDIT PL9q27 (consensus fork cutoff), independent, CPU only. Nov 19 18:43-19:00 UTC, helper audit-q27

**VERDICT: SUBMITTABLE WITH RISKS.** The delta implements the U8 `<rule>` text exactly, it is lossless, and it is
deterministic across TP ranks. With equal constants it matches tree-cand26 bit for bit and launches one search.
I found no memory-safety or state bug. The open risk is speed. The only latency numbers so far (`pytest-q27.out`)
were taken while a 4-rank rig server shared the GPU, and they show one outlier: the consensus arm costs **+912 us**
over union at 32 requests on periodic text, where about +113 us is expected. The ladder re-measures this in a GPU
slot (`rig/logs/b125-27-lat.out`). Its status line (`chain27.sh:18`, `head -6`) cuts off the bs=32 lines, so read
the file itself.

Artifact identity: `patch-PL9q27.diff` is 399,877 B (123 B free), sha256 4bd5d57c5eca23e9, with 38 files, the same
file list as PL9q26. Applied with `git apply` to `sglang` 297e54fd, all 38 files are byte-identical to
`tree-cand27` (`research/b127/audit-q27/scratch/`). tree-cand26 and tree-cand27 differ only in the two files
named in the task (`diff -rq`, `__pycache__` excluded). Longest added line in the patch: 120 characters.

## Findings, ranked

**F1 (MEDIUM until re-measured): the second search doubles the search cost, and one sample is 8x worse.**
- What it adds: one more launch of `_lookup_tile` on the same grid (`dflash.py:594-602`). It does the same loads
  as the first search plus one bound load per tile (`:439-442`), so it should cost about as much as the first.
- `pytest-q27.out`, consensus minus union, median in us (graphed, W=131072):

  | Requests | Sparse | Periodic |
  |---|---|---|
  | 1 | +2.6 | +6.0 |
  | 4 | +3.8 | +17.6 |
  | 16 | +11.8 | +63.0 |
  | 32 | +21.3 | **+912** (union alone 115) |

- Every cell except bs=32 periodic is about one more search. I see no mechanism in the code that would cost 8x at
  bs=32 only:
  - The bs=32 pointer for `best[1]` is 132 B in, so only 4-byte aligned. bs=1, 4 and 16 are not 16-byte aligned
    either (8, 20 and 68 B).
  - The atomics go to the same 32 cells in both launches.
- Most likely cause: time-slicing. The b119-L2x 4-rank server ran until 18:44:56 (`chain-pl.status`) and the
  tests ran at 18:39-18:40. A 12-call group at bs=32 consensus takes about 2.8 ms, longer than a timeslice.
- Expected clean cost per decode step at 32 users: about +20 us (sparse) to +115 us (periodic, or real text whose
  last token is common), 0.05-0.4% of a 30-47 ms step. That is about 0.03% score or less, against the gain the
  consensus-ref measured (-0.87% steps on spans, i.e. about +0.4% score).
- If about 1 ms per step reproduces on an idle GPU: about 2.5% of decode time at 32 users, which eats most of the
  gain.
- What would kill it: `b125-27-lat.out` reads `graph_consensus_minus_union_us` > ~250 at bs=32 periodic.

**F2 (LOW, readability): the shortened comment is thin but still covers what the rules need.**
- `dflash.py:404-408` still states request-local, proposals only, emitted only if equal to the target's own greedy
  pick, the ring rewritten before the first decode step, and nothing read past the anchor.
- Removed in this delta:
  - what the ring holds: prompt + committed ids, out-of-vocabulary ids stored as -1 and never proposed;
  - what W means;
  - the period repeat;
  - the one-liners "Order by capped match length, then latest end" (old `:452`), "-1 marks a ring slot never
    written or seeded from an out-of-vocabulary id" (old `:529`), "The observed continuation is one period" and
    the FP64 rationale (old `:560-561`).
- The comment also never says that FORK_MAX is the cutoff when there is no second copy, and "agrees past the fork
  or not" is ambiguous.
- None of this breaks a rule (FP64 is higher precision than stock).
- If bytes allow (123 free, about 76 more if the F3 fallback goes), append ", else FORK_MAX" (14 B) and restore
  "# key: capped match length, then latest position." (about 55 B).

**F3 (INFO): the 1-D fallback `second = torch.full_like(best, -1)` (`:600-601`) is dead code on our path.**
- The worker always passes `(2, rows)` (`dflash_worker_v2.py:809`), and `substitute_lookup` has no other caller.
- It is safe:
  - Eagerly, it is a fresh buffer that the apply kernel resets.
  - Inside a capture, the allocation comes from the graph pool and the fill is captured. Because everything is on
    one stream, reuse of the freed block later in the same graph is ordered after the apply kernel.
  - My emulator run of the 1-D path gives the same proposals as the 2-D path on all 1,500 batches.
- Should it exist? It is not needed. Removing it frees about 76 B for F2.

**F4 (INFO, same as q26 R6): new JIT specializations.**
- The bound-carrying search variant and the CONSENSUS=True apply kernel compile on first use. That is the warmup
  `run_once` before capture (`decode_cuda_graph_runner.py:1469-1470`), as in q26. Nothing compiles inside a
  capture.
- The eager selector path (bool greedy mask) compiles at runtime, but the judge's flags do not reach it.

No HIGH finding.

## Item table

| # | Item | Verdict | Evidence |
|---|---|---|---|
| 1 | Semantics = rule text; identity | PASS | See notes 1a-1e below |
| 2 | Lossless | PASS | See note 2 |
| 3 | TP-rank determinism | PASS | See note 3 |
| 4 | Memory safety and state | PASS | See note 4 |
| 5 | Cost | RISK (F1) | +2.6..+21 us sparse, +6..+63 us periodic (bs 1-16); bs=32 periodic +912 us on a shared GPU, about +113 expected; memory +4*rows B (132 B at rows=33) |
| 6 | Rules | PASS | See note 6 |
| 7 | Tests | PARTIAL | See below |

Notes for items 1-6, with `dflash.py` line numbers in tree-cand27:

1. Semantics:
   - a. has2 needs a second occurrence of the same capped length and a chain2 with no negative id (`:553-555`).
     chain2 uses the same `_chain` (`:491-494`, `:543`, `:554`). g is computed at `:556`. The cutoff by class is
     LIMITS = (max, agree, split) (`:557-561`, `:623`).
   - b. The armed gate is unchanged (`:550`, `:567`). The FP64 comparison is at `:569-570`.
   - c. The bound filter is applied per candidate before the max (`:456-459`), so key2 is the largest key below
     key1.
   - d. Identity: equal constants give `consensus` False (`:598`), one search, and CONSENSUS=False (no read of
     `best[1]`).
   - e. Fuzz: 1,500 batches and 30,413 rows (agree 3,496 / split 5,256 / none 21,661) with 0 mismatches against my
     rule-text reference. Keys equal in both planes. Equal to cand26 at fork_max 0.95, 0.5 and 0. consensus.py
     agrees on 3,489 anchors (1,212 with has2), 0 mismatches.
2. Lossless:
   - Plane 1 feeds only `cutoff`, `fork` and the existing proposal store (`:573`). The ring is never written (fuzz
     asserts it).
   - The verify pass and accept are untouched, the same as in q26 item 1.
3. TP-rank determinism:
   - Both launches use an order-free `atomic_max` (`:461`). The second launch reads plane 0 only after the first
     launch completes (same stream, `:596`/`:602`), and it never writes plane 0.
   - In the apply kernel each program owns one row and does load-then-store on its own cells (`:526-531`).
   - The host decision (`:597-598`) depends on constants and the buffer shape only.
   - No new collective.
4. Memory safety and state:
   - Row 0 and padding lanes exit before any access (`:432`, `:524`).
   - A negative bound returns early (`:441`). Offsets are masked with `& (W-1)` within the row.
   - Both planes are reset before every early exit, including no-hit and veto (`:527`, `:531`); fuzz and tests
     assert this.
   - Plane 0 writes stay within `rows`, so they cannot spill into plane 1.
6. Rules:
   - The rule is general: no token ids, no load levels.
   - Patch is 399,877 B. Longest added line is 120 characters. Readable source.
   - The comment carries the 5 required facts (F2).

## Item 7: what the tests pin

| Item | Pinned by | Status |
|---|---|---|
| Both search planes, ties, window wrap (W=512, streams up to 3W), ids -1, row 0 stale values kept, padding lane never vetoes | `test_second_search_random_and_wrap[cpu, cuda]` | Pinned |
| One launch v two in identity mode; no read of plane 1 in identity; stale plane 1 cleared | Same test, `test_lookup.py:1227-1246`, CPU emulator only | Pinned |
| Each class at FP32-adjacent logits around 0.999 / 0.5 / 0.95 in FP64: unique, shorter-is-none, invalid chain2 does not fall back to an older valid copy, through/all = agree, at/before = split; policies split 0 / max 0 / identity | `test_consensus_cutoffs[cpu, cuda]` | Pinned |
| Consensus path captured in a graph at W=131072, eager output checked | `test_cuda_full_window_latency` | Pinned, but no latency assertion and graph outputs not checked after replays |
| The worker's real graph path (`_capture_lookup` with `lookup_best` (2, rows)) under the DEFAULT constants | Nothing: `test_cuda_graph_replay_and_sparse_verify` and `test_cuda_eager_selector_gate` set fork_agree = fork_split = fork_max (identity only) | Not pinned |
| Per-step correctness across graph replays with changing rings, i.e. plane 1 is clean at the start of each replay | Nothing | Not pinned |

The most important missing test: graph replay of the consensus path over changing rings. It checks that the
result is exact every step, stable across replays, and leaves both planes clean. The ladder's live replay
(`live-cand27.txt`) covers this end to end. I wrote this test but did not run it (it needs the GPU); it uses the
helpers in `test_lookup.py`:

```python
def test_cuda_graph_consensus_replay_steps():
    """Consensus lookup in one CUDA graph over changing rings: exact each step, replay-stable, both planes clean."""
    import torch
    from sglang.kernels.ops.speculative import dflash

    width, n = 512, 12
    rng = np.random.default_rng(27)
    marker = list(range(100, 112))

    def make_streams():
        out = []
        for _ in range(n):
            s = rng.integers(0, 6, int(rng.integers(40, 3 * width))).tolist()
            for _ in range(int(rng.integers(0, 4))):
                s += marker + rng.integers(200, 203, 8).tolist()
            out.append(s + marker)
        return out

    rings, rows, pos, walk = history_arrays(make_streams(), width)
    dev = lambda x: torch.from_numpy(np.ascontiguousarray(x)).cuda()
    ring, reqs, positions, out, staged = dev(rings), dev(rows), dev(pos), dev(walk), dev(walk)
    best = ring.new_full((2, n + 1), -1)
    tags = torch.ones(n + 1, dtype=torch.uint8, device="cuda")
    tags[-1] = 0
    lattice = dev(np.zeros((n + 1, SLOTS, 4, 4), np.float32))

    def step():
        out.copy_(staged)
        dflash.substitute_lookup(ring, reqs, positions[:, 0], best, out, tags, lattice)

    step()  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for it in range(25):
        streams = make_streams()
        rings, _, pos, walk = history_arrays(streams, width)
        scores = rng.normal(0, 2, (n + 1, SLOTS, 4, 4)).astype(np.float32)
        keys = np.full((2, n), -1)
        chains = np.full((2, n, SLOTS), -1)
        for b, row in enumerate(rows[:-1]):
            for rank, (key, chain) in enumerate(two_matches(streams[row - 1], width)):
                keys[rank, b], chains[rank, b] = key, chain
            walk[b, : it % (SLOTS + 1)] = chains[0, b, : it % (SLOTS + 1)]
        for dst, src in ((ring, rings), (positions, pos), (staged, walk), (lattice, scores)):
            dst.copy_(dev(src))
        graph.replay()
        first = out.cpu().numpy()
        graph.replay()
        np.testing.assert_array_equal(out.cpu().numpy(), first)
        assert (best[:, 1:] == -1).all().item()
        wanted = union_reference(
            keys[0] // width, chains[0], walk[:-1], scores[:-1],
            second_m=keys[1] // width, second_chain=chains[1],
        )
        np.testing.assert_array_equal(first[:-1], wanted)
        np.testing.assert_array_equal(first[-1], walk[-1])
```

## Reproduce (CPU only, host numpy)
- `python3 research/b127/audit-q27/fuzz.py 1500`: real kernel bodies of cand27 and cand26 through `lookup_cpu.py`
  (copied here), against a reference written from the rule text. Output in `fuzz1500.out`.
- `python3 research/b127/audit-q27/compare_consensus.py`: consensus.py `lookup()` against the same reference.
  Output in `compare_consensus.out`.
- Limits of the emulator: it runs programs one after another, so atomic races and Triton type rules are covered
  only by the CUDA tests (`pytest-q27.out`: 50 passed in the judge's image).
- A pre-existing difference, not a delta issue: the kernel counts -1 == -1 as a match while consensus.py stops at
  negative ids. It is only reachable with out-of-vocabulary ids in the window.

## Against the q26 full audit (read after the above)
- q26 R1 (bitwise-identical lattice across ranks): unchanged. The consensus path adds no new float input, only a
  different constant cutoff.
- q26 R6 (JIT): unchanged in kind (F4).
- Memory: q26 counts about 20 MiB per GPU. This delta adds 132 B.
- Nothing in q26 conflicts with the findings above.
