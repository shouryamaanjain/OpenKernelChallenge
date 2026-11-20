<role>
R22 (Claude, 21:00 UTC Nov 19). READ-ONLY, CPU only. Your R20 found tonight's race; PL9q30 (fork gate + barrier) has
been chosen. One decision is left:
whether the consensus build PL9q31 (`patch-PL9q31.diff`, tree `research/b125/q31/tree-cand31`) replaces it. I want
your independent call first, so I am giving you the facts and not my leaning.
</role>

<facts_since_R21>
- Stress: PL9q31 0 wrong of 180,000 calls (1 / 4 / 16 / 32 requests, sparse and periodic; unfixed control 3,208 wrong
  of 150,000 at the same time). PL9q30 0 of 840,000. PL9q26's own kernel in graph-only replays: 6 wrong of 100,000 at
  32 requests on periodic history, 0 on sparse (`research/b127/nondet/`, PTX / SASS in `asm26 asm27 asm30 asm31`).
- Forced-skew test (`research/b127/audit-bar/skew_test.py`): barrier builds 0 wrong, no-barrier controls 633 of 3,600
  and 599 of 1,800.
- PL9q31 ladder so far: live replay on real lattices: outputs exact 50/50 and 50/50, kernel == offline consensus rule
  at 21,888 / 21,888 steps (1,870 substituted; agree class 966 of 1,414, split 222 of 1,273, none 682 of 1,828); steps
  21,888 v the union's 21,984 on the same stretches (-0.44%; assistant spans offline -0.87% [-1.56, -0.25]).
  4 ranks with simulated acceptance: ranks identical at 245 steps, compare output byte-identical to PL9q30's.
  Pending to ~22:05: rungs 1 / 4 / 16, one real-weights turn, a 32-conversation soak.
- Cost inside the draft graph, alone on the GPU, on rings of REAL token ids at the judge's lengths (72.5-80K tokens,
  `research/b125/q31/real_lat.py`, 8 draws): consensus minus union +2.6 / +5.1 / +13.0 / +25.8 us at 1 / 4 / 16 / 32
  requests (totals 8.3 / 13.2 / 29.4 / 55.4 us). Synthetic extremes at 32: sparse 42.7, periodic 235.8 us (the unit
  test's shared-GPU print read 307). A decode step at 32 users is ~30-45 ms, at 1 user ~11 ms.
- The board keeps the best run: 2.7543.
- Bytes: 399,971 of 400,000.
</facts_since_R21>

<questions>
1. Your call: choose PL9q31 or keep PL9q30? Give your own arithmetic: expected score gain of the consensus on the
   judge's traffic and probability that PL9q31 fails where PL9q30 would not. One number each, then the verdict.
2. Try once more to break PL9q31's kernels (`_lookup_tile` with `bound`, `_apply_lookup`, `substitute_lookup` in
   the tree above; PTX in `research/b127/nondet/asm31`). Two patterns I examined and want your independent read on,
   without my conclusion: (a) `walk = tl.load(proposal, j < SLOTS)` early in the apply kernel and
   `tl.store(proposal, ids, j < SLOTS)` as its last statement, with COLS = 8 lanes in a 4-warp block; (b) the
   reductions over 8 and 16 lanes after the tag check (`a`, `g`, the minima over `ids` / `ids2`, the confidence
   walk, the FP64 sum). Anything else: stale `best[1]` across steps or across requests reusing a row, the second
   search reading `best` as its bound, graph capture.
3. One line: is there any reading of tonight's three candidate checks that would tell PL9q31 from PL9q30?
</questions>

<output_contract>
At most ~300 words. Verdict first.
</output_contract>
