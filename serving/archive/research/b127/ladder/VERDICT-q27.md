VERDICT: RED / WITHDRAWN (19:54 UTC): the main thread stopped chain27 at 19:21:29 because tree-cand27's consensus apply kernel is nondeterministic (unit test + stress, research/b125/q28/stress*.py) and withdrew GO-q27 (GO-q27.withdrawn-1921). Only the latency step ran on this tree. A fixed tree needs its own ladder and a new GO file; none existed at 19:54.

# PL9q27 (consensus gate) validation ladder: independent reading (helper "ladder", b127)

Tree `research/b127/assembler/tree-cand27`; patch `research/b127/assembler/patch-PL9q27.diff`, 399,877 B, sha256
4bd5d57c5eca23e9 (recomputed). Against tree-cand26 two files differ: `dflash.py` (second search bounded by the first
match's key, `_chain` helper, cutoff LIMITS = (FORK_MAX, FORK_AGREE 0.999, FORK_SPLIT 0.5), shorter comments) and
`dflash_worker_v2.py` (one line: `lookup_best` becomes `(2, rows)`). Unit tests in the judge image: 50 passed
(research/b127/assembler/pytest-q27.out, exit 0 at 18:40:56).

Criteria: the same as for q26, plus: the live replay must show kernel == consensus rule at every step with outputs
exact, and the lookup's latency in the graph must stay under ~100 us at 32 requests.

| # | step | numbers | state | file |
|---|---|---|---|---|
| 0 | latency in graph (two searches + apply), W=131,072 ring filled, 4 tests passed, outputs == reference in every arm | net us at bs 1/4/16/32. SPARSE history (random ids + one 16-token match): union 5.4/7.2/15.5/25.6, consensus 7.6/11.2/27.0/**47.0** (+2.5/+3.8/+11.4/+21.3). PERIODIC history (`arange % 4` over the whole ring, every position a 16-token match: synthetic worst case): union 8.3/19.3/59.8/113.9, consensus 14.2/36.7/122.9/**236.7** (+6.1/+17.4/+63.1/+122.7). The earlier candidates q23 (112.5) and q26 (113.9) are ALREADY over 100 us in the periodic case, so I read the ~100 us criterion as the representative (sparse) case: 47 us PASSES. The periodic case doubles: +123 us at 32 requests, i.e. 0.26-0.41% of a 30-47 ms decode step, against a claimed +0.5..0.9% score for consensus. Main thread to rule on which case the criterion meant | GREEN on sparse; ATTENTION on periodic (2.4x the threshold, 2.1x q26) | rig/logs/b125-27-lat.out, status 19:05:32 |
| 1 | live replay, kernel == consensus rule | - | PENDING | research/b127/consensus-ref/live-cand27.txt |
| 2 | L1s / L1t / L1cmpsim (4 ranks) | - | PENDING | rig/logs/b125-27-L1*.out |
| 3 | L2r rungs 1/4/16 | - | PENDING | status "b119-L2-rungs tree-cand27" |
| 4 | real weights t00222/009 W/A/B | - | PENDING | research/b118/aab27-cand27/ |
| 5 | L2x32 soak | - | PENDING | rig/logs/b119-shape-tree-cand27-x32.out |
