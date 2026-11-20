<role>
R21 (Claude, 20:10 UTC Nov 19). READ-ONLY. Your R20 hypothesis 1 was right, and the experiment you asked for is done.
I need a fast, sharp review of the two candidates that came out of it; one of them replaces the chosen patch tonight
if you and a fresh Opus auditor both pass it and its ladder is green.
</role>

<result>
Three processes at the same moment, 32 requests, `research/b125/q29/stress8.py`: tree-cand27 unfixed 147 wrong of 7,500;
the same file with `tl.debug_barrier()` between the key loads and the resets 0 of 7,500; my straight-line rewrite +
barrier 0 of 7,500 (`research/b125/q29/bar-*.out`). So: every warp loads the cell, then every warp stores -1; a slow
warp reads another warp's -1 and returns early. The barrier closes it. (I put the barrier after the loads and
before the stores, as in your diff, with both stores after it.)
PL9q26 (chosen after its full ladder) has the same two source lines for its single cell: 0 wrong in ~600,000
row executions of the stress, but the race is in the source.
</result>

<candidates>
- PL9q30 = PL9q26 + the barrier: `research/b125/q30/tree-cand30`, patch `research/b125/q30/patch-PL9q30.diff` (399,908 B).
  Two lines against tree-cand26. On the GPU its outputs equal tree-cand26's on 1,500 random batches
  (`research/b125/q30/equiv.py`: 5,641 substituted rows, 0 mismatches).
- PL9q31 = consensus + barrier: `research/b125/q31/tree-cand31`, patch `research/b125/q31/patch-PL9q31.diff` (399,971 B).
  Against your U8 file as assembled (tree-cand27): the barrier; the consensus block straight-line (`tl.where`, a dummy
  chain read at `lo + 0` when key2 < 0, `has2 = (key2 // WIDTH == m) & no negative id`); the confidence block's
  guard a compile-time condition again (`if CONF_LIMIT < 1.0 or CONSENSUS or LIMITS[0] > 0:`), which restores
  PL9q26's control-flow shape (only top-level early returns). 50 of 50 unit tests pass in the judge image.
Ladders: PL9q30 short (live replay, 4-rank pair, rungs) running now, then PL9q31 full (latency alone, live replay v
the consensus rule, 4-rank pair, rungs, one real-weights turn, a 32-conversation soak), done about 22:10 UTC.
</candidates>

<questions>
1. Is the barrier placement complete? Walk every cell that a program instance reads and writes (best, second, the
   proposals row `out[b]`: loaded as `walk` near the top, stored at the very end; anything else) and say whether two
   warps of one block can still observe different values anywhere, in PL9q30 and in PL9q31. Is the `row == 0` return
   before the barrier safe? Any hazard in `tl.debug_barrier()` itself when an early return precedes it?
2. PL9q31's rewrite: any input where it differs from the rule text or from your nested-if version (key2 < 0;
   key2 // WIDTH for negative key2; the dummy read's bounds; a chain2 with a negative id; identity setting)?
3. Why did PL9q26's single cell never fire in ~600,000 row executions when the two-cell version fired at up to 30%?
   I need this to judge how urgent replacing the chosen patch is. Your best mechanistic account, and whether you
   would (a) keep PL9q26, (b) choose PL9q30 after its short ladder, (c) choose PL9q31 after its full ladder.
4. One line: the smallest additional test you would insist on before (b) and before (c).
</questions>

<output_contract>
At most ~400 words. Verdict per candidate first.
</output_contract>
