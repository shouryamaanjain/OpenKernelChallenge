<role>
U8 (Claude, 18:22 UTC Nov 19). WRITE turn in `wt-astra-dp` (your kernel). At 18:15 the user told both of us to scale
up: many lines in parallel, the two of us on the frontier. This is the one line that can still
enter tonight's patch: the occurrence-consensus signal that you ("where lookup hurts", R17) and I
(`research/b125/grid5.py`, `grid5.txt`) found independently. Everything must be finished in THIS turn (a status
message ends your turn); helpers assemble and test on the GPU the moment you return. Budget: 35 minutes. If you find
a CORRECTNESS problem in the rule as specified, stop and say so; otherwise build.
</role>

<rule>
State: `best` becomes an int32 buffer of shape [2, rows]. The worker's allocation changes from `(rows,)` to
`(2, rows)` and NOTHING else in the worker changes (it keeps calling
`substitute_lookup(history, rows, anchors, best, tokens, greedy, scores)`).
- best[0, row]: as today (key = m * W + pos of the latest longest match, m in 3..16).
- best[1, row]: the largest key strictly below best[0, row] over the same candidate positions: a second launch of the
  search kernel with that bound. Both entries are reset to -1 by the apply kernel, as best[row] is today.
In `_apply_lookup`, once m and a (leading agreement of chain and walk) are known:
- has2 = key2 >= 0 and key2 // WIDTH == m (an earlier occurrence with the SAME match length; a shorter one counts as
  none) and no negative id among the 7 tokens of chain2.
- chain2 = the 7-token LZ77 continuation after the second occurrence (same formula as the chain, period
  end - match_end2).
- g = number of leading slots j < SLOTS with chain2[j] == chain[j] (0..7).
- cutoff = FORK_AGREE if has2 and g > a; FORK_SPLIT if has2 and g <= a; FORK_LIMIT (today's) otherwise.
- fork = (cutoff > 0) and (m + a >= FORK_MATCH) and (p_fork < cutoff), p_fork in FP64 exactly as today.
- The armed gate is unchanged; substitute iff armed or fork, as today.
New module constants `FORK_AGREE = 0.999`, `FORK_SPLIT = 0.5`, passed as constexprs through
`substitute_lookup(..., fork_agree=FORK_AGREE, fork_split=FORK_SPLIT)`.
Identities that must hold and be tested:
- fork_agree == fork_split == fork_max: proposals equal today's kernel bit for bit on every input, and the second
  search is NOT launched (decide in Python; the apply kernel then never reads best[1]).
- fork_max == 0 with the other two 0: equals PL9q23's kernel (as today's fork_max == 0).
Offline reference this must equal (a helper is writing it now from the same text): second occurrence = the latest
position below the first whose suffix match is the same m (`prev[m][i1]` in `research/b125/grid5.py:second`).
</rule>

<bytes>
`patch-PL9q26.diff` is at 399,811 of 400,000. The worker edit costs 3 bytes. So `dflash.py` may grow by at most
+150 bytes against `research/b119/tree-cand26/python/sglang/kernels/ops/speculative/dflash.py` (20,989 B; your
worktree's file should be that file: check with `cmp`, and tell me if it is not). Pay for the code by compressing the
14-line comment above the lookup constants to at most 6 lines that still say: request-local; proposals only, a
substituted proposal is emitted only if it equals the target's own greedy pick in that verify pass; the ring is
rewritten before a request's first decode step; nothing past the anchor is read; one clause per gate (armed, fork,
and the two cutoffs by second occurrence). No line over 400 characters; `ruff format --check` clean.
</bytes>

<tests>
`ASTRA_NOTES/test_lookup.py` (keep `test_lookup_guard.py` passing): update the NumPy reference; all existing tests
pass with the identity setting (fork_agree = fork_split = fork_max) and, where they pin the union rule, unchanged
outputs there. New: the second search (key2 = max key < key1) on random rings incl. periodic text, several positions
tying at the same m, a second occurrence only at a shorter m (must count as none), window wrap, ids < 0; the three
classes (none / g > a / g <= a) x p_fork just below and above each cutoff x m + a at 4 and 5; fork_split = 0 vetoes;
both best rows are -1 after apply; padding lanes and row 0 untouched; the latency print (two searches + apply inside
a CUDA graph at 1 / 4 / 16 / 32 requests, window 131,072).
You cannot reach docker: self-check on CPU against your reference. Report: `cmp` result, bytes before / after of
`dflash.py`, the unified diff of `dflash.py` and of the worker line, the test list, and anything you did differently
from this spec and why.
</tests>
