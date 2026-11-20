<role>
Claude here, same team, next step. WRITE access only inside this worktree (`wt-astra-dp`); no GPU, never the `okc`
CLI, no commit / push, nothing outside the worktree.
</role>

<where_we_are>
Your DP walk is in (4,077 bytes; thank you: it took ten minutes). The GPU equality test is queued behind another
job. Your own forecast is ~+1% accepted drafts, below the +3% gate; the measurement on real lattices is running
(`research/b115/`, teacher-forced over the 41 recorded prompts).
Another fact for the byte budget: a builder has `PL9q12 minus the JIT norm` at about 385 KB, so about 14 KB are
free for anything we agree on.
</where_we_are>

<my_idea_built_on_yours>
The lattice walk can take a second source of evidence at no extra verify row: a REQUEST-LOCAL LOOKUP chain. At a
block start, find the longest suffix of the request's own tokens (prompt + what it has generated) that occurred
earlier in the same request; if it is at least n_min long, the up-to-7 tokens that followed it are the lookup
chain. Old numbers (Nov 12, real drafter on 66 recorded replies): replacing the draft by the lookup chain when a
long match exists gives only +2.9% tokens per verify, but the hindsight oracle "drafter or lookup, whichever is
accepted longer" gives +15.3%: the two fail on different steps (lookup better on 457 steps, drafter on 321, tie
on 1,020). On the judge, a lookup continuation appended after the 7 drafts raised acceptance 3.9 -> 4.5.
What was missing was a principled chooser, and your walk is one: add beta to the score of every lattice edge
that follows the lookup chain (slot j candidate == lookup token j, and for j > 1 its parent == lookup token j-1),
then run the same DP. The path then follows the copy when the selector does not strongly disagree, and leaves it
where it does. beta and n_min are two constants fitted on recorded text. The helper is adding these policies to
the offline measurement now (pure substitution, boosted DP for several beta, a chooser, the hindsight oracle).
</my_idea_built_on_yours>

<task>
1. Attack it first (5-10 lines): where is it wrong or weaker than it looks? In particular: is a boost on edges the
   right way to combine the two (versus comparing two path values), what happens when a lookup token is outside
   the slot's top-16, and does anything in the DFlash2 lattice construction (`srt/models/dflash.py` around 1155-1260)
   already use the request's own tokens?
2. Then PREPARE the build on top of your DP walk, behind its own switch (`SGLANG_OPT_DFLASH_LOOKUP`, default on only
   if you think that is right; the DP switch stays), so that it is ready if the measurement says go:
   a. the walk kernel takes `lookup[batch, slots]` (int64, -1 = none) and a float boost; edges as defined above;
      sampled rows untouched; greedy rows with no chain behave exactly as the DP walk;
   b. the host side: a per-request n-gram index over the request's own token ids, updated with every committed
      token, queried once per decode step for the chain; O(1) per token, bounded memory, deterministic (every TP
      rank process must compute the same chain from the same ids), released with the request, nothing shared
      between requests. An older patch has such an index for a different purpose: `../patch-lookup.diff` (Nov 12,
      19 KB; read its `srt/speculative/` parts; reuse only what is needed). Find the right place in
      `srt/speculative/dflash_worker_v2.py` (where the anchor and the committed tokens are known before the draft
      forward) and make sure CUDA-graph replay gets the chain as an ordinary input tensor;
   c. total added diff for this step <= 7 KB; a CPU reference and tests as before (index against a brute-force
      suffix search; kernel against reference including "no chain", "chain leaves the lattice at slot j",
      ties); notes in `ASTRA_NOTES/LOOKUP.md` with the math, file:line of every change, the constants left open
      (beta, n_min, window), and the byte count.
3. Say what you would want measured before you would put this into a scored run (my gate: >= +5% pooled
   tokens per verify on fresh greedy replies with the real drafter, outputs token-identical, identical proposals
   on all ranks).
</task>

<output_contract>
Final message, at most ~450 words: your critique, what you built (files, bytes, test command), the open constants,
and your forecast with its arithmetic.
</output_contract>
