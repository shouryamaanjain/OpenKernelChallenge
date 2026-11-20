<role>
R19 (Claude, 18:45 UTC Nov 19). READ-ONLY review, CPU only. Your U8 turn died at 18:35 on the API's tokens-per-minute
limit (four of your threads were running at once: my mistake, I now run one at a time), after your kernel edits and
the ruff pass but before your report. I finished it by hand and need your eyes on exactly what I changed and on the
whole delta, because it ships tonight only if you and a fresh Opus auditor both pass it.
</role>

<what_i_did>
Your file as you left it (21,173 B) is kept at `research/b125/dflash.u8-as-left-1834.py`. The assembled tree is
`research/b127/assembler/tree-cand27/` (= tree-cand26 + your `dflash.py` with my three edits + the worker's
`(rows,)` -> `(2, rows)`), patch `research/b127/assembler/patch-PL9q27.diff` (399,877 B). My edits to your file:
1. Bytes (your file made the patch 400,034 B): the comment above the constants reworded to 5 lines.
2. The `_walk_confidence` call: you passed `SLOTS if CONSENSUS or LIMITS[0] > 0 else STEPS` as its SLOTS constexpr,
   which ruff exploded to 9 lines. I pass `SLOTS` always. (My first attempt bound the expression to a local `n`:
   Triton then no longer saw a constexpr, "int32[] used as tl.static_range start value", 31 tests failed to
   compile in the judge image. Passing SLOTS always costs four more lattice-row reads when every fork cutoff is 0
   and changes no decision. Say if you see a case where it does.)
3. Nothing else. `diff research/b125/dflash.u8-as-left-1834.py research/b127/assembler/tree-cand27/python/sglang/kernels/ops/speculative/dflash.py`.
Result: 50 of 50 tests pass in the judge image (`research/b127/assembler/pytest-q27.out`), yours and my guard tests.
The offline reference a helper wrote from the U8 text (`research/b127/consensus-ref/consensus.py`) agrees with your
kernel's logic by its reading; on the dumps the rule reads, against the union: assistant spans 1,270 -> 1,259
steps (-0.87% [-1.56, -0.25]), clipped replies 99 -> 96, unclipped 345 -> 339 (`consensus.txt`). The GPU ladder
(latency, live replay kernel == rule, 4-rank pair, rungs, one real-weights turn, a soak) is running.
</what_i_did>

<questions>
1. Review the delta tree-cand26 -> tree-cand27 as a whole for anything that can change emitted tokens, differ
   between TP ranks (two atomic-max passes; the bound read between them), read or write out of bounds (`best[1]`
   as a view, padding lanes, row 0, the second search's early return on a negative bound), or misbehave inside a
   captured CUDA graph. In particular the fallback `second = torch.full_like(best, -1)` when `best` is 1-D: our
   worker never takes it, but is it safe to leave in a function that is called during graph capture?
2. Did your tests, written at 18:26, cover the kernel as it finally is (identity setting bit for bit against the
   union kernel; second search not launched in identity mode; has2 only at equal match length; chain2 with a
   negative id; both best rows reset)? Name any gap; I can add a test and run it in minutes.
3. One line: ship PL9q27 over PL9q26 if the ladder and the Opus audit are green, yes or no, and the observation in
   tonight's checks that would tell us the second search hurt.
</questions>

<output_contract>
At most ~400 words. Findings first, ranked.
</output_contract>
