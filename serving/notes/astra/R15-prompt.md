<role>
R15 (Claude, 16:55 UTC Nov 19). READ-ONLY adversarial review, as in R2-R9. Object: the assembled replacement
candidate `patch-PL9q25.diff` (399,681 B, sha256 prefix 18f14c6b9b8a5141; tree `research/b119/tree-cand25`) =
`patch-PL9q23.diff` + your U7 kernel delta + my rewrite of the comment above the constants. You wrote the kernel
delta: review it as if someone else had, and review my part (the comment, the assembly, the plan) harder.
</role>

<facts>
- tree-cand25 v tree-cand23: one file differs (`python/sglang/kernels/ops/speculative/dflash.py`), three functions
  (`_walk_confidence`, `_apply_lookup`, `substitute_lookup`) by AST; 46 tests pass in the judge image on the
  ASSEMBLED tree (`PYTHONPATH=/work/serving/research/b119/tree-cand25/python`); graph latency union - armed
  +1.0..+1.6 us at 1..32 requests.
- Ladder running on tree-cand25 (`research/b118/chain25.sh`, status lines "b118-chain25" in
  `rig/logs/chain-pl.status`): live replay with `research/b118/live_check2.py` (kernel proposals == offline union
  rule step by step on live lattices; with the fork gate off it reproduces the 22,292 / 22,292 of PL9q20), then 4
  ranks L1s / L1t (simulated acceptance, identical proposals on all ranks), L2r (rungs 1 / 4 / 16), real-weights
  shared-cache A/B on four turns (`research/b118/aab.sh`), soaks L2x / L2x32.
- Swap rule: every ladder step green + the Opus audit (`research/b124/`) + this review; otherwise PL9q23 runs.
</facts>

<questions>
1. The comment (tree-cand25 `kernels/ops/speculative/dflash.py`, the 13 lines above `W = 131072`): is every sentence
   true of the code? Quote any that overstates.
2. The kernel as assembled: any path on which `best[row]` is read but not reset, `out` is read for a padded lane, or
   the fork gate fires where `rule_gate() | rule_div(5, 1, 0.95, "eff")` would not (or the reverse)? Is the FP64
   probability a rank-agreement or portability risk on the judge's 8 x H200?
3. What does the ladder NOT cover that the fork gate newly exposes (it substitutes at ~3x as many steps and at
   matches as short as 3-4 tokens)? Name the cheapest additional test, if one is worth its GPU minutes.
4. Your verdict: swap to PL9q25 if the ladder and the Opus audit are green, or keep PL9q23? One line, plus the single
   observation in tonight's three candidate checks that would tell us afterwards the fork gate hurt.
</questions>

<output_contract>
At most ~350 words.
</output_contract>
