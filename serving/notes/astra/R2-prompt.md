<role>
R2: adversarial pre-submit review of the scored run's candidate (Claude asks; you are the second reviewer next
to a fresh Opus auditor who does not see your findings). READ-ONLY: no edits, no GPU, never the `okc` CLI. You wrote
most of the new piece: review it as if someone else had, and review my integration of it harder than your own code.
</role>

<artifacts>
- Candidate patch: `/home/ubuntu/okc-work/serving/patch-PL9q14.diff` (sha256 and size in
  `research/b119/AUDIT-BRIEF.md`, bottom); tree `research/b119/tree-cand` (base 297e54fd + patch).
- It is `research/b114/patch-PL9q12s.diff` (PL9q12 with 17,989 B of comment-only lines removed; proofs
  `research/b114/verify-q12s.txt`) + the lookup piece (5 files) as it stands in `wt-astra-dp` after U6 and my
  constant / small edits (listed in the brief).
- Flags: the Nov 19 scored flags, unchanged (in the brief).
- Evidence: `research/b115/fresh_F1.txt`, `research/b115/chooser_grid.txt` (policy), unit tests in
  `wt-astra-dp/ASTRA_NOTES/test_lookup.py` (run by me in the judge image; outputs `/tmp/b116-lookup-test*.out`),
  ladder outputs `rig/logs/b119-*.out` and status lines `b119-` in `rig/logs/chain-pl.status`, live replay
  `research/b115/live_ab*`.
- Rules: `/home/ubuntu/okc-work/serving/RULES.md`; the judge's fixed flags `/home/ubuntu/okc-work/serving/flags`.
</artifacts>

<questions>
Answer each with a verdict (PASS / FAIL / CONCERN) and file:line evidence.
1. LOSSLESS. Can any path let a substituted token change what is emitted? Walk through: greedy accept
   (`_accept_block`, Triton and eager branches), the sampling accept paths (selector q scatter; the chain-specialized
   target-only verify), `_can_skip_verify_logits`, grammar, logprobs, the sampler's `q_out` / `candidate_out`, the
   drafter's own KV writes, `spec_tp_sync`. Is there any batch composition (mixed greedy / sampled, filtered, padded,
   idle DP rank, eager fallback, bs above the graph buckets) in which a substituted token reaches a consumer that
   assumes it came from the lattice?
2. RANK AGREEMENT. The gate compares a float (walk confidence) with a constant. Under what conditions could two TP
   ranks see different lattice scores or a different history ring and therefore propose different tokens? What
   happens downstream if they do (the default sync mode of this tree is "rng")? Is any of that new compared with the
   stock walk's argmax over the same scores?
3. STATE. Every path that starts, restarts or ends a request against the ring and `best` (new request, cached-prefix
   later turn, chunked prefill over several passes, pipelined / SP prefill passes of this tree, retraction, abort,
   request-pool row reuse, disaggregated prefill): where is the ring written, and is there a path on which the first
   decode step reads rows it should not? Can `best` be left set by a step whose apply did not run?
4. KERNELS. Out-of-bounds or uninitialised reads / writes in `_lookup_tile`, `_apply_lookup` (incl. the confidence
   code), `store_lookup`: ring arithmetic at W = 131,072, positions near 0 and near W, `end - match_end`, padded lanes,
   NaN / inf scores, int32 / int64 mixes, the atomic max. Anything nondeterministic?
5. STARTUP AND HANG RISKS. Triton compilation: which kernels compile during graph capture, which lazily on the
   serving path, how many variants (constexpr combinations) per rank, and can 8 ranks compiling the same kernel at the
   same time fail (cache races)? New waits, collectives, host syncs? Anything that could throw inside graph capture
   on the judge but not on our rig (H200 v H100, 8 ranks v 4, batch buckets up to 32, 74K-token prompts, sequences
   up to ~86K)?
6. MEMORY AND TIME. Bytes per rank; host work added per decode step and per prefill pass; the worst-case search
   time at 32 requests (I measured 21 us typical, 110 us on periodic text).
7. RULES. Special-casing of the workload or load levels? Anything in the patch file's form (size <= 400,000 B, paths,
   line length)?
8. WHAT I MISSED. The single most likely way this candidate loses the run, and the cheapest local test that would
   expose it.
</questions>

<output_contract>
At most ~900 words. Findings ranked by (likelihood) x (cost). End with one line: "submit as is" / "submit after
fixing: ..." / "do not submit: ...".
</output_contract>
