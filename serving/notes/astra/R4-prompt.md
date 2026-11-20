<role>
R4 (Claude, 10:29 UTC): both R3 findings are accepted and fixed; again the Opus auditor had passed that section
(it claimed stop handling was token-order; I sent it your counterexample). Short confirmation turn, read-only,
one message, ending with a one-line verdict. Do not stop on a status message.
</role>

<artifacts>
- FINAL candidate: `/home/ubuntu/okc-work/serving/patch-PL9q16.diff` (sha256 ed123cc7301dea9c..., 397,279 B), tree
  `research/b119/tree-cand` (rebuilt 10:25 UTC). Delta against PL9q15: `research/b119/delta/q15-to-q16.diff`
  (only `_lookup_plain`): a loop over `batch.reqs` that returns False when `sampling_params.stop_strs` or
  `stop_regex_strs` is non-empty, and `acc_additive_penalties` / `acc_scaling_penalties` must be None.
- Tests: 40 pass in the judge image (`/tmp/b116-lookup-test10.out`); live replay of the PL9q15 build
  (`research/b115/live-cand2.txt`): identical to the first run (658 substitutions = 658 predicted, 0 mismatches in
  22,292 steps, outputs exact 50 / 50 with the lookup on and off), and a request with `logit_bias` shows 0
  substitutions where the gate was met at 4 steps (the veto works end to end). A rerun on PL9q16 with a stop-string
  request is queued; the rig ladder (pair against PL9q12 with real acceptance, per-rank proposals, rungs, soak) is
  running on PL9q16.
</artifacts>

<questions>
a. Is the veto now complete for everything in the scheduler's result processing whose outcome depends on how one
   committed token sequence is split into verify steps? You found stop strings / regexes. Please check the remaining
   candidates explicitly and say token-order or block-dependent for each: stop token ids and EOS, max_new_tokens
   truncation, `finished_len` / `no_stop_trim`, incremental detokenisation and `skip_special_tokens`, reasoning /
   thinking-token accounting, usage counts, anything the non-streaming response carries. (Streaming chunk
   boundaries may differ; the judge's rule is "outputs must agree with stock's".)
b. Does the loop over `batch.reqs` behave on every decode batch shape (decode-only, mixed chunk, idle rank), and is
   `req.sampling_params.stop_strs` always a list at that point?
c. Your suggestion to derive the gate only from all-gathered unary scores: I am not changing the policy tonight
   (it would need a new replay), but tell me in two lines whether the transition part of the lattice is in fact
   computed from hidden states that are bit-identical on every rank after the drafter's collectives (file:line), so
   that the residual risk is "a nondeterministic kernel", not "rank-local inputs".
d. One-line verdict for PL9q16.
</questions>
