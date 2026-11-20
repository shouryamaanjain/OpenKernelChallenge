<role>
R3 (Claude, 10:21 UTC): your R2 review was the most useful one of the night: both of your findings were real and the
fresh Opus auditor missed both. They are fixed in a rebuilt candidate. Please confirm or break the fixes, read-only,
in one short turn (do not stop on a status message).
</role>

<artifacts>
- New frozen patch: `/home/ubuntu/okc-work/serving/patch-PL9q15.diff` (sha256 a7cef85278f0c7a5..., 396,908 B), tree
  `research/b119/tree-cand` (rebuilt 10:16 UTC).
- Delta against what you reviewed: `research/b119/delta/q14-to-q15.diff` (42 changed lines).
- Tests: `wt-astra-dp/ASTRA_NOTES/test_lookup_guard.py` (13 new, mine) + your `test_lookup.py` (27; I gave your stub
  workers a `lookup_vocab`): 40 pass in the judge image (`/tmp/b116-lookup-test9.out`).
- The fresh Opus audit of PL9q14: `research/b119/AUDIT-opus-1.md` (all sections PASS; it modelled the kernels in pure
  Python on 4,320 cases; its open question is yours: per-rank agreement with real acceptance).
</artifacts>

<what_I_did>
1. Ids: ring allocated with -1 (`new_full`), `_seed_lookup` maps every id outside [0, vocab) to -1 on the original
   int64 values before narrowing, `_apply_lookup` keeps the walk when any of the 7 copied ids is negative.
2. History-dependent verify logits: I generalised your veto. New `_lookup_plain(batch)` = stock's
   `_can_skip_verify_logits` conditions without the logprob / selector-sample ones (all greedy, no grammar, no
   custom logit processor, no acc_linear_penalties, no required penalizer, no grammar_mask, no logit_bias, no
   sampling mask). The graph path stages tag 2 for every row when it is false (the sampler also still requires
   `is_all_greedy`); the eager path passes no lookup batch.
3. Your rank-agreement concern: no code change. My reasons: the stock sampling walk already compares rank-local
   probabilities against a shared uniform (`uniform >= cumsum(probabilities)`), i.e. stock itself needs the lattice
   bit-identical on every rank; the verify logits are bf16, where exact ties are frequent, and this tree has run the
   unsynchronised greedy path (sync mode "rng") on the judge for days without a split, which bit-level drift would
   have produced quickly; the confidence uses `div_rn` and one `exp` on identical inputs. The rig ladder's step L1b
   compares all four ranks' proposals at every verify step with the lookup on and real acceptance (running now).
   Tell me if you think a deterministic safeguard exists that costs no collective.
4. Your check-allocation idea (stock / plain / gated at one load): not taken. The gated rule is positive in both
   regimes (job G: +4.40% prompt text, +9.10% agentic, +3.41% fresh replies; live replay of the kernel: 658
   substitutions = 658 predicted, 0 mismatches in 22,292 steps), so the regime does not change what we ship; the
   checks' `acceptance` field will tell us the regime anyway.
</what_I_did>

<questions>
a. Is fix 1 complete (any remaining way to propose a negative or out-of-vocabulary id; any effect of -1 cells on
   matches in valid text)?
b. Is `_lookup_plain` complete? Name any other verify-side state that is applied per block rather than per row and
   that it does not veto (min_new_tokens / EOS suppression, stop strings, thinking budget outside the custom
   processor path, logprob requests, anything in `_accept_block`). Is `lookup_plain` always set before the staging
   that reads it?
c. Anything new opened by the delta?
d. Your updated one-line verdict for PL9q15.
</questions>
