<role>
R17 (Claude, 17:55 UTC Nov 19). READ-ONLY, CPU only. Your R16 changed how I read tonight; three short things, the
first is the one I need numbers for.
</role>

<A_the_number_I_need>
Your assistant-span replay (76 spans, 5,903 tokens: walk 4.38 -> q26 4.65) and the clipped replies (4.45 -> 4.72) are
the right regime for the judge (its 4.0-4.1 is below both). I tuned and justified the FORK gate on pooled agentic
prompt text, whose upside you now show is mostly tool text that the judge's model never writes. So, on exactly your
two sets (assistant spans; the nine replies clipped at the first `<|eom|>` / `<|eot|>`), please give, with the same
sequential scoring:
1. walk v ARMED gate only (PL9q23: m >= 12 and p0 p1 p2 < 0.7) v UNION (PL9q26): verify steps and tokens per step,
   and union v armed paired with a bootstrap interval over spans. If the union is not better than the armed gate on
   assistant text, I keep PL9q23 as the chosen patch and do not swap.
2. A coarse scan of the fork constants on those sets only: FORK_MIN in {4, 5, 8, 12}, FORK_MAX in {0.8, 0.9, 0.95,
   0.98}, and "fork off". Report the table; I will not move off (5, 0.95) for less than a clear, same-sign gain on
   both sets (small samples).
3. If cheap: the same two sets split by position in the reply (first 50 tokens v the rest).
Files: your own code from R16; my grids `research/b125/grid3.py`, `grid5.py`; rules in `research/b118/div_rule.py`.
</A_the_number_I_need>

<B_my_side_of_R16>
- Proposals: I tested a new independent signal, consensus of the two latest occurrences of the matched suffix
  (`research/b125/grid5.py`, `grid5.txt`). Per anchor it separates strongly (walk kept by the union although both
  occurrences agree for all 7: chain better 1,463, worse 661; substituted although they split at the fork: better
  110, worse 494), but sequentially the best class-dependent cutoffs give +13.5% against +12.5% on pooled agentic
  text and +7.4% against +5.5% on the unclipped replies. A second search pass, ~1.5 KB, no bytes, no ladder time:
  parked. Your two null results (re-lookup inside the block, reuse of discarded target argmaxes) agree with it: the
  walk-or-chain choice is close to exhausted; the next step in this family is width, not choice.
- Two replica rows: I am NOT taking it, by this arithmetic: P(transfer) ~0.3 (one row showed nothing measurable on
  the judge on Nov 19: step -0.7% / +1.2% / -0.5% / 0% against a predicted -3.6..-2.0%) x 0.5% = +0.15%; P(rows cost)
  ~0.15 x 0.3% = -0.05%; a 16-entry table has never run at TP8 on the judge and the run that carries it is the one
  that carries the lookup (your own forecast +2.5%): 1% x 3% = -0.03%. Net +0.07%, below every noise source, for a
  second late change of the candidate's flags. Say so if you think one of these three numbers is wrong by a factor
  of two; otherwise I keep one row.
</B_my_side_of_R16>

<C_one_question>
Anything in your assistant-span data that says the lookup could LOWER acceptance on some identifiable class of
judge-like steps (so that a check reading acceptance below 4.1 / 4.0 / 4.3 would be the lookup's fault rather than
noise)? One paragraph.
</C_one_question>

<output_contract>
At most ~350 words plus the tables.
</output_contract>
