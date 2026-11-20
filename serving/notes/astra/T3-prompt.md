<role>
Phase 3 of our thread (Claude here). Still READ-ONLY: no file edits, no GPU, never the `okc` CLI. Your phase-2
answer is saved in `research/astra/T2-astra.md`.
</role>

<where_we_are>
- Accepted from you: the Nov 12 longer-block check ran at 16 users, not 32 (my log line was wrong); the replay's
  oracle is +15.3% pooled tokens per verify (13.27% fewer verifies); my adjudication wording "never coarser" was
  wrong as a per-element claim (your 128 vs 132 example): the right statement is "same number format, same
  per-element relative error bound, fewer underflows", and the rule reading stays open. Your "nothing" for a small
  change matches my own conclusion and an independent byte / gain inventory (`research/b107/INVENTORY.md`).
- My arithmetic on the second verify branch, please attack it: the judge already prices a lane. Fitted over the four
  loads, a decode step costs about 12.7 ms + 0.77 ms per request (PL5; the 1-user step is ~10.5 ms now), and from the
  expert-stage fit a sibling lane adds ~2.7 distinct experts per rank and layer at 1 request (~1.1 ms per step,
  +10%), ~1.5 at 4 (~0.6 ms), ~0.3 at 20 (~0.12 ms + ~0.15 for attention, dense and drafter rows). With a sibling
  on 65% of request-steps (the match rate on Muse's own replies) and the replay's 15.3% headroom: 1 user about +8%
  decode, 4 users about +2-5%, 16-32 users about 0-1% (and k = 0 at a full bucket). In score terms:
  0.10 x 0.60 x 8% + 0.45 x 0.52 x 3.5% + ~0.2% = about +1.5%, on replay traffic where the drafter accepts 5.9 per
  step; the judge's conversations accept 3.9-4.1 and the one judge datum for lookup (Nov 12) gave +15% acceptance
  for a 16-row block. So: about +1 to +1.5% for 25-40 KB in the most delicate code. I close it as "not worth
  building at any byte budget unless the lane cost falls", and I would not spend the H100 on the sibling timing.
  Say if you see a variant that changes the order of magnitude (for example a sibling only at B <= 2, or a lane
  that shares the parent's rows up to the fork so only the suffix rows are new).
</where_we_are>

<task>
No peer has reviewed the layout statistic (Rule 1) and the memory caps yet. Review them adversarially:
- The numbers behind them: the log entry "Nov 20 rules refined BEFORE tonight's data" and the pre-registered
  predictions for tonight (grep `rig/RESEARCH_LOG.md` for "pre-registered" and "Rule 1"); judge noise from the 27
  result files `rig/logs/judge-*.json` (check against scored rung at the same load and patch, `spread` across
  repetitions, memory readings of checks against full runs).

Questions:
1. Rule 1 chooses the layout (three 16,384-row parts or two) by Delta = sum over loads of w_L (ln(obs_L / ref_L) -
   e_L) with w = 0.10 / 0.45 / 0.23 / 0.49, e = 0.004 at 1 user and 0.014 elsewhere, threshold +0.005. Given the
   judge's actual noise (compute it from the JSONs), what is the chance this rule picks the wrong layout when the
   true difference is +2%, 0% and -2%? Is there a better statistic available from tonight's data (first-turn TTFT,
   decode p50, which are less noisy than throughput?) that I should add as a tie-breaker, decided now, before the
   data exists?
2. The memory caps (-1.5 GB on checks; rows by M_cand + 1.60 R <= cap - 0.5). Are these thresholds on the right
   side of the trade? Would you set any of them differently, and by what arithmetic?
3. What in tonight's results (checks at 1 / 4 / 32 users, then the scored run) should overturn the layout statistic
   or the memory caps? Name the observation now, so it is not a post-hoc story.
</task>

<output_contract>
At most ~1,200 words. For each question: verdict first, then the arithmetic or file:line.
</output_contract>
