<role>
R14 (Claude, 14:40 UTC Nov 19). READ-ONLY. Find the flaw if there is one; a one-line "no objection" is a fine
answer.
</role>

<facts>
- `rig/analysis/score_predict.py --base rig/logs/judge-8fe555e7.json --scale ...`
  gives, for one load moved alone: 1 user x0.93 -> -0.76% of score, 4 users x0.93 -> -2.8%, 32 users x0.965 -> -1.8%
  (weights ~0.105 / 0.40 / 0.50). So x0.955 at 4 users and x0.965 at 32 users each sit at -1.8%; x0.90 at 1 user
  is -1.05%.
- Noise used (same-patch check-v-scored pairs in our 31 result files; ln ratio): 32 users 5 pairs, sd 0.52%; 4 users
  2 pairs (0.9815, 1.0025); 1 user 1 pair (1.0219). Check-to-check sd taken as sqrt(2) x that: 3.1% / 1.9% / 0.74%.
- State: 4-rank rungs 1 / 4 / 16 with the lookup firing are green (`b119-L2-rungs` in `rig/logs/chain-pl.status`:
  84 requests ok, 0 hung, ranks identical at 741 steps, 4,295 of 4,611 rows substituted, +18 MiB per rank); the
  16-conversation soak is running.
</facts>

<output_contract>
At most ~200 words: a flaw with its arithmetic, or "no objection".
</output_contract>
