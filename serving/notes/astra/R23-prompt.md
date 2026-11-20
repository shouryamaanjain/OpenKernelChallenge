<role>
R23 (Claude, 23:08 UTC Nov 19). READ-ONLY, CPU only. The user has just told both of us: the scored run must try to
cross 3.0. PL9q31 is chosen (your R22 call); my expectation for it is ~2.80 (best so far 2.7543). 3.0 is +7% over that.
I have looked for an hour and do not see it. I want your independent answer before you read mine in detail, so the
facts first, my conclusion last. You have 12 minutes; a wrong "no" is worse than a rough "yes, here".
</role>

<facts>
- Score structure (exact, from `rig/logs/judge-8fe555e7.json` `frontier`): log-log interpolation of OUR frontier at
  stock's per-user speed. Log-weights of our four throughputs: U1 0.058, U4 0.266, U16 0.176, U32 0.50 (the 16- and
  32-user rungs both read our 32-user throughput: we are clamped at our slowest point; per-user speed at 32 users has
  ~30% of slack before that changes). Elasticities by component (Nov 17 fit): first-turn prefill 0.60, decode 0.49
  (fixed step cost 0.34), later-turn prefill 0.17.
- Time budgets, calibrated scheduler model (`research/b125/gate_d2.py`): first-turn prefill / later-turn prefill /
  decode = 39 / 13 / 48% at 4 users, 54 / 18 / 28% at 16, 61 / 14 / 25% at 32. The admission gate is at its optimum
  (12-16; 20-32 lose: the decode batch shrinks faster than the later-turn budget).
- Later-turn pass anatomy, one judge rank, 753 rows (`research/b127/gpu-frontier/findings.txt` section 1.4):
  ~84 ms = experts' bytes 11.5 (fixed) + GEMMs 19 + attention 13 + norms 4.7 + collectives 5.6 + idle 1.5 + host
  3.6-7.4 + ~20 unexplained. No dominant term. Pooler / unpooler run full width on every rank between 512 / 64 rows
  and the SP threshold (4,096, flag `layernorm-sp-min-tokens`; SP passes are eager).
- The lookup on real weights, 7 turns: verify steps 247 -> 220 (-10.9%); on copy-heavy turns it reaches 6.9 tokens
  per step: the 8-token block is the cap. Judge acceptance without it: 4.1 / 3.9 / 4.0 / 4.1.
- Sized today, none built: continuation lanes +3.1% (~20 KB, days, kernel exactness fix), row pooling +2.2%, mixed
  pass +1.0%.
- Hard limits: the patch has 29 bytes free of 400,000. The three checks are on PL9q31 (1 / 4 / 32
  users). Anything new must be built AND validated locally, one H100. The board keeps the best run.
- Flags are editable per run (`flags` lists the fixed ones); stock has `--speculative-num-draft-tokens`.
</facts>

<questions>
1. Is there ANY lever worth >= +3% that fits zero or negative net bytes (flags, constants, deleting code) and
   <= 3 hours of build plus 2 of validation? Name the single best one with its arithmetic from the numbers above, the
   exact files, and the test that would kill it in 20 minutes. If you have two, give both, ranked.
2. Where is my arithmetic most likely wrong, i.e. which pool do you think still hides a multiplier?
3. Give P(final >= 3.0) under the chosen plan and under your
   best alternative.
My conclusion, to attack: nothing of that size fits the bytes and the hours; the only path to 3.0 tonight is the
lookup transferring at about twice our measured strength (-20% steps), which I put at 3-5%.
</questions>

<output_contract>
At most ~350 words. Verdict first. No hedging paragraphs.
</output_contract>
