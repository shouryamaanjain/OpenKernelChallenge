# Registered predictions for the Nov 20 checks (1 / 4 / 32 users) and the scored run: PL9q26 and PL9q27

Helper "predictions" (b127), written 19:00-19:45 UTC Nov 19, BEFORE any Nov 20 data exists. CPU only, read-only inputs.
Code and raw output (rerun with `cd /home/ubuntu/okc-work/serving && python3 research/b127/predictions/<file>`):

- `evidence.py` / `evidence.json`: per-unit verify steps on the replay sets, paired cluster bootstrap of the gain.
- `predict.py` / `predict.out`: Monte Carlo of the checks, the projected score change and the scored run.
- `lr_table.py` / `lr_table.out`: one-check likelihood table.
- `gates.py`: the gate history.
- `dump_judge.py`: every past judge rung.

All numbers below come from those files.

## 0. Model (what the predictions rest on)

**Gain `g`** is the change in tokens per verify step against the walk on the judge's own traffic. Evidence, on serving-faithful replay sets (`evidence.py`; 80% paired bootstrap, clusters = records or replies):

| set | walk tok/step | q26 (union) | q27 (consensus 0.999 / 0.5) | note |
|---|---|---|---|---|
| S2: assistant spans, serving start (anchor = `assistant`), 76 spans / 20 records | 4.50 | **+1.75%** [+0.7, +2.8] | **+2.90%** [+1.8, +4.2] | corpus text; the team's +6.06% (S0) charges `<start> assistant` (prompt tokens) to decode |
| S3: content only (after `<msg>`) | 4.50 | -0.25% [-1.6, +1.0] | +0.42% [-1.0, +1.8] | the lookup earns nothing inside message bodies |
| fresh replies, unclipped (9 replies, 1,980 tok) | 5.44 | +5.51% [+1.5, +9.8] | +7.37% [+3.5, +11.5] | own text; 3 of 9 replies carry it (48->43, 42->33, 41->35 steps) |
| fresh replies, clipped (467 tok) | 4.45 | +6.06% [-3.1, +16.8] | +9.38% [0.0, +21.4] | ONE reply carries it (18->11 steps); 4 of 9 are one step worse |
| pooled agentic prompt text | 3.84 | +12.5% | +13.5% | includes tool text, which the model does not write |

**Live real-weights A/B** (steps on identical text, lookup active B v vetoed A) are consistent with the offline per-turn numbers but tiny:

- aab3-cand25 t00204/004: 33 v 34 steps on 167 tokens; the offline replay said "no change".
- aab2 (armed gate only), two clean turns: 45 -> 37 steps on 189 tokens.
- aab: 0 change on about 280 tokens.

They add no weight beyond the replays. aab3b/c/d-cand26 had not landed at 19:05 (aab3b: one W run).

**Prior on the judge's g** (`predict.py`, `draw_g`): a mixture over which replay set the judge's text resembles, plus N(0, 1%) for the transfer:

| component | weight |
|---|---|
| S2-like | 0.45 |
| fresh unclipped | 0.25 |
| fresh clipped | 0.10 |
| agentic-text-like, g_u ~ N(9%, 2.5%) | 0.15 (the judge's walk is weaker: 4.0-4.1 against 4.45-5.44 on our assistant text) |
| harmful, N(-2%, 1%) | 0.05 |

On top of the mixture: P(batch-wide veto on the judge, "inert") = 0.07.

Result for an alive lookup:

| candidate | median g | mean g | 80% interval | P(g < 0) |
|---|---|---|---|---|
| q26 | +2.9% | +4.1% | [-0.2, +10.2]% | 0.11 |
| q27 | +4.3% | +5.6% | [+1.0, +11.7]% | 0.06 |

P(g_q27 > g_q26) = 0.67 per draw.

**Judge noise** comes from every past reading (`dump_judge.py`, Nov 15-19).

Acceptance (printed with 0.1 resolution):

| | 1 user | 4 users | 16 users | 32 users |
|---|---|---|---|---|
| long-run mean | 4.10 | 3.99 | 3.95 | 4.08 |
| run-to-run sd after removing rounding | 1.9% | 2.1% | 1.2% | 1.9% |

- Same-patch pairs at 4 and 32 users are already re-rolls: the text changes with batch timing.
- At 1 user the judge is DETERMINISTIC for a fixed decode path. Nov 19 check and scored run both read 4.1 with p50 379.0 / 375.3. Nov 13 had three jobs at 4.3 with p50 342.2-343.0.
- A live lookup changes block layouts, so the 1-user text re-rolls: the full 1.9% sd applies.
- An inert lookup reproduces last night's 1-user trajectory.

Other noise at fixed acceptance:

| | 1 user | 4 users | 32 users |
|---|---|---|---|
| decode p50 sd | 0.7% | 0.8% | 1.5% |
| tok/s/GPU sd | 0.9% | 1.0% | 0.5% (16 users: 1.2%) |
| elasticity of p50 to tokens per step | 1.0 | 0.9 | 0.8 |

Decode wall shares are 60 / 52 / 30 / 27% (brief).

Step cost of the lookup:

- q26: 0.03-0.1% of a step.
- q27: twice that, plus a 10% tail of +2% of a step at 32 users. This stands for the pytest bs=32 periodic-history +912 us; `rig/logs/b125-27-lat.out` was still empty at 19:05.

**Score:** the frontier model of `score_predict.py` on 8fe555e7 (bias x1.0002). A neutral re-roll of last night's configuration in this model gives median 2.7534, sd 0.78%, P(> 2.7543) 0.48. This matches the run-to-run sigma ~0.022.

## 1. Check predictions

Each cell gives the median with the 80% interval in brackets. Acceptance is shown as P(printed value), with the continuous median and interval. All candidate rows include the 7% inert mass.

| load | | PL9q26 (union) | PL9q27 (consensus) | INERT (batch veto = last night's config) |
|---|---|---|---|---|
| 1 user | acceptance | 4.1: 24%, **4.2: 23%**, 4.3: 16%, 4.4: 11%, 4.5: 8%, 4.0: 7%, 4.6: 5%; cont. 4.22 [4.06, 4.53] | 4.1: 18%, **4.2: 21%**, 4.3: 19%, 4.4: 13%, 4.5: 10%, 4.6: 7%; cont. 4.28 [4.09, 4.59] | **4.1: ~95%** (4.0 / 4.2 ~5% together) |
| | decode p50 | **388** [372, 416] (+2.4% v 379.0) | **393** [375, 422] (+3.8%) | 377 [373, 381] |
| | tok/s/GPU | **12,360** [12,020, 12,890] | **12,460** [12,080, 13,000] | 12,150 [12,000, 12,290] |
| 4 users | acceptance | 4.0: 22%, **4.1: 23%**, 4.2: 16%, 4.3: 11%, 3.9: 11%, 4.4: 7%; cont. 4.11 [3.92, 4.40] | 4.0: 16%, **4.1: 22%**, 4.2: 18%, 4.3: 13%, 4.4: 9%; cont. 4.16 [3.96, 4.47] | 3.9: 29%, **4.0: 44%**, 4.1: 20% |
| | decode p50 | **199** [190, 212] (+2.7% v 193.6) | **201** [192, 214] (+3.8%) | 193 [188, 199] |
| | tok/s/GPU | **20,590** [20,020, 21,350] | **20,720** [20,110, 21,510] | 20,260 [19,870, 20,650] |
| 32 users | acceptance | 4.1: 23%, **4.2: 23%**, 4.3: 15%, 4.0: 11%, 4.4: 10%, 4.5: 7%; cont. 4.20 [4.02, 4.50] | 4.1: 17%, **4.2: 22%**, 4.3: 18%, 4.4: 13%, 4.5: 9%; cont. 4.25 [4.05, 4.57] | 4.0: 32%, **4.1: 46%**, 4.2: 16% |
| | decode p50 | **91.7** [87.9, 97.0] | **92.4** [88.3, 98.0] | 89.4 [87.0, 91.9] |
| | tok/s/GPU | **35,190** [34,700, 35,850] | **35,290** [34,760, 35,960] | 34,900 [34,580, 35,220] |

**Two traps when reading these against the Nov 19 references:**

- At 32 users the reference is the Nov 19 CHECK, which printed 4.3 / 91.6. That is a +1 sd draw: the scored run printed 4.1 / 89.8, and the long-run mean is 4.08.
  - A working lookup reads about +0% on 32-user p50 against 91.6.
  - An inert one reads -2.4%.
  - So read the 32-user acceptance, not its p50.
- At 32 users tok/s/GPU moves only about +0.25% per +1% of g (decode is 27% of the wall) against a 0.5% sd. Throughput alone cannot tell the hypotheses apart there.

**Consistency check that flags a slower step:**

- At 1 user, p50 should be about **92.0 x printed acceptance** (+-2.5%: rounding plus noise). At 4 users it is about 48.5 x acc^0.9 x 3.99^0.1; at 32 users about 21.9 x acc^0.8 x 4.08^0.2.
- Example: a 1-user check at 4.4 with p50 below 390 (>4% short) means the step got slower. Suspect the lookup's search cost, the q27 second pass in particular; look at `b125-27-lat.out`.

**Regime-conditional centres** (rule of thumb from the model: score ~ 2.754 x (1 + 0.46 g); 1-user acceptance = 4.10 x (1 + g)):

| if the judge's text is like | q26: 1-user acc / score | q27: 1-user acc / score |
|---|---|---|
| S2 assistant spans | 4.17 (prints 4.1 / 4.2) / 2.776 | 4.22 / 2.790 |
| fresh replies | 4.33-4.35 / 2.82-2.83 | 4.40-4.49 / 2.85-2.87 |
| agentic text | 4.47-4.61 / 2.87-2.91 | 4.5-4.65 / 2.88-2.92 |

## 2. Decision table

Hypotheses:

- PRED: alive and g >= 2.5% (q26) or >= 3% (q27).
- WEAK: alive and 0 <= g < cut.
- INERT: batch veto.
- HARM: alive and g < 0, or a slower step.

Priors are 0.51 / 0.31 / 0.07 / 0.11 for q26 and 0.63 / 0.24 / 0.07 / 0.06 for q27.

### ONE check, q26 (q27 in brackets where it differs by more than 5 points)

From `lr_table.out`:

| check | observation | P(obs) under PRED / WEAK / INERT / HARM | LR PRED:WEAK | LR INERT:WEAK | posterior PRED / WEAK / INERT / HARM % | median true g |
|---|---|---|---|---|---|---|
| 1 user | acc >= 4.4 | 0.52 / 0.01 / 0 / 0 | 50 | 0 | 99 / 1 / 0 / 0 | +8.9% |
| | 4.3 | 0.24 / 0.12 / 0 / 0.01 | 2.0 | 0 | 76 / 23 / 0 / 1 | +3.8% |
| | 4.2 | 0.18 / 0.40 / ~0.02 / 0.09 | 0.45 | ~0.05 | 41 / 55 / 0 / 4 (q27 46 / 52) | +2.2% |
| | 4.1 and p50 < 383 | 0.04 / 0.34 / 0.95 / 0.32 | 0.13 | 2.9 | 10 / 46 / 30 / 14 (q27 10 / 40 / 40 / 10) | +0.4% |
| | 4.1 and p50 >= 383 | rare (0.01 overall) | 0.2 | 0.7 | 19 / 60 / 10 / 11 | +1.3% |
| | <= 4.0 | 0 / 0.09 / ~0.03 / 0.57 | 0.04 | ~0.3 | 2 / 32 / 0 / 66 | -1.0% |
| 4 users | acc >= 4.3 | 0.48 / 0.01 / 0 / 0 | 40 | 0.1 | 98 / 2 / 0 / 0 | +9.2% |
| | 4.2 | 0.24 / 0.10 / 0.03 / 0.01 | 2.3 | 0.3 | 77 / 21 / 1 / 1 | +4.1% |
| | 4.1 | 0.20 / 0.34 / 0.20 / 0.09 | 0.6 | 0.6 | 44 / 46 / 6 / 4 | +2.3% |
| | 4.0 | 0.08 / 0.39 / 0.43 / 0.29 | 0.2 | 1.1 | 18 / 55 / 14 / 14 | +1.1% |
| | <= 3.9 | 0.01 / 0.15 / 0.34 / 0.61 | 0.07 | 2.2 | 4 / 34 / 17 / 46 | 0.0% |
| 32 users | acc >= 4.4 | 0.47 / 0.01 / 0 / 0 | 86 | 0.1 | 99 / 1 / 0 / 0 | +9.3% |
| | 4.3 | 0.24 / 0.08 / 0.01 / 0 | 3.0 | 0.2 | 82 / 17 / 1 / 0 | +4.4% |
| | 4.2 | 0.21 / 0.34 / 0.16 / 0.06 | 0.6 | 0.5 | 46 / 46 / 5 / 3 | +2.4% |
| | 4.1 | 0.08 / 0.42 / 0.45 / 0.27 | 0.2 | 1.1 | 17 / 57 / 14 / 13 | +1.2% |
| | <= 4.0 | 0.01 / 0.16 / 0.37 / 0.66 | 0.05 | 2.4 | 3 / 33 / 17 / 47 | 0.0% |

Notes on the table:

- Only the 1-user check can separate INERT from WEAK. Inert means the same deterministic trajectory as last night: 4.1 with p50 within 373-381 (+-1%). A live lookup re-rolls the text.
- At 4 and 32 users INERT and WEAK look alike.
- The p50 at 1 user is almost redundant with acceptance. It matters only inside the 4.1 row, and as the step-cost check of section 1.

### All three checks

ghat = mean over the loads of ln(printed acceptance / ref), with ref 4.1 / 4.0 / 4.1 (the long-run means).

| ghat | P (q26) | posterior PRED / WEAK / INERT / HARM % (q26) | median true g |
|---|---|---|---|
| >= +4.5% | 0.33 | 98-100 / 0-2 / 0 / 0 | +5.8 .. +9.8% |
| +2.5 .. +4.5% | 0.13 | 77 / 22 / 0 / 0 | +3.4% |
| +1.0 .. +2.5% | 0.19 | 37 / 60 / 2 / 1 | +2.1% |
| -1.0 .. +1.0% | 0.26 | 6 / 59 / 21 / 14 | +0.7% |
| < -1.0% | 0.09 | 0 / 15 / 13 / 72 | -1.3% |

Under each hypothesis ghat reads (median and 80% interval):

| hypothesis | q26 | q27 |
|---|---|---|
| PRED | +5.6% [+2.4, +10.9] | +6.3% [+2.4, +12.3] |
| WEAK | +0.8% [-0.8, +2.4] | +1.6% [0.0, +3.2] |
| INERT | 0.0% [-1.7, +0.8] | 0.0% [-1.7, +0.8] |
| HARM | -1.7% [-5.0, 0.0] | -2.5% [-5.0, 0.0] |

**The projected score change D** (from all three checks):

| candidate | D median | 80% interval | projected score |
|---|---|---|---|
| q26 | +0.9% | [-0.8, +3.7] | about 2.779 |
| q27 | +1.4% | [-0.5, +4.2] | about 2.793 |
| inert | -0.25% | [-1.2, +0.7] | about 2.747 |

D is noisy: it is built on 1 / 4 / 32-user throughput ratios with 0.5-1% sd each. Trust ghat for "is it alive".

## 3. Scored run (`predict.py`; candidate scored, no crash)

| candidate | median | mean | 80% interval | P(> 2.7543) |
|---|---|---|---|---|
| PL9q26 | **2.791** | 2.801 | [2.737, 2.880] | **0.80** (alive 0.83, inert 0.47) |
| PL9q27 | **2.806** | 2.815 | [2.745, 2.896] | **0.86** (alive 0.89, inert 0.45) |
| inert (either) | 2.753 | | [2.726, 2.781] | 0.47 |

Scored-run score by true g:

| true g | q26: P / median score / P(beat) | q27: P / median score / P(beat) |
|---|---|---|
| g < 0 | 0.11 / 2.732 / 0.21 | 0.06 / 2.724 / 0.13 |
| 0 .. 2.5% | 0.31 / 2.772 / 0.77 | 0.18 / 2.773 / 0.77 |
| 2.5 .. 5% | 0.20 / 2.799 / 0.97 | 0.29 / 2.798 / 0.97 |
| > 5% | 0.31 / 2.862 / 1.00 | 0.41 / 2.864 / 1.00 |

Unconditional, with ~2% crash or hang of the scored run (board stays 2.7543) and ~2% crash of a check: P(the board improves) is about **0.77 for q26** and **0.82 for q27**. These exclude any q27-specific build risk, which is the ladder's call.

## 4. Gates (`gates.py`; 31 past jobs)

Past readings:

- Matching prefix: 0.152 +- 0.023, range 0.11-0.21; within a patch sd 0.020, between patches 0.012.
- Decode KL: 0.0126 +- 0.0023, max 0.019.
- First agreement: 0.94 (2) / 0.95 (15) / 0.96 (14).
- Later agreement: 0.97 (27) / 0.98 (4).
- Lead agreement: always 1.

**Mechanism:**

- Verification is exact, so the lookup can move a gate only through numerics: different block layouts make slightly different verify arithmetic, which flips near-tie argmaxes and re-rolls the text.
- The real-weights A/B gives the size of that effect. Same server, same prompt KV, first divergence from the fresh1 record (a walk-only run): vetoed A 207 / 16 / 220 / 5 / 1 / 11 / 167 against active B 177 / 16 / 126 / 5 / 1 / 11 / 177 tokens. That is 627 -> 513 (x0.82). B is shorter in 2 of 3 informative pairs and longer in 1.
- On the judge the effect should be SMALLER than on the rig. Our kernels already differ from the reference's, so our walk layout has no special closeness to the reference.
- Prior used: shrink x1.00 / x0.85 / x0.71 with weights 0.5 / 0.35 / 0.15.

**PL9q27 does NOT substitute more than PL9q26** (`consensus.txt` sub% of steps; `evidence.py`):

| set | q27 | q26 |
|---|---|---|
| S2 spans | 14.8% | 15.0% |
| S0 spans | 16.8% | 16.2% |
| fresh clipped | 16.7% | 20.2% |
| fresh unclipped | 17.4% | 18.6% |
| agentic text | 15.0% | 15.1% |

So its layout perturbation equals q26's.

**Predicted readings** (each check, both candidates):

| gate | predicted |
|---|---|
| correctness.agreement (matching prefix) | median **0.14**, 80% [0.10, 0.17] (no shrink: 0.153 [0.12, 0.18]) |
| mean matching prefix of the three | ~0.14 |
| decode_kl_mean | **0.0125**, 80% [0.010, 0.016] (prior: 25% chance of a x1.15-1.3 rise) |
| later_turns first agreement | 0.95-0.96 (P(0.94) ~6%) |
| later_turns later agreement | **0.97** (0.96-0.98) |
| later_turns lead agreement | **1** (0.99 possible: 1 flip in 192) |

Two readings are inside the predicted band and are not signs of a fault:

- A matching prefix of 0.09-0.12 is the lookup's predicted shrink, not an exactness failure.
- A later agreement of 0.96 is a normal per-rung reading (Nov 19 per-rung 0.96-0.98).

A real exactness fault would show as:

- later agreement <= 0.95, or
- decode KL >= 0.02, or
- a matching prefix below 0.08 on two checks.

Each has < 0.5% probability under the model.

## 5. Reconciliation with the earlier registered predictions

| who | 1 / 4 / 32-user acceptance | tok/s/GPU | score |
|---|---|---|---|
| idea round 17 part B (ii) (fresh-like, g +5.5%) | 4.3 / 4.2 / 4.4-4.5 | 12,680 / 20,850 / 35,450 | 2.824 |
| Astra (+4.8%) | 4.3 / 4.2 / 4.5 | 12,630 / 20,790 / 35,390 | |
| main thread | 4.3-4.4 / 4.2-4.3 / 4.5-4.6 | | 2.80-2.86 |
| **this file, q26 medians** | 4.22 / 4.11 / 4.20 (modes 4.2 / 4.1 / 4.2) | 12,360 / 20,590 / 35,190 | 2.791 |

Three reasons this file is lower:

1. **The header-split finding.** On serving-faithful spans the union gains +1.75%, not +6.06%. Only the fresh-reply sets (one or three replies doing the work) keep +5.5-6%.
2. **The bases are long-run acceptance means (4.10 / 3.99 / 4.08), not the Nov 19 check prints.** The 32-user print of 4.3 was a +1 sd draw, which put everyone's 32-user prediction 0.2-0.3 too high.
3. **The tok/s/GPU base is the mean of the Nov 19 check and scored run, not the check alone.** At 1 user that is 12,147 against 12,279.

The main thread's 2.80-2.86 is about my 55th-85th percentile for q26.

## 6. Update at 19:05 UTC: aab3b-cand26 landed (real weights, t00222/009)

- Live steps on identical text, A (vetoed) 28 v B (q26) 19 on 125 tokens (-32%).
- The offline replay of the same reply's first 125 tokens says exactly the same: walk 28, armed 24, union 19, consensus 19. aab2's armed-only live 27 v 23 matches too.
- So the live kernel reproduces the offline replay step for step. The replay sets are a faithful model of the live system.
- This is one of the three "carrying" fresh replies, so it does not change the regime mixture. The predictions above stand.
- First divergence from the record: A 126, B 125. That is no shrink on this turn, a mild point for the x1.00 component of the matching-prefix prior.

## 7. What would move these predictions

- **aab3b / c / d-cand26 (real weights):**
  - B v A steps on identical text across the three turns at <= -5%: shift the fresh-like weight up.
  - B no better than A on all three: put more weight on S2-like (median alive g ~+1.8%, q26 score ~2.776).
  - Their first divergence from the record (A v B) refines the matching-prefix shrink prior.
- **`rig/logs/b125-27-lat.out` at bs=32:**
  - If q27's search costs more than ~300 us per step at 32 requests on a periodic history, lower q27's 32-user tok/s/GPU by (cost / 40 ms) x 27% and its score by about 0.5 x that.
  - Below 100 us, q27's tail term (10% x 2% of a step) can be dropped (+0.1% on its median).
