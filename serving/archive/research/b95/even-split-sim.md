# Even split of a lone prompt's last two chunks vs halves: CPU simulation (b95, Nov 17 ~20:40 UTC)

Files (new, `research/b95/`): `sched_sim_even.py` (copy of `b86/sched_sim_pl.py` + options), `check_repro.py` (+`.out`),
`even_sweep.py` (`main_grid.out/.json`, `sens.out`), `lone_prompt_cost.py` (+`.out`), `lone_stats.out`, `diag_h1.out`.

## Verdict: KILL the even split
- 4-user throughput gain: +0.12% (today's layout), +0.06% (A3), -0.09% (D), under the 0.3% bar at every H.
- Where halves is usable (H <= 1.5) the even split never beats it. On a lone tail both save the same 110 ms today;
  in A3 halves saves more (110 against 90 ms). On top of halves it adds +0.00 / -0.04 / -0.07 score points (today /
  A3 / D). Halves also reaches the 41 later-turn one-part SP passes per 32-user run; the even split cannot.
- It pays only where halves is host-bound (H >= 2.5): +0.26% score today, +0.09..0.18 in A3, +0.01 in D. Even then
  only in a lone-only, layout-aware form; the rule as written in ideas.md (always split at the head) loses 1.7%.

## Model: what I assumed
- Base: `b36/calibration_joint_v2.json` member 0 check3: one-part SP pass (NCCL) 120 + 0.02545 ms/row, attention
  0.000165, decode 12.7 + 0.77 B, gate 12. Chunk 32,768 (today, A3) or 49,152 (D).
- Parts: exactly snap-PL9q3's `pipeline_cuts` (part 16,384 / 10,928 / 16,384; a cut every part's rows while >= 4,096
  remain). Halves cut a one-part SP pass of >= 4,096 rows at ceil_align(n // 2, 8). A pass of >= 2 parts is
  pipelined; this replaces `PIPE_MIN`.
- GPU cost of a pipelined pass is the simulator's own line, SP0P 10 + SP1P x rows + attention. SP1P = 0.0212 for two
  parts, 0.019838 for >= 3 (timeline simulator with the power-cap stretch, log Nov 17 14:20). Plus PF x 62 x
  (k - rows / 16,384), PF = 0.4 ms GPU per part-layer (log Nov 17 09:55); zero for 2 x 16,384, where the line was derived.
- H is not in the simulator; this term is my assumption. Parts take turns on one host thread, so a layer costs
  max(GPU time of the layer, k x H), taken separately for the 46 sliding and 16 full-attention layers. A hard max is
  optimistic at the crossover. One-part passes keep their judge-calibrated line (1 x H stays under 4.4 ms per layer).
- Even rule: EVEN=1 (as written) means the head of a pass with C < R < 2C takes ceil_align(ceil(R / 2), 8). EVEN=2
  splits only if the other waiting rows are < 2C - R. SMART also requires that the unsplit tail R - C would be one
  part and both halves have >= part + 4,096 rows. Main tables use EVEN=2 + SMART, the idea's best form. After a
  capped head only whole requests join, because stock keeps one chunked request.
- 48 seeds, per-request random streams, so each variant sees the same requests; 2 s.e. of a 4-user change <= 0.06%.
  Score from `rig/analysis/score_predict.py` on judge-e9e77289; the elasticity product agrees within 0.02 points.

## Results: change against "neither" (same layout, same H)
Cells: throughput change at 1 / 4 / 16 / 32 users (%), then the score change (%).

| today H | halves | even split | both |
|---|---|---|---|
| 0.5 | +0.67 / +0.12 / +0.51 / +3.72 -> **+2.08** | +0.67 / +0.12 / +0.34 / +0.12 -> **+0.26** | +0.67 / +0.12 / +0.51 / +3.72 -> **+2.08** |
| 1.0 | +0.67 / +0.12 / +0.51 / +3.72 -> **+2.08** | +0.67 / +0.12 / +0.34 / +0.12 -> **+0.26** | +0.67 / +0.12 / +0.51 / +3.72 -> **+2.08** |
| 1.5 | +0.67 / +0.12 / +0.48 / +3.21 -> **+1.83** | +0.67 / +0.12 / +0.34 / +0.12 -> **+0.26** | +0.67 / +0.12 / +0.48 / +3.21 -> **+1.83** |
| 2.5 | +0.26 / +0.08 / +0.26 / -0.07 -> **+0.08** | +0.67 / +0.12 / +0.34 / +0.12 -> **+0.26** | +0.67 / +0.12 / +0.32 / -0.07 -> **+0.16** |
| 3.5 | -0.29 / +0.01 / -0.06 / -3.44 -> **-1.78** | +0.67 / +0.12 / +0.34 / +0.12 -> **+0.26** | +0.67 / +0.12 / +0.14 / -3.37 -> **-1.55** |

| A3 H | halves | even split | both |
|---|---|---|---|
| 0.5 | +0.67 / +0.08 / +0.33 / +3.77 -> **+2.05** | +0.55 / +0.06 / +0.21 / +0.11 -> **+0.18** | +0.55 / +0.06 / +0.29 / +3.75 -> **+2.01** |
| 1.0 | +0.67 / +0.08 / +0.33 / +3.77 -> **+2.05** | +0.55 / +0.06 / +0.21 / +0.11 -> **+0.18** | +0.55 / +0.06 / +0.29 / +3.75 -> **+2.01** |
| 1.5 | +0.67 / +0.08 / +0.30 / +3.25 -> **+1.79** | +0.55 / +0.06 / +0.21 / +0.11 -> **+0.18** | +0.55 / +0.06 / +0.27 / +3.24 -> **+1.75** |
| 2.5 | +0.26 / +0.03 / +0.08 / -0.07 -> **+0.03** | +0.55 / +0.06 / +0.21 / +0.11 -> **+0.18** | +0.55 / +0.06 / +0.18 / -0.09 -> **+0.08** |
| 3.5 | -0.30 / -0.03 / -0.22 / -3.48 -> **-1.85** | +0.55 / -0.16 / +0.17 / +0.11 -> **+0.09** | +0.55 / -0.16 / +0.04 / -3.43 -> **-1.72** |

| D H | halves | even split | both |
|---|---|---|---|
| 0.5 | +0.00 / +0.00 / +0.17 / +3.84 -> **+1.94** | +0.00 / -0.09 / +0.03 / +0.09 -> **+0.01** | +0.00 / -0.09 / +0.11 / +3.80 -> **+1.87** |
| 1.0 | +0.00 / +0.00 / +0.17 / +3.84 -> **+1.94** | +0.00 / -0.09 / +0.03 / +0.09 -> **+0.01** | +0.00 / -0.09 / +0.11 / +3.80 -> **+1.87** |
| 1.5 | +0.00 / +0.00 / +0.14 / +3.32 -> **+1.68** | +0.00 / -0.09 / +0.03 / +0.09 -> **+0.01** | +0.00 / -0.09 / +0.08 / +3.27 -> **+1.60** |
| 2.5 | +0.00 / +0.00 / -0.03 / -0.07 -> **-0.04** | +0.00 / -0.09 / +0.03 / +0.09 -> **+0.01** | +0.00 / -0.09 / -0.00 / -0.11 -> **-0.09** |
| 3.5 | +0.00 / +0.00 / -0.21 / -3.54 -> **-1.83** | +0.00 / -0.09 / +0.03 / +0.09 -> **+0.01** | +0.00 / -0.09 / -0.10 / -3.51 -> **-1.83** |

Sensitivities (`sens.out`; score %, at H = 1.0; today / A3 / D):
- EVEN=1 as written: -1.70 / -0.19 / -1.05. Each head with R in (C, 2C) ends its pass at R / 2, which breaks chains.
- EVEN=2 without SMART: -0.23 / +0.18 / +0.01. At 4 users today loses 0.84%: two one-part 17,248-row passes replace
  32,768 + 1,728.
- Pure line (PF = 0, the claim's arithmetic): even +0.33 / +0.24 / +0.06; halves +2.85 / +2.86 / +2.67; both minus
  halves 0.00 / -0.05 / -0.04.
- EXPO (exchange time unequal parts leave exposed): today's even halves are 16,384 + 4,312, so even alone falls to
  +0.14 (at 1 user +0.06% instead of +0.67%); halves +1.79.
- Desynchronized users (first turns +-20%, output SD 80; 2.9 of 8 first turns lone at 4 users): even +0.35% at
  4 users, +0.30 score at any H. Halves +0.48% at 4 users, +2.14 at H 1.0, -1.74 at 3.5; both = halves at H 1.0.
- Halves rule (side result): +2.1 at H <= 1.0, +1.8 at 1.5, ~0 at 2.5, -1.8 at 3.5; the ~3,000-row later-turn halves
  go host-bound above H ~ 1.4. With an 8,192-row threshold: +0.39 (H 1.0), -0.03 (H 3.5).

## 3. Lone tails, their share, and the 146 ms
Today's layout, "neither", 48 seeds (`lone_stats.out`):

| users | first turns / run | lone first turns | one-part SP passes with first-turn rows | lone tails (rows) |
|---|---|---|---|---|
| 1 | 2 | 2.00 | 2.00 / run; 11.6% of first-turn rows; 2.6% of wall | 2 x 8,624 |
| 4 | 8 | 0.35 (all second conversation) | 0.50; 0.96%; 0.5% | 0.25 x 8,624 + 0.12 x 17,248 |
| 16 | 32 | 1.31 | 4.31; 2.19%; 1.8% | 6,912 (wave end) + 0.4 x 10,352 + 0.35 x 17,248 + 0.25 x 8,624 |
| 32 | 32 | 0 | 1.00; 0.58%; 0.55% | 1 x 13,824 (wave end) |

At 32 users there are also 41 later-turn one-part SP passes per run (14.9 s, 13% of the wall); halves gains mostly there.
- How I know: a first turn counts as lone if no pass it is in holds another first turn's rows (instrumented). An
  arrival probe: at 4 users, in about half the seeds the four second conversations arrive within 0.2-0.3 s and chain.
  The users stay in lockstep over 13 similar turns, because the prefill-first wave serves all of them before any
  decode; in the other seeds one user trails by 5-8 s. At 16 users the 16 arrive in clusters over ~30 s. So the
  claim's "4 / 16 lone prompts per repetition" does not hold in the calibrated model, only at 1 user. It holds better
  if the judge's conversations differ more (the desync row).
- Cost per layer, attention aside (attention is the same for any split of the same rows): one part (120 + 0.02545 r)
  / 62 = 1.935 + 0.000410 r ms; two pipelined parts (10 + 0.0212 r) / 62 = 0.161 + 0.000342 r, plus
  0.4 x (2 - r / 16,384). At 8,624 rows: 5.47 against 3.11 ms (+0.59 PF).
- The 146 ms reproduces exactly with the pure line: (10 + 0.0212 x 32,768) + (120 + 0.02545 x 8,624) = 704.7 + 339.4,
  against 2 x (10 + 0.0212 x 20,696) = 897.5, so -146.6. Caveats:
  - (a) Halves give the same -146.6: the same rows in the same number of parts, and the line is linear.
  - (b) With PF both save 110.
  - (c) In A3 the 32,768-row pass has three parts and the even split leaves two: even -90 against halves -110 (pure
    line -102 / -147).
  - (d) In D the tail is already 25,008 = 16,384 + 8,624 (two parts): even -9 (pure -34), halves 0.
  - (e) With EXPO, today's even split saves only 10.
  - (f) The halves' 4,312-row parts go host-bound from H ~ 2.3 (-43 at 2.5, +49 at 3.5); the even split stays
    GPU-bound up to 3.5.
- The simulator agrees: at 1 user the even split saves 0.22 s per run of two lone prompts, 110 ms each.
- Claim against simulator (today, SMART): 1 user +1.3% / +0.67%; 4 users +1.2% / +0.12%; 16 users +1.6% / +0.34%;
  score ~+1.0 / +0.26, and +0.00 over halves.

## 4. Sanity checks (`check_repro.out`: ALL CHECKS OK)
- With the original keys, every float output and budget of `sched_sim_pl.py` is bit-identical: 4 cost models (today
  NCCL, PL5, PL10 2p, PL10 4p) x 4 loads x seeds 0-3. With H = PF = 0, parts mode equals the original with
  PIPE_MIN = part + 4,096 to a relative 2.2e-16 for all three layouts.
- An even-split pass has [C/2, C] rows by construction (asserted, never fired); the largest pass of every run is C.
  The smallest even-split part is 4,312 (today, D) or 9,768 (A3). Prompt rows and token totals per seed are equal
  across all four variants, and a request retires only when its rows reach 0.

## 5. Stock chunking code (sglang/, unpatched in our trees)
- Budgets: `PrefillAdder` gets `rem_chunk_tokens` (this round's `--chunked-prefill-size`, less mixed-decode rows) and
  `rem_input_tokens` (`--max-prefill-tokens`) (scheduler.py:4157). Each admitted request charges both with its
  page-ceiled extend (`_update_prefill_budget`, schedule_policy.py:895). The pass ends when either is <= 0
  (`budget_state`); at 32,768 / 32,768 they bind together.
- Hook: the continuing chunked request is added first (scheduler.py:4176-4184). `adder.chunked_req_limit` (today only
  SPF's `shortest_prefill_chunk_limit`) is min'd into `_rem_tokens` in `add_chunked_req` (schedule_policy.py:1169),
  after `available_chunk_tokens` and before `fit_chunk` / `floor_chunked_tokens`. Put the cap
  ceil_align(ceil(R / 2), lcm(page, tp, truncation_align)) there when C < R < 2C. A fresh prompt already in (C, 2C)
  (D: 74,160 < 98,304) is cut in `_select_prefill_admission` (1646-1671), a second hook (first request of a pass only).
- Edge cases:
  - A capped head leaves `rem_chunk_tokens` > 0. The next request that does not fit whole becomes `new_chunked_req`
    and trips `assert self.chunked_req is None` (scheduler.py:4326); stock guards this only for SPF (policy.py:1647).
  - Align to page, tp (whole rows per rank) and truncation alignment.
  - SWA and memory caps can cut the chunk below R / 2: test against the capped C.
  - Several requests in a batch: only the continuing head is capped; others join only if they fit whole.
  - Joined mid-prompt: a request truncated as a rider becomes the head in the next round and is seen normally.
  - Split only if the waiting rows cannot fill the tail pass, and only if both halves are two-part passes; the
    scheduler then reads `layernorm_sp_pipeline_part_tokens`.
  - `dynamic_chunk_sizer` changes C per round.
- Scope: only a request's last two chunks change. But the guard also keeps a waiting request from starting in the
  capped pass, so that request's boundaries move: a 20,000-row arrival then needs 2 passes instead of riding whole in 1.
