# What the judge's correctness gates measure (b122, Nov 19 2026, 14:05 UTC, read-only)

Confidence labels: **established** = stated by the organisers' own text (the CLI's labels, rules) or exact
arithmetic over all 31 result files that have a result; **likely** = the only reading consistent with all the
evidence, but the formula itself is not published; **guess** = more than one reading fits.

## Sources

- **S1, the okc CLI binary** `/home/ubuntu/.okc/bin/okc` (Nov 12 build; read with python over its bytes; okc was
  NOT run). Its strings (byte offset):
  - `" later turns, scored by stock"` (0x3cb7b8)
  - `"running: build, one load, rescoring (about 25 minutes)"` (0x3d7467)
  - `"running: build, agentic sweep, rescoring (up to 90 minutes)"` (0x3d8b07)
  - `" over %v reference turns"` (0x3c84f5), `"agree with stock's "` (0x3c4262), `"matching prefix"` (0x3c2813)
  - `"first turns"`, `"later turns"`, `"agreement: unavailable"` (0x3c07c5..0x3c07db).
  It has no strings for `lead`, `nll`, `drop` or `rise`.
- **S2, the CLI's rendered output, saved by us.** `rig/logs/judge-3a88d2c6.txt:86-90` (scored run, Nov 13):
  ```
  outputs     agree with stock's  over 176 reference turns
              prefill KL 0.05 (≤ 0.11) · decode KL 0.012 (≤ 0.035)
              matching prefix 0.15 (≥ 0.05)
  rescoring   passed  later turns, scored by stock
              agreement: first turns 0.95 (≥ 0.85) · later turns 0.97 (≥ 0.92)
  ```
  The same block is in `rig/logs/judge-35e46f88.fulllog.txt:3-7` ("over 32 reference turns", "matching prefix 0.17").
  Its numbers are the JSON's `correctness.references`, `prefill_kl_mean`, `decode_kl_mean`, **`agreement`**
  (= "matching prefix") and `later_turns.first_agreement` / `later_agreement`.
- **S3, `RULES.md:12-14`**: "multi-turn agentic coding conversations, sampled greedily (temperature 0)";
  **`RULES.md:28`**: "Your outputs must agree with stock SGLang's".
- **S4, the 31 judge JSONs with a result** (`rig/logs/judge-*.json`: 7 scored, 24 checks at 1 / 4 / 16 / 32 users,
  Nov 12 - Nov 19, day-1 patches through PL9q12). The arithmetic is under each field.
- **S5, the in-tree analogue of the workload**, `rig/upstream/base-wt/python/sglang/benchmark/datasets/agentic_trace.py:36-40`:
  "replays each conversation round by round, feeding the server's real assistant reply back into the next round's
  history."
- **S6, SGLang's own KL test**, `rig/upstream/base-wt/python/sglang/test/kl_test_utils.py:125-127`
  (`logr = input_logprob - output_logprob; kl_approx = (np.exp(logr) - 1) - logr`) and
  `.claude/skills/kl-consistency-test/SKILL.md:64` ("`avg_kl_div` is the k3 estimator ... applied to the sampled
  token's logprob"). This is the house definition of "prefill/decode KL"; the judge may or may not use it.
- **S7, the public docs**, fetched 2026-11-19 13:55 UTC with a generic client: `https://openkernelchallenge.dev/llms.txt`,
  `/api/v1/serving`, `/api/v1/rules`, the site's JS bundle. **None of them defines any of these fields.** The only
  related item is `/api/v1/serving` `check.rescore_conversations: 10`. Our older copies (`research/audit16/`) say the same.

## The run's phases (frame for everything below)

1. Our server runs the sweep: conversations of 13 turns (`result.shape.turns`), first prompt ~74K tokens, ~753 new
   tokens per later turn, replies of varied length with a mean of 220, greedy. Our own replies are fed back as history
   (S5, and the existence of phase 3: if later prompts were fixed, later turns could be compared with stored
   references like the first ones; no live stock scorer would be needed). **likely**
2. "outputs ... agree with stock's over N reference turns": our replies to turns whose prompt is identical to one stock
   answered are compared with stock's stored replies and logprobs (the sandbox probe lists `/kc-root/secret/references`).
3. "rescoring": a **separate stock SGLang server** is started after ours and reads our served conversations
   (`later_turns.startup_s` = 101.1 s in 28 of 31 runs, 111.1 / 141.1 in the others, against 241-341 s for our own
   `startup_s`, which moves with our patch; `later_turns.seconds` 191-248 s in total). **established** (S1 "scored by
   stock" + this startup timing). Stock's scoring takes ~90-146 s for 10-16 conversations of ~86K tokens, i.e. ~9-10K
   tokens/s: one teacher-forced prefill per conversation fits. **likely**

## correctness block (S2 "outputs")

### `correctness.agreement` = "matching prefix" (0.16; min `agreement_min` 0.05)
- **Compares** our reply with stock's stored reply to the same prompt, both free-running and greedy. **established**
  (S2 prints this JSON value under the label "matching prefix", inside "agree with stock's over N reference turns").
- **Positions:** the output tokens of the `references` reference turns. The value is the mean fraction of each reply
  that is identical to stock's before the first differing token. **likely**: the label says prefix; and a constant
  per-token divergence rate p gives a mean prefix fraction (1/p)(1-(1-p)^220)/220, which yields p = 0.021-0.041 over
  the 31 runs (e.g. 0.028 for 0.16), the same size as 1 - `later_agreement` (0.02-0.03).
- **One flip at token 50 of 220:** if it is the turn's first divergence, the turn loses everything after it
  (0.77 of that turn's value); if the turn had already diverged before token 50 (most turns: the mean prefix is ~35
  tokens), it costs nothing. Range over 31 runs: 0.11-0.21, the same for every patch we sent.

### `correctness.decode_kl_mean` (0.012; max 0.035)
- **Compares** our decode next-token distribution (our output logprobs) with stock's stored one on the reference
  turns. **likely**
- **Positions:** only where our context equals stock's, i.e. inside the matching prefix (and at most the first
  divergent position). **likely**: 84% of reply positions lie after the first divergence; comparing there, index by
  index, would compare different contexts and give a far larger mean than 0.008-0.019. The estimator (full or top-k
  KL, or SGLang's k3 on the token's logprob, S6) is **guess**.
- **One flip at token 50:** removes positions 51+ of that turn from the sample; it does not add 170 bad positions.
  At a true near-tie the two distributions are still close, so the mean barely moves.

### `correctness.prefill_kl_mean` (0.049; max 0.11) and `correctness.prefill_top1` (0.82; min `prefill_top1_min` 0.62)
- **Compares** our prefill (input logprobs over the reference turn's prompt) with stock's stored prefill for the same
  prompt tokens. **likely** (the label says "prefill KL"; the prompts of reference turns are fixed). Which prompt
  positions (all ~74K, or the last part) is **guess**.
- `prefill_top1`: the fraction of those positions where our top-1 equals stock's top-1, **or** where it equals the
  prompt's actual next token (the model's accuracy at predicting the prompt). **guess**, both fit. It depends on the
  load's reference set more than on the patch: 0.79-0.81 at 1 and 4 users, 0.83-0.86 at 16 users, 0.80-0.82 scored.
  Prefill KL at 1 user read 0.052 / 0.052 / 0.053 on three different patches, so the reference set looks fixed per
  load.
- **One decode flip:** no effect. Reference prompts contain no tokens we generated. **likely**

### `correctness.references` (176; `min_references` 24), `short`, `invalid`
- `references` = the number of reference turns, the "N" in "over N reference turns" (S2). **established**
- Arithmetic, exact in 31 of 31 runs: the sum over rungs of max(24, slots x conversations_per_slot x reps):
  1 user max(24, 6) = 24, 4 users 24, 16 users 96 (scored) or 32 (check), 32 users 32; scored 24 + 24 + 96 + 32 = 176.
  So roughly one reference turn per conversation, with the 1-user rung topped up to 24. **established** (arithmetic).
  What they are: turns whose prompt is identical to the one stock answered, presumably first turns, since later
  prompts carry our own replies. **likely**
- `short` = replies shorter than requested (the "exactly the tokens it asks for" rule); `invalid` = unparseable or
  failed replies. **guess** (both 0 in every run).

## later_turns block (S2 "rescoring ... later turns, scored by stock")

The rescored set is `conversations` = 10 per check (`rescore_conversations`) or 16 per scored run (4 per rung,
`per_rung[].conversations`). All arithmetic below is exact in 31 of 31 runs:
`served_positions = first_positions + later_positions`; `lead_positions = 12 x conversations` (13 turns - 1);
`served / (conversations x 13)` = 202-230 (mean 221); `first_positions / conversations` = 166-267 (mean 226, one
first reply each); `later_positions / (conversations x 12)` = mean 221; the `per_rung[].later_positions` sum to
`later_positions`.

### `later_turns.first_agreement` (0.96; min `first_agreement_min` 0.85)
- **Compares** each token we served in a first-turn reply with **stock's** top-1 at that position, stock being
  teacher-forced on our exact conversation (our prompt + our own reply so far). **established** that stock scores it
  (S1, S2: "first turns", "scored by stock"), and that it is teacher-forced: it covers every served token
  (served = first + later) and reads 0.96 where the free-running comparison reads 0.16. "Equal to stock's top-1" is
  **likely**: "agreement" is separate from the NLL fields.
- **Positions:** all reply tokens of turn 1 of the rescored conversations (`first_positions`, ~220 per conversation).
- **One flip at token 50:** costs that one position at most. Positions 51-220 are scored in our own (new) context
  and agree at the usual rate. For a true near-tie, stock's own argmax is either token about half the time, so the
  expected cost is ~0.5 position.

### `later_turns.later_agreement` (0.97; min `agreement_min` 0.92)
- Same measure over the reply tokens of turns 2-13 (`later_positions`, ~220 x 12 per conversation). Those turns'
  prompts contain our earlier replies and are served from our reused cache, but they are scored by stock, not by our
  own prefill. **established** (S1, S2); per load 0.96-0.98 (Nov 19: 0.97 / 0.96 / 0.97 / 0.98 at 1 / 4 / 16 / 32).
- **One flip at token 50:** at most 1 position, as above.

### `later_turns.lead_agreement` (1; min `lead_agreement_min` 0.8, `min_lead_positions` 100)
- Same stock-vs-ours top-1 agreement at **one position per later turn**: `lead_positions = 12 x conversations`
  exactly (192 = 16 x 12, 120 = 10 x 12). **established** (count). Which position: the first token of each later
  reply, the one produced by the extend pass on the reused cache. **likely** ("lead"; a subset of later positions,
  since served = first + later). It reads 1 in all 31 runs (~4,200 positions), so these tokens are near-deterministic
  (template / channel tokens), and the gate catches a broken cache restore or extend, not near-ties.
- **One flip at token 50:** no effect (only a flip at token 0 of a later turn counts).

### `later_turns.first_nll` (0.25) and `later_nll` (0.2)
- Mean negative log-likelihood, in nats, of our served tokens under stock's teacher-forced distribution, over the
  first-turn and later-turn positions. **likely** (the name; only a model scoring given tokens yields an NLL; no other
  NLL source exists in the run). Ranges: first 0.22-0.30, later 0.15-0.21; later is lower in every run.
- **One flip at a near-tie:** our token's stock probability is about the same as the other's, so this changes by
  ~0 (at worst ~+0.1 nat at one position, /220 = +0.0005).

### `bounds.agreement_drop_max` (0.03) and `bounds.nll_rise_max` (0.07)
- **Differences within our own run, between first turns and later turns**, both scored by stock:
  drop = `first_agreement - later_agreement` <= 0.03, rise = `later_nll - first_nll` <= 0.07. **likely**
  - The result carries no stock values of these quantities and no per-load NLL, so "vs stock" or "between loads"
    has nothing to be computed from.
  - It is the natural design of a "later turns" check: first turns, which reuse no conversation cache, are the
    control for later turns, which run on reused (HiCache / radix) state. This is SGLang's own KL-consistency idea
    (S6: "catches a radix-cache prefix that does not reproduce a fresh prefill").
  - Read as first-vs-later, the bounds are not redundant with `agreement_min` 0.92 / `first_agreement_min` 0.85.
    Read as "vs stock's later agreement (~0.97)", 0.92 would be redundant.
  - Might also be applied per rung: `per_rung[]` carries first / later agreement and `passed`, but no NLL. **guess**
- Our values: drop = -0.01 to -0.03 and rise = -0.02 to -0.13 in all 31 runs (later turns are easier). These bounds
  have never been near binding.

### Other `later_turns` fields
- `served_positions`: all reply tokens of the rescored conversations (= first + later). **established** (arithmetic).
- `unmatched_positions` (0 in every run): served tokens that could not be aligned with the token stream stock rescored,
  for example after a re-tokenization or template difference. **guess**
- `min_positions` 20000 / `min_lead_positions` 100 / `min_rung_first_positions` 400 / `min_rung_later_positions` 5000:
  sample-size floors. Below them the result is `insufficient` and the rung is not `checked`. **likely**
- `incomplete`: some rescored conversation did not finish. **guess**

## Effect of one extra near-tie flip per 220-token reply

The table assumes the flip is a genuine near-tie, so stock's own argmax at that position goes either way. Today's
values are from the best run, `judge-8fe555e7`.

| gate | today | bound | effect of +1 flip per reply | margin, in extra disagreeing positions per reply |
|---|---|---|---|---|
| `correctness.agreement` (matching prefix) | 0.16 | >= 0.05 | flip at a random position: 0.151 -> 0.129 (p = 0.03); flip at token 50: -> 0.118. Costs the whole tail only when the flip lands before the turn's first divergence | the prefix fraction must fall 3x (to a mean prefix of ~11 tokens; p ~0.09) |
| `decode_kl_mean` | 0.012 | <= 0.035 | ~0: shorter matched window, not extra bad positions | n/a |
| `prefill_kl_mean`, `prefill_top1` | 0.049, 0.82 | <= 0.11, >= 0.62 | 0: prompt positions only | n/a |
| `first_agreement` | 0.96 | >= 0.85 | -0.002 expected (-0.0045 at worst): 1 position of 220 | ~24 |
| `later_agreement` | 0.97 | >= 0.92 | -0.002 expected (-0.0045 at worst) | ~11 |
| `lead_agreement` | 1 | >= 0.8 | 0 (only a flip at token 0 of a later reply counts) | n/a |
| `first_nll`, `later_nll` | 0.25, 0.20 | (rise <= 0.07) | ~0 (<= +0.0005) | n/a |
| drop (first - later) | -0.01 | <= 0.03 | 0 if the flips are spread evenly. If only later turns flip: +0.0045 at most | ~9, later turns only |

The one-flip-costs-170 effect exists only in `correctness.agreement`, which is the gate with the widest margin. Every
gate based on stock's rescoring charges one position per flip.
