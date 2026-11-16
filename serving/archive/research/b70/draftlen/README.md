# Batch 70 job 2: draft length by newly activated experts. Allowed, lossless, and not worth building

## Allowed and lossless (V for the rules, I for losslessness)

- **`--speculative-num-draft-tokens` is not on the judge's fixed or denied list** (saved Nov 15 copy of
  `/api/v1/serving`, `launch_flags.denied`). Its "makes speculation inexact" group denies only
  `--speculative-accept-threshold-*`, `--speculative-use-rejection-sampling` and the draft-model overrides, so the
  flag is editable.
- **Verifying a shorter prefix of the draft block keeps outputs exact.** Our DFlash draft proposes greedy tokens, and
  verification is token-wise (`dflash_worker_v2.py` L491-506). Only how many tokens a step can accept changes. With
  sampling, the RNG stream's use changes with the step structure, so outputs are equal in distribution, not
  token-identical.
- **Block size today:** DFlash's block size is `speculative_num_draft_tokens`, fixed at startup (`dflash_worker_v2.py`
  L507-524). The draft config says `block_size` 8; a mismatch only warns. Verify graphs are captured for 8 tokens per
  request. A **per-step** length needs new verify-prefix code and graphs per length.

## Measured (`draftlen.py` / `draftlen.out`; E model, night1 decode routes, 3,000 steps per B)

**Model:**
- k consecutive recorded rows per request stand in for the drafted tokens.
- Tokens per step per request = 1 + Σ q^j, with q = 0.795 fitted to accept length 4.1 at k = 8. That gives 2.93 /
  3.65 / 4.10 tokens at k = 4 / 6 / 8.
- The expert op costs 8 + 9.06 × busiest µs per layer, over 60 layers.
- The "oracle" picks the best k per step from the step's **true** routes. That is an upper bound for any rule that
  predicts newly activated experts.

**Expert-op µs per accepted token:**

| Requests | Replicas | k = 4 | k = 6 | k = 8 | Oracle per-step k |
|---|---|---|---|---|---|
| 1 | none | 1,150 | 1,094 | 1,095 | 1,082 (-1.2%) |
| 1 | R = 4 v2 | 910 | 864 | 867 | 856 (-1.3%) |
| 4 | none | 546 | 506 | 494 | 493 (0%) |
| 4 | R = 4 v2 | 439 | 412 | 407 | 406 (0%) |
| 16 | none | 219 | 193 | 182 | 182 (k = 8 every step) |
| 16 | R = 4 v2 | 186 | 166 | 158 | 158 |
| 32 | none | 128 | 111 | 103 | 103 |
| 32 | R = 4 v2 | 112 | 97 | 91 | 91 |

**Reading:**
- **The busiest rank's experts per token barely change with k at 1 request** (1.81 / 1.77 / 1.80): tokens of one
  block route mostly to different experts. So a shorter block saves expert work only in proportion to the tokens it
  gives up.
- **At 4 or more requests, k = 8 is best on every step.**
- **Everything else in the step does not shrink with k** at low batch (weights stream regardless), so a shorter k
  loses tokens per step for nothing.
- **Even the oracle gains at most 1.3% of expert-op time at 1 request**, roughly 0.6% of the decode step and about
  0.05% of the score.
- **Replicas are the bigger lever:** R = 4 with table v2 cuts expert-op time per token by 21% / 18% / 13% / 11% at
  1 / 4 / 16 / 32 requests.

**Decision: drop it.**
