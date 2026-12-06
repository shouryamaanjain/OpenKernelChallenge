# Final entry

| file | job | judge score | notes |
|---|---|---|---|
| `patch-PL9q31.diff` + `flags.txt` | `39c62dbb47e042c8` (Nov 20 03:16:29 UTC) | **2.8166x** | The last scored run of the track and our best. Judge passed; every correctness gate normal; memory 6.8 GB under stock. |

Published by the organisers as [PR #55](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/55)
("shouryamaanjain · score 2.817"), whose 38 files are byte-identical to this patch applied to the base, and in their
[dataset of scored runs](https://huggingface.co/datasets/paradigmxyz/muse-spark-open-kernel-challenge) with the same
score and per-load ratios. Provisional rank #55 of 356 by score; as of Dec 6, 2026 the organisers' review of the
submissions is still open and final standings have not been announced.

The patch applies to SGLang v0.5.23 (commit `297e54fd`). sha256
`ae3519153e7e10f34846ec867eb69e53b4d5ef195734b26f04db7102f1886663`, 399,971 bytes (limit 400,000), 38 files (14 new),
9,750 lines. `flags.txt` holds the launch flags as the judge resolved them. The submit line was:

    okc serve submit patch-PL9q31.diff --flag swa-full-tokens-ratio=0.15 --flag 'no enable-hierarchical-cache' \
      --flag enable-layernorm-sp --flag cuda-graph-max-bs-prefill=2048 --flag mem-fraction-static=0.7406 \
      --flag min-free-slots-delay=12 --flag layernorm-sp-lend-experts --flag layernorm-sp-pipeline-pull \
      --flag layernorm-sp-pipeline-part-tokens=16384 --flag chunked-prefill-size=49152 \
      --flag max-prefill-tokens=49152 --flag layernorm-sp-expert-replicas=1

## The scored run

Created 2026-11-20 03:16:29 UTC, ran for 26:25; server startup 261 s; judge image
`lmsysorg/sglang@sha256:f832b5c3...`, 8 GPUs.

| users | ratio (enters the score) | our rung, tok/s/GPU | stock, tok/s/GPU | tokens per verify step | decode p50, tok/s/user | TTFT p90 first / later turn, s |
|---|---|---|---|---|---|---|
| 1 | 2.9228 | 12,510 | 6,473 | 4.2 | 389.2 | 3.29 / 0.149 |
| 4 | 2.7626 | 20,776 | 9,761 | 4.2 | 197.6 | 9.18 / 0.178 |
| 16 | 2.8311 | 29,434 | 12,273 | 4.3 | 84.9 | 31.56 / 0.254 |
| 32 | 2.7532 | 34,747 | 12,620 | 4.4 | 96.3 | 65.26 / 1.235 |

The score is the geometric mean of the four ratios. A ratio is our throughput at stock's per-user speed, read by
log-log interpolation on our own throughput curve, divided by stock's throughput at that load; it is not rung over
rung. The 16- and 32-user ratios both read our 32-user rung (34,747), because stock's per-user speed at those loads
is below our slowest point.

Gates of the run: 176 reference turns; decode KL 0.012 (limit 0.035); prefill KL 0.051 (limit 0.11); matching
prefix 0.14 (minimum 0.05); 0 short and 0 invalid replies; rescoring by a stock server over 16 conversations:
agreement on first turns 0.95 (minimum 0.85), later turns 0.97 (minimum 0.92), lead 1. GPU memory at peak -6.8 GB
against stock (limit +2 GB).

## The three checks before it (same patch, same flags)

| job | UTC | users | tok/s/GPU | vs the Nov 19 check | tokens per verify step (Nov 19) | memory vs stock, GB |
|---|---|---|---|---|---|---|
| `4df28487051f494e` | Nov 20 00:03:03 | 1 | 12,450 | +1.4% | 4.3 (4.1) | -9.7 |
| `df6b5ff59b244a46` | Nov 20 00:03:23 | 4 | 21,067 | +3.8% | 4.2 (4.0) | -7.0 |
| `52047c9b46d04a92` | Nov 20 00:03:43 | 32 | 34,767 | -0.5% | 4.2 (4.3) | -8.5 |

No 16-user check was run (three checks a day); the 16-user load was first exercised by the scored run.

## What changed against the previous best

The previous best was `patch-PL9q12.diff` with the same flags: 2.7543 on Nov 19 (job `8fe555e7d6f0400f`, ratios
2.7981 / 2.6300 / 2.8476 / 2.7464). `patch-PL9q31.diff` adds one thing, the request-local lookup in the drafter:

- A ring per request holds the request's own tokens (131,072 wide). In the draft CUDA graph a search kernel finds the
  latest longest match (3 to 16 tokens) of the current suffix in that ring, and an apply kernel replaces the
  drafter's 7 proposals with the continuation found there when a gate allows it. The target model still verifies
  every proposal, so an emitted token is always the target's own greedy pick.
- Gates: "armed" (match of 12 or more and the drafter's own first three picks have joint probability under 0.7) and
  "fork" (match plus shared picks of 5 or more, and the drafter's pick at the first differing slot under a cutoff).
  The cutoff is 0.95, or 0.999 / 0.5 when a second occurrence of the same match length continues like the first
  past that slot / parts there.
- A barrier in the apply kernel closes a cross-warp race found on Nov 19 (every warp of the block loads the match
  key; without the barrier one warp could clear it before the others had read it, which could leave a row
  unsubstituted on one rank only; on the judge this was a risk estimated at 0.1 to 1 step per run, never observed).
- The lookup is off for any batch with grammar, stop strings, sessions, penalties, logit bias or sampling.

Effect on the judge: tokens per verify step 4.1 / 3.9 / 4.0 / 4.1 -> 4.2 / 4.2 / 4.3 / 4.4; ratios +4.5% / +5.0% /
-0.6% / +0.25%; score +2.26%.

## Validation of `patch-PL9q31.diff` before it was submitted

- Unit tests of the lookup kernels in the judge's image: 50 pass (`../tools/lookup_tests/`).
- Determinism: 0 wrong results in 180,000 calls on synthetic histories and in 320,000 graph replays on rings of real
  token ids at the judge's context lengths, while the unfixed build failed 1,226 of 320,000; a forced-skew test:
  0 of 1,800 (unfixed 599) (`../tools/lookup_stress/`).
- Live replay on real drafter outputs: the kernel equals the offline rule at 21,888 of 21,888 verify steps, replies
  exact.
- Four TP ranks on the one H100 (small real-like model): identical proposals on all ranks in every run (245, 750,
  559 and 1,366 verify steps); the scores the gates read are bit-identical on all ranks.
- Real weights (paged on the H100), three turns of 220 tokens: replies identical with the lookup on and off, 0 of
  2,064 emitted tokens against their verify row's top-1, verify steps 114 -> 97 (one of the three turns was
  chosen for its gain).
- The patch file applied to a pristine base equals the tested tree file for file (6,070 files).
- An independent read-only audit of the final file against the rules, plus a second model's review: no defect found;
  the listed risks are in the README's integrity section.

Single judge runs vary by about 1% from run to run, so 2.8166 against 2.7543 is a real but modest gain.
