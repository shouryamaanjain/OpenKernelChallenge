# Facts sheet (measurements and constraints only; no idea lists)

Written Nov 18 19:50 UTC by Claude (main researcher) for GPT-6.2 Astra. Everything here is a measurement, a rule or a
description of what exists. Numbers marked (model) come from my calibrated scheduler / timeline models, not directly
from the judge: question them.

## The task

- Serving track of the Muse Spark Open Kernel Challenge. Entry = one patch to SGLang v0.5.23 (commit 297e54fd) plus a
  list of launch flags. Rules: `RULES.md`; the judge's fixed flags: `flags` (both in this directory's parent's parent,
  `/home/ubuntu/okc-work/serving/`).
- Model: Meta Muse Spark Open: 62 layers, hidden 8192, 128 heads / 16 KV heads (head_dim 64), every layer MoE (256
  experts, top-8, expert width 4096, pre / post expert projections 8192 <-> 4096). Attention pattern `sFsss` repeated:
  46 sliding-window layers (window 2048, RoPE) and 16 full-attention layers. Experts are NVFP4 except layers 0 and 61
  (BF16); attention and lm_head are BF16. Vocabulary 202,048.
- Drafter: DFlash2 block drafter: 5 dense layers (hidden 8192, 64 heads, MLP 28672), non-causal block of 8 (1 known
  token + 7 drafts), fed by the target's hidden states of layers [1, 16, 30, 44, 59]. A decode step = draft forward on
  bs x 8 positions, then a target verify forward on bs x 8 tokens, greedy accept (about 4.0 tokens per step measured
  on the judge), then the target hidden states are written into the draft KV.
- Judge hardware: 8 x H200, TP8 / EP8 (experts spread 32 per rank, everything else tensor-parallel), greedy decoding.
- Workload: agentic multi-turn conversations: first turn 74,160 prompt tokens, +753 new prompt tokens per later turn,
  13 turns, 220 output tokens per turn on average ("lengths varied"), prefix cache hit 0.92. Loads: 1, 4, 16 and 32
  concurrent users. Throughput counts tokens per second per GPU (input + output).
- Score: at each load, our throughput read at stock's per-user speed (interpolated along our own frontier of
  (per-user speed, throughput) points), divided by stock's throughput; the score is the geometric mean over the four
  loads. TTFT must stay <= 2 x stock's at each load. Memory: <= stock + 2 GB per GPU at the peak. The patch must be
  lossless ("no lower precision, approximations or skipped work beyond what stock SGLang does"), <= 400,000 bytes,
  only source / JSON under `python/sglang/` (not `srt/model_loader/`), no added line over 400 characters, nothing
  special-cased to the workload or the load levels.
- Budget: 1 scored run + 3 single-load check runs per UTC day (the board keeps a team's best run). Local hardware:
  ONE H100 80 GB (no multi-GPU node): multi-rank timings measured locally are not valid, only single-rank kernels,
  functional tests on a 4-rank dummy / real-like model on the one card, and a "twin" that times per-rank segments.

## Judge numbers (full result JSONs: `rig/logs/judge-*.json`, 29 runs; `result.rungs`, `result.frontier`)

Stock (from every run's `frontier.points`): 6,512 / 9,887 / 12,298 / 12,638 tok/s/GPU at 1 / 4 / 16 / 32 users, at
per-user speeds of 141.8 / 56 / 17.3 / 9 tok/s/user.

Our best run inside every rule (Nov 18, job 04114142, score 2.5524, memory -6.8 GB against stock):

| users | tok/s/GPU | tok/s/user (e2e) | TTFT first-turn p90 | TTFT later p90 | ratio read by the score |
|---|---|---|---|---|---|
| 1 | 11,569 | 251.4 | 3.68 s | 0.155 s | 2.579 |
| 4 | 19,643 | 109.8 | 9.38 s | 0.181 s | 2.449 |
| 16 | 27,501 | 38.7 | 33.75 s | 0.246 s | 2.628 |
| 32 | 32,315 | 23.3 | 72.19 s | 1.409 s | 2.557 |

- Score sensitivity (exact frontier model, `rig/analysis/score_predict.py`): +10% at one of our load points (throughput
  and per-user speed together) changes the score by +1.0% (1 user), +4.5% (4 users), +2.3% (16 users), +4.9% (32
  users). Reason: stock's 1-user speed (141.8) lies between our 1-user and 4-user points, so the 1-user rung mostly
  reads our 4-user throughput; the 16- and 32-user rungs both read our 32-user throughput.
- Time shares per load (model, calibrated on the Nov 17 run): 1 user: first-turn prefill 25%, later-turn prefill 8%,
  decode 60%. 4 users: 33 / 14 / 52% (mean decode batch 3.4). 16 users: 50 / 19 / 30%. 32 users: 60 / 12 / 27%.
- Score elasticity by component (model): first-turn prefill wave 0.60, decode 0.49 (of which the batch-independent
  cost of a step: 0.34), later-turn prefill 0.17.

## What the current patch does (read the code for the truth; this is orientation only)

Tree to read: `/home/ubuntu/okc-work/serving/wt-codex-q12` (git worktree: base 297e54fd + the Nov 20 candidate patch
`patch-PL9q12.diff` as uncommitted changes; `git diff` there is the patch, 399,821 bytes: 179 bytes of budget left).
Stock tree for comparison: `git -C /home/ubuntu/okc-work/serving/wt-codex-q12 show HEAD:<path>`.

- Sequence-parallel ("SP") prefill behind `--enable-layernorm-sp`: the row-wise work a TP8 server repeats on all 8
  ranks is split by rows across ranks, with cross-rank exchanges where a layer needs all rows.
- Pipelined passes (`srt/layers/layernorm_sp_pipeline.py`): a first-turn pass (up to 49,152 rows, 32,768 on
  Nov 18) runs as 2-3 staggered parts of 16,384 rows whose layers take turns, so one part's GPU work overlaps
  another's exchange; exchanges are CUDA-IPC copies ordered by interprocess events ("pull") instead of NCCL kernels.
- Expert kernels (`srt/layers/muse_spark/`, `python/sglang/kernels/`): a persistent NVFP4 expert kernel with a
  one-launch "route rows" layout; per-pass lending of hot experts between ranks over CUDA IPC; replica rows of hot
  experts for decode (`--layernorm-sp-expert-replicas`); a verify-attention kernel; a bit-identical JIT RMSNorm.
- Smaller pieces: `/generate` token-id contract fast path, speculative TP sync default "rng", drafter fc kept whole
  per rank, KV / memory sizing flags.

## Time maps (older measurements; the patch has moved since, so treat as starting points)

- Decode step at 1 request on the judge (Nov 17, patch PL5): about 12.7 ms batch-independent = 62 layers x ~180 us of
  latency-bound work plus the drafter. Per layer, about: four cross-rank collectives 56 us, experts on the slowest
  rank 57 us, QKV 15, o_proj 7, router ~10, attention 11, slices and glue ~20. Judge decode speed p50 at 1 user:
  381.9 tok/s/user, at 4 users 196.5, at 16 users 81.8, at 32 users 88.7 (`tok_s_per_user_p50`).
- Prefill layer-chunk of 16K rows on the judge (twin, Nov 16, older patch, 10.34 ms): compute path ~7.65 ms,
  collectives 1.6-2.0 ms (350 GB/s), unexplained 0.7-1.1 ms. Full-attention layers over the long context add ~0.95-1.25
  ms per layer-chunk (FA3-style attention kernel at ~550-615 TFLOPS).
- Power (H100, local): tensor-core work runs at the 700 W cap whenever the GPU is busy more than ~70% of the time: a
  2.2 TFLOP BF16 GEMM takes 3.24 ms at 100% duty (678 TFLOPS, SM clock 1,336 MHz), 3.02 ms at 80%, 2.95 ms at 50%
  (745 TFLOPS, 1,830 MHz). The 32-user first wave therefore has an energy floor of roughly 43 s against ~60 s
  (model); filling idle time gains about two thirds of what a fixed-duration timeline predicts.
- The first wave at 32 users today: TTFT first-turn p90 72 s (32 conversations x 74,160 tokens prefilled before most
  decoding starts).

## Tools on this box

One H100 (often busy with a soak test: go through `rig/gpu_slot.sh NAME CMD` if you must run on it, and prefer not
to before 22:00 UTC today); `nsys`, `ncu` (sudo), compute-sanitizer, cuobjdump / nvdisasm, py-spy, DCGM; the
`okc-serve` docker container runs the judge's exact image; `rig/analysis/` holds the simulators and replay tools
(`sched_sim.py`, `score_predict.py`, `twin_report.py`, ...). Never call the `okc` CLI.
