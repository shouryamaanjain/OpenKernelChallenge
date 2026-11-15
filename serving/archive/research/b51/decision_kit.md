# Batch 51 job 1: decision kit for the Nov 16 results

## Reference (Nov 15, same configuration: patch-M + scored flags, 32 users)
| Metric | Check b85da425 | Scored 724b81b5 (32-user rung) | Gate / bound |
|---|---|---|---|
| tok/s/GPU | 28,448 | 28,655 | |
| TTFT first p90 | 83.78 s | 83.99 s | ≤ 2x stock (182 s) |
| TTFT later p90 | 1.414 s | 1.384 s | ≤ 2x stock (3.47 s) |
| decode p50 (tok/s/user) | 84.7 | 84.1 | |
| over_stock_gb | -9.4 | -9.3 | ≤ +2.0 (the check still says "passed" above it) |
| startup_s | 281.3 | 281.2 | |
| cache hit | 0.92 | 0.92 | |
| prefill_kl_mean / prefill_top1 | 0.051 / 0.83 | 0.055 / 0.82 | ≤ 0.11 / ≥ 0.62 |
| decode_kl_mean | 0.011 | 0.013 | ≤ 0.035 |
| later-turn agreement (first / later) | 0.94 / 0.97 | 0.95 / 0.97 | ≥ 0.85 / ≥ 0.92; drop ≤ 0.03 |

**Assumed noise (one 32-user rep):**

| Metric | Noise |
|---|---|
| tok/s | ±1% (check vs scored: +0.7%) |
| TTFT first | ±0.7 s |
| TTFT later | ±0.05 s |
| decode p50 | ±1 |
| over_stock | ±0.2 GB |
| startup | ±15 s |
| prefill KL | ±0.006 |
| decode KL | ±0.003 |
| agreement | ±0.01 |

"Same as X" below means within this noise.

**Score implication of a scored run** (`rig/analysis/score_predict.py --base logs/judge-724b81b5.json --set 32=T:U`,
CPU; tok/s/user scaled with T):

| c32 tok/s/GPU | 28,655 | 29,300 | 29,550 | 30,000 | 30,400 | 30,800 | 31,450 | 32,200 |
|---|---|---|---|---|---|---|---|---|
| score, other loads unchanged | 2.282 | 2.308 | 2.318 | 2.335 | 2.351 | 2.366 | 2.391 | 2.419 |
| score, 1-user x1.015, 4-user x1.02 | | 2.331 | | | 2.375 | | 2.415 | |
| score, 1-user x1.03, 4-user x1.04 | | 2.354 | | | 2.398 | | 2.439 | |

- **Rule of thumb:** +1% at 32 users is about +0.009 score (+0.4%).
- The 1- and 4-user rungs also gain from faster first-turn chunks and F1. E: +1.5..+4%, which is the bottom two
  rows.
- The scored run measures all loads, so expect the row-2 / row-3 range rather than row 1.

**Predictions on record** (Batch 48-50, corrected):

| Patch | tok/s/GPU | TTFT first | over_stock |
|---|---|---|---|
| R | 29,000-29,550 | 79.7-81.4 s | -9.1..-9.7 GB |
| S2 | 30,000-30,800 | 73.5-77.0 s | ≈ R |
| U at 0.78 | 30,700-32,200 | 69-74 s | S2 + 6.9 GB |

## Check 1: patch-R (pipelined SP attention collectives + F1 + API rider)
| # | Outcome (vs Nov 15 reference) | Most likely cause | Mechanism conclusion | Nov 16 action |
|---|---|---|---|---|
| R1 | tok/s ≥ 29,000 and TTFT first ≤ 81.5 s | pipelining pays as modelled (-0.4 ms per layer-chunk) | pipelining works on H200 | none on R; it is the base for S2 / U |
| R2 | tok/s 28,700-29,000, TTFT first 81.5-83 s | pipelining pays about half: NCCL-under-GEMM contention worse on H200, or the high-priority side stream delays the GEMMs | partial | rig: sub-block GEMM time with and without the side collectives; consider `_PIPELINE_MAX_PARTS` 2 instead of 4 (fewer, larger sub-blocks) |
| R3 | tok/s same as reference (28,350-28,700), TTFT first same | no gain | pipelining nil on the judge | decide by S2: lending does not need pipelining. Rebuild S2 / U on patch-N + lending (+F1 + API) if R3 and S2 both show it |
| R4 | TTFT first ≥ 85 s or tok/s < 28,300 | regression: the side-stream collectives slow the qkv / o_proj GEMMs more than they hide | pipelining hurts | drop pipelining (`pipelined_row_bytes = 0`); keep F1 + API |
| R5 | decode p50 ≥ 85.5 (vs 84.7) | F1 pays in decode (-4 us per layer per step) | F1 works | none |
| R6 | decode p50 ≤ 83.5 | F1 or the API rider slower in decode (unexpected) | F1 regression | rig: decode step with and without F1 |
| R7 | TTFT later > 1.55 s | host-side change (API rider) or later-turn SP batches slower | later-turn path | API timing on the rig |
| R8 | over_stock > -8.8 GB | pipelining keeps sub-block partials until the join (+0.5 GB) | memory, not a gate problem | none (margin 10 GB) |
| R9 | prefill_kl > 0.065 or top1 < 0.80 | block-cyclic RS order changes rounding for rows whose owner changes (expected small), or a layout bug | numerics | rig pair vs patch-N on the real-like model (already known: order-only differences) |
| R10 | decode_kl > 0.016 | F1 not bit-identical on H200 (proof was on H100) | F1 numerics | F1 bit-identity test on H200 shapes is impossible locally; consider F1 off |
| R11 | startup > 300 s | JIT for new modules (F1, verify attention) | load cost only | none |

## Check 2: patch-S2 + `--layernorm-sp-lend-experts` (compare with check 1 of the same night)
| # | Outcome (vs check 1 = R) | Most likely cause | Mechanism conclusion | Nov 16 action |
|---|---|---|---|---|
| S1 | tok/s ≥ R + 2.5%, TTFT first ≤ R - 3 s | loans made, pull hidden on the copy engine, expert stage about x0.83 | lending works | Nov 16: constants (1400, 6, 256), floor 5,120, single-call lending (Batch 47), MoE row-sparse dispatch or CE (job 3) |
| S2a | tok/s R + 0.5..2.5%, TTFT first R - 1..3 s | fewer or smaller loans (judge routing less uneven than recorded), or donors save less (model T2) | lending works, smaller | log loans per layer and busiest/mean per pass (rank 0, every 50th pass) in the next build; try charge 1024-1400 / 6 loans |
| S2b | tok/s ≈ R (±1%), TTFT first ≈ R (±1 s) | no loans (counts below `_MIN_MOVED_ROUTES`, or the plan never fires: threshold 8,192 not reached?) or the gains cancel | lending inert | rig: replay a judge-like 16K chunk with the S2 tree and the judge flags; check the `lends` condition (`sp_lends_experts` set on every MoE layer?) |
| S2c | TTFT first R + 0.5..1.5 s, tok/s ≤ R | the pull serialized (SM copy, or waits on the main stream), or a host bubble per layer (bincount sync) larger than modelled | overlap failing | rig nsys of one lending layer (host gaps); a judge diagnostic build that logs per-layer event times |
| S2d | TTFT first ≥ R + 5 s | a one-off stall in the first chunk (a JIT not caught, IPC first use) or a per-layer stall | first use, or a hang-like wait | check startup_s (+8-15 s expected for prepare + JIT). If startup is normal, a runtime stall: the first-use audit diff on the rig |
| S2e | over_stock > R + 0.8 GB | lending transients above 0.44 GB, or peer-mapping cost | memory | fine unless above -2 GB; U's fraction choice depends on it (below) |
| S2f | cache hit < 0.90 or TTFT later > R + 0.15 s | KV pool -0.86 GB (scratch) causes spill | KV | 1-slot scratch (Batch 47 job B needs the kernel's NEXP contract) or +0.01 mem fraction |
| S2g | prefill_kl > R + 0.015 or top1 < R - 0.02 | a lending numerics bug (wrong scale, stale peer table, scratch race) beyond the one extra bf16 rounding | correctness | rig forced-lending pair on the real-like model with judge flags; negative control |
| S2h | decode_kl ≠ R (beyond noise) | not lending (it never runs in decode); something else in S2 | | diff S2 vs R1 outside lending |
| S2i | startup crash (`cudaIpc*`, illegal address at load) | IPC mapping limits or a dead peer at load | IPC on the judge | one exported allocation per rank (pack all layers' tables contiguously); fall back to NCCL transport |
| S2j | startup_s > R + 30 s | 868 IPC opens + 62 gloo gathers slower than estimated | load only | none unless over the time limit |

## Check 3: patch-U (+ lending + replicated o_proj, `mem-fraction-static` 0.78)
**First confirm in the JSON:** `serving_flags` shows 0.78.

| # | Outcome (vs check 2 = S2) | Most likely cause | Mechanism conclusion | Nov 16 action |
|---|---|---|---|---|
| U1 | tok/s ≥ S2 + 2%, TTFT first ≤ S2 - 2.5 s | the all-to-all is fast (0.1 ms) and replaces the 0.45 ms RS | B2 works | keep |
| U2 | TTFT first ≤ S2 - 5 s | B2 plus the TP communicator now created at load (Batch 49 item 1 was real) | lazy-init stall confirmed | add the load-time NCCL warm-up to every tree (6 lines, `b49/first_use_audit.md`) |
| U3 | tok/s S2 + 0..1.5%, TTFT first S2 - 0..2 s | the all-to-all slower than modelled (P = 16, slow CTAs), or the o_proj GEMM at K = 8192 slower than expected | B2 small | rig: one-GEMM time [2048, 8192] x [8192, 8192]^T vs the sub-block GEMMs; read P (row U4) |
| U4 | cache hit < 0.90, TTFT later > S2 + 0.15 s, gain smaller | KV spill: P = 32 makes the point-to-point buffers 2.6 GiB | KV short | P = (U - S2 "avail mem" after capture in the startup logs) - 8.32 - 0.3 GB, then divide by 84 MiB. Next: 0.79, or cap the point-to-point channels |
| U5 | over_stock > +1.5 | S2's own over-stock was high (above -5.4) | memory | 0.77 or lower; recompute from S2's value: f = 0.73 + (target - S2 + 0.1) / 141 |
| U6 | prefill_kl > S2 + 0.015 | an indexing bug, or rank order of the full weight | correctness | rig wrong-rank-order control; the equivalence test |
| U7 | startup crash at `_replicate_o_proj` / the probe | NCCL point-to-point connect failure or OOM at load | load | read the startup log; drop U |
| U8 | startup_s > S2 + 20 s | communicator creation + 62 gathers + permute copies | load only | none |

**Implication:** the candidate list depends on which mechanisms proved out. Job 3's ranking assumes R1 + S1
+ U1.
