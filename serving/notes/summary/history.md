# History of judge runs (serving track, Nov 12-20, 2026)

> Source paths in this sheet are those of the working directory. In this repository: `rig/RESEARCH_LOG.md` (also `L:n`,
> `LOG:n`, `log:n`) is `notes/RESEARCH_LOG.md`, cited by the line numbers of that file; `mem/<file>` and `memory/<file>` are
> `notes/handoffs/<file>`;
> `rig/logs/judge-<id8>.json` is `results/judge/{scored,checks}/judge-<id8>.json`; `research/bNN/...` and other `rig/...` paths are
> in `archive/` (or `rig/`, `tools/`, `notes/audits/`); `T/` is the final patch's tree, i.e. `python/sglang/` after applying
> `final/patch-PL9q31.diff` to SGLang v0.5.23.

Sources: `rig/logs/judge-<id8>.json` (times from `created_at`, flags from `serving_flags`, ratios from
`result.frontier.points`, rung throughput from `result.rungs`, memory from `result.gpu_memory`, gates from
`result.correctness` / `result.later_turns`); job list `the judge's job list (`okc serve jobs --json`)` (38 jobs: 10 scored
submissions incl. one duplicate, 28 checks). `L` = `rig/RESEARCH_LOG.md`; `memory/` = the auto-memory notes in
`notes/handoffs/`.

**Patch matching.** The judge's `content_hash` does NOT match the sha256 of any patch file: the log says the judge
hashes patch + flags (+ users) (L:6839-6840), and e.g. check cc7eaf9b and scored 04114142 share content_hash
3844d23c558bc105 with identical patch + flags. The sha256 of the submitted patch is `result.patch.sha256`; every
file named below was matched by `sha256sum` of `patch-*.diff` (and `patch.diff`) in the work directory against
that field. Two jobs have no patch hash: 58585b9c (infra error, no result) and 9c8a69be (duplicate, no JSON).

**Two readings per load.** `result.frontier.points[].ratio` (the per-load ratio that enters the geometric mean) is
read at stock's per-user speed on our throughput/latency curve; `result.rungs[].tok_s_per_gpu` is the measured
throughput of our rung at that load. They differ (e.g. 39c62dbb: 1-user frontier point 18,920 tok/s/GPU vs rung
12,510) because the frontier is interpolated (L:1194-1196; memory/okc-serving-score-elasticities.md:10).

## Scored runs

| UTC (created_at) | job | patch | score | ratios 1/4/16/32 | mem over stock (GB) | valid |
|---|---|---|---|---|---|---|
| 2026-11-12 19:57:29 | 546c0c4b | patch-moe2.diff | 1.2605 | 1.324 / 1.2635 / 1.255 / 1.2025 | -0.1 | yes |
| 2026-11-13 02:45:22 | 3a88d2c6 | patch-B.diff | 1.5883 | 1.6493 / 1.569 / 1.5682 / 1.5681 | -0.2 | yes |
| 2026-11-14 08:25:52 | fe6bf0cd | patch-E.diff | 1.8649 | 1.8879 / 1.8227 / 1.9052 / 1.8451 | -10.1 | yes |
| 2026-11-15 04:29:34 | 724b81b5 | patch-M.diff | 2.2823 | 2.3737 / 2.2038 / 2.3094 / 2.2459 | -9.3 | yes |
| 2026-11-16 03:29:36 | da946602 | patch-U.diff | crashed (hang) | - | - | no result |
| 2026-11-17 03:13:22 | e9e77289 | patch-PL5.diff | 2.607 | 2.6356 / 2.5291 / 2.6695 / 2.5961 | **+13.5** | judge "passed", but over the +2 GB rule (L:4109-4112) |
| 2026-11-18 03:00:33 | 04114142 | patch-PL9q1.diff | 2.5524 | 2.5791 / 2.4493 / 2.6277 / 2.557 | -6.8 | yes |
| 2026-11-19 02:48:28 | 8fe555e7 | patch-PL9q12.diff | 2.7543 | 2.7981 / 2.63 / 2.8476 / 2.7464 | -7.9 | yes |
| 2026-11-19 03:38:55 | 9c8a69be | (duplicate of 8fe555e7) | - | - | - | not run (`status: duplicate`, jobs.json) |
| 2026-11-20 03:16:29 | 39c62dbb | patch-PL9q31.diff | **2.8166** (final, best) | 2.9228 / 2.7626 / 2.8311 / 2.7532 | -6.8 | yes |

Note: for 9c8a69be the time is the `submitted_at` of the judge's job list.

### 2026-11-12 19:57:29 UTC, job `546c0c4b` (judge-546c0c4b.json)

- Patch: `patch-moe2.diff` sha256 d4afb250817ccd1f, 136,848 B. Judge `content_hash` 518fb0737dafca05.
- Flags (`serving_flags`): `(none)`
- Status: done/ok; passed True; **score 1.2605**.
- Ratios 1 / 4 / 16 / 32 users (`result.frontier.points`): 1.324 / 1.2635 / 1.255 / 1.2025. Rung tok/s/GPU (`result.rungs`): 7,845.2 / 12,107.1 / 15,377.9 / 15,328.8. Acceptance: 3.9 / 3.8 / 4 / 4.2.
- Memory over stock: -0.1 GB (limit +2). Gates: correctness pass (prefill KL 0.05, decode KL 0.011, prefill top-1 0.82, agreement 0.15); later turns pass (first 0.95, later 0.97, lead 1).
- New vs previous scored run: First scored run. `patch-moe2.diff` = Marlin block-size fix + our persistent NVFP4 experts kernel + `torch.cuda.empty_cache()` after packing + grouping of multi-launch batches by local experts; no flags (memory/okc-serving-work-state.md:34).

### 2026-11-13 02:45:22 UTC, job `3a88d2c6` (judge-3a88d2c6.json)

- Patch: `patch-B.diff` sha256 270552de2221bc57, 147,282 B. Judge `content_hash` 0cc371375f04eeb7.
- Flags (`serving_flags`): `--hicache-size 80 --swa-full-tokens-ratio 0.15`
- Status: done/ok; passed True; **score 1.5883**.
- Ratios 1 / 4 / 16 / 32 users (`result.frontier.points`): 1.6493 / 1.569 / 1.5682 / 1.5681. Rung tok/s/GPU (`result.rungs`): 9,247.6 / 14,199.2 / 18,260.9 / 19,790.4. Acceptance: 4.3 / 4 / 4 / 4.1.
- Memory over stock: -0.2 GB (limit +2). Gates: correctness pass (prefill KL 0.05, decode KL 0.012, prefill top-1 0.82, agreement 0.15); later turns pass (first 0.95, later 0.97, lead 1).
- New vs previous scored run: `patch-B.diff` = patch-moe2 + upstream run-copy backport of the HiCache write-back (`staged_write_back.cuh`, one `cudaMemcpyAsync` per contiguous host-page run) + upstream PR #45015 (column-split pre/post-expert projections on Hopper); flags `swa-full-tokens-ratio 0.15`, `hicache-size 80` (memory/okc-serving-work-state.md:36-37; rig/RESEARCH_LOG.md:45-46).

### 2026-11-14 08:25:52 UTC, job `fe6bf0cd` (judge-fe6bf0cd.json)

- Patch: `patch-E.diff` sha256 fe8513ef2d54c604, 160,526 B. Judge `content_hash` ef05bfe56198a0db.
- Flags (`serving_flags`): `--cuda-graph-max-bs-prefill 2048 --enable-layernorm-sp --hicache-size 80 --mem-fraction-static 0.73 --swa-full-tokens-ratio 0.15`
- Status: done/ok; passed True; **score 1.8649**.
- Ratios 1 / 4 / 16 / 32 users (`result.frontier.points`): 1.8879 / 1.8227 / 1.9052 / 1.8451. Rung tok/s/GPU (`result.rungs`): 9,559.4 / 15,741.3 / 21,352.1 / 23,423.8. Acceptance: 4 / 4 / 4 / 4.1.
- Memory over stock: -10.1 GB (limit +2). Gates: correctness pass (prefill KL 0.052, decode KL 0.011, prefill top-1 0.8, agreement 0.14); later turns pass (first 0.96, later 0.97, lead 1).
- New vs previous scored run: `patch-E.diff` = patch-B + sequence-parallel prefill for the Marlin/our-kernel MoE runner; flags add `enable-layernorm-sp`, `cuda-graph-max-bs-prefill 2048` (SP passes run eagerly) and `mem-fraction-static 0.73` (fixes the +8.4 GB KV-sizing trap of check a3aa8c49) (rig/RESEARCH_LOG.md:285-292, :230-235).

### 2026-11-15 04:29:34 UTC, job `724b81b5` (judge-724b81b5.json)

- Patch: `patch-M.diff` sha256 96756318fc0bda5f, 322,392 B. Judge `content_hash` 4a03b88865a27f62.
- Flags (`serving_flags`): `--cuda-graph-max-bs-prefill 2048 --enable-layernorm-sp --hicache-size 80 --mem-fraction-static 0.73 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15`
- Status: done/ok; passed True; **score 2.2823**.
- Ratios 1 / 4 / 16 / 32 users (`result.frontier.points`): 2.3737 / 2.2038 / 2.3094 / 2.2459. Rung tok/s/GPU (`result.rungs`): 11,005 / 18,610.2 / 24,986 / 28,654.6. Acceptance: 4.2 / 4.1 / 3.9 / 4.1.
- Memory over stock: -9.3 GB (limit +2). Gates: correctness pass (prefill KL 0.055, decode KL 0.013, prefill top-1 0.82, agreement 0.16); later turns pass (first 0.95, later 0.97, lead 1).
- New vs previous scored run: `patch-M.diff` = patch-J line + patch-K (verify-attention kernel, wide expert stage, split draft fc, reorder) + route-row expert launches + D2; new flag `min-free-slots-delay 12` (admission gate) (rig/RESEARCH_LOG.md:1030-1038, :1176-1179; memory/okc-serving-nov14-findings.md).

### 2026-11-16 03:29:36 UTC, job `da946602` (judge-da946602.json)

- Patch: `patch-U.diff` sha256 68e39869c8bb41aa, 391,284 B. Judge `content_hash` 749f04ce13f3e394.
- Flags (`serving_flags`): `--cuda-graph-max-bs-prefill 2048 --enable-layernorm-sp --hicache-size 80 --layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj --mem-fraction-static 0.78 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15`
- Status: done/crashed; passed False; **score None**.
- Ratios 1 / 4 / 16 / 32 users (`result.frontier.points`): -. Rung tok/s/GPU (`result.rungs`): -. Acceptance: -.
- Memory over stock: - GB (limit +-). Gates: no gate readings.
- New vs previous scored run: `patch-U.diff` = patch-R (pipelined SP collectives on a side stream, JIT RMSNorm) + expert lending (S2) + replicated o_proj; flags add `layernorm-sp-lend-experts`, `layernorm-sp-replicate-o-proj`, `mem-fraction-static 0.78`. HUNG: scheduler watchdog, no rung reported (rig/RESEARCH_LOG.md:2274-2282).

### 2026-11-17 03:13:22 UTC, job `e9e77289` (judge-e9e77289.json)

- Patch: `patch-PL5.diff` sha256 0bd9b7070c56d33a, 399,923 B. Judge `content_hash` c8a466d21443bd6c.
- Flags (`serving_flags`): `--chunked-prefill-size 32768 --cuda-graph-max-bs-prefill 2048 --enable-layernorm-sp --hicache-size 80 --layernorm-sp-lend-experts --layernorm-sp-pipeline-min-tokens 32768 --layernorm-sp-pipeline-pull --max-prefill-tokens 32768 --mem-fraction-static 0.73 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15`
- Status: done/ok; passed True; **score 2.607**.
- Ratios 1 / 4 / 16 / 32 users (`result.frontier.points`): 2.6356 / 2.5291 / 2.6695 / 2.5961. Rung tok/s/GPU (`result.rungs`): 11,488.7 / 20,202.7 / 28,046.4 / 33,121.6. Acceptance: 4.1 / 4.1 / 4 / 4.
- Memory over stock: 13.5 GB (limit +2). Gates: correctness pass (prefill KL 0.047, decode KL 0.012, prefill top-1 0.82, agreement 0.14); later turns pass (first 0.95, later 0.97, lead 1).
- New vs previous scored run: `patch-PL5.diff` = V9 line (patch-N + lending v2 + one-launch route-row layout, first uses moved to load time, no replicated o_proj) + pipelined SP passes of 32,768 rows in two parts pulled over CUDA IPC; flags add `layernorm-sp-pipeline-pull`, `layernorm-sp-pipeline-min-tokens 32768`, chunk / max-prefill 32768; o_proj replication and 0.78 dropped (rig/RESEARCH_LOG.md:2583-2585, :4096-4100). Memory read +13.5 GB against the +2 GB rule (rig/RESEARCH_LOG.md:4109-4119).

### 2026-11-18 03:00:33 UTC, job `04114142` (judge-04114142.json)

- Patch: `patch-PL9q1.diff` sha256 f870a768954557d5, 398,920 B. Judge `content_hash` 3844d23c558bc105.
- Flags (`serving_flags`): `--chunked-prefill-size 32768 --cuda-graph-max-bs-prefill 2048 --enable-hierarchical-cache (dropped) --enable-layernorm-sp --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull --max-prefill-tokens 32768 --mem-fraction-static 0.72 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15`
- Status: done/ok; passed True; **score 2.5524**.
- Ratios 1 / 4 / 16 / 32 users (`result.frontier.points`): 2.5791 / 2.4493 / 2.6277 / 2.557. Rung tok/s/GPU (`result.rungs`): 11,569 / 19,642.7 / 27,501.3 / 32,315. Acceptance: 4 / 3.9 / 4 / 4.1.
- Memory over stock: -6.8 GB (limit +2). Gates: correctness pass (prefill KL 0.054, decode KL 0.011, prefill top-1 0.81, agreement 0.15); later turns pass (first 0.95, later 0.97, lead 1).
- New vs previous scored run: `patch-PL9q1.diff` = PL5 line + a per-pass memory bound (trims) + other PL9 changes; flags: host KV tier dropped (`--enable-hierarchical-cache` removed), `layernorm-sp-pipeline-part-tokens 16384` instead of min-tokens 32768, `mem-fraction-static 0.72` (rig/RESEARCH_LOG.md:4844-4851, :5604-5611). Valid (-6.8 GB) but 2-3% slower than PL5 at 4/16/32 users (rig/RESEARCH_LOG.md:5610-5611).

### 2026-11-19 02:48:28 UTC, job `8fe555e7` (judge-8fe555e7.json)

- Patch: `patch-PL9q12.diff`, `research/b104/patch-PL9q12.diff`, `research/b111/wt.diff` sha256 5192bda1bf1dc3cf, 399,821 B. Judge `content_hash` 5a23bbd98130c4b2.
- Flags (`serving_flags`): `--chunked-prefill-size 49152 --cuda-graph-max-bs-prefill 2048 --enable-hierarchical-cache (dropped) --enable-layernorm-sp --layernorm-sp-expert-replicas 1 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull --max-prefill-tokens 49152 --mem-fraction-static 0.7406 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15`
- Status: done/ok; passed True; **score 2.7543**.
- Ratios 1 / 4 / 16 / 32 users (`result.frontier.points`): 2.7981 / 2.63 / 2.8476 / 2.7464. Rung tok/s/GPU (`result.rungs`): 12,015.9 / 20,239.4 / 29,034.4 / 34,866.2. Acceptance: 4.1 / 3.9 / 4 / 4.1.
- Memory over stock: -7.9 GB (limit +2). Gates: correctness pass (prefill KL 0.049, decode KL 0.012, prefill top-1 0.82, agreement 0.16); later turns pass (first 0.96, later 0.97, lead 1).
- New vs previous scored run: `patch-PL9q12.diff` = PL9q9's prefill pieces + 6b + retuned pass bound + `/generate` fast path + sync default "rng" + F1 (JIT RMSNorm <= 1,536 rows) (rig/RESEARCH_LOG.md:6357-6362); flags: layout D (`chunked-prefill-size`/`max-prefill-tokens` 49152, three 16,384-row parts), `layernorm-sp-expert-replicas 1`, `mem-fraction-static 0.7406` (rig/RESEARCH_LOG.md:6757-6759, :6790-6792). The +7.9% was all first-turn prefill; decode pieces unmeasurable (rig/RESEARCH_LOG.md:6805-6813).

### 2026-11-19 03:38:55 UTC, job `9c8a69be` (jobs.json)

- Patch: (no result JSON). Judge `content_hash` -.
- Flags (`serving_flags`): `(none)`
- Status: duplicate; passed None; **score None**.
- Ratios 1 / 4 / 16 / 32 users (`result.frontier.points`): -. Rung tok/s/GPU (`result.rungs`): -. Acceptance: -.
- Memory over stock: - GB (limit +-). Gates: no gate readings.
- New vs previous scored run: Exact resend of 8fe555e7's patch + flags: `status: duplicate`, `duplicate_of: 8fe555e7d6f0400f`, no run (rig/RESEARCH_LOG.md:6838-6841).

### 2026-11-20 03:16:29 UTC, job `39c62dbb` (judge-39c62dbb.json)

- Patch: `patch-PL9q31.diff`, `research/b125/q31/patch-PL9q31.diff` sha256 ae3519153e7e10f3, 399,971 B. Judge `content_hash` eef518394cef2e6e.
- Flags (`serving_flags`): `--chunked-prefill-size 49152 --cuda-graph-max-bs-prefill 2048 --enable-hierarchical-cache (dropped) --enable-layernorm-sp --layernorm-sp-expert-replicas 1 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull --max-prefill-tokens 49152 --mem-fraction-static 0.7406 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15`
- Status: done/ok; passed True; **score 2.8166**.
- Ratios 1 / 4 / 16 / 32 users (`result.frontier.points`): 2.9228 / 2.7626 / 2.8311 / 2.7532. Rung tok/s/GPU (`result.rungs`): 12,510 / 20,776.2 / 29,433.8 / 34,746.6. Acceptance: 4.2 / 4.2 / 4.3 / 4.4.
- Memory over stock: -6.8 GB (limit +2). Gates: correctness pass (prefill KL 0.051, decode KL 0.012, prefill top-1 0.82, agreement 0.14); later turns pass (first 0.95, later 0.97, lead 1).
- New vs previous scored run: `patch-PL9q31.diff` = PL9q12 line + request-local prompt-lookup drafting layered on DFlash, with its gates (fork gate), a `tl.debug_barrier()` against a cross-warp race in the apply kernel, and two-occurrence consensus; flags identical to Nov 19 (rig/RESEARCH_LOG.md:7747-7750, :7916, :8054-8055).

## Check runs (28 jobs)

Users: from jobs.json `users`, or from `result.rungs[0].concurrency` where jobs.json has none (Nov 12-14 checks
ran at the judge's default, 16 users). Throughput = `result.rungs[0].tok_s_per_gpu`.

| UTC (created_at) | job | users | patch (sha256 prefix) | flags | what it tested (source) | result | mem over stock (GB) | passed |
|---|---|---|---|---|---|---|---|---|
| 2026-11-12 18:07:58 | `35e46f88` | 16 | `patch.diff (block-size fix; 2,252 B)` (ba5ca797e679) | `(none)` | `patch.diff` (Marlin block-size fix only): first judge reading, 1.034x at 16 users (memory/okc-serving-work-state.md:31). | 12,721.9 tok/s/GPU (acc 3.9, TTFT first p90 84.475 s) | 0 | True (done/ok) |
| 2026-11-12 18:08:06 | `601752ab` | 16 | `patch-lookup.diff` (05693b88fab0) | `--speculative-num-draft-tokens 16` | Prompt-lookup drafting + 16-token blocks: acceptance 3.9 -> 4.5 but decode p50 48.8 -> 39.9 tok/s/user, 0.991x: dropped (memory/okc-serving-work-state.md:32; rig/RESEARCH_LOG.md:130-132). | 12,136.3 tok/s/GPU (acc 4.5, TTFT first p90 85.371 s) | -0.1 | True (done/ok) |
| 2026-11-12 19:11:38 | `40cbe1fa` | 16 | `patch-moe.diff` (86492b1c7e9b) | `(none)` | Our persistent NVFP4 experts kernel: 1.169x, but weight memory 69.85 -> 82.7 GB from allocator-cached packing blocks, later-turn TTFT p90 6.3 s (memory/okc-serving-work-state.md:33). | 14,364.3 tok/s/GPU (acc 4, TTFT first p90 74.272 s) | -0.2 | True (done/ok) |
| 2026-11-13 02:19:51 | `ae984ef6` | 32 | `patch-B.diff` (270552de2221) | `--hicache-size 80 --swa-full-tokens-ratio 0.15` | patch-B + SWA ratio 0.15 + hicache 80 at 32 users before the scored run (same patch/flags as 3a88d2c6). | 19,723.9 tok/s/GPU (acc 4.1, TTFT first p90 128.136 s) | -1.6 | True (done/ok) |
| 2026-11-13 03:36:48 | `86cd9595` | 1 | `patch-C.diff` (c77f7cb36346) | `--hicache-size 80 --swa-full-tokens-ratio 0.15` | patch-C (text-prompt tokenization cache) at 1 user: no effect, 9,277 vs 9,248 scored rung (memory/okc-serving-work-state.md:41). | 9,277 tok/s/GPU (acc 4.3, TTFT first p90 6.401 s) | -1.6 | True (done/ok) |
| 2026-11-13 04:00:41 | `6bbfc56f` | 1 | `patch-D.diff` (45d074919ece) | `--hicache-size 80 --swa-full-tokens-ratio 0.15` | patch-D (adds the request-path decode skip) at 1 user: no effect, 9,248 (memory/okc-serving-work-state.md:42; memory/okc-serving-score-frontier-and-sp.md:21). | 9,247.7 tok/s/GPU (acc 4.3, TTFT first p90 6.416 s) | -1.5 | True (done/ok) |
| 2026-11-14 00:00:39 | `58585b9c` | 16 (L:60) | (no patch hash in the JSON; the log names patch-E, L:55-60) | `--enable-layernorm-sp --hicache-size 80 --swa-full-tokens-ratio 0.15` | First SP check (SP collectives captured in prefill graphs up to 16,384 rows): ran 4,202 s = 70-min limit, infra error; cause later isolated to PyNccl reduce-scatter / all-gather captured in breakable prefill graphs (rig/RESEARCH_LOG.md:60-62, :227-229). | the serving run ended without a result (no reason) | - | None (failed/infra_error) |
| 2026-11-14 04:44:34 | `36f9c614` | 16 | `patch-G.diff` (dd4b81ef2ac7) | `--hicache-size 80 --swa-full-tokens-ratio 0.15` | patch-G tokenization cache without SP: 18,138 at 16 users, later TTFT 0.293 s (was 0.300): no change, harness sends token ids (rig/RESEARCH_LOG.md:64-69). | 18,138.2 tok/s/GPU (acc 4, TTFT first p90 58.981 s) | -0.2 | True (done/ok) |
| 2026-11-14 04:47:45 | `ebd2054a` | 16 | `patch-H.diff` (b386f3923cbe) | `--hicache-size 80 --init-expert-location /sgl-workspace/sglang/python/sglang/srt/eplb/placements/muse_spark_open_ep8.json --swa-full-tokens-ratio 0.15` | patch-H static expert placement (coding-fitted file): 18,536 (+2.2%); dropped as workload-specific (rig/RESEARCH_LOG.md:193-211, :260-267). | 18,536 tok/s/GPU (acc 4, TTFT first p90 55.593 s) | -0.2 | True (done/ok) |
| 2026-11-14 06:07:28 | `a3aa8c49` | 16 | `patch-E.diff` (fe8513ef2d54) | `--cuda-graph-max-bs-prefill 2048 --enable-layernorm-sp --hicache-size 80 --swa-full-tokens-ratio 0.15` | patch-E eager SP diagnostic: 21,177 (+16.8% over 18,138); memory +8.4 GB from KV sizing when the largest prefill batch is not graph-captured (rig/RESEARCH_LOG.md:222-235). | 21,177.1 tok/s/GPU (acc 4.1, TTFT first p90 46.945 s) | 8.4 | True (done/ok) |
| 2026-11-15 00:00:45 | `53d74fae` | 32 | `patch-J.diff` (738e9d733b09) | `--enable-layernorm-sp --hicache-size 80 --swa-full-tokens-ratio 0.15` | patch-J, SP collectives as eager breaks inside prefill graphs: 23,399 vs 23,424 baseline (-0.1%): SP in graphs buys nothing (rig/RESEARCH_LOG.md:1063-1069). | 23,398.8 tok/s/GPU (acc 4.1, TTFT first p90 101.171 s) | -1.8 | True (done/ok) |
| 2026-11-15 00:01:05 | `407a8f9c` | 32 | `patch-J.diff` (738e9d733b09) | `--cuda-graph-max-bs-prefill 2048 --enable-eplb --enable-layernorm-sp --eplb-algorithm swap --eplb-rebalance-num-iterations 8 --expert-distribution-recorder-buffer-size 8 --hicache-size 80 --mem-fraction-static 0.73 --swa-full-tokens-ratio 0.15` | patch-J + online EPLB swap (interval 8): 23,698 (+1.2%), memory -7.9 (+2.2 GB vs no EPLB) (rig/RESEARCH_LOG.md:1070-1077). | 23,698.3 tok/s/GPU (acc 4.1, TTFT first p90 98.187 s) | -7.9 | True (done/ok) |
| 2026-11-15 03:37:43 | `b85da425` | 32 | `patch-M.diff` (96756318fc0b) | `--cuda-graph-max-bs-prefill 2048 --enable-layernorm-sp --hicache-size 80 --mem-fraction-static 0.73 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | patch-M + `min-free-slots-delay 12` at 32 users: 28,448 (+21.4% over 23,424) (rig/RESEARCH_LOG.md:1117-1128). | 28,448.3 tok/s/GPU (acc 4, TTFT first p90 83.782 s) | -9.4 | True (done/ok) |
| 2026-11-16 00:03:16 | `2a1c4831` | 32 | `patch-R.diff` (dc17bf657d74) | `--cuda-graph-max-bs-prefill 2048 --enable-layernorm-sp --hicache-size 80 --mem-fraction-static 0.73 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | patch-R pipelined SP collectives: 28,001 = no gain (-0.7% after stock normalisation) (rig/RESEARCH_LOG.md:2131-2139). | 28,001 tok/s/GPU (acc 4.1, TTFT first p90 85.626 s) | -9.6 | True (done/ok) |
| 2026-11-16 00:03:36 | `b1e617ef` | 32 | `patch-S2.diff` (61f14b09ca96) | `--cuda-graph-max-bs-prefill 2048 --enable-layernorm-sp --hicache-size 80 --layernorm-sp-lend-experts --mem-fraction-static 0.73 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | patch-S2 + expert lending: 29,785, +6.4% over patch-R same night (rig/RESEARCH_LOG.md:2148-2158). | 29,784.9 tok/s/GPU (acc 4.1, TTFT first p90 78.211 s) | -10.4 | True (done/ok) |
| 2026-11-16 02:43:10 | `e4fc66f2` | 32 | `patch-U.diff` (68e39869c8bb) | `--cuda-graph-max-bs-prefill 2048 --enable-layernorm-sp --hicache-size 80 --layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj --mem-fraction-static 0.78 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | patch-U (+ replicated o_proj, mem 0.78): 30,448, +2.2% over S2; memory -3.9 (rig/RESEARCH_LOG.md:2204-2213). | 30,448.4 tok/s/GPU (acc 4, TTFT first p90 74.976 s) | -3.9 | True (done/ok) |
| 2026-11-17 00:03:02 | `c9a1ca70` | 4 | `patch-V9.diff` (dea3a4e96455) | `--cuda-graph-max-bs-prefill 2048 --enable-layernorm-sp --hicache-size 80 --layernorm-sp-lend-experts --mem-fraction-static 0.73 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | V9 at 4 users: 18,768 (+0.85% vs patch-M's scored 4-user rung) (rig/RESEARCH_LOG.md:4017-4020). | 18,768 tok/s/GPU (acc 3.9, TTFT first p90 8.813 s) | -10.3 | True (done/ok) |
| 2026-11-17 00:03:22 | `aa2ca788` | 16 | `patch-V9.diff` (dea3a4e96455) | `--cuda-graph-max-bs-prefill 2048 --enable-layernorm-sp --hicache-size 80 --layernorm-sp-lend-experts --mem-fraction-static 0.73 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | V9 at 16 users: 26,600 (+6.5% vs patch-M's scored 16-user rung) (rig/RESEARCH_LOG.md:4050-4052). | 26,600 tok/s/GPU (acc 3.9, TTFT first p90 33.87 s) | -8.6 | True (done/ok) |
| 2026-11-17 00:03:41 | `20b00bdf` | 32 | `patch-PL5.diff` (0bd9b7070c56) | `--chunked-prefill-size 32768 --cuda-graph-max-bs-prefill 2048 --enable-layernorm-sp --hicache-size 80 --layernorm-sp-lend-experts --layernorm-sp-pipeline-min-tokens 32768 --layernorm-sp-pipeline-pull --max-prefill-tokens 32768 --mem-fraction-static 0.73 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | PL5 (pipelined, two pulled parts, 32,768-row passes) at 32 users: 33,016 (x1.108 over the lending check); memory +1.4 GB (rig/RESEARCH_LOG.md:4066-4076). | 33,015.5 tok/s/GPU (acc 4, TTFT first p90 68.784 s) | 1.4 | True (done/ok) |
| 2026-11-18 00:03:18 | `61fae6f0` | 4 | `patch-PL9q1.diff` (f870a7689545) | `--chunked-prefill-size 32768 --cuda-graph-max-bs-prefill 2048 --enable-hierarchical-cache (dropped) --enable-layernorm-sp --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull --max-prefill-tokens 32768 --mem-fraction-static 0.72 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | PL9q1 at 4 users: 19,280 (rig/RESEARCH_LOG.md:5612-5613). | 19,279.9 tok/s/GPU (acc 4, TTFT first p90 9.394 s) | -6.6 | True (done/ok) |
| 2026-11-18 00:03:38 | `cc7eaf9b` | 16 | `patch-PL9q1.diff` (f870a7689545) | `--chunked-prefill-size 32768 --cuda-graph-max-bs-prefill 2048 --enable-hierarchical-cache (dropped) --enable-layernorm-sp --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull --max-prefill-tokens 32768 --mem-fraction-static 0.72 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | PL9q1 at 16 users: 26,962. Same content_hash as scored 04114142: a check is not deduplicated against a scored run (rig/RESEARCH_LOG.md:5612-5613, :6839-6841). | 26,962.4 tok/s/GPU (acc 3.9, TTFT first p90 32.308 s) | -8.7 | True (done/ok) |
| 2026-11-18 02:36:15 | `0bfb9276` | 32 | `patch-PL9q1.diff` (f870a7689545) | `--chunked-prefill-size 32768 --cuda-graph-max-bs-prefill 2048 --enable-hierarchical-cache (dropped) --enable-layernorm-sp --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull --max-prefill-tokens 32768 --mem-fraction-static 0.72 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | PL9q1 at 32 users: 32,081 vs PL5's 33,016; first wave ~+5% beyond node difference (rig/RESEARCH_LOG.md:5593-5600). | 32,080.6 tok/s/GPU (acc 4, TTFT first p90 72.824 s) | -9.6 | True (done/ok) |
| 2026-11-19 00:03:07 | `1cf8775d` | 1 | `patch-PL9q12.diff`, `research/b104/patch-PL9q12.diff`, `research/b111/wt.diff` (5192bda1bf1d) | `--chunked-prefill-size 49152 --cuda-graph-max-bs-prefill 2048 --enable-hierarchical-cache (dropped) --enable-layernorm-sp --layernorm-sp-expert-replicas 1 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull --max-prefill-tokens 49152 --mem-fraction-static 0.7406 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | PL9q12 + layout D + 1 replica row at 1 user: 12,279 (+6.1% vs Nov 18 scored rung) (rig/RESEARCH_LOG.md:6757). | 12,278.8 tok/s/GPU (acc 4.1, TTFT first p90 3.273 s) | -8.9 | True (done/ok) |
| 2026-11-19 00:03:27 | `9e91a6eb` | 4 | `patch-PL9q12.diff`, `research/b104/patch-PL9q12.diff`, `research/b111/wt.diff` (5192bda1bf1d) | `--chunked-prefill-size 49152 --cuda-graph-max-bs-prefill 2048 --enable-hierarchical-cache (dropped) --enable-layernorm-sp --layernorm-sp-expert-replicas 1 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull --max-prefill-tokens 49152 --mem-fraction-static 0.7406 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | Same config at 4 users: 20,290 (+5.2% vs Nov 18 check) (rig/RESEARCH_LOG.md:6758). | 20,289.6 tok/s/GPU (acc 4, TTFT first p90 9.149 s) | -8 | True (done/ok) |
| 2026-11-19 02:26:35 | `5b44a5a7` | 32 | `patch-PL9q12.diff`, `research/b104/patch-PL9q12.diff`, `research/b111/wt.diff` (5192bda1bf1d) | `--chunked-prefill-size 49152 --cuda-graph-max-bs-prefill 2048 --enable-hierarchical-cache (dropped) --enable-layernorm-sp --layernorm-sp-expert-replicas 1 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull --max-prefill-tokens 49152 --mem-fraction-static 0.7406 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | Same config at 32 users: 34,954 (+9.0% vs Nov 18 check); first-turn TTFT p90 64.5 s vs 72.8 (rig/RESEARCH_LOG.md:6775-6781). | 34,954.4 tok/s/GPU (acc 4.3, TTFT first p90 64.545 s) | -7.7 | True (done/ok) |
| 2026-11-20 00:03:03 | `4df28487` | 1 | `patch-PL9q31.diff`, `research/b125/q31/patch-PL9q31.diff` (ae3519153e7e) | `--chunked-prefill-size 49152 --cuda-graph-max-bs-prefill 2048 --enable-hierarchical-cache (dropped) --enable-layernorm-sp --layernorm-sp-expert-replicas 1 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull --max-prefill-tokens 49152 --mem-fraction-static 0.7406 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | PL9q31 (gated lookup + consensus + barrier) at 1 user: 12,450 (+1.4%), acceptance 4.3 vs 4.1 (rig/RESEARCH_LOG.md:8031-8036, :8043). | 12,449.8 tok/s/GPU (acc 4.3, TTFT first p90 3.286 s) | -9.7 | True (done/ok) |
| 2026-11-20 00:03:23 | `df6b5ff5` | 4 | `patch-PL9q31.diff`, `research/b125/q31/patch-PL9q31.diff` (ae3519153e7e) | `--chunked-prefill-size 49152 --cuda-graph-max-bs-prefill 2048 --enable-hierarchical-cache (dropped) --enable-layernorm-sp --layernorm-sp-expert-replicas 1 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull --max-prefill-tokens 49152 --mem-fraction-static 0.7406 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | PL9q31 at 4 users: 21,067 (+3.8%), decode p50 +9.8% (rig/RESEARCH_LOG.md:8044). | 21,067.2 tok/s/GPU (acc 4.2, TTFT first p90 9.177 s) | -7 | True (done/ok) |
| 2026-11-20 00:03:43 | `52047c9b` | 32 | `patch-PL9q31.diff`, `research/b125/q31/patch-PL9q31.diff` (ae3519153e7e) | `--chunked-prefill-size 49152 --cuda-graph-max-bs-prefill 2048 --enable-hierarchical-cache (dropped) --enable-layernorm-sp --layernorm-sp-expert-replicas 1 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull --max-prefill-tokens 49152 --mem-fraction-static 0.7406 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15` | PL9q31 at 32 users: 34,767 (-0.5%) (rig/RESEARCH_LOG.md:8045). | 34,767.4 tok/s/GPU (acc 4.2, TTFT first p90 64.882 s) | -8.5 | True (done/ok) |
## Notes on the check list

- Users for 1cf8775d / 9e91a6eb: jobs.json and the JSONs give 1cf8775d = 1 user, 9e91a6eb = 4 users; the log's
  table agrees (L:6757-6758).
- Nov 18: the log first wrote "check 1 (4 users, job cc7eaf9b or 61fae6f0)" (L:5481); the JSONs give 61fae6f0 = 4
  users, cc7eaf9b = 16 users.
- Check cc7eaf9b and scored run 04114142 have the same `content_hash` (3844d23c558bc105): the judge did run both
  (a check is not deduplicated against a scored run), while the exact resend of a scored run (9c8a69be) was not run
  (L:6838-6841).
- Check 58585b9c ran 4,202 s against the harness's 70-minute limit and came back `infra_error` (L:60).
- A check reports `passed` even when `gpu_memory.over_stock_gb` is over the limit (a3aa8c49: +8.4 GB, passed)
  (mem/okc-serving-nov14-findings.md:15; judge-a3aa8c49.json).
