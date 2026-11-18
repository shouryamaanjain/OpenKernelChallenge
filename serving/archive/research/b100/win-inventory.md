# Win inventory against the Nov 19 candidate (read-only audit, Nov 18)

**Candidate:** `patch-PL9q9.diff` (sha cc88331d6e82b21b, 399,632 B, 30 files), tree `snap-PL9q9/python/sglang`.

**Flags:**
- swa-full-tokens-ratio=0.15, no enable-hierarchical-cache, enable-layernorm-sp, cuda-graph-max-bs-prefill=2048
- mem-fraction-static=0.725, min-free-slots-delay=12
- layernorm-sp-lend-experts, layernorm-sp-pipeline-pull, layernorm-sp-pipeline-part-tokens=16384
- chunked-prefill-size=49152, max-prefill-tokens=49152

**Conventions:**
- `L####` means a line of `rig/RESEARCH_LOG.md`.
- `J <job>` means a judge JSON in `rig/logs/judge-<job>.json`.
- Evidence classes:
  - **J**: judge.
  - **B**: single-process H100 bench (valid timing).
  - **R1**: one-rank rig server (valid timing).
  - **MR**: multi-rank rig. Its timings are functional only (L1010: "Multi-rank rig timings stay out of every decision").
  - **SIM / TW / RP**: simulator, judge twin, or allocation replay. These are models.
- Patch room is 400,000 - 399,632 = **368 B**.

## Summary

- **MISSING (measured gain, absent from the candidate, no recorded reason): none found.**
  - Every measured win is IN, SUPERSEDED, or dropped with a reason written in the log.
  - File-level check: every file that left the patch line after V9 / CE5 is either rebalancer wiring (exec_.py, parallel_hook.py, eplb/*, muse_spark_omni.py) or the host-tier copy kernel.
  - Every hunk removed inside a file (pulled qkv gather, replicated o_proj, timed warm-up, late load-line repeat, chained all-reduce line) has a logged reason.
- **Dropped items whose reason does not hold today (or never held as written):**
  1. The F1 JIT RMSNorm.
  2. The `/generate` contract rider.
  3. The router kernel (its reason, "no patch room", holds only until a diet is done).
  - Section 2 has the details.
- **Open item, not a missing win.**
  - The Nov 18 tree read 2-3% below PL5 on the judge (32 users: x2.517 against x2.588, L5847-5853).
  - Idea round 5 (`research/ideas.md` :399-423) puts this on trims, node and acceptance noise, and the 9-series exchanges at "~0 +- 1%".
  - q9 is meant to remove the trims. PL5's NCCL o_proj path is not in the candidate, so if the 32-user check reads <= x2.53, that path is the remaining suspect.

## 1. Table of measured changes

### A. Launch flags

| # | Change | Measured gain (where, size, source) | Lives in | State in candidate |
|---|---|---|---|---|
| A1 | `swa-full-tokens-ratio=0.15` | **J** ae984ef6, 32 users: x1.554, KV pool 1.89M to 3.78M tokens, later-turn TTFT 0.72 s vs stock 2.81 s. **J** scored 3a88d2c6: 1.588 (L46-47). Not separated from patch-B's code changes. | flag | **IN**: flag list, `swa-full-tokens-ratio=0.15`. Ratio 0.10 was rejected for SWA margin and truncation risk (L2793-2803). |
| A2 | `hicache-size=80` | Same runs. Sizing rule for ratio 0.15 (memory note `okc-serving-prefill-kv-findings`). | flag | **SUPERSEDED** by A5: the tier is off, so the size is moot. |
| A3 | `enable-layernorm-sp` + `cuda-graph-max-bs-prefill=2048` (eager SP) | **J** a3aa8c49, 16 users: 21,177 vs 18,138 tok/s/GPU, +16.8% (L223-226). SP captured in graphs hung (58585b9c, L61). | patch-E onward | **IN**: both flags are in the flag list. Code: `srt/layers/layernorm_sp.py` `runs_sp`, `models/muse_spark.py` `_forward_sp_experts_gathered`, flag `layernorm_sp_min_tokens` (default 4,096). |
| A4 | `mem-fraction-static` (memory gate) | **J** a3aa8c49 read +8.4 GB at 0.85 (L231-234). 0.73 gave -10.1 GB (fe6bf0cd, L296). 0.72 gave -6.8 GB over the full ladder (04114142). | flag | **IN** as 0.725, which pays for the three parts' +0.67 GB of outboxes (L6105-6106). |
| A5 | `no enable-hierarchical-cache` | **R1** (one rank, snap-S2): first-turn TTFT -2.6%, run -3.9% (L1928-1940). **J**: confounded inside Nov 18's run (L4864-4870, L5882). | flag | **IN**: flag list. |
| A6 | `min-free-slots-delay=12` (stock delayer) | **J** b85da425, 32 users: +21.4% together with patch-M (L1145-1147). The threshold's share is +5.6..6.7% (L1183, L1226-1227). Gate 16: +0.4..0.9% (L1190). Gates above 12 closed (L36). | flag | **IN**: flag list. |
| A7 | Larger passes (`chunked-prefill-size` / `max-prefill-tokens` 32768) | **J** 20b00bdf, 32 users: 33,016, +10.8%, together with the pipeline (L4245-4251). Without the pipeline it was **R1** -0.5% and closed (L360-368). | flags | **IN** as 49152 (layout D). D itself is SIM / RP only, not yet judged (L6094-6106). |
| A8 | `layernorm-sp-lend-experts` | **J** b1e617ef: +6.4% (L2218-2227) | flag | **IN**: flag list |
| A9 | `layernorm-sp-pipeline-pull` + `-part-tokens=16384` | **J** 20b00bdf: +10.8% with A7 | flags | **IN**: flag list |
| A10 | `layernorm-sp-expert-replicas` | **B** only (see D17) | flag | **DROPPED.** "Needs 0.737 and reads about -1.7..-4.0 GB (10-25% odds of a check over the cap) for +0.8% that no judge run has measured" (L6108-6111). The reason holds. |
| A11 | `init-expert-location` (patch-H static placement) | **J** ebd2054a, 16 users: +2.2% (L194-200) | patch-H | **DROPPED**, rules: the placement is fitted to the workload (L264-268). The reason holds. |
| A12 | EPLB swap flags | **J** 407a8f9c, 32 users: +1.2% (L1097-1099) | patch-J..V9 | **SUPERSEDED** by lending: lending refuses `--enable-eplb`, and the wiring was removed in W3 / X12 (L2652-2655). |
| A13 | `speculative-num-draft-tokens=16` + lookup | **J** 601752ab: x0.991, a loss. The JSON says 16 users; L131-133 says 32. | patch-lookup | **DROPPED**: a loss on the judge. |

### B. Expert path (prefill and decode)

| # | Change | Measured gain | Lives in | State in candidate |
|---|---|---|---|---|
| B1 | Persistent NVFP4 expert kernel in place of Marlin, plus `empty_cache` after packing | **J** 40cbe1fa, 16 users: x1.169. **J** scored 546c0c4b: 1.260 (memory note `okc-serving-work-state`). | patch-moe2 onward | **IN**: `kernels/jit/csrc/muse_spark/nvfp4_experts.cuh`, `muse_spark_fp4_moe.py` `_forward_experts_kernel`, `muse_spark_nvfp4_moe.py:153` `torch.cuda.empty_cache()`, env `SGLANG_OPT_MUSE_SPARK_NVFP4_EXPERTS_KERNEL` (default True) |
| B2 | Marlin block-size fix (`patch.diff`) | **J** 35e46f88, 16 users: x1.034 | patch.diff..patch-J | **SUPERSEDED**: reverted to stock "because the kernel replaces Marlin wherever we run" (L479-480). No NVFP4 layer runs Marlin on the judge. |
| B3 | Kernel prologue: id loads in groups, no restore delay on empty launches, un-grouping as a gather | **B** -2.2% per route, -1.6% for the gather (L573-582) | patch-K onward | **IN** by lineage. The argsort and un-grouping of calls over 1,024 tokens are **SUPERSEDED** by route rows (B5). |
| B4 | Wide stage (passes of 80-128 tokens) | **B** busiest rank 284.7 to 264.0 ns per route, -7.3% (L652-654) | patch-K onward | **IN**: `nvfp4_experts.cuh` `run_wide` (:1425) |
| B5 | Route-row prefill path | **B** x0.820 busiest, x0.806 random (L832-834). **J** first wave -17.5% with B7 and C1 (L1153-1155). | patch-L / M | **IN**: `ops/moe/muse_spark_nvfp4_experts.py:140` "muse_spark_nvfp4_experts_route_rows_forward", `nvfp4_experts_routes.cuh` |
| B6 | Pipelined combine | **B** -1.4..-2% (L872-874) | patch-L | **IN** by lineage, later reworked (B8) |
| B7 | D2: packing released in blocks | **B** x0.751 / x0.746 of patch-K (L937-938) | patch-M | **IN**: `prepack_x_blocks` (`nvfp4_experts.cuh:1019`) |
| B8 | Route rows v2: one-launch layout, register-spill fix, combine bank-conflict fix A+B+D | **B** interleaved: 16K mean x0.913-0.924 (L2037, L2064-2066). Spill fix alone x0.921 (L2010-2018). With lending -7.8% (L2024-2026). | V5 onward | **IN**: `nvfp4_experts_routes.cuh` `token_rows` / `launch_counts`, `nvfp4_experts.cuh` `list_pair`. Fix C was dropped as not bit-identical (L2031-2033). |
| B9 | 16-m-tile route-row stage (X14) | **B** A/B: mean x0.924 at 16K, slowest x0.912-0.927 (L3400) | X14, CE5 onward | **IN**: `run_w` (`nvfp4_experts.cuh:1298`) |
| B10 | Expert-sorted route-row variant (5% faster in the kernel) | **B** (L806-808) | none | **DROPPED**: "not worth it". It needs every route's z kept plus a separate combine. The reason holds. |
| B11 | BF16 layers 0 / 61 as per-expert cuBLAS GEMMs, gathered finalize (q9) | **B** x0.607 at 16K. Recorded routing: layer 0 7.37 to 4.62 ms, layer 61 8.42 to 5.35 ms. Scratch 5.13 to 1.00 GiB. **RP** 205 to 21 trims (L5551-5559). | PL9q6, q8, q9 | **IN**: `models/muse_spark.py` `_sorted_bf16_experts` (:1165), `_SP_SORTED_BF16_BLOCK`. Not yet judged. |
| B12 | BF16 slices (PL9q4) | **B**: slower, x1.10-1.42 (L5246-5252) | PL9q4 | **SUPERSEDED** by B11 (L39) |
| B13 | Router kernel (wt-proj) | **B** 8.9 to 6.2 us at 8 tokens, 14.1 to 7.7 at 32 (L4836-4839, `research/b88/REPORT.md`). Not bit-identical: FP32 summation order differs. Not run on 8 ranks. | wt-proj / patch-PROJ1 (403,445 B) | **DROPPED**: "14 KB of patch (3.4 KB over after an 8.8 KB comment diet)", "not worth a new patch on the last day" (L24, L4840-4843). See section 2. |
| B14 | Plain-BF16 QKV / o_proj decode kernels | **B**: no gain (L4835-4836) | wt-proj | Closed: no gain |

### C. Attention, drafter, decode glue

| # | Change | Measured gain | Lives in | State in candidate |
|---|---|---|---|---|
| C1 | Verify-attention kernel: QK-norm, FP8 KV write, attention and output gate in one kernel | **B** sliding 24.7 to 5.0 us (1 request) .. 36.9 to 18.8 (32); full 38.7 to 21.2 .. 402 to 259 (L541-544). **J** 724b81b5: 1-user decode p50 +20%, together with C3 (L1219-1221). | patch-K onward | **IN**: `verify_attention.cuh`, `models/muse_spark.py` `_verify_attention_inputs`, env `SGLANG_OPT_MUSE_SPARK_VERIFY_ATTENTION` (default True). `muse_spark_qk_norm_rope_store.py` is stock; our diff only adds `warm_up` and exports `qk_norm_triton_config`. |
| C2 | Attention plan override at exactly 4 requests | ~8 us per full layer (L594-595) | none | **DROPPED**, rules: special-casing a load level. The reason holds. |
| C3 | Split DFlash fc (upstream #45895) | Prediction +1.9% (L598-604). Judged jointly with C1. | patch-K onward | **IN**: `models/dflash.py` `_fc_gatherer`, env `SGLANG_OPT_DFLASH_SPLIT_FC` (default True) |
| C4 | Decode reorder: router branch first, pre-expert norm before the join | **R1** step 8,081 to 8,052 us (L719-721) | patch-K c8bad86c onward | **IN**: `models/muse_spark.py:969` |
| C5 | Upstream PR #45015: column-split pre/post-expert projections on Hopper | Not isolated; inside patch-B (ae984ef6, 3a88d2c6) | patch-B onward | **IN**: `ops/communication/muse_spark_all_gather.py` `projection_max_tokens`, `_SM90_MAX_TOKENS` |
| C6 | **F1**: bit-identical JIT RMSNorm | **B** -5.3 us per pre-expert norm at 1-8 rows, 8-9 us on 8192-wide norms, "~0.35 ms of a 10.9 ms step at 1 user", 799 comparisons bit-identical (L1449-1451). **J** 2a1c4831 at 32 users: decode p50 84.4 vs 84.7 (L2205). | patch-R, S2, U, V6 | **DROPPED** in V7 (L2384-2389) for two reasons: shedding hang suspects (audit rank 6 of 7, "low", `research/intel.md` E68) and "nothing measurable on the judge". See section 2. |
| C7 | F2: fused attention all-reduce at decode | Estimate +0.1% (L1412-1413) | none | Dropped |

### D. Sequence parallelism, exchanges, expert balance

| # | Change | Measured gain | Lives in | State in candidate |
|---|---|---|---|---|
| D1 | SP collectives as eager breaks inside graphs (patch-I / J) | **J** 53d74fae: -0.1% (L1090-1096) | patch-J | **DROPPED**: no gain |
| D2 | Pipelined sub-collectives (patch-P / Q / R) | **J** 2a1c4831: -0.7% after normalising by stock (L2198-2208) | patch-R..V4 | **DROPPED** in V6 / W4 (L2269-2271) |
| D3 | Lending v1, then v2 | **J** b1e617ef: +6.4%. v2 **B** x0.796 vs v1 x0.828 (L1713-1719). | S2, V3 onward | **IN**: `layers/muse_spark/muse_spark_expert_lending.py` `plan_loans`, `_MAX_LOANS = 8`; `expert_lending.cuh` `kMaxLent = 4`, `kMaxBorrowed = 2` |
| D4 | Lending floor at 5,120 rows (patch-T) | **B** x0.87 at 5,120 rows, estimate +0.35% (L1609-1616) | T, V onward | **IN**: help text of `layernorm_sp_lend_experts` in `fields/parallel.py` ("5,120 or more tokens") |
| D5 | Lending pull waits for issued work, not the `released` event | No speed change on the bench. A judge-only effect of up to 0.1 ms per lending layer (L1774-1777). | V4 onward | **IN**: `muse_spark_expert_lending.py:249` `scratch.pull.wait_stream(...)` |
| D6 | Lending kernels and peer maps prepared at load | Avoids a 7.9 s cold compile inside a timed chunk (L1584-1590) | S2 onward | **IN**: `ops/moe/muse_spark_expert_lending.py` `load_kernels` |
| D7 | Lending scratch holds two rows (q0) | 849 MB per rank back; pl36 about -1 GiB at ready (L4814-4817, L5055-5060) | q0 onward | **IN** |
| D8 | Replicated o_proj | **J** e4fc66f2, 32 users: 30,448 vs 29,785, +2.2%, at 0.78, memory -3.9 (L2277-2283). "The one measured multiplier that is NOT in the V line" (L2652). | U, X12..PL8a | **DROPPED** in PL8b (L3855-3860) for four reasons: 7.3 GB per GPU, "mostly redundant in pipelined passes", never in a passed scored run, and the patch-size cap. **The memory reason holds:** the candidate's predicted reading is -3.3..-5.6 GB, and +7.3 GB breaks the cap. |
| D9 | Pulled qkv gather (CE1-CE5) | Never judged. **MR** dummy weights bit-identical; the real-like pair FAILED (L3261-3265). | CE5 | **SUPERSEDED** by the pipelined pass (L3502, L3540) |
| D10 | Pipelined SP pass with pull transport (PL5) | **J** 20b00bdf: +10.8%; first wave 8.48 vs 9.64 ms per layer-chunk (L4245-4251) | PL5 onward | **IN**: `layers/layernorm_sp_pipeline.py` `Pipeline`, `PullTransport`, `split_extend_batch`; flags A9 |
| D11 | Fixed-size parts, cut where stock's chunks end | Correctness: fp8-KV chunk boundaries are numerics (L3731-3752) | PL6b onward | **IN**: `--layernorm-sp-pipeline-part-tokens`, `keep_part_order` (`layernorm_sp.py:299`) |
| D12 | Partial sums produced in the outbox, o_proj pulled in place (PL8 / 9) | Expected -3..-5% (L3839-3841). **J**: PL9q1 -2.8% vs PL5 at 32 users, confounded (L5847-5853). Round 5: "~0 +- 1%". | PL8a onward | **IN**: `layernorm_sp.py` `partial_out`, `next_outbox`. Not a verified win. |
| D13 | Staggered start of parts (PL9a) | **TW** +1.1%; **SIM** 6.17 vs 6.46 ms (four parts) | PL9a onward | **IN**: `layernorm_sp_pipeline.py` `_admitted`. It is active only with more than two parts, so the candidate's layout D is its first judge use. |
| D14 | PL10a: every eager exchange pulled | Hypothesis refuted by the judge load lines of 20b00bdf (L4254-4261) | PL10a | **DROPPED**. The reason holds. |
| D15 | Layout D (three 16,384-row parts in 49,152-row passes) | **SIM** 6.71 vs 7.25-7.37 ms; **RP** +3..3.6 GB of reading; EV +2.3% (L6070-6078) | flags | **IN** |
| D16 | A3 (three 10,928-row parts), halves (PL9q10), two 24,576-row parts, 6b | **SIM**, estimates; 6b +0.3..0.45% (L5729-5733, L5797-5808) | PL9q10, wt-pl9v, wt-pl9w | A3 **DROPPED** for host cost per part-layer (L5940-5943). Halves not used, gated on host cost (L23). 6b PARKED, now part of PL9q11 for Nov 20 (L6245-6251). Two parts of 24,576 is Nov 20 option #3 (L21). |
| D17 | Decode replica rows | **B** R = 2: x0.913 / 0.901 / 0.944 / 0.953 at 1 / 4 / 16 / 32 requests (L2246-2252). Real-like end-to-end PASS (L2292-2306). Never judged. | wt-m, X7 onward | Code **IN** (`layers/muse_spark/muse_spark_expert_replicas.py` `plan_replicas`, `fill`; kernel `replica_moves`). Flag not set (A10). |
| D18 | Static placement / rebalancer / relief splits / static replica rows for prefill | Static placement: see A11 / A12. Static replica rows for prefill: **SIM** x0.775 vs lending's x0.80, "closed for speed" (L2897-2899). | none | Dropped or superseded (see A11, A12) |

### E. Memory

| # | Change | Measured gain | Lives in | State in candidate |
|---|---|---|---|---|
| E1 | Pass-memory bound + trims (PL5n / p, q1) | Made the run valid: **J** PL5 read +13.5 GB (e9e77289); PL9q1 read -6.8 GB (04114142). The cost is the trims, ~1.5-2% of a pass (L5847-5853). | PL5n onward | **IN**: `layernorm_sp.py` `bound_pass_memory` (:435), `trim_cache` (:450), `_PASS_BYTES_PER_ROW = 224 * 1024` |
| E2 | Cheap memory statistics (p trees) | `memory_reserved` cost 70-170 us per call; the replacement costs ~10 us; trim check per part 3.5 to 0.6 ms (L4519-4523) | p onward | **IN**: `layernorm_sp.py:432` `memory_stats_as_nested_dict` |
| E3 | Bound excludes memory no trim returns (q1) | pl40: ~1 GiB; without it, a trim per pass is about -1.8% (L5068-5084) | q1 onward | **IN** |
| E4 | Lower bound, 176 / 200 KiB per row | **RP**: hundreds of trims and no lower peak (L4931-4932, L5986-5990) | none | **DROPPED**. The reason holds. |

### F. Start-up, warm-ups, hang hardening (none is a measured speed win)

| # | Change | Evidence | State |
|---|---|---|---|
| F1 | Eager module loading under SP (V8) | Hardening, +2.2 GB per rank (L2523-2540) | **IN**: `entrypoints/engine.py` `CUDA_MODULE_LOADING=EAGER` |
| F2 | Load-time warm-ups (V9): both routing-JIT shapes, the qk-norm variants, 33.5 MB collectives | **MR** cold ladder only (577 vs 871 s): not a speed number; judge gain "unquantified" (L2603-2609) | **IN**: `models/muse_spark.py` `prepare_before_cuda_graph_capture`, `post_load_weights`; `muse_spark_qk_norm_rope_store.py` `warm_up`; `muse_spark_routing_jit.py` `load_kernels`; `layernorm_sp.py` `warm_up_collectives` |
| F3 | Timed warm-up lines, late repeat of the load lines, chained all-reduce line (CE4 / CE5) | Diagnostics | Removed in PL3 / PL6b for bytes (L3540-3541, L3760-3761) |
| F4 | Graph-capture fixes (gc paused during capture; capture inputs kept) | Stability | **IN**: `base_cuda_graph_runner.py` `freeze_gc`, `full_cuda_graph_backend.py` `_capture_inputs` |

### G. Host path, tokenization, KV tier

| # | Change | Measured gain | Lives in | State in candidate |
|---|---|---|---|---|
| G1 | Host-tier run-copy backport (`kvcacheio/staged_write_back.cuh`) | **R1** 74K first-turn TTFT 3.20 to 2.41 s (memory note `okc-serving-prefill-kv-findings`) | patch-A..PL9q1 | **DROPPED** from q6 on: "unused without the tier" (L5424-5425, L5466-5467). The reason holds: the tier is off. |
| G2 | Text tokenization cache (patch-G / C) | Local 178 to 32 ms; **J** 36f9c614 and 86cd9595: no change (L65-70) | patch-G | **DROPPED**: judge null. The reason holds. |
| G3 | Chat-path decode skip (patch-D) | **R1** -20 ms; **J** 6bbfc56f: no change | patch-D | **DROPPED**: judge null. The reason holds. |
| G4 | `/generate` contract fast path ("API rider") | **B** the check on 80K ids 8.6-15.9 to 0.9-1.7 ms; 57,557 fuzzed bodies identical; worth "~+0.2% if the harness uses /generate" (L1413-1415). **R1** later-turn TTFT 35.5 to 31.9 ms (L1460-1462). | patch-R, S2, U, V6 | **DROPPED** in V7 (L2384-2389): "the judge sends /v1/chat/completions, so it never runs there", plus a hang suspect ranked 7 of 7, "very low". See section 2. |

## 2. Dropped items whose reason does not hold, and what bringing them back takes

Ranked by expected gain. None of them is free: the candidate has 368 B of room. A rough count finds about 60 KB of whole-line comments and docstrings in the patch's added lines. q9 already condensed some docstrings (`research/b95/trim_docs.py`). A diet is possible, but it costs reviewability.

### 1. F1 JIT RMSNorm: about +0.9% (estimate, never judged at 1-4 users)

**Why the reason no longer holds:**
- It was dropped to shed hang suspects after U's hang (L2436-2437). The audit ranked it 6 of 7, "low". U's hang was never explained.
- Its "nothing measurable" reading came from one 32-user comparison: decode p50 84.4 vs 84.7, across two nodes, with stock itself moving -0.9% (L2203-2205).
- At 32 users a decode step is about 47 ms (my arithmetic: 4 accepted tokens / 84.7 tok/s), so the expected effect was ~0.7%: inside the noise. The judge never ran it at 1 or 4 users, where the decode step's fixed cost matters most.

**Gain by the log's own numbers:**
- "~0.35 ms of a 10.9 ms step at 1 user" (L1451) is ~2.8% of the 12.7 ms fixed decode step.
- The fixed-step elasticity is 0.34 (memory note `okc-serving-score-elasticities`). That gives about **+0.9% score**.
- This is the same arithmetic the log uses for the router kernel ("decode fixed cost -1.5..-3%: score +0.5..+1%", L4840-4841). The 0.9% is my conversion; the log never converted F1.

**What it takes:**
- **Bytes:** re-add four files from `patch-V6.diff` (or `research/b41/f1/f1.diff`), 15,343 B in total. This needs a ~15 KB diet.
  - `kernels/jit/csrc/muse_spark/rms_norm_torch_order.cuh`: 8,776 B
  - `kernels/ops/layernorm/muse_spark_rms_norm.py`: 3,639 B
  - `kernels/ops/layernorm/__init__.py`: 670 B
  - `srt/layers/muse_spark/muse_spark_layers.py` (`_rms_norm` call site): 2,258 B
- **Dependencies:** none. The candidate does not touch `muse_spark_layers.py`, and the current class still calls `F.rms_norm` at :117 / :132.
- **Validation:**
  - `research/b41/f1/test_f1_bitexact.py --module` on real-like weights, plus `compile_check.sh` (spill and stack line).
  - A decode pair on the rig, compute-sanitizer, and a fresh audit.
- **Risk:** new code on every decode step on the last day.

### 2. Router kernel: +0.4% (L24) to +0.5..+1% (L4840-4841)

**Why it was dropped:** "no patch room" and "last day". It needs 14,000 B: kernel 9,081, op 2,745, registry 625, hooks 1,578 (`research/b88/REPORT.md`).

**Why the reason is weaker now:** only bytes block it. The log's own condition for taking it (L4983) is "only if the bytes come from my own docstrings and a real-weights agreement run is clean".

**What it takes:**
- **Bytes:** ~14 KB of diet. It competes with F1 for the same bytes.
- **Rules:** not bit-identical. FP32 summation order differs, by 1e-7 relative, with top-8 equal on every tested row. That is the same class of difference the audits accepted elsewhere, but it decides expert choice.
- **Evidence gaps:** the gain was never measured on 8 ranks, and agreement was never checked on real weights (end-to-end only on dummy weights).

### 3. `/generate` contract rider: ~+0.2% (L1414), only if the harness posts to `/generate`

**Why the reason no longer holds:** the stated reason (L2385) rests on a `/v1/chat/completions` line. In the judge logs that line is the server's own warmup:
- `rig/logs/judge-04114142.startup.log:269` sits before "fired up and ready" at :271.
- In all 23 saved startup logs the only such line sits 2 lines before "fired up" (checked log by log); `/freeze_gc` comes right after it.

**Our own evidence points away from the chat route:**
- Patch-D's chat-path change did nothing at 1 user (6bbfc56f vs 86cd9595; memory note `okc-serving-score-frontier-and-sp`).
- RULES.md:82 names `bench_serving --backend sglang`, which posts to `/generate`.
- On `/generate` the check runs on every request (`sglang/.../entrypoints/http_server.py:937`).
- `research/intel.md` batch 39 (:5726) says "Endpoint unknown". The idea round 8 notes (ideas.md :738-740) say the same.

**What it takes:**
- **Bytes:** 1,508 B (`srt/entrypoints/api_contract.py` `_elide_accepted_token_ids`, from `patch-V6.diff` / `patch-U.diff`). This needs ~1.2 KB of diet.
- **Validation:** the existing 57,557-body fuzz (`research/b42/api`) and the route test.

### Dropped items whose reason still holds (no action)

| Item | Why it stays out |
|---|---|
| Replicated o_proj (D8) | Memory: +7.3 GB against the candidate's predicted -3.3..-5.6 GB, and the KV pool slack is only ~0.27M tokens, about 2.2 GB. |
| Host-tier copy fix (G1) | The tier is off. |
| Static placement (A11) | Rules. |
| Lookup / N=16 (A13) | Judge loss. |
| Tokenization cache, chat decode skip (G2, G3) | Judge nulls. |
| PL10a (D14) | Hypothesis refuted. |
| Pipelined sub-collectives, graph SP (D1, D2) | Judge nulls or losses. |
| 4-request attention plan (C2) | Rules. |
| Expert-sorted route rows (B10) | Needs a separate combine. |
| Lower pass bound (E4) | Trims, measured in the replay. |
| Unread-work trees | The rules question waits on the user's go-ahead (L22). |

Replica rows, 6b and layout E are already in the Nov 20 plan, so none of them is missing.

## 3. Launch flags changed on any scored run

| Flag (value) | Scored runs | Judge evidence for the value | In the flag list? |
|---|---|---|---|
| swa-full-tokens-ratio=0.15 | Nov 13 3a88d2c6 through Nov 18 04114142 | ae984ef6: x1.554 at 32 users, KV 3.78M tokens, later TTFT 0.72 s vs 2.81 s stock. 3a88d2c6: 1.588. | Yes |
| hicache-size=80 | Nov 13 through Nov 17 e9e77289 | Same runs: the host pool sized for ratio 0.15 | No: moot, the tier is off |
| enable-layernorm-sp | Nov 14 fe6bf0cd onward | a3aa8c49: +16.8% at 16 users | Yes |
| cuda-graph-max-bs-prefill=2048 | Nov 14 onward | SP captured in graphs hung (58585b9c). Graph SP through breaks was -0.1% (53d74fae). | Yes |
| mem-fraction-static: 0.73 (Nov 14, 15, 17), 0.78 (Nov 16, hung), 0.72 (Nov 18) | all | 0.85 read +8.4 GB (a3aa8c49). 0.73 read -10.1 / -9.3 GB on the full ladder (fe6bf0cd, 724b81b5), but PL5 at 0.73 read +13.5 (e9e77289). 0.72 + bound read -6.8 (04114142). | Yes, at 0.725 |
| min-free-slots-delay=12 | Nov 15 724b81b5 onward | b85da425: +21.4% with patch-M; the threshold's share is +5.6..6.7% | Yes |
| layernorm-sp-lend-experts | Nov 16 (hung), Nov 17, Nov 18 | b1e617ef: +6.4% | Yes |
| layernorm-sp-replicate-o-proj | Nov 16 da946602 (hung, no rung) | e4fc66f2: +2.2% at 32 users | No: the flag no longer exists in the tree (PL8b) |
| layernorm-sp-pipeline-min-tokens=32768 | Nov 17 e9e77289 | 20b00bdf: +10.8% | Replaced by part-tokens (the same cut for 32,768-row passes: `research/ideas.md` round 5 :411-414) |
| layernorm-sp-pipeline-part-tokens=16384 | Nov 18 | 04114142: 2.552 | Yes |
| layernorm-sp-pipeline-pull | Nov 17, Nov 18 | 20b00bdf: +10.8%. The IPC load line reads 134 MB per peer in 2.70 ms (L4254-4257). | Yes |
| chunked-prefill-size / max-prefill-tokens 32768 | Nov 17, Nov 18 | 20b00bdf: +10.8% with the pipeline. Without it, R1 -0.5% (L360-368). | Changed to 49152 (layout D, not yet judged) |
| no enable-hierarchical-cache | Nov 18 | 04114142, confounded: PL9q1 read 2-3% below PL5, mostly put on trims (round 5). R1 A/B -2.6% TTFT. | Yes |

**Flags used only on checks, never scored:**
- `speculative-num-draft-tokens=16`: 601752ab, x0.991.
- `init-expert-location`: ebd2054a, +2.2%, dropped for the rules.
- The EPLB set (`enable-eplb`, `eplb-algorithm=swap`, `eplb-rebalance-num-iterations=8`, `expert-distribution-recorder-buffer-size=8`): 407a8f9c, +1.2%, superseded by lending.
- `layernorm-sp-expert-replicas`: never on any judge run.

The patch also sets `CUDA_MODULE_LOADING=EAGER` under SP (an environment default in `engine.py`, not a flag).

## 4. Claims that rest only on dummy weights, multi-rank rig timing, or models: do not count them as wins

**Multi-rank rig timing only:**
- V9 warm-ups "markedly faster": the cold ladder ran 577 vs 871 s and 688 vs 1,024 s (L2603-2609). They are IN, but as hardening only.
- Communicator warm-up "nothing measurable" (L1941-1945).
- PL9q4: pl49 at 503/532 vs 503/542 s (L5353-5354).
- Patch-L's "slow soak level" was a rig artefact (L942-1010).

**Dummy weights only:**
- Pulled qkv gather: bit-identical on dummy weights; the real-like pair FAILED and was never resolved (L3261-3265, L3418-3427).
- Patch-Q / R block-cyclic pairs: identical only on dummy weights; on real-like weights they differ by summation order (L1568-1576).
- q6: pl50-1 (L5444-5446). q4: pl47-1, dummy and multi-rank (L5266-5275).
- Router kernel end-to-end: "Dummy weights: startup and decode proven, not agreement" (b88).
- First lending and replica pairs were blind (L1562-1567, L2259-2265). Both were later re-proven on real-like weights, and lending on the judge.

**Simulator, twin or replay only (none confirmed on the judge yet):**
- Stagger (+1.1% twin).
- Four parts (4-6% twin).
- Layout D (EV +2.3%).
- A3, halves, the two 24,576-row parts, even split (+0.26%).
- 6b speed.
- q9's trim reduction (replay).
- In-place sums (PL8 / 9, expected -3..-5%; not seen on the judge).
- PL10a (refuted).

PL5's judge gain was "half of what the simulator and the twin said" (L4252-4253).

**Single-rank rig only, judge confounded:**
- Host tier off (-2.6% TTFT).
- min-free-slots on R1 (batch counts only; the judge's +5.6..6.7% is the evidence).

**Bench only, never judged:**
- Decode replica rows (R = 2 / 4).
- q9's BF16 path speed.
- F1.
- The router kernel.

All four are valid single-GPU measurements, but none has a judge number.
