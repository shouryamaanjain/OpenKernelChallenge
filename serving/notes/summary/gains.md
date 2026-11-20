# What worked, ranked by measured gain

> Source paths in this sheet are those of the working directory. In this repository: `rig/RESEARCH_LOG.md` (also `L:n`,
> `LOG:n`, `log:n`) is `notes/RESEARCH_LOG.md`, cited by the line numbers of that file; `mem/<file>` and `memory/<file>` are
> `notes/handoffs/<file>`;
> `rig/logs/judge-<id8>.json` is `results/judge/{scored,checks}/judge-<id8>.json`; `research/bNN/...` and other `rig/...` paths are
> in `archive/` (or `rig/`, `tools/`, `notes/audits/`); `T/` is the final patch's tree, i.e. `python/sglang/` after applying
> `final/patch-PL9q31.diff` to SGLang v0.5.23.

Conventions. `L:n` = `rig/RESEARCH_LOG.md` line n. `mem/<file>:n` = the auto-memory note
`notes/handoffs/<file>` line n. `judge-<id8>.json` = the judge
result file in `rig/logs/`. "Scored delta" = change of the official score between consecutive valid scored runs
(several pieces usually landed together; the split between them is the log's own attribution). "Check delta" =
one-load check against a reference at the same load. RIG / SIM / BENCH = measured on our single H100 or in our
simulators, not on the judge: labelled as such.

Final configuration (job 39c62dbb, score 2.8166, judge-39c62dbb.json): `patch-PL9q31.diff` (sha256 ae3519153e7e10f3,
399,971 B) + flags `--chunked-prefill-size 49152 --cuda-graph-max-bs-prefill 2048 --enable-hierarchical-cache
(dropped) --enable-layernorm-sp --layernorm-sp-expert-replicas 1 --layernorm-sp-lend-experts
--layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull --max-prefill-tokens 49152
--mem-fraction-static 0.7406 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15`. The final patch touches 38
files (judge-39c62dbb.json `result.patch.files`).

Final build vs stock as the judge logged them (judge-39c62dbb.json `result.launch_settings`): chunked_prefill_size
49,152 (stock 16,384); max_prefill_tokens 49,152 (16,384); cuda_graph_max_bs_prefill 2,048 (stock graphs to
16,384); mem_fraction_static 0.7406 (0.85); swa_full_tokens_ratio 0.15 (0.8); enable_hierarchical_cache false
(true); min_free_slots_delay 12 (stock unset); token capacity 3,023,512 (1,889,034); SWA token capacity 453,526
(1,511,227); KV cache 16.508 GB (37.636); prefill graph memory 3.219 GB (15.791); decode graph memory 0.478 GB
(0.334); weights 75.271 GB (69.85); memory available at startup 29.578 GB (20.678).

Score path of valid runs: 1.2605 -> 1.5883 -> 1.8649 -> 2.2823 -> (2.607 over the memory rule) -> 2.5524 -> 2.7543
-> 2.8166 (judge-546c0c4b / 3a88d2c6 / fe6bf0cd / 724b81b5 / e9e77289 / 04114142 / 8fe555e7 / 39c62dbb.json).
Stock's first judge reading of the base tree with only the block-size fix: 1.034x at 16 users (mem/okc-serving-work-state.md:31).

## Ranked list

| # | Piece (in final patch / flags) | What it does | Measured gain, where | Date |
|---|---|---|---|---|
| 1 | **Our NVFP4 experts kernel** (persistent kernel, later route-row launches, D2 packing release, wide stage) | Replaces stock's Marlin MoE path with our own persistent NVFP4 grouped-expert kernel, ported from our kernel-track `muse_moe_w4a16/kernels/moe_persistent.cu` (mem/okc-serving-work-state.md:47; JIT build bit-identical to the kernel-track build, :51); later versions launch one routing slot per row in 8,192-row launches (3 launches per 16K chunk instead of 16), release token-tile packing in 32 blocks (D2), and run 80-128-token passes as 8 m-tile units (wide stage) | JUDGE check: 16 users 12,722 -> 14,364 tok/s/GPU (+12.9%), decode p50 48.8 -> 71.7 tok/s/user (check 40cbe1fa vs 35e46f88; mem/okc-serving-work-state.md:31,33; judge-40cbe1fa.json). First scored run 1.2605 (judge-546c0c4b.json). Route rows + D2 (patch-M): first-turn TTFT -17.5% at 32 users, "transfers in full", experts ~58% of an SP chunk (L:1125-1127). BENCH: route-row build 271.5 -> 222.6 ns per local route (mem/okc-serving-nov14-findings.md:47); patch-M op x0.75 of patch-K's, ~205 / 211 ns per route (L:1059-1060) | Nov 12 (kernel), Nov 14-15 (route rows, D2) |
| 2 | **patch-B + `swa-full-tokens-ratio 0.15` + `hicache-size 80`** (HiCache run-copy backport, upstream #45015 column-split projections) | Backports upstream's one-`cudaMemcpyAsync`-per-host-page-run write-back (stock issued ~6 tiny DtoH copies per token: 445,703 copies, ~1.6 s of a 5.25 s 74K prefill); column-splits pre/post-expert projections on Hopper; shrinks the sliding-window pool share from the 0.8 fallback to 0.15 so the full-attention pool grows ~1.9x (1.89M -> 3.63M tokens) and 32 users stop evicting | JUDGE scored delta 1.2605 -> 1.5883 (+26.0%) (judge-546c0c4b, judge-3a88d2c6.json). Not separated piece by piece on the judge. RIG: 74K first-turn TTFT 3.20 -> 2.41 s from the run-copy backport (mem/okc-serving-prefill-kv-findings.md:26); KV arithmetic mem/okc-serving-prefill-kv-findings.md:14,16,33 | Nov 13 |
| 3 | **Pipelined SP passes with CUDA-IPC pull** (`layernorm-sp-pipeline-pull`, `layernorm-sp-pipeline-part-tokens 16384`) + pass memory bound | Splits each large prefill pass into parts so one part's exchanges overlap another's compute; peers pull rows from each other's buffers over CUDA IPC instead of NCCL collectives | JUDGE check at 32 users 29,785 -> 33,016 (x1.108, PL5 20b00bdf vs lending check b1e617ef; L:4066-4071). Per layer of a 16K chunk the pipeline took 1.16 ms of 2.5 ms of collectives off (L:4082-4084). Scored 2.2823 -> 2.607 (+14.2%) but memory +13.5 GB (judge-e9e77289.json; L:4096-4112). First valid scored version (PL9q1, no host tier, pass bound): 2.5524 (+11.8% over 2.2823, also includes lending v2 + layout from #5) (judge-04114142.json; L:5604-5611) | Nov 16-18 |
| 4 | **Sequence-parallel prefill for the Marlin / our-kernel runner** (`enable-layernorm-sp`, `cuda-graph-max-bs-prefill 2048`, `mem-fraction-static`) | Stock's Megatron-style SP (Blackwell-only upstream) ported to Hopper: between the row-parallel reduce and the next column-parallel GEMM each rank keeps 1/8 of the tokens, so replicated GEMMs and norms drop 8x; SP passes run eagerly (graphs capped at 2,048 rows) | JUDGE check at 16 users 18,138 -> 21,177 (+16.8%), TTFT first 59.0 -> 46.9 s (a3aa8c49 vs 36f9c614; L:222-226). JUDGE scored delta 1.5883 -> 1.8649 (+17.4%) (L:296; judge-fe6bf0cd.json) | Nov 13-14 |
| 5 | **Layout of chunk / part sizes: layout D** (`chunked-prefill-size` / `max-prefill-tokens` 49152 with three 16,384-row parts) + PL9q12's prefill pieces | Fewer, larger prefill passes, each pipelined in three staggered parts | JUDGE scored delta 2.5524 -> 2.7543 (+7.9%); first wave ~11% shorter at both ends (1 user TTFT 3.27 vs 3.68 s; 32 users 64.5 vs 72.8 s) (L:6775-6781, :6791-6794); "the whole +7.9% is prefill" (L:6809-6811). Per load +3.9 / +3.0 / +5.6 / +7.9% vs the time-share model's +2.5 / +3.3 / +5 / +6% (L:6825-6828) | Nov 19 |
| 6 | **Expert lending** (`layernorm-sp-lend-experts`) | Per layer, from the pass's own route counts, the busiest ranks lend packed experts (28.3 MB) to the idlest ranks, which pull them over CUDA IPC and take a share of the routes; lossless, nothing fitted | JUDGE check at 32 users 28,001 -> 29,785 (+6.4%), TTFT first -8.7% (b1e617ef vs 2a1c4831; L:2148-2157); +4.7% vs the Nov 15 reference (L:2154). At 4 users V9 (lending v2 + layout) +0.85% (L:4017-4020). BENCH: slowest rank's expert time x0.827 at 16,384 rows (mem/okc-serving-expert-lending.md:20) | Nov 15-16 |
| 7 | **Admission gate `min-free-slots-delay 12`** | Raises DFlash's min-free-slots prefill delayer from 4 to 12 so later-turn prefills at 32 users are batched into SP-sized passes (requests per batch 2.0 -> 6.7 on the rig); cannot trigger at <= 16 users | JUDGE: part of check b85da425 (+21.4% at 32 users with patch-M) and scored 1.8649 -> 2.2823 (+22.4%); the log's reading of the gate alone: "roughly +5-8%" (L:1129), SIM calibrated to the judge: +5.6..+6.7% (L:1148-1155). Earlier uncalibrated SIM said +11..25% (mem/okc-serving-nov14-findings.md:31). SIM (`gate_d2.py`, Nov 19) gate sweep at 32 users: 12-16 is the optimum (14 x1.0037, 16 x1.0021, 20 x0.9954, 32 x0.966) (L:7950-7952) | Nov 14-15 |
| 8 | **Request-local prompt lookup with gates** (patch-PL9q31: substitution of a lookup chain into the DFlash block, fork gate, two-occurrence consensus, `tl.debug_barrier()` race fix) | When the request's own context contains a long suffix match, propose that chain as the draft block; gates keep it from firing where it loses | JUDGE scored delta 2.7543 -> 2.8166 (+2.26%; per load +4.5 / +5.0 / -0.6 / +0.25%) (L:8054-8057); acceptance 4.2 / 4.2 / 4.3 / 4.4 vs 4.1 / 3.9 / 4.0 / 4.1 (L:8060-8061); check at 4 users +3.8%, decode p50 +9.8% (L:8044). OFFLINE (real drafter lattices): substitution +9.5% per block, +4.9% sequential tokens per step (L:7036-7037); RIG real weights: verify steps 41 -> 35 on one turn, ON == OFF output (L:7216-7219) | Nov 19-20 |
| 9 | **Fused verify attention + split draft fc + decode reorder** (patch-K, inside patch-M) | Our kernel-track decode attention for the 8-row DFlash verify step; the DFlash context fc split across ranks (upstream #45895); router branch issued first | JUDGE: in the scored 1.8649 -> 2.2823 jump, decode p50 at 1 user 320 -> 385 (+20%) (L:1185, :1191-1193); not separated from acceptance (4.2 vs 4.0) and the expert kernel. BENCH: verify attention saves ~1.1 / 1.1 / 2.1 / 3.4 ms per verify step at 1 / 4 / 16 / 32 users (L:442-448); the same numbers are cited as the cost of losing it at block 16 (L:7988-7989) | Nov 14 |
| 10 | **`mem-fraction-static` sizing** (0.73, then 0.72, final 0.7406) | With prefill graphs capped below the chunk size the KV pool is sized from the fraction and would eat the eager passes' room; lowering it keeps the peak below stock | JUDGE: eager-SP check read +8.4 GB at stock's fraction (a3aa8c49; L:230-235); with 0.73 the scored run read -10.1 GB (L:295-296). Enabler, not a speed gain | Nov 14 |
| 11 | **Dropping the host KV tier** (`--enable-hierarchical-cache` removed) | Stops the write-through copy of every prefilled token to host memory that nothing reads back while the pool holds the working set | RIG: 74K first-turn TTFT -2.6%, 12-conversation wall -3.9% (L:1871-1879). JUDGE: never isolated; PL9q1 (no tier) read 2-3% slower than PL5 (tier on) at 4 / 16 / 32 users, cause not separated (L:5593-5600, :5610-5611) | Nov 15 (rig), Nov 18 (judge) |
| 12 | **SPEC_TP_SYNC default "rng"** (patch-PL9q12a) | Skips the per-step greedy-accept broadcast from rank 0, safe because every rank computes target_predict from all-gathered data | Estimate +0.14% (L:6230-6231); RIG cross-rank count clean (L:6272-6279). JUDGE: "nothing measurable" for the decode pieces together (L:6805-6811) | Nov 18 |
| 13 | **F1: JIT RMSNorm for <= 1,536 rows** (PL9q12) | Fused RMSNorm kernel for decode-sized rows, warmed at load | BENCH: -5.3 / 5.3 / 4.8 / 3.1 us per norm at 1 / 8 / 32 / 256 rows, est. +1.0% score; 8.6 us slower at 2,048 rows, hence the gate (L:6112-6115). JUDGE: not measurable (L:6805-6811) | Nov 18 |
| 14 | **One replica row** (`layernorm-sp-expert-replicas 1`) | Each rank holds one extra expert row per layer for the layer's most popular experts; a per-step rule in the kernel prologue moves touched experts from busy owners to idle hosts in decode | SIM on recorded routing: busiest-rank experts at R=2: 7.51 -> 6.40 (1 request) ... 24.55 -> 22.77 (32) (L:2049-2051). JUDGE: "nothing measurable" (L:6805-6811); Astra: "no positive decode effect is resolved" (L:6816-6819) | Nov 16-19 |
| 15 | **Load-time compile / warm-up of our JIT kernels; eager CUDA module loading under SP** | Lending and other kernels are compiled and peers mapped at weight-load time instead of inside the first timed pass (7.9 s compile for the lending kernels on a cold cache); from V8 the tree sets `CUDA_MODULE_LOADING=EAGER` under SP and V9 warms routing / qk-norm shapes and collectives at load (the remedy for the Nov 16 hang lead) | No speed gain measured; RIG: eager loading +16 s to ready, +2,182 MiB per rank (L:2430-2432); V9 cold rig ladder 13/13 in 577 s and 52/52 in 688 s vs V7 871 s and 1,024 s (failures.md 1.1, citing L:2501-2502); every scored run from V9 on completed (judge-e9e77289 / 04114142 / 8fe555e7 / 39c62dbb.json) (mem/okc-serving-expert-lending.md:16; L:2422-2437) | Nov 15-16 |

Not in the final configuration but measured as gains on the judge: replicated o_proj +2.2% at 32 users (e4fc66f2,
L:2204-2213; dropped with the Nov 16 hang suspects, L:2315-2317); static expert placement +2.2% at 16 users
(ebd2054a; dropped as workload-specific, L:193-211, :260-267); online EPLB +1.2% (407a8f9c, L:1070-1077). See failures.md.

Prediction quality of each step: see rig.md.

## Where the time goes (as the log states it)

**Exact score weights.** From judge-8fe555e7.json, log-log interpolation at stock's per-user speed: U1 0.058, U4
0.266, U16 0.176, U32 0.50 (the 16- and 32-user rungs both read our 32-user throughput) (L:7946-7947). Earlier
estimate from the PL5 run (score elasticity for +10% at one load point): 1 user 0.10, 4 users 0.45, 16 users 0.23,
32 users 0.49 (mem/okc-serving-score-elasticities.md:10). These two sets disagree for 1 / 4 / 16 users; the first is
a weight on throughput, the second an elasticity of the score to throughput and per-user speed together at one of
OUR load points (stock's 1-user reading sits 74% of the way to our 4-user point, mem/okc-serving-score-elasticities.md:10).
Nov 14 version: 32 users ~0.49, 4 users ~0.27, 1 user ~0.12, 16 users ~0.10 (mem/okc-serving-nov14-findings.md:29).

**Score elasticities by component** (Nov 17, PL5 costs): first wave 0.60, decode 0.49 (of which the fixed cost
of a step, 12.7 ms = 62 layers x ~180 us of latency-bound work: 0.34), later-turn prefill 0.17
(mem/okc-serving-score-elasticities.md:14; also L:11-12).

**Time shares per load** (calibrated scheduler model, PL5 costs; first wave / later-turn prefill / decode):
1 user 25 / 8 / 60%; 4 users 33 / 14 / 52% (mean batch 3.4); 16 users 50 / 19 / 30%; 32 users 60 / 12 / 27%
(mem/okc-serving-score-elasticities.md:14). Earlier estimates: Nov 12 GPU-time shares 27/7/66, 47/13/40, 61/16/23,
66/17/17 (mem/okc-serving-prefill-kv-findings.md:12); Nov 14 per conversation: 1 user ~56% decode / ~32% first-turn
/ ~12% later-turn; 32 users first-turn 55%, later-turn 21%, decode 22% (mem/okc-serving-nov14-findings.md:43).
Check of the model on Nov 19: a ~10% shorter wave x wave shares 25 / 33 / 50 / 60% predicts +2.5 / +3.3 / +5 / +6%;
observed +3.9 / +3.0 / +5.6 / +7.9% (L:6825-6828).

**Workload shape** (judge JSON `shape`): 13 turns, first turn 74,160 tokens, +753 new tokens per later turn, mean
output 220 tokens (judge-39c62dbb.json `result.shape`; mem/okc-serving-prefill-kv-findings.md:10). Expected cache
hit 0.92 (judge-39c62dbb.json).

**Decode step anatomy.** A decode layer at 1 request on the judge is about: four collectives 56 us, experts on the
slowest rank 57, QKV 15, o_proj 7, router ~10, attention 11, slices and glue ~20
(mem/okc-serving-score-elasticities.md:14). Rig anatomy: a target layer is 15 launches at 1 request; ~37 us per
layer is latency-bound glue (router chain 18.7 us, FFN boundary + aux cast + QKV split-K reduce 8.5 us, attention
boundary 5 us) (mem/okc-serving-nov14-findings.md:41). Decode-step time implied by acceptance / decode p50 on the
judge: 1 user 10.8-10.9 ms (Nov 19), 10.47 (Nov 18), 11.01 (Nov 17); 4 users 20.3-20.7 / 19.85-20.21 / 20.55 ms
(L:6805-6808). Busiest rank touches 7.5-7.6 experts vs a mean of 4.6 at 1 request (L:2042;
mem/okc-serving-route-rows-v2.md).

**First-turn wave.** Stock per layer of a 16K chunk on one rank (H100 nsys): ~15.9 ms, MoE chain 55%, dense 24%,
attention 10%, norms 10% (mem/okc-serving-prefill-kv-findings.md:22). On the judge, SP chunk per layer per 16K rows
~11.1 ms: busiest-rank expert kernel ~6.5 ms, collectives ~2.5, rest ~2 (mem/okc-serving-nov14-findings.md:27).
Synchronous 16K chunk = 2.5 ms of collectives (0.76 + 0.75 + ~0.42 + ~0.42 + 0.15) + 7.1 ms (L:4082-4084). Wave
speed: lending check 9.64 ms per layer per 16,384 rows, PL5 8.48 ms (L:4071-4072); PL9q1 8.98 ms vs ~6.9 in the
simulator's GPU-bound model: "~25-30% of each pass is not compute" (L:5599-5601). 32-user wave 92.3 s of a 146.6 s
rung on Nov 15 (63%) (L:1148-1150). Final run first-turn TTFT p90 64.88 s at 32 users vs stock 184.5 (L:8045).
Measured collective costs on the judge's load line (8 ranks, minimum over ranks): 2,048 B per rank all-gather
0.147 ms, reduce-scatter 0.065, all-reduce 0.063; 33,554,432 B: 0.758 / 0.745 / 0.239 ms; IPC pull of 134,217,728 B
from each peer 2.700 ms, one byte 0.149 ms (L:4075-4080).

**Later-turn pass.** ~84 ms per 753-row pass on a judge rank = experts' bytes 11.5 + GEMMs 19 + attention 13 +
norms 4.7 + collectives 5.6 + idle 1.5 + host 3.6-7.4 + ~20 unexplained (`research/b127/gpu-frontier/findings.txt`,
quoted at L:7948-7950). Nov 14 model: ~1.8 ms per layer = ~115-130 ms, matching the judge's later-turn TTFT p50 of
0.13 s then (L:107-109). A 753-row pass run sequence-parallel needs 0.77 ms of GPU work per layer but 34 eager
launches and 5 collectives (L:7972-7973).

**Energy / power cap.** RIG (H100): tensor-core work runs at the 700 W cap above ~70% duty; BF16 GEMM of 2.2 TFLOP
3.24 ms at 100% duty (678 TFLOPS, 1,336 MHz, 689 W), 3.02 at 80%, 2.95 at 50% (745 TFLOPS, 1,830 MHz, 543 W). Busy
time stretches ~3.8% per +10% duty, so idle-filling gains count about two thirds (three-part passes: wave -6.6%, not
-9.8%). Energy floor of the 32-user first wave ~43 s (29 PFLOP per GPU at 1.02 J/TFLOP, 690 W) vs ~60 s modelled
for PL5 (mem/okc-serving-power-cap.md:8-12; L:12-13). Not measured on the H200 (same 700 W limit assumed).

**Noise floor.** Stock at 16 users repeats within +-0.4% across checks, ours within ~0.7% (L:47-49); 1-user results
carry ~+-7% acceptance noise when numerics change (L:300-304); scored rungs read ~2% above checks at 4 and 16 users
on Nov 18 (L:5612-5613), within 0.2-2.2% on Nov 19 (L:6803-6804).
