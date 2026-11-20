# rig.md: the local rig and how accurate it was

> Source paths in this sheet are those of the working directory. In this repository: `rig/RESEARCH_LOG.md` (also `L:n`,
> `LOG:n`, `log:n`) is `notes/RESEARCH_LOG.md`, cited by the line numbers of that file; `mem/<file>` and `memory/<file>` are
> `notes/handoffs/<file>`;
> `rig/logs/judge-<id8>.json` is `results/judge/{scored,checks}/judge-<id8>.json`; `research/bNN/...` and other `rig/...` paths are
> in `archive/` (or `rig/`, `tools/`, `notes/audits/`); `T/` is the final patch's tree, i.e. `python/sglang/` after applying
> `final/patch-PL9q31.diff` to SGLang v0.5.23.

Fact sheet. Every number carries its source. Shorthands:

- `log:N` = `rig/RESEARCH_LOG.md` line N.
- `mem/<name>:N` = `notes/handoffs/<name>` line N.
- `judge-<id8>.json` = `rig/logs/judge-<id8>.json` (judge side: `result.rungs`,
  `result.frontier`, `result.gpu_memory.over_stock_gb`).
- `b127/...`, `b130/...` = `research/b127/...`, `.../research/b130/...`.

Where two sources give different numbers, both are given.

---

## 1. Hardware: local box against the judge

| | local | judge | source |
|---|---|---|---|
| GPUs | 1x H100 80GB (SM90) | one node of 8x H200, TP8 / EP8 | mem/okc-serving-local-env.md:11-12 |
| memory bandwidth | 3.35 TB/s | 4.8 TB/s | mem/okc-serving-local-env.md:11 |
| SMs | (H100) | H200 = 132 SMs (from the judge's startup log) | mem/okc-serving-work-state.md:45 |
| host | 16 cores, 249 GB RAM | "five ranks sit on NUMA node 2"; load-time lines are the fastest of 8 ranks | mem/okc-serving-local-env.md:11; log:5187-5188 |
| power | 700 W cap (measured) | "same die and 700 W limit (not measured there)" | mem/okc-serving-power-cap.md:8, :12 |
| image | `okc-serving:judge` = the judge's image (sglang 0.5.23, torch 2.14.1+cu130, nvcc 13.0) | same | mem/okc-serving-local-env.md:13 |

The full model (816B params, ~50 GB of NVFP4 experts per rank) cannot be loaded on the box, so there is no local
end-to-end run of the real workload (mem/okc-serving-local-env.md:12).

---

## 2. What the rig could and could not run

### 2.1 One-rank (TP1) rank models: per-kernel timing valid, composition not

- Rank models (e.g. `muse-L5-rank32`: 16 q heads, 2 KV heads, 32 local experts = one judge rank) give valid
  per-kernel durations on the H100, but at TP1 "all 8 routes local (expert kernel 8x a judge rank's routes) and
  pooler / unpooler / LM head / drafter full width (1/8 on the judge)" (b127/gpu-frontier/findings.txt:7-18).
- Decode composition is NOT representative at TP1: drafter + head ~4 ms and target head 1.2 ms of an 8.3 ms
  cycle, against ~0.55 ms of 12.5 ms on a real rank (log:337-340). What does transfer: one rank's verify-attention
  chain (26.6 us per layer at batch 1 on the H100) (log:341-343).
- Kernel benches (`rig/bench/experts_op_time.py`) and the one-rank smoke were the speed instruments
  (mem/okc-serving-local-env.md:21). The smoke's first-turn TTFT turned out to be host-bound noise: the same tree
  spanned 3.3-4.5 s within 15 minutes (log:1168-1173).

### 2.2 Multi-rank dummy models on the one GPU (TP4 / TP8 time-sliced): functional tests only

- "Discrete speed levels": with 4 TP ranks time-slicing the H100, every GPU phase of a run is scaled by ~1x, 2x
  or 3x (prefill-graph capture 87.7 / 170.5 / 253.5 s; soak wall 143 / 283 / 418 s). Cause not established. Rule
  adopted: multi-rank rig runs are functional tests only, never timing comparisons ("I misread them three times
  in one evening, in both directions") (mem/okc-serving-local-env.md:21). Re-confirmed Nov 19 as the cause of a
  replica-row wall-time gap (log:6905, log:6926-6927).
- MPS did not get through graph capture in 10 minutes: not usable (mem/okc-serving-local-env.md:21).
- Dummy weights are blind to expert values: with `--load-format dummy` the NVFP4 codes / scales are never
  initialised, the experts output zeros, so dummy pairs cover attention, collectives and plumbing only; anything
  touching expert values needs a `-real` variant compared same-tree with a negative control
  (mem/okc-serving-local-env.md:23).
- Local experts per rank decide the NVFP4 path: the persistent expert kernel runs only with 32 local experts; a rig
  model with 16 per rank silently runs the stock Marlin chain, which distorts memory and expert timings
  (mem/okc-serving-local-env.md:27).
- Multi-rank launches need `SGLANG_ENABLE_GRAPH_POOL_PRECARVE=0` (the judge pre-carves 0.82 GB); more than two
  parts per 16,384-row pass do not fit four ranks on the card (mem/okc-serving-local-env.md:25).
- NOT reproducible locally (Nov 14, after the first SP check hung): "8 ranks with graphs to 16384, real NCCL
  transports, custom all-reduce v2" (log:89). The rig's NCCL runs over a single shared GPU, "so 'passes locally'
  says little about" collectives captured in graphs (log:122-124).
- Rig loopback transport ~1 GB/s: rebalance timings (3-4 s) not representative (log:319-320).

### 2.3 Paged real-weights server (`rig/real/`) and the replay harness (`rig/replay/`)

- Built Nov 12: TP1 eager, experts paged from local NVMe (406 GB pack), pinned RAM LRU 128.6 GiB, GPU LRU 11 GiB;
  prefill ~51-79 s per chunk, decode ~1.3-1.65 s/token, agentic turn (7-8K ctx) ~6.5-7.5 min, 70K turn 8.9 min.
  Selftest: paged forward bit-identical to summed stock EP8 rank modules (mem/okc-serving-local-real-model.md:29).
  Summary figure "~7 min/agentic turn" (MEMORY.md index).
- Purpose: functional questions only, never timing; "It cannot reproduce the judge's 8-rank numerics or any
  timing" (mem/okc-serving-local-real-model.md:11, :23).
- Replay harness: stock DFLASH worker + real drafter against recorded turns, ~0.7 s per replayed turn; 66/66
  turns reproduce the recorded tokens (mem/okc-serving-local-real-model.md:43).
- Gotcha: stock Marlin MoE is not run-to-run reproducible when an expert exceeds the M-block size in a wave
  (mem/okc-serving-local-real-model.md:29).

### 2.4 The judge twin (`RIG_TWIN`, Nov 16)

- A cross-process GPU token so that each rank's kernels run alone between collectives; per-rank segment timing of
  a multi-rank server on one H100; two 4-rank runs stand for judge ranks 0-3 / 4-7 (mem/okc-serving-judge-twin.md:10).
- Limits: covers eager prefill passes only (decode runs in graphs); not with lending or replicas (their plans see 4
  ranks); short segments need GPU-event time (mem/okc-serving-judge-twin.md:12).
- Its measurement (snap-X13, per layer of a 16K chunk): expert kernel 2.94 ms mean rank / 4.53 slowest of 8;
  attention interval 2.1-2.26 (GPU busy 1.64); shard-side ~0.6; GPU busy 5.99 ms per layer on the mean rank;
  judge-equivalent compute path ~6.7-7.2 ms against the judge's measured 10.34 ms per layer (patch-M)
  (mem/okc-serving-judge-twin.md:14; log:2882-2885).

### 2.5 Scheduler / wave simulators

- `analysis/sched_sim.py` (Nov 14): closed loop, FCFS chunked prefill, DFlash steps, slot delayer, cost models
  fitted to the scored run; "reproduces throughput within 2-12%" (log:381-382).
- Calibrated scheduler model (`research/b36/sched_sim_cal.py`, Nov 15), fitted jointly to the baseline and check 3
  at 32 users (log:1148-1149). Its pass price: SP0 = 120 ms per pass (fits 70-200) + SP1 = 0.0254 ms per row
  (log:3866-3867).
- Later variants: `research/b86/sched_sim_pl.py` (chunk size as a parameter, log:3902), `research/b97/d_ladder.py`
  (fitted to Nov 18's 32-user rung: 7.26 ms per layer-chunk before attention, log:5759-5760),
  `b127/wave-sim/layout_sim.py` (fitted to the Nov 19 scored run).
- Pipeline timeline simulator `analysis/async_sp_sim.py` (recorded routing, fixed kernel durations) (log:3327,
  log:4526).
- Power-cap correction: a timeline with fixed kernel durations over-predicts idle-filling ideas; busy time stretches
  ~3.8% per +10% duty; "discount idle-filling gains by about a third" (mem/okc-serving-power-cap.md:10, :12).

### 2.6 The score model (`analysis/score_predict.py`)

- The judge's curve reading is log-log linear between our points; Nov 14 frontier values reproduced within 0.4%,
  score 1.8642 v 1.8649 (log:492-493).
- Elasticities from the Nov 17 run (`--base logs/judge-e9e77289.json`): +10% at one load point gives 1 user
  +1.0%, 4 users +4.5%, 16 users +2.3%, 32 users +4.9% (log:4417-4423; mem/okc-serving-score-elasticities.md:10).
  An earlier version (Nov 14, on the Nov 14 run) gave 32 users +5.0%, 4 users +3.7%, 1 user +1.8%, 16 users +1.6%
  (log:494-495): the two differ because the frontier reading moved with our curve (mem/okc-serving-score-elasticities.md:10, :12).
- Component elasticities: first wave 0.60, decode 0.49 (fixed step cost 0.34), later-turn prefill 0.17
  (mem/okc-serving-score-elasticities.md:14).

### 2.7 Memory calibration

- Recipe (Nov 17): record allocations on a BF16-layer rig model, replay at the judge's rows, then reading [GB over
  stock] = 1.4 + (peak reserved GiB over the first pass's start - 17.6) x 1.074 - 1.47 x (0.73 - mem_fraction) /
  0.01; anchors PL5's 32-user check (+1.4 GB) = unbounded replay +17.6 GiB (mem/okc-serving-memory-calibration.md:10-13).
- Caveat (Nov 18): `-e64b2` runs the stock Marlin chain (caches distort differences between trees); differences
  should be recorded on `-e128h64bl` and added to the judge's actual reading of a reference tree
  (mem/okc-serving-memory-calibration.md:19).
- Blind spot found Nov 17: layers 0 and 61 have BF16 experts with 320 KiB of scratch per row in an SP pass (5.1 GiB
  per 16,384-row part); all-NVFP4 rig models miss it (mem/okc-serving-memory-calibration.md:8).

---

## 3. Every prediction-versus-judge pair in the log

Judge numbers are tok/s/GPU of the rung unless stated. "Pred" was written before the run unless noted.

### Nov 12-13 (kernels, drafting, request path)

| # | date | what | prediction / local number | judge | verdict | sources |
|---|---|---|---|---|---|---|
| 1 | Nov 12 | prompt-lookup extension, block 16 | replay on 66 recorded turns: 8.62 tokens per verify step at N=16 v 5.91 at N=8 (+45%); net decode estimate N=16 +27% / +19% / +11% / +1% at 1/4/16/32 req | job 601752ab (16 users): acceptance 3.9 -> 4.5, decode p50 48.8 -> 39.9 tok/s/user, x0.991; 12,136.3 tok/s/GPU v 12,721.9 (35e46f88) | MISS (net loss) | mem/okc-serving-local-real-model.md:53; mem/okc-serving-work-state.md:26, :32; log:131, log:6609 (ran at 16 users, not 32); judge-601752ab.json, judge-35e46f88.json |
| 2 | Nov 12 | real drafter acceptance | replay: 5.91 tokens per verify step on Muse's own forced-220-token replies (pooled 5.79) | judge acceptance 3.8-4.4 across all runs; long-run means 4.10 / 3.99 / 3.95 / 4.08 at 1/4/16/32 users | local text far more favourable | mem/okc-serving-local-real-model.md:44; b127/predictions/PREDICTIONS.md:59-61; judge-*.json `rungs[].acceptance` |
| 3 | Nov 13 | text-prompt tokenization cache (patch-C) | later-turn TTFT -90 ms, +7-10% at 1 user, ~+3% score | check 86cd9595 (1 user): 9,277 v 9,248 (scored c1), later TTFT p90 0.185 s v 0.19 | NO EFFECT (harness sends multi-message prompts / ids) | log:66-69; mem/okc-serving-work-state.md:39; judge-86cd9595.json |
| 4 | Nov 13 | decode skip (patch-D) | later TTFT -~25 ms | check 6bbfc56f: later TTFT p90 0.189 s v 0.186 / 0.185 | REFUTED | mem/okc-serving-work-state.md:40; log:6082-6084 |
| 5 | Nov 13 | SP prefill (patch-E), expectation | prefill x1.3-1.37, score +15-20% | first SP check 58585b9c hit the 70 min limit (infra error); eager-SP check a3aa8c49 +16.8% at 16 users; scored Nov 14 +17.4% board | HELD once the hang was avoided; the hang was not reproducible on the rig | log:55-62, log:223, log:296 |

### Nov 14

| # | what | prediction | judge | verdict | sources |
|---|---|---|---|---|---|
| 6 | static expert placement (patch-H), check ebd2054a, 16 users | 19,050-19,600; TTFT first 54-56 s; cross-validated busiest/mean 1.50 -> ~1.19, +5-8% score | 18,536 (+2.2% on 18,138); TTFT first 55.59 s | throughput 2.7-5.4% below range; "about a third of what I predicted"; rule adopted: "budget ~40% of any gain measured on recorded OpenHands routing" | log:74-79, log:194-206; judge-ebd2054a.json |
| 7 | eager-SP diagnostic a3aa8c49, 16 users | 20,300-21,500; TTFT first 45-49 s; later TTFT unchanged (~0.29 s) | 21,177; 46.9 s; later 0.331 s (+13%); memory +8.4 GB (not predicted; KV sizing rule) | throughput and TTFT IN range; later TTFT and memory missed | log:94-95, log:223-233; judge-a3aa8c49.json |
| 8 | mem-fraction 0.73 (rig repro of the sizing rule) | rig: linear in the fraction; judge peak "~8.5 GiB below stock" | scored fe6bf0cd: -10.1 GB | direction right, 1.6 GB more margin than predicted | log:282-283, log:295-296; judge-fe6bf0cd.json |
| 9 | scored fe6bf0cd | score 1.84-1.94 (mid 1.90); rungs 9,700-10,300 / 15,900-16,600 / 21,000-21,400 / 23,100-24,300; memory -7..-10 GB | 1.8649; 9,559 / 15,741 / 21,352 / 23,424; -10.1 GB | score at the low end; 1 and 4 users 1.5% / 1% under (acceptance 4.0 v 4.3) | log:289-299; judge-fe6bf0cd.json |
| 10 | score model reproduction of fe6bf0cd | 1.8642 | 1.8649 | within 0.04% | log:492-493 |

### Nov 15

| # | what | prediction | judge | verdict | sources |
|---|---|---|---|---|---|
| 11 | check 1 53d74fae (patch-J, SP collectives as eager breaks in prefill graphs, 32 users) | 24,300-24,900 (+4-6%), memory ~stock (16-user version of the plan: 21,900-22,400, -0.5..+0.5 GB) | 23,399 (-0.1%); -1.8 GB | MISSED: "an eager SP chunk loses nothing to Python ... the chunk is GPU-bound" | log:389, log:326-327, log:1063-1069; judge-53d74fae.json |
| 12 | check 2 407a8f9c (online EPLB, interval 8) | 24,500-25,200 (+5-7.5%); memory -8.5..-9.5 GB; simulation on recordings: busiest/mean 1.497 -> 1.232 | 23,698 (+1.2%); -7.9 GB | MISSED: "about a third of what the simulation on my recordings gave (the 40% transfer rule again)" | log:390, log:331-332, log:244, log:1070-1077; judge-407a8f9c.json |
| 13 | check 3 b85da425 (patch-M + `min-free-slots-delay=12`) | Nov 14 plan: 26,500-28,000 (that plan's check 3 was patch-E + gate); then 31,000-33,500; revised 03:08 to 28,500-32,500 | 28,448 | first MISSED, revised met at its lower edge | log:391, log:1080-1086, log:1118-1124; judge-b85da425.json |
| 14 | slot threshold alone (simulator) | `sched_sim.py`: +11-25% at 32 users (+13 .. +24.6% across cost variants) | judge: "roughly +5-8%"; calibrated model afterwards: +5.6..+6.7% | simulator over-predicted ~2-3x | log:383-385, log:416, log:1129, log:1155 |
| 15 | scored 724b81b5 | 2.15-2.28, central 2.22 | 2.2823 | top edge; low loads gained +15..18% v guessed +10..15% | log:1131-1137, log:1176-1193; judge-724b81b5.json |
| 16 | score model reproduction of 724b81b5 | 2.287 | 2.2823 | +0.2% | log:1197 |
| 17 | calibrated scheduler model (fitted at 32 users) on the 16-user rung it never saw | 21,417-21,494 | 21,352 | within 0.3-0.7% | log:1148-1149 |
| 18 | expert-kernel share of an SP chunk | rebalancer replay implied 42%; my estimate 58%; calibrated model ~52% | judge's -17.5% wave with a x0.70 expert op implies ~58% | sources disagree (42 / 52 / 58%) | log:1104, log:1125-1127, log:1155 |

### Nov 16

| # | what | prediction | judge | verdict | sources |
|---|---|---|---|---|---|
| 19 | pipelined collectives, timeline model from published NCCL numbers | saves 15-36 ms per 16K chunk (-2.4..-5.7%), +1.5..+3.6% score, TTFT first 79-82 s at 32 users | - (see #20) | - | log:1247-1249 |
| 20 | check 2a1c4831 (patch-R) | 28,900-29,600; TTFT first 80.5-82.5 s | 28,001; 85.6 s; memory -9.6 GB | MISS: "pipelining is nil to slightly negative on the judge" (rig had shown GEMMs x1.2-1.85 slower under a collective's blocks) | log:2130-2140; judge-2a1c4831.json |
| 21 | check b1e617ef (patch-S2, expert lending) | +3..+5.5% over check 1; TTFT first 76-80 s; memory -8.2..-8.5 GB (+0.9 GB over R) | +6.4% (29,785); 78.2 s; -10.4 GB (0.8 GB LOWER than R) | throughput ABOVE range; memory direction wrong | log:2146-2155; judge-b1e617ef.json |
| 22 | lending, earlier estimate on local routing | expert stage 5.1 -> ~4.2 ms per layer, 32 users +4..5%, score +3..4% ("local-routing predictions have transferred at ~40% before") | +6.4% at 32 users (check v check) | ABOVE (an adaptive mechanism, not a fitted file) | log:1513-1516, log:2152 |
| 23 | check e4fc66f2 (patch-U, replicated o_proj, mem-fraction 0.78) | 30,700-32,200 (+2.4..+4.7% on S2); TTFT first 69-74 s | 30,448 (+2.2%); 75.0 s; -3.9 GB | just under the range | log:1615, log:2203-2209; judge-e4fc66f2.json |
| 24 | memory calibration back-fitted on patch-U at 0.78 | -2.3 GB | -3.9 GB | 1.6 GB off | log:5090 |
| 25 | scored da946602 (patch-U) | R, S2, U each passed one 32-user check; rig validation passed | HUNG (scheduler watchdog), no rung | the rig did not see this fault | log:2274-2281; judge-da946602.json |

### Nov 17

| # | what | prediction | judge | verdict | sources |
|---|---|---|---|---|---|
| 26 | V9 at 4 users, c9a1ca70 | 18,600-19,400 (Nov 16 23:00); 18,950-19,350 (Nov 16 09:55); memory -9..-10.5 GB | 18,768; -10.3 GB | IN (the 23:00 range; under the 09:55 one) | log:3813, log:2585, log:4017-4019; judge-c9a1ca70.json |
| 27 | V9 at 16 users, aa2ca788 | 25,000-26,300 (23:00); 25,600-26,400 (09:55) | 26,600; -8.6 GB | ABOVE both | log:3813, log:2586, log:4050-4052; judge-aa2ca788.json |
| 28 | PL5 check 20b00bdf (pipelined pulled SP, 32,768-row passes, 32 users) | 34,500-37,500 (x1.15-1.25 of V9's rung); memory -6..-7.5 GB; twin: pipelined 32,768-row pass x1.27 v synchronous 16,384-row passes | 33,016 (x1.108 on the S2 check); memory +1.4 GB | "the gain is half of what the simulator and the twin said, and the memory estimate was wrong by 8 GB" | log:3815-3816, log:3465, log:4066-4073; judge-20b00bdf.json |
| 29 | load-line hypothesis (fixed cost of an SP pass) | NCCL small all-gather / reduce-scatter 0.25-0.45 ms each | 0.147 / 0.065 ms (2,048 B); pulled exchange 0.149 ms | REFUTED | log:3876, log:4075-4079 |
| 29b | pulled-exchange load line | "134217728 B from each peer in ~3-5 ms, one byte from each in < 0.5 ms" | 2.700 ms; 0.149 ms | IN (faster end) | log:3816-3817, log:4077 |
| 30 | PL5 wave per layer | `async_sp_sim.py`: 6.86 ms per layer-chunk | 8.48 ms per layer per 16,384 rows | simulator 19% low (the o_proj reduce-scatter still an NCCL kernel beside GEMMs) | log:4068-4069, log:4256-4260 |
| 31 | scored e9e77289 (PL5) memory | decision rule took the check's +1.4 GB; risk written after submission: +1.7..+3.2 GB | +13.5 GB (score 2.607) | MISS by ~10 GB: the allocator cache grows with the length of the run | log:4089-4095, log:4096-4115; judge-e9e77289.json |
| 32 | rig allocation replay of a judge-like ladder | no policy +6.6 GiB up to 16 users, +8.9 at 32 | PL5 held ~10.8 GB more than V9 in the 32-user check and ~23 GB more over the ladder | "my synthetic order under-predicts the judge" | log:4218-4223 |
| 33 | V9 scored (never run; PL5 was scored instead) | 2.36-2.48 (or 2.38-2.42 in the 09:55 version) | - | not tested | log:3814, log:2594 |

### Nov 18

| # | what | prediction | judge | verdict | sources |
|---|---|---|---|---|---|
| 34 | PL9q1 checks at 4 / 16 users (61fae6f0, cc7eaf9b) | ~21,000 / ~29,500 (Nov 17 morning); updated 20,900 / 29,300; memory -8 +- 1.5 GB (formula: "about -8 GB in every check") | 19,280 / 26,962; -6.6 / -8.7 GB | memory HELD (edge); speed WRONG by -8% | log:4855-4856, log:5108-5109, log:5091-5092, log:5527-5533; judge-61fae6f0.json, judge-cc7eaf9b.json |
| 35 | PL9q1 check at 32 users (0bfb9276) | ~35,000 (35,300 earlier) | 32,081; -9.6 GB | WRONG by -8% | log:4856, log:5561-5565; judge-0bfb9276.json |
| 36 | scored 04114142 (PL9q1) | Nov 17: 2.73-2.78; Nov 18 02:51 (after the checks): 2.50-2.55, rungs ~11,000 / 19,300-19,900 / 27,000-27,700 / 32,000-32,300, memory -6 +- 1 GB | 2.5524; 11,569 / 19,643 / 27,501 / 32,315; -6.8 GB | Nov 17 prediction WRONG; 02:51 prediction HELD (top) | log:5109, log:5583-5584, log:5604-5609; mem/okc-serving-memory-calibration.md:19; judge-04114142.json |
| 37 | wave per layer, two parts (PL9q1) | simulator's GPU-bound model ~6.9 ms (two parts 6.72) | 8.98 ms per layer per 16,384 rows | simulator ~25-30% low ("~25-30% of each pass is not compute"); reproduces the UNPIPELINED trees (sync 9.48 v judge 9.0-9.64) | log:5599-5601, log:5633-5636 |
| 38 | trims as the cause of PL9q1's loss | Nov 17 estimate ~1.5% of a pass; 02:51 hypothesis up to 8x amplification | rig pl71: trims coincide across ranks; ~1.5% stays; ~2-3% of the loss unexplained | not separable with judge data | log:5567-5579, log:5589-5598 |

### Nov 19

| # | what | prediction (registered) | judge | verdict | sources |
|---|---|---|---|---|---|
| 39 | check 1 user, 1cf8775d | 11,850-12,600 (earlier 11,700-12,200) | 12,279 | IN | log:6686-6687, log:5798, log:6757; judge-1cf8775d.json |
| 40 | check 4 users, 9e91a6eb | 19,650-20,700 (earlier 19,450 .. 20,100) | 20,290 | IN | log:6687, log:5798-5799, log:6758; judge-9e91a6eb.json |
| 41 | check 32 users, 5b44a5a7 | 32,750-35,200 (earlier 32,600 .. 34,600) | 34,954 | IN (upper part) | log:6687, log:5799, log:6775-6776; judge-5b44a5a7.json |
| 42 | first-turn TTFT p90 at 32 users | 66-69.5 s (~70.5 if layout D level) | 64.5 s (check), 64.8 s (scored) | BETTER than predicted | log:6688, log:6777, log:6801 |
| 43 | layout D wave cut | timeline model: -6.6% | -11.4% (72.8 -> 64.5 s) | model under-predicted | log:6777, log:6781 |
| 44 | decode p50 | 390-401 at 1 user, 202-208 at 4 users | 379 / 193.6 (scored 375.3 / 192.2) | MISSED | log:6689, log:6767-6770, log:6802 |
| 45 | memory | -5.6..-3.3 GB (Nov 18 calibration); plan B: worst check -4.7..-7.3, full run within 0.5 GB | checks -8.9 / -8.0 / -7.7; full run -7.9 | ~2 GB better than every forecast ("-6.3 central, -4.0..-7.8"); full v worst check gap -0.2 | log:5792-5793, log:6689-6690, log:6763-6764, log:6804; judge-8fe555e7.json |
| 46 | scored 8fe555e7 | 2.69 +- 0.04 (mine), 2.667 (Astra); after the checks ~2.77 (~2.74 without acceptance luck) | 2.7543 | registered forecasts LOW; post-check estimate close | log:6690, log:6790-6792, log:6795, log:6802; judge-8fe555e7.json |
| 47 | time-share model (wave shares 25 / 33 / 50 / 60%) applied to a ~10% shorter wave | +2.5 / +3.3 / +5 / +6% at 1/4/16/32 users | +3.9 / +3.0 / +5.6 / +7.9% | "The model holds" | log:6825-6827 |
| 48 | decode pieces (one replica row, JIT norm, sync default), H100 benches | -3.6% / -3.9% / -2.5% / -2.0% of a step | -0.7% / +1.2% / -0.5% / 0% (implied step v pooled earlier runs) | NOT seen on the judge; judge step noise later put at +-5% between nights | log:6895-6901, log:6928-6930 |
| 49 | replica rows inside rig servers (nsys) | slowest-rank expert kernel 241.3 / 227.0 / 221.4 us per layer at 0 / 1 / 4 rows | (no judge-visible effect, #48) | gain real on the rig, not visible on the judge | log:6924-6925 |

### Nov 20 (final)

| # | what | prediction (registered) | judge | verdict | sources |
|---|---|---|---|---|---|
| 50 | candidate checks 1 / 4 / 32 users (registered Nov 19 for the lookup candidate, carried forward "unchanged from 12:46" at log:7394-7397) | tok/s 12,450-12,900 / 20,600-21,200 / 35,200-35,800; acceptance 4.2-4.5 / 4.1-4.4 / 4.2-4.6; memory -8.9 / -8.0 / -7.7 (+0.02) | 12,450 (4df28487) / 21,067 (df6b5ff5) / 34,767 (52047c9b); acceptance 4.3 / 4.2 / 4.2; memory -9.7 / -7.0 / -8.5 | 1 user at the low edge, 4 users IN, 32 users BELOW; acceptance IN | log:7125-7129, log:8043-8045; judge-4df28487.json, judge-df6b5ff5.json, judge-52047c9b.json |
| 51 | predictions helper (b127, Monte Carlo, for PL9q26) | 12,360 [12,020, 12,890] / 20,590 [20,020, 21,350] / 35,190 [34,700, 35,850]; acceptance (continuous) 4.22 / 4.11 / 4.20 | same three checks | 1 and 4 users inside the 80% intervals; 32 users 34,767 just above the lower bound | b127/predictions/PREDICTIONS.md:90-100 |
| 52 | Astra R16 registration | acceptance 4.3 / 4.2 / 4.5; tok/s 12,630 / 20,790 / 35,390 | 4.3 / 4.2 / 4.2; 12,450 / 21,067 / 34,767 | mixed | log:7529-7530 |
| 53 | lookup gain (tokens per step) from replays | +2.6% (fresh-like) to +6% (agentic-text-like) score; judge regime "assistant text" +6.06% offline | "+0.2-0.3 tokens per verify step at every load, as the assistant-span replays said (+6%)" | HELD at the assistant-text end | log:7502-7506, log:7525-7529, log:8064-8065 |
| 54 | scored 39c62dbb | helper 2.791 [2.737, 2.880], P(> 2.7543) 0.80; registered central 2.791 (PL9q30) / 2.806 (PL9q31); three checks projected ~2.79 / 2.791; frontier map "1-user acceptance 4.3-4.5 = ~2.80-2.85" | 2.8166; memory -6.8 GB | slightly ABOVE the central forecasts, inside the interval | b127/predictions/PREDICTIONS.md:197-200; log:7971, log:8050, log:8063-8064; judge-39c62dbb.json |
| 55 | score model bias on 8fe555e7 | x1.0002 | - | (calibration) | b127/predictions/PREDICTIONS.md:84 |

### Memory-reading predictions in one list (GB over stock; limit +2)

| run | predicted | judge | sources |
|---|---|---|---|
| fe6bf0cd (Nov 14 scored) | -8.5 (also "-7..-10") | -10.1 | log:291, log:295-296 |
| 53d74fae (Nov 15) | ~stock (-0.5..+0.5 in the 16-user plan) | -1.8 | log:327, log:389, log:1065 |
| 407a8f9c (Nov 15) | -8.5..-9.5 | -7.9 | log:332, log:1071 |
| b1e617ef (Nov 16) | -8.2..-8.5 | -10.4 | log:2152, log:2155 |
| e4fc66f2 (Nov 16), back-fit of the formula | -2.3 | -3.9 | log:5090 |
| c9a1ca70 / aa2ca788 (Nov 17, V9) | -9..-10.5 | -10.3 / -8.6 | log:3813, log:4018, log:4051 |
| 20b00bdf (Nov 17, PL5 check) | -6..-7.5 | +1.4 | log:3816, log:4068-4069 |
| e9e77289 (Nov 17, PL5 scored) | (+1.7..+3.2, written after submission) | +13.5 | log:4091-4092, log:4109 |
| Nov 18 checks (PL9q1) | -8 +- 1.5 | -6.6 / -8.7 / -9.6 | log:5109, log:5531, log:5563 |
| 04114142 (Nov 18 scored) | -6 +- 1 | -6.8 | log:5584, log:5608; mem/okc-serving-memory-calibration.md:19 |
| Nov 19 checks + 8fe555e7 | -5.6..-3.3; plan B worst check -4.7..-7.3 | -8.9 / -8.0 / -7.7; full -7.9 | log:5793, log:6689, log:6755-6758, log:6804 |
| Nov 20 checks + 39c62dbb | -8.9 / -8.0 / -7.7 (+0.02) | -9.7 / -7.0 / -8.5; full -6.8 | log:7128, log:8043-8045, log:8059 |

Fit statement in the log: the formula's anchors fit V9 (-10.3 / -8.6), R (-9.6), S2 (-10.4) and U (-3.9) "within
~1.7 GB" (log:5088-5090; mem/okc-serving-memory-calibration.md:13).

---

## 4. How well each instrument transferred (summary of section 3)

| instrument | where it was right | where it was wrong | sources |
|---|---|---|---|
| score model (`score_predict.py`) | reproduces boards within 0.04% (Nov 14), 0.2% (Nov 15), bias x1.0002 (Nov 19) | only as good as its inputs (Nov 17 rung guesses: 2.73-2.78 v 2.5524) | log:493, log:1197; PREDICTIONS.md:84; log:5609 |
| calibrated scheduler model | 16-user rung within 0.3-0.7% (fitted at 32); 16 users x1.029-1.037 model/judge | 1 user x0.658-0.669 and 4 users x0.950-0.956 model/judge (low loads under-modelled) | log:1149; b127/wave-sim/d_ladder_nov18fit.out:2-5; b127/wave-sim/layout_full.out:3 |
| first scheduler sim (`sched_sim.py`) | rig batching (2.5 requests per batch) | slot threshold +11-25% v judge +5-8% | log:381-385, log:1129 |
| pipeline timeline sim (`async_sp_sim.py`) | unpipelined trees (sync 9.48 v judge 9.0-9.64 ms) | pipelined passes: 6.72-6.86 v judge 8.48-8.98 ms; layout D -6.6% v -11.4% | log:5633-5636, log:4256, log:6781 |
| judge twin | per-layer compute path 6.7-7.2 ms + collectives at measured rates (2.5 ms) = judge's 10.34 ms (after the Nov 17 load lines) | pipelined pass x1.27 v judge ~x1.11 | log:4082-4084, log:3465, log:4072 |
| memory calibration | fresh-check readings within ~1.7 GB; Nov 18 full run -6 +- 1 v -6.8 | full-run growth over the ladder (+13.5 v +1.4 check); Nov 19 ~2 GB pessimistic | log:5090; log:4109; log:6763 |
| recorded local routing / text | mechanisms and exactness | fitted gains transfer at ~1/3-40% (placement, EPLB); lookup and tokenization local data "more favourable than the judge's conversations" three times | log:199-206, log:1076, mem/okc-serving-work-state.md:32, :39 |
| kernel benches (prefill) | expert kernel "transfers in full" (Nov 15: wave -17.5%) | - | log:1125 |
| kernel benches (decode) | rig server nsys confirms the replica-row gain | judge step showed none of the -2..-3.9% | log:6924-6925, log:6899-6900 |
| rig functional tests | bit-identity, exactness, many hangs found | Nov 14 SP-in-graph hang and Nov 16 patch-U hang not reproduced locally | log:83-89, log:2274-2281 |

---

## 5. H100 versus H200: factors used, what transferred, what did not

### Factors and facts used

- Expert op per touched expert: 9.06 us on the H100 (28.3 MB), 6.4-7.0 us on the H200, so H100 gains were scaled by
  ~x0.72 (log:1784; b127/gpu-frontier/findings.txt:45). Replica-row benefit: "H200 estimate = 0.72 x benefit -
  cost" (log:6882); idea round 2: "replica-row gains measured on the H100 scale by ~0.7 on the H200
  (bandwidth-bound): two rows ~+1.4%, not +2%" (log:5187).
- Route-row launch model: slowest rank -10.7% at 16K on the H100, -9.2% "H200-like" (log:1798).
- Kernel-track H200 numbers reused for decode shapes: QKV 14.6 -> 8.9 us, o_proj 6.6 -> 4.5, router 26.2 -> 4.0 at
  8 tokens (log:4440-4443).
- Decode step on a judge rank modelled as 12.7 ms fixed + 0.77 ms per request (b130/cost16.txt:6); fixed cost =
  62 layers x ~180 us (mem/okc-serving-score-elasticities.md:14). Decode layer at 1 request on the judge: four
  collectives 56 us, experts on the slowest rank 57, QKV 15, o_proj 7, router ~10, attention 11, slices and glue ~20
  (mem/okc-serving-score-elasticities.md:14); log:4437-4439 gives ~176 us with glue ~14 and slices 6 (the two
  breakdowns differ slightly).
- Block-16 verify cost on a judge rank, built from H100 TP1 anatomy + real-routing expert term + judge scaling:
  step(16) / step(8) = 1.30 / 1.32 / 1.31 / 1.32 at 1 / 4 / 16 / 32 requests; "FA3 at 16 rows on an H200 is not
  measured" (b130/cost16.txt:5-15). Never run on the judge (closed, log:7997-8014).

### Links and collectives (measured on the judge, via startup load lines)

- Nov 17 PL5 load lines (minimum over 8 ranks): NCCL 2,048 B all-gather 0.147 ms, reduce-scatter 0.065, all-reduce
  0.063; 33,554,432 B all-gather 0.758, reduce-scatter 0.745, all-reduce 0.239; CUDA-IPC pulled exchange 134,217,728 B
  from each peer in 2.700 ms, one byte in 0.149 ms. Both transports move ~310-350 GB/s into a rank (log:4075-4081).
- Published comparison numbers used before: NCCL all-gather / reduce-scatter 344-360 GB/s peak on H100, ~247 GB/s
  at 16 MB, 17-21 us floor (log:1247); flat 64 MiB peer copies on 8xH200 378.7 GB/s (log:3185).
- Second reading of the pulled exchange: 0.149 / 0.290 ms (two runs), 348 GB/s (log:5721-5722).
- The judge's startup logs were cut before the load lines on Nov 18 ("NO load line tonight") (log:5545-5546).

### Power cap

- H100, `research/b91/duty_power.py`: BF16 GEMM 2.2 TFLOP 3.24 ms at 100% duty (678 TFLOPS, 1,336 MHz, 689 W),
  3.15 at 90%, 3.02 at 80%, 2.96 at 65%, 2.95 at 50% (745 TFLOPS, 1,830 MHz, 543 W); cap acts on power averaged over a
  few hundred ms (mem/okc-serving-power-cap.md:8; log:4522-4526).
- Consequence used: three-part pipelined passes wave -6.6%, not -9.8%; 32-user first-wave energy floor ~43 s against
  ~60 s modelled for PL5 (mem/okc-serving-power-cap.md:10).
- Transfer to the H200: assumed (same die, same 700 W), "not measured there" (mem/okc-serving-power-cap.md:12); the
  sources add that "H200's memory power leaves less for compute" (log:3230). Gap of 79-88 ms (judge) v ~60-64 ms
  (bottom-up from H100 kernels) for a later-turn pass is attributed partly to "judge clocks under the 700 W cap,
  collective variance, host" (b127/gpu-frontier/findings.txt:63).

### What transferred, what did not

- Transferred: the persistent NVFP4 expert kernel and route rows ("the expert-kernel work transfers in full",
  log:1125); expert lending (above its local estimate, log:2152); layout D (better than modelled, log:6777-6781);
  SP prefill (+16.8% at 16 users, log:223).
- Did not transfer: SP collectives inside prefill graphs (rig said gain; judge -0.1%, log:1067-1069); pipelined
  NCCL collectives (rig GEMM slowdown x1.2-1.85 under collective blocks showed on the judge as nil / negative,
  log:2135-2140); decode-side kernel gains of replica rows / JIT norm / sync default (log:6899-6901); fitted
  placement and EPLB on recorded routing (~1/3, log:199, log:1076); lookup and tokenization (local text / load
  generator unrepresentative, mem/okc-serving-work-state.md:32, :39).
- Unexplained remainder: the judge's two-part wave at 8.98 ms per layer per 16,384 rows against ~6.9 in the
  simulator: "~25-30% of each pass is not compute"; host v links "still unknown" (log:5599-5602).

### Judge noise (the yardstick for every pair above)

- Check v scored rung on the same tree: +1.9% / +2.0% / +0.7% at 4 / 16 / 32 users (Nov 18) (log:5611-5613); Nov 19:
  1 user check 2.2% higher than the rung, 4 and 32 users within 0.3% (log:6803-6804).
- tok/s/GPU sd 0.9% / 1.0% / 0.5% at 1 / 4 / 32 users (16 users 1.2%); acceptance run-to-run sd 1.9 / 2.1 / 1.2 / 1.9%
  (b127/predictions/PREDICTIONS.md:59-74). At 1 user the judge is deterministic for a fixed decode path
  (PREDICTIONS.md:65).
- Implied decode step between nights on unchanged code: +-5% (helper), against an earlier pooled +-1.4% estimate
  (log:6928-6929).
- Early estimate: "noise is ~0.5%" (log:199); 1-user results carry ~+-7% of acceptance noise whenever numerics
  change (log:304).
- Node-to-node: stock's own TTFT moved +1.1% between nodes in the Nov 17 / Nov 18 32-user pair (log:5594-5595).

---

## Gaps

- No explicit score prediction found for the Nov 12 / Nov 13 scored runs (546c0c4b, 3a88d2c6) or for the crashed
  Nov 16 run (da946602).
- Pairs 50-52 were registered for the lookup candidates PL9q14 / PL9q26; the run that went out was PL9q31 (consensus
  rule + barrier). The log gives a separate central score for PL9q31 (2.806) only (log:8063-8064).
- The judge's startup logs are truncated at "first request" (`result.startup_log.cut`), so most load lines after
  Nov 17 were not available (log:5545-5546).
