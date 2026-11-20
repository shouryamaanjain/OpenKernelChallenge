# What did not work, and why

> Source paths in this sheet are those of the working directory. In this repository: `rig/RESEARCH_LOG.md` (also `L:n`,
> `LOG:n`, `log:n`) is `notes/RESEARCH_LOG.md`, cited by the line numbers of that file; `mem/<file>` and `memory/<file>` are
> `notes/handoffs/<file>`;
> `rig/logs/judge-<id8>.json` is `results/judge/{scored,checks}/judge-<id8>.json`; `research/bNN/...` and other `rig/...` paths are
> in `archive/` (or `rig/`, `tools/`, `notes/audits/`); `T/` is the final patch's tree, i.e. `python/sglang/` after applying
> `final/patch-PL9q31.diff` to SGLang v0.5.23.

Fact sheet for the serving-track write-up (Muse Spark Open, SGLang v0.5.23 at 297e54fd, judge 8xH200 TP8/EP8).
Every number cites its source: `LOG:N` = `rig/RESEARCH_LOG.md` line N (in `serving`);
`mem/<note>:N` = memory note `notes/handoffs/<note>.md` line N;
`judge-<id8>.json` = `rig/logs/judge-<id8>.json`. Dates are 2026, UTC. "Rig" = the local one-H100 rig; rig and
simulator numbers are labelled as such. Where two sources disagree, both are given.

---

## Part 1. The two lost scored runs

### 1.1 Nov 16: scored run da946602 hung (no score)

- **What ran.** Job da9466028bf6407c, `patch-U.diff` (sha256 68e39869c8bb41aa, 391,284 B; LOG:1580) with the flags
  of its passed 32-user check: `--enable-layernorm-sp --layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj
  --cuda-graph-max-bs-prefill 2048 --mem-fraction-static 0.78 --min-free-slots-delay 12 --swa-full-tokens-ratio 0.15
  --hicache-size 80` (judge-da946602.json `serving_flags`). Judge status `crashed`, error `ClientPayloadError`
  (judge-da946602.json; `rig/logs/judge-da946602.txt:44`), "ran for 17:46" (`judge-da946602.txt:40`).
- **What the judge said.** Startup 301 s, ready 03:35:25, pod killed 03:47:40 (pod 1,051 s): "SGLang's scheduler
  watchdog stopped the server: a scheduler made no progress within its timeout (a hang: a rank stuck in a kernel or a
  collective, or waiting on another rank). No server exception was captured" (LOG:2275-2278). No rung reported.
- **Where it hung.** Same tree had passed one 32-user check that night: patch-U check e4fc66f2, 30,448 tok/s/GPU,
  +2.2% over S2's 29,785 (LOG:2204, LOG:2211-2212). The default 300 s watchdog puts the hang start at most 435 s after
  ready; the scored ladder is 10 slots (1/4/16 users x 3 reps of 2 conversations, 32 users x 1 rep); with patch-M's
  rung rates the hang began inside the 4-user rung if the judge goes load by load (LOG:2339-2343). The 1-user rung
  completed either way (LOG:2343).
- **Root cause: never established.** "V9 risks: the cause of patch-U's hang is still unknown" (LOG:4575). The hang
  audit found no concrete defect: no rank-dependent branch around a collective, no spin-wait in lending, U1's expert
  kernel byte-identical to N1's (LOG:2335-2338). Local repro failed: 1-user rung 13/13 and 4-user rung 52/52 on the
  4-rank rig; the rig cannot run a 16-user rung of that shape nor 8 ranks (LOG:2303-2305; LOG:2288-2292).
- **Suspects, as ranked in the log.** U's 2-part band (8,192-16,383 rows; no mechanism found); mem-fraction 0.78 on
  its first ladder ("a failed allocation inside NCCL's proxy hangs without a traceback"); lending at odd sizes; the
  JIT RMSNorm (low); the `/generate` rider (very low) (LOG:2348-2352). Best lead found later: CUDA lazy kernel
  loading (default since 12.2) serialized with running kernels; the CUDA guide warns of deadlock "if cross-kernel
  synchronization is required, but kernel execution has been serialized", and an open SGLang issue reports all 8
  schedulers stuck in `cuModuleLoadData` under the 300 s watchdog with no Python error: "our symptom" (LOG:2423-2429).
  Cold-cache rig ladder: kernels are built and loaded mid-run in every tree, stock included (4-user rung most), so
  this is "a standing exposure ... not a trigger that explains why patch-U hung and patch-M did not" (LOG:2463-2466).
  Our flags stop prefill graphs at 2,048 rows, so qk-norm Triton variants, the routing JIT kernel and NCCL's first
  large messages first happen while serving (LOG:2479-2489).
- **Remedies shipped.** V8: `CUDA_MODULE_LOADING=EAGER` (+16 s to ready, +2,182 MiB per rank on the rig;
  LOG:2430-2431, LOG:2435-2437). V9: load-time warm-ups of routing kernel shapes, qk-norm row counts, and collectives
  at 1,024 elements and a 33.5 MB shard (LOG:2491-2494); rig cold ladder V9 13/13 in 577 s and 52/52 in 688 s vs V7
  871 s and 1,024 s (LOG:2501-2502); late Triton loads 0 at ready (V7: 52 over the ladder) (LOG:2496-2497). V7 also
  dropped the pipelined sub-collectives, the replicated o_proj, the JIT RMSNorm and the rider to cut suspects
  (LOG:2306-2311, LOG:2315-2317). Not taken: `NCCL_SET_STACK_SIZE=1` (untestable on 8 real GPUs) (LOG:2469-2471).
- **Process consequence.** No scored run of a tree before its loads other than 32 are checked
  (LOG:2297-2298). A later stall seen on the rig (Nov 19 18:05, SWA admission retrying
  forever) was shown "NOT REACHABLE" on the judge (margin >= 320,000 SWA tokens) and "Not the Nov 16 mechanism"
  (LOG:7612-7615, LOG:7654-7658).

### 1.2 Nov 17: scored run e9e77289 read +13.5 GB over stock (limit +2 GB)

- **What ran.** Job e9e77289, `patch-PL5.diff` (sha256 0bd9b707, 399,923 B by file size), V9's flags + `layernorm-sp-pipeline-pull
  layernorm-sp-pipeline-min-tokens=32768 chunked-prefill-size=32768 max-prefill-tokens=32768` (LOG:4097-4098).
  Score 2.607 (ratios 2.636 / 2.529 / 2.670 / 2.596) (LOG:4098-4099); `gpu_memory.over_stock_gb` = 13.5
  (judge-e9e77289.json; LOG:4109). The judge marked it passed, but by the rule ("at most 2 GB more GPU memory per GPU
  than stock, at peak") it was out of bounds (LOG:4109-4111). It stayed listed on the board (LOG:8; LOG:4516).
- **The check that let it through.** Check 20b00bdf, same patch and flags at 32 users: passed, 33,016 tok/s/GPU,
  memory **+1.4 GB** (LOG:4066-4069; judge-20b00bdf.json `over_stock_gb` 1.4). The scored run with the same settings
  was sent on this check's memory reading (LOG:4089-4090).
- **Why +1.4 in a check and +13.5 in the full run (log's root cause).** "The peak grows with the length of the run:
  one rung (~72 large passes) +11.8 GB of dynamic memory over V9's level, the whole ladder (~360 large passes) ~+25
  GB, which is about everything the card has left (31 GB free after startup ...). No OOM, so what grew was
  reclaimable: torch's allocator cache, not live tensors" (LOG:4112-4115). PL5 held 10-12 GB more dynamic memory
  than V9 in one check and 22-24 GB more over the ladder; "torch frees cached blocks when a cudaMalloc fails, so it
  is torch's cache (hypothesis A), not a driver leak" (LOG:4178-4181). Uniform passes do not grow the cache; varied
  pass sizes (later-turn batches of every size, 4,096..32,768 rows) defeat best-fit reuse (LOG:4184-4190). Per row in
  flight: ~530 KB (LOG:4085-4087). Rig: a pipelined 32,768-row pass peaks at 4.94 GiB per rank (158 KB per row), but
  short rig runs show no growth (LOG:4116-4122).
- **Decision-rule error, in the log's words.** "it compared the 32-user check's memory with the cap, although a
  scored run is the whole ladder on one server" (LOG:4126-4127). V9 had already shown the 16-user rung 1.0-1.8 GB above
  the 32-user one (LOG:4089-4092). Calibration lesson: "an hour was lost on Nov 17 to a wrong calibration
  (back-computing a check's peak from the ladder's growth)" (mem/okc-serving-memory-calibration:17).
- **Also missed that night.** PL5 check predicted 34,500-37,500 at -6..-7.5 GB, got 33,016 at +1.4: "the gain is half
  of what the simulator and the twin said, and the memory estimate was wrong by 8 GB" (LOG:4072-4073).
- **Fix.** `trim_idle_cache()` at every eager SP pass start: empty the allocator cache when reserved - allocated
  exceeds 192 KB per row of the largest pass (PL5m; LOG:4130-4134). Cost of a trim: 21 ms per cycle vs 0.2 ms
  with the cache kept, ~2% of a large pass if done every pass (rig bench, LOG:4123-4125). Next scored run
  (04114142, PL9q1 with the bound) read -6.8 GB (LOG:5604-5607).

---

## Part 2. Other judge-run failures and misses

| Date | Job | What failed | Measurement / cause | Source |
|---|---|---|---|---|
| Nov 12 | 40cbe1fa (check) | MoE-kernel port lost GPU memory | 12.9 GB of weight memory left in allocator-cached blocks, KV capacity 1.0M tokens, later-turn TTFT p90 6.3 s (18x stock), still 1.169x; fixed with `torch.cuda.empty_cache()` after packing each layer | mem/okc-serving-prefill-kv-findings:18 |
| Nov 14 00:00 | 58585b9c (check) | SP prefill with collectives captured in CUDA graphs | `infra_error`, "the serving run ended without a result" (judge-58585b9c.json); hit the 70 min limit (LOG:95); cause: "what hung was PyNccl reduce-scatter / all-gather CAPTURED in the breakable prefill graphs" (LOG:227-228); SP eager then worked: +16.8% (LOG:223) | LOG:119-127, 222-229 |
| Nov 14 | a3aa8c49 (check) | memory +8.4 GB over stock | with prefill graphs capped below the chunk size, post-capture KV sizing is skipped and the pool is sized from `--mem-fraction-static 0.85`: 5.70M tokens instead of 3.53M; fixed by `--mem-fraction-static 0.73` | LOG:230-235; judge-a3aa8c49.json |
| Nov 18 | 04114142 (scored) | below the (invalid) Nov 17 run | 2.5524 vs 2.607: x1.007 / x0.972 / x0.981 / x0.976 per load; "PL9q1 with the bound and without the host tier is 2-3% slower at 4 / 16 / 32 users"; Nov 17's predictions for it (2.73-2.78) "were wrong" | LOG:5605-5611, LOG:5609 |
| Nov 19 | 9c8a69be (scored submit) | duplicate, no run | exact resend of 8fe555e7's patch + flags returned `status: duplicate`, `duplicate_of: 8fe555e7d6f0400f`, `result: null` | LOG:6838-6841 |

---

## Part 3. Ideas built or measured, then dropped (chronological)

| Date | Idea | What it would do | Measurement that killed it | Source |
|---|---|---|---|---|
| Nov 12 | Longer draft block (16 tokens) + n-gram lookup (check 601752ab) | more tokens per verify | acceptance 3.9 -> 4.5 but decode 48.8 -> 39.9 tok/s/user, x0.991. Load disagrees: log first says 32 users (LOG:131), later corrected to **16 users**, throughput -4.6% (LOG:6609-6610) | LOG:130-132, LOG:6609-6610 |
| Nov 13-14 | Text-prompt tokenization cache (patch-G, check 36f9c614) | skip re-tokenizing ~75K tokens per later turn | 18,138 tok/s/GPU, later TTFT 0.293 s (was 0.300): "no change. The harness sends token ids" | LOG:64-69 |
| Nov 13 | Chat-path cache (patch-D, check 6bbfc56f, 1 user) | cut chat-template host cost | 9,247.7 tok/s/GPU, later TTFT 0.189 vs 9,247.6 / 0.186; Nov 18 re-measure: chat route 170-203 ms per later turn, stock's 0.225 s later TTFT cannot hold it: "REFUTED ... the harness sends ids" | mem/okc-serving-score-frontier-and-sp:40; LOG:6075-6084 |
| Nov 13-14 | Static expert placement (patch-H, check ebd2054a, 16 users) | even out the busiest EP rank (1.50x mean) with a fitted file | judge +2.2% (18,536 vs 18,138) against predicted 19,050-19,600; the fitted file is coding-specific: non-coding text 1.612 -> 1.583 vs coding 1.525 -> 1.152; dropped as workload special-casing (RULES.md) | LOG:71-79, 193-211, 260-267 |
| Nov 14 | Relief-style per-chunk replica split | split hot experts' tokens across replicas | simulator 1.19 -> 1.04-1.10 busiest/mean, but the judge transferred ~40% of recorded-routing gains: estimate cut from +2.5% to ~+1%, demoted | LOG:168-181, LOG:206-207 |
| Nov 13-14 | Larger prefill chunks (first try) | fewer chunk boundaries | one-rank rig: 8192 -> 1.40 s, 16384 -> 1.26 s, 32768 -> 1.29 s per 74K prompt; graph memory 4.9 / 8.9 / 16.8 GB (later reopened and taken at 32,768 / 49,152) | mem/okc-serving-prefill-kv-findings:38; LOG:2903-2904 |
| Nov 13-14 | HiCache write_back policy | avoid write-through copies | after the run-copy backport: 2.32 vs 2.41 s per 74K prompt (rig); "write_back saves almost nothing. Not worth a check" | mem/okc-serving-prefill-kv-findings:39 |
| Nov 15 | SP collectives as eager breaks inside prefill graphs (check 53d74fae, 32 users) | win back Python cost of eager SP | 23,399 vs 23,424 (-0.1%), predicted 24,300-24,900: "an eager SP chunk loses nothing to Python ... the chunk is GPU-bound" | LOG:1063-1069 |
| Nov 15 | Online EPLB swap rebalancer (check 407a8f9c, 32 users) | rebalance experts from live routing | +1.2% (23,698), TTFT first -3.4%, memory +2.2 GB vs same flags; predicted 24,500-25,200 (+5-8%); later superseded by expert lending (+6.4%, LOG:2148-2157) and removed for bytes (-25..27 KB) | LOG:1070-1077; LOG:1851; LOG:2006 |
| Nov 15 | Rebalancer backoff / cumulative policies | more refits | simulation: windowed 1.346, cumulative 1.350 vs once@8 1.373; out-of-sample 1.424: "the imbalance is mostly specific to each prompt" | LOG:1273-1287 |
| Nov 15 | Stage replica: 16 m-tiles per stage | expert kernel stage reuse | 0.951 of two stages (-4.9% per FLOP) at best: "worth ~5% at best; closed" | LOG:1088-1094 |
| Nov 15 | Split expert call to hide the expert-input gather | overlap 128 MiB gather (0.35 ms) | own-shard + rest cost +0.22 ms mean rank, +0.33 ms slowest: "the whole saving" | LOG:1569-1571 |
| Nov 15 | Head all-to-all for qkv | mirror of replicated o_proj | +264 MB per layer (+16.4 GB for the full qkv weight): closed by arithmetic | mem/okc-serving-route-rows-v2:29; LOG:1730; LOG:2944 |
| Nov 16 | Pipelined SP sub-collectives (patch-R, check 2a1c4831, 32 users) | overlap collectives with GEMMs | 28,001 vs 28,448 reference: -0.7% after normalising by stock (raw -1.6%); predicted 28,900-29,600; rig shows GEMMs x1.2-1.85 slower under a collective's blocks | LOG:2131-2141 |
| Nov 16 | Replicated o_proj (patch-U, check e4fc66f2) | replace o_proj reduce-scatter | +2.2% at 32 users (30,448 vs 29,785) but costs 7.3 GB a GPU; removed in V7 after the hang; not revived | LOG:2204; LOG:6025; LOG:2549 |
| Nov 16 | JIT RMSNorm + `/generate` contract fast path | decode norm and host check | removed in V7 after the hang (decode p50 84.4 vs 84.7 at 32 users: no measurable gain there); **revived** in PL9q12 on Nov 18 (+0.7% score est., never judged at 1/4 users before) | LOG:2306-2311; LOG:6013-6022 |
| Nov 16 | Combine redesign of route-row launches | stage rows ahead, skip barrier | exact, but x0.9957 / x1.0039 at 16,384 rows within A-vs-A drift x0.996 / x1.012: "prediction refuted, as the three earlier combine experiments were" | LOG:2404-2413 |
| Nov 16 | Draft length by experts | shorter drafts | oracle 1.2% at 1 request, 0 above | LOG:2472 |
| Nov 16 | Rank-local prefill (weights pulled to the GPU that owns a prompt) | remove cross-GPU exchange in the first wave | modelled +7.6% score, but NO-GO: needs 15-23 GB per GPU vs ~0.8 GB slack, SWA overrun, 25-45 KB of patch vs 22.7 KB left | LOG:2817-2826, LOG:2836-2839 |
| Nov 16 | Pipeline parallelism over layers; staggering conversations; several candidate blocks per step | — | PP: prefill x0.70 but decode 1.5-2.6x slower; candidate blocks: tokens +37% for +36% step cost | LOG:2827-2830 |
| Nov 16 | Pull everything over CUDA IPC | replace all collectives | <= 0.25 ms of 9-10 ms per layer for 7-12 KB of patch; no spin-wait kernel fits beside the expert kernel (64,512 of 65,536 registers) | LOG:3051-3056 |
| Nov 16 | SplitZip lossless BF16 activation compression | fewer bytes on links | "arithmetic says no gain at 350 GB/s links" | LOG:3200-3202 |
| Nov 16 | SWA ratio 0.10 (to buy a replica row) | free 1.57 GiB | SWA margin 1.35-1.9x instead of 2.0-2.9x; running out truncates replies (gate failure): kept 0.15 | LOG:2688-2691; mem/okc-serving-prefill-kv-findings:31 |
| Nov 17 | PL10a: whole-pass pulls | lower exchange latency | judge load lines: NCCL fixed latency 0.07-0.15 ms, pulled exchange 0.149 ms, both ~310-350 GB/s into a rank: "nothing to gain" | LOG:4074-4081 |
| Nov 17 | Pipelining later-turn SP batches as two parts | hide traffic | host-bound (1.3-2.0 ms per layer and part vs ~1.4 ms GPU): at most ~+1% at 32 users, possibly negative | LOG:4009-4014 |
| Nov 17 | Concurrent decode beside pipelined passes | fill prefill idle with decode | rig: decode step x5.7-9.6 slower, prefill layer +13..25%, combined 0.98-0.99 of serial; card at its 700 W cap 89-98% of busy time; scheduler model loses at every load | LOG:4478-4500 |
| Nov 17 | Gates above 12 (`min-free-slots-delay`) | batch later turns | "gains 1-2% at 16 users only with later-turn TTFT at the 2x limit; gates above 12 at 32 users lose"; wall flat gate 8-16 | LOG:4446; LOG:3909; LOG:34 |
| Nov 17 | Other Nov 17 closures (list) | — | stock `prefill-decode-interval`; fewer decode collectives; weight prefetch; multi-candidate verification; mixed prefill + verify batches; 16 MB cap of v2 all-reduce; dequantized hot experts on cuBLAS; even split of a lone prompt's last two passes (+0.26% at best); lowering BF16 path threshold (< 0.1%); three 10,928-row parts (host turns per row x1.5) | LOG:34-38 |
| Nov 17 | Unread work in first-turn prefill (wt-pl9r / PL9q13) | skip last layer's FFN for rows nobody reads, and draft context outside the drafter window | built; est. +2.1% score (+2.7% with attention) (LOG:4906-4907); kept OUT for the rules ("skipped work beyond what stock SGLang does") (LOG:4909-4912, LOG:7437-7439); also closed for bytes (14 KB diet) (LOG:6137-6139); the old delta "would have crashed every later turn on this base"; rig trees wrote draft context as zeros (LOG:5365-5366, LOG:6973-6977) | as cited |
| Nov 17 | Halves for one-part passes (PL9q10) | split lone passes | built and clean on rig, +2% only if judge host cost per part-layer <= ~1.5 ms; estimate 2.4-4.1 ms: not used | LOG:22; LOG:5359-5364 |
| Nov 18 | Three staggered 10,928-row parts | more overlap | simulator over-promised the pipelined pass by 1.76 ms per layer; a per-part-layer cost paid 1.5x per row (+0.9 ms) vs <= -0.5 ms overlap: ~-4% if per part-layer; odds of helping ~25%; dropped | LOG:5632-5643 |
| Nov 18 | PL9q11 memory case (by-expert path + lower cache bound) | -3.0 GiB | "REFUTED": live peak 8.48 -> 6.36 GiB but reserve does not follow; PL9q11 reads +0.1..+0.55 GB ABOVE q9 | LOG:6147-6153 |
| Nov 18 | Replicated pooler / unpooler weights | drop decode collectives | 64 MiB to stream per layer: no gain | LOG:27; LOG:5751-5753 |
| Nov 18 | 65,536-row passes | fewer passes | taps over 2^31 elements above ~52,400 rows; memory (~530 KB per row in flight: +17 GB) | LOG:28; LOG:4087-4088; LOG:6945 |
| Nov 18 | Smaller draft blocks at 1-4 users | fewer experts read | fewer tokens accepted: about level | LOG:29 |
| Nov 18 | Stock flags `--speculative-use-block-verification`, `--speculative-adaptive`, `--speculative-draft-window-size` | free acceptance | greedy decoding: block verification equals token-wise verification; adaptive is EAGLE-only; draft window does not avoid the prompt's draft KV | LOG:30-33; LOG:5806-5811 |
| Nov 18 | Stock `--schedule-policy` spf / lpm | later turns ride in big passes | calibrated model: spf x0.9986, lpm x0.9998 of fcfs | LOG:5953-5959 |
| Nov 18 | Router kernel (wt-proj) | faster routing | +0.3..0.4% with the BF16 path only; TF32 rounding on the H200 unverified; 13 KB (3.5 KB over the limit) | LOG:6023-6024; LOG:23 |
| Nov 18 | Second verify branch (sibling lane) | more accepted tokens | +1 to +1.5% score on replay traffic (less on the judge's 3.9-4.1 acceptance) for 25-40 KB: not built | LOG:6613-6618 |
| Nov 19 | DP walk over the drafter lattice (Astra) | better path choice | offline 65,559 blocks: 3.0067 -> 3.0117 accepted drafts per block = +0.16%, "below my +3% gate by 20x" | LOG:7030-7033 |
| Nov 19 | Plain lookup substitution (match >= 16) | copy chains | on the model's own replies the walk gets 5.79 of 7 and the chain 5.82: "no difference"; -1.65% [-6.4, +2.3] steps; replaced by the gated lookup | LOG:7079-7084 |
| Nov 19 | Four replica rows (and the decode pieces in general) | lower busiest-rank expert count | H100 bench: four rows +0.65-0.75% over one row (LOG:6891-6892); judge: one row + JIT norm + sync default predicted -3.6/-3.9/-2.5/-2.0% of a step, observed -0.7/+1.2/-0.5/0%, a 2.5-3.5 sigma miss: "the decode pieces are unproven on the judge" (LOG:6805-6810, LOG:6895-6902); four rows dropped from the candidate (LOG:7058) and predicted +0.8 GB on the other node cluster (LOG:7123) | as cited |
| Nov 19 | Later-turn gate above 16 users | batch 16-user later turns | calibrated scheduler model: gate 18 x0.996, 20 x1.009 at later TTFT 0.62 s (limit 0.69), 22 x1.012 over the limit, 24-32 lose 0.5-5% (16 users) / 1.5-3.4% (32); lockstep -18% at 4 users | LOG:7616-7624 |
| Nov 19 | Consensus gate PL9q27 (two-occurrence lookup consensus) | +0.4% score est. | WITHDRAWN: wrong outputs under stress, 1-13% of sequences at 4 requests (tree-cand27), PL9q29 rewrite 12 of 36,000; root cause a cross-warp race (`tl.load` then `tl.store(-1)` executed by every warp); a barrier fixed it (0 of 72,000); the same race fired in PL9q26 in graph-only mode (6 wrong in 100,000 calls at 32 requests) | LOG:7671-7694; LOG:7724-7738; LOG:7803 (header) |
| Nov 19 | Admission gate retune at 32 users | — | `gate_d2.py`: 14 x1.0037, 16 x1.0021, 20 x0.9954, 24 x0.985, 28 x0.977, 32 x0.966: "at its optimum" | LOG:7951-7952 |
| Nov 19 | First-turn prefix reuse | cache shared prefix | judge already reports cache_hit 0.92; a >= 5,400-token shared prefix would print 0.93: nothing to recover | LOG:7955-7957 |
| Nov 19 | Mixed pass (decode riding prefill passes); row pooling; lanes | +1.0% / +2.2% / +3.1% | need days and kilobytes; 29 B free of 400,000; mixed-pass helper ceiling +1.06% modelled, 15-17 KB, ~3.5 days | LOG:7958; research/b127/mixed-pass/DESIGN.md:18-21 |
| Nov 19 | Flag sweep, wave-sim neighbours | — | no flag change reaches +0.5% (best gate 14-16 +0.14%); chunk 52,416 with three 17,472-row parts +0.24% (never run); four parts -0.8%, two parts -3.6% | LOG:7645-7649 |
| Nov 19 | Richer lookup choosers (likelihood ratio, lattice-plausible chain, logistic, per-request adaptive) | better walk-or-chain choice | each gains only by substituting 4-13x more often: 9-17 of 41 records and 2-6 of 9 turns worse; adaptive at N=12 +0.8 / +0.5 points in-sample | research/ideas.md:1569 |
| Nov 19 | Wide verify on long matches (16 / 32 rows) | more tokens per step | -15.9% steps (16 rows), -22.5% (32 rows) on fresh replies; ~+3% score uniform 16-row, ~+5..7% with per-request lanes: "sized, not buildable in a day" | research/ideas.md:1571 |
| Nov 19 | Re-run the lookup inside the block; reuse discarded target predictions | — | 0.00% / +0.58%; hindsight bound 14 tokens per 1,300: dead | research/ideas.md:1933 |
| Nov 19 | Two replica rows | — | expected +0.07% (0.3 x 0.5% - 0.15 x 0.3% - 1% x 3%): not taken, Astra agrees ("keep one") | research/ideas.md:1934 |
| Nov 19 | SP passes below 4,096 rows | cheaper later-turn passes | fitted SP path at 753 rows 149 ms vs 79 ms replicated: dead with the SP fixed cost | research/ideas.md:1952 |
| Nov 19 | Pooled verify rows across requests (Astra X1) | width at constant rows | replay +3.5% score at equal step time; not built (bytes, days): first item of a next version | LOG:7660-7664; research/ideas.md:1948 |
| Nov 20 | Block length 16 (`--speculative-num-draft-tokens`) with the lookup | fewer verify steps | real weights: 72 v 97 steps (x0.742); judge-rank step cost 16 v 8 rows = 1.30-1.32 (1.22-1.40); 0.742 x 1.31 = 0.97 on copy-heavy turns, ~1.07 on judge-like traffic: "break-even at best" | LOG:7997-8011; research/b130/cost16.txt (header table) |
| Nov 20 | Wider first-turn prefill by flags (73,728-token chunks, 24,576-row parts; Astra R25) | fewer passes | modelled +1.34% (+0.35% if per-part fixed cost is zero), memory +5.23 GB per GPU; own reading +0.2..0.8%; "the class of change that was flagged on Nov 17"; not taken | LOG:8016-8027 |

---

## Part 4. Pieces that were tried and later superseded (not failures on the judge, but out of the final)

- **Host cache tier (HiCache) and its copy-stall fix.** Stock's write-through copied each prefilled token with ~6
  tiny DtoH memcpys: 445,703 copies for one 74K prompt, ~1.6 s of 5.25 s (mem/okc-serving-prefill-kv-findings:14).
  The run-copy backport took a rig 74K TTFT 3.20 -> 2.41 s (mem/okc-serving-prefill-kv-findings:26). Later the tier
  itself was dropped: rig A/B without `--enable-hierarchical-cache` 74K TTFT -2.6%, 12-conversation run -3.9%
  (mem/okc-serving-route-rows-v2:27); nothing reads the host tier back at 32 users (LOG:1697). The backport stayed
  in the patch "unused without the tier" (LOG:5153). Final flags: `--enable-hierarchical-cache` removed
  (judge-39c62dbb.json `serving_flags`).
- **Graph-mode SP (patch-J path)** and **EPLB**: superseded by eager SP and expert lending (rows above).
- **PL9q26 fork gate** replaced by PL9q30 / PL9q31 after the race fired in its kernel
  (LOG:7710; LOG:7803); final = PL9q31 (consensus + barrier), score 2.8166 (LOG:8052-8057).

## Recurring lesson recorded in the log

- Gains measured on our recorded traffic transferred at ~40% to the judge: "third time the local data was more
  favourable than the judge's conversations (lookup drafting, tokenization, now routing)" (LOG:202-207); same for
  rebalancing (LOG:1073-1076) and the lookup (+6% on assistant spans vs the 17.6% fewer steps a 3.0 needed;
  LOG:8063-8065).
