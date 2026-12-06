# serving: Muse Spark Open on 8xH200, a patch to SGLang

## 1. The problem

The serving track of the Open Kernel Challenge (Nov 12-20, 2026) asked for a patch to SGLang v0.5.23 (commit
`297e54fd`) that makes it serve Meta's Muse Spark Open faster on one node of eight H200s. Muse Spark Open is a
62-layer mixture-of-experts model (816B parameters, 42B active; 256 experts per layer, 8 routed per token) with
NVFP4 expert weights. The judge runs it tensor-parallel and expert-parallel over the eight GPUs (TP8 / EP8, so
each GPU owns 32 experts per layer), greedy, with the DFlash2 block drafter: each decode step the drafter proposes
7 tokens and the target model verifies the block of 8 in one pass.

The workload is multi-turn agentic coding conversations: 13 turns, a first prompt of 74,160 tokens, 753 new prompt
tokens per later turn, replies of varied length with a mean of 220 tokens. It is replayed at 1, 4, 16 and 32
concurrent users. At each load the score is our throughput at stock's per-user speed, divided by stock's throughput
on the same node; the final score is the geometric mean over the four loads, so stock is 1.00.

The rules, in short: the patch must be lossless (no lower precision, approximation or skipped work beyond stock's),
outputs must agree with stock's, GPU memory may exceed stock's by at most 2 GB per GPU at peak, time to first token
may be at most twice stock's at each load, the patch may touch only source and JSON under `python/sglang/` and be at
most 400 KB, and it has to read like a pull request, with nothing special-cased to the challenge's workload or load
levels. Launch flags may be changed except a fixed list. The judge gave one scored run and three one-load check
runs per day.

We had one H100 to develop on. The full model does not fit on it, so the real workload never ran locally at speed
or on eight ranks; section 7 describes what stood in for that and how well it predicted the judge.

## 2. Final result

**2.8166x** stock (job `39c62dbb47e042c8`, Nov 20 03:16:29 UTC), with `final/patch-PL9q31.diff` and the flags in
`final/flags.txt`. Per load: 2.9228 / 2.7626 / 2.8311 / 2.7532 at 1 / 4 / 16 / 32 users. Judge passed, memory 6.8 GB
under stock, agreement with stock 0.95 on first turns and 0.97 on later turns. Details in `final/FINAL.md`.

After the track the organisers published each participant's best serving patch as a pull request, ours as
[PR #55](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/55) ("shouryamaanjain · score 2.817"),
and every scored run of both tracks as a
[Hugging Face dataset](https://huggingface.co/datasets/paradigmxyz/muse-spark-open-kernel-challenge). Sorted by
score, that puts this entry **#55 of 356**. The rank is provisional: as of Dec 6, 2026 the organisers are still
reviewing the submissions and have not announced final standings. The PR's 38 files are byte-identical to
`final/patch-PL9q31.diff` applied to the base, and the dataset's rows for our eight scored runs with a score match
`results/submissions.csv` (job ids, times, scores, per-load ratios and patch sha256).

Every scored run, in order (38 judge runs in all: 10 scored, 28 checks; `results/submissions.csv`):

| UTC | job | patch | score | per load 1 / 4 / 16 / 32 | memory vs stock | what was new |
|---|---|---|---|---|---|---|
| Nov 12 19:57:29 | `546c0c4b` | patch-moe2 | 1.2605 | 1.324 / 1.264 / 1.255 / 1.203 | -0.1 GB | our persistent NVFP4 experts kernel in place of the Marlin chain |
| Nov 13 02:45:22 | `3a88d2c6` | patch-B | 1.5883 | 1.649 / 1.569 / 1.568 / 1.568 | -0.2 | host-cache write-back in runs, column-split projections, sliding-window pool share 0.15 |
| Nov 14 08:25:52 | `fe6bf0cd` | patch-E | 1.8649 | 1.888 / 1.823 / 1.905 / 1.845 | -10.1 | sequence-parallel prefill for our MoE runner |
| Nov 15 04:29:34 | `724b81b5` | patch-M | 2.2823 | 2.374 / 2.204 / 2.309 / 2.246 | -9.3 | fused verify attention, route-row expert launches, split draft fc, admission gate |
| Nov 16 03:29:36 | `da946602` | patch-U | crashed | - | - | pipelined collectives, expert lending, replicated o_proj: the server hung in the full run |
| Nov 17 03:13:22 | `e9e77289` | patch-PL5 | 2.6070 | 2.636 / 2.529 / 2.670 / 2.596 | **+13.5** | pipelined prefill passes pulled over CUDA IPC: passed by the judge but over the memory rule |
| Nov 18 03:00:33 | `04114142` | patch-PL9q1 | 2.5524 | 2.579 / 2.449 / 2.628 / 2.557 | -6.8 | the same with a per-pass memory bound, no host KV tier |
| Nov 19 02:48:28 | `8fe555e7` | patch-PL9q12 | 2.7543 | 2.798 / 2.630 / 2.848 / 2.746 | -7.9 | 49,152-token prefill passes in three parts, small decode pieces |
| Nov 19 03:38:55 | `9c8a69be` | patch-PL9q12 | duplicate | - | - | an exact resend; the judge does not rerun one |
| Nov 20 03:16:29 | `39c62dbb` | patch-PL9q31 | **2.8166** | 2.923 / 2.763 / 2.831 / 2.753 | -6.8 | request-local lookup in the drafter |

`milestones/` holds the patch of each run that set a new best inside every rule (seven), and lists the three that
did not count: the crash, the memory-flagged run and the duplicate.

## 3. Architecture of the final patch

The patch is 399,971 bytes (the limit is 400,000) over 38 files, 14 of them new. By area:

**MoE experts.** One persistent CUDA kernel per rank runs that rank's 32 NVFP4 experts for a whole batch, in place
of stock's Marlin chain (`kernels/jit/csrc/muse_spark/nvfp4_experts*.cuh`). It is our kernel-track MoE kernel
moved into SGLang's JIT kernel framework. Routes are laid out one per row and launched in blocks of up to 20,480
rows, so a rank usually runs its share of a 16,384-token part in one launch (two on the busiest rank), where our first
version took 16 launches of 1,024 tokens. Other model shapes keep the stock path.

**Prefill.** Stock runs every prefill pass with each rank holding all tokens between the tensor-parallel GEMMs.
The patch ports SGLang's sequence-parallel mode (so far only for other MoE runners) to this runner: between a
row-parallel reduce and the next column-parallel GEMM each rank keeps one eighth of the tokens, so the replicated
norms and projections shrink eightfold (`srt/layers/layernorm_sp.py`). On top of that:
- passes longer than one part run as parts of 16,384 tokens whose layers take turns, so one part's exchanges are in
  flight while another computes (`srt/layers/layernorm_sp_pipeline.py`);
- the parts exchange rows as copies over CUDA IPC, ordered by interprocess events, instead of NCCL collectives;
- per layer, the ranks with the most routed experts lend packed experts (28 MB each) to the least loaded ranks,
  which read the weights over CUDA IPC and take over those routes for that pass
  (`srt/layers/muse_spark/muse_spark_expert_lending.py`, `expert_lending.cuh`). Every route is still computed once;
- a bound on the allocator cache per pass keeps peak memory from growing over a long run (the Nov 17 lesson).
Sequence-parallel passes run eagerly; passes under 4,096 tokens stay on stock's replicated path, inside prefill CUDA
graphs up to 2,048 tokens and eager above.

**Decode.** A fused kernel does QK-norm, the FP8 KV write, attention and the output gate for one 8-token verify
block (`verify_attention.cuh`, from our kernel-track attention kernel). A JIT RMSNorm repeats torch's operation
order for up to 1,536 rows. The DFlash context projection is split over the ranks and gathered. Each rank can hold
copies of a few popular experts of other ranks ("replica rows") and take over their routes in small passes. The
per-step broadcast of the greedy accept decision from rank 0 is off by default (`SGLANG_SPEC_TP_SYNC` "rng"),
because every rank computes it from the same gathered data.

**Drafter lookup (the last addition).** Each request keeps a ring of its own tokens on the GPU. Inside the draft
CUDA graph one kernel searches the ring for the longest earlier occurrence of the current suffix and another
replaces the drafter's 7 proposals with the text that followed it, when one of two gates allows it (a long match
with an unsure drafter, or a match plus shared picks of 5 or more tokens where the drafter's pick at the first
differing token is unsure, with the cutoff moved by whether a second occurrence agrees). Proposals only: the target
verifies each one, so an emitted token is always the target's own greedy pick. `final/FINAL.md` has the gates'
constants.

**Runtime hygiene.** Our kernels are compiled and peers mapped at load time, the routing and norm kernels and the
collectives are warmed there, CUDA modules load eagerly under sequence-parallel prefill, Python garbage collection
is also disabled during graph capture (stock only freezes it), and a request with a list of token ids skips a slow
validation path on `/generate`.

**Flags** (on top of the judge's own launch line):

| flag | effect |
|---|---|
| `--enable-layernorm-sp` | sequence-parallel prefill |
| `--layernorm-sp-pipeline-part-tokens 16384`, `--layernorm-sp-pipeline-pull` | parts of 16,384 tokens, exchanged over CUDA IPC |
| `--chunked-prefill-size 49152`, `--max-prefill-tokens 49152` | prefill passes of up to three parts (stock: 16,384) |
| `--layernorm-sp-lend-experts` | expert lending in passes of 5,120 tokens or more |
| `--layernorm-sp-expert-replicas 1` | one replica row per rank and layer |
| `--cuda-graph-max-bs-prefill 2048` | prefill CUDA graphs only up to 2,048 tokens (larger passes run eagerly) |
| `--mem-fraction-static 0.7406` | a smaller KV pool (stock 0.85), which leaves room for the eager passes |
| `--swa-full-tokens-ratio 0.15` | sliding-window KV tokens as a fraction of full-attention tokens (stock falls back to 0.8) |
| `--min-free-slots-delay 12` | later turns wait until 12 request slots are free, so their prefill is batched |
| `--no enable-hierarchical-cache` | drops the host KV tier, whose write-through nothing read back at our pool size |

## 4. Where the time goes

Score weights. The four ratios read our own throughput curve at stock's per-user speed. With our numbers, the
16- and 32-user ratios both read our 32-user throughput, the 4-user ratio reads mostly our 16-user point and the
1-user ratio mostly our 4-user point. In log terms the score weighs our 1 / 4 / 16 / 32-user throughput about
0.06 / 0.27 / 0.18 / 0.50.

Time shares per load (our calibrated scheduler model, Nov 17 costs):

| users | first-turn prefill | later-turn prefill | decode |
|---|---|---|---|
| 1 | 25% | 8% | 60% |
| 4 | 33% | 14% | 52% |
| 16 | 50% | 19% | 30% |
| 32 | 60% | 12% | 27% |

- **First-turn prefill.** At 32 users the 32 first prompts (2.37M tokens) take about 65 s (stock: about 185 s).
  Per layer and 16,384-token chunk on one rank the expert kernel is the largest part, collectives and exchanges
  next. On the H100 this work runs at the 700 W power cap above about 70% duty (a GEMM that takes 2.95 ms at 50%
  duty takes 3.24 ms at 100%); if the H200 behaves the same, that puts an energy floor of about 43 s under that wave.
- **Decode.** A verify step at one request costs about 11 ms on the judge: 62 layers of about 180 us, most of it
  latency rather than arithmetic (four small collectives 56 us, the slowest rank's experts 57, projections and
  router about 30, attention 11, glue 20). Each further request adds about 0.8 ms. The drafter's proposals are
  accepted at about 4.1 tokens per step on the judge's traffic (the judge reports only the mean). On our
  real-weights turns the distribution was bimodal: a step mostly either failed early or took the whole block.
- **Later-turn prefill.** A 753-token pass costs about 84 ms on a judge rank with no dominant term (expert weight
  reads 11.5, GEMMs 19, attention 13, norms 5, collectives 6, host 4-7, about 20 unexplained), about three to four
  times the per-token cost of a large prefill pass. At 4 and 16 users these passes interrupt the running decoders.

Run-to-run noise on the judge is about 1% in throughput at a load, and more at 1 user whenever numerics change,
because acceptance moves.

## 5. What worked, ranked by measured gain

Numbers are from the judge unless marked; pieces that landed in the same run are split as our log attributed them.
`notes/summary/gains.md` has the sources line by line.

| # | piece | measured |
|---|---|---|
| 1 | Persistent NVFP4 experts kernel, later with route-row launches | +12.9% at 16 users in its first check; first scored run 1.2605; patch-M's expert-kernel work (route rows, packing release) cut the 32-user first wave by 17.5% |
| 2 | Host-cache write-back in runs, column-split projections, sliding-window pool share 0.15 | scored 1.2605 -> 1.5883 (+26%), not separated on the judge |
| 3 | Sequence-parallel prefill for our runner | +16.8% at 16 users in a check; scored 1.5883 -> 1.8649 |
| 4 | Pipelined passes with CUDA-IPC pulls | x1.108 at 32 users in a check (together with the second lending version and the one-launch layout; not separated); first rule-compliant scored version 2.5524 (+11.8% over 2.2823, with lending) |
| 5 | Passes of 49,152 tokens in three parts, with PL9q12's other prefill pieces | scored 2.5524 -> 2.7543 (+7.9%), all of it first-turn prefill; the layout and the patch's pieces are not separated |
| 6 | Expert lending | +6.4% at 32 users in a check |
| 7 | Admission gate for later turns (`min-free-slots-delay 12`) | about +5-8% at 32 users (inside a +21% check with patch-M) |
| 8 | Request-local lookup in the drafter | scored 2.7543 -> 2.8166 (+2.3%); tokens per verify step 4.1 / 3.9 / 4.0 / 4.1 -> 4.2 / 4.2 / 4.3 / 4.4 |
| 9 | Fused verify attention, split draft fc | decode p50 at 1 user 320 -> 385 tok/s in the 1.8649 -> 2.2823 run, together with the experts kernel; H100 bench: 1.1 to 3.4 ms per verify step |
| 10 | Smaller KV pool fraction | an enabler: the eager passes read +8.4 GB over stock without it, -10.1 with it |
| 11 | Dropping the host KV tier | H100 rig: first-turn TTFT -2.6%; never isolated on the judge |
| 12 | Sync default "rng", JIT RMSNorm, one replica row | benches said 2 to 4% of a decode step; nothing measurable on the judge |

## 6. What did not work

`notes/summary/failures.md` lists 56 dropped ideas with the measurement that ended each. The ones that cost or
taught the most:

- **Two scored runs were lost** (section 10): a hang on Nov 16 and a memory reading over the rule on Nov 17.
- **Static expert placement** fitted on recorded routing: +2.2% at 16 users on the judge against a predicted 5-8%,
  and the fit was specific to coding prompts, so it was dropped as workload-specific. An online rebalancer gave
  +1.2% for 2.2 GB. Gains fitted on our recorded routing transferred at about a third; expert lending, which uses
  each pass's own routing, replaced both.
- **Sequence-parallel collectives inside prefill CUDA graphs**: the first attempt ran into the judge's time limit,
  the second measured -0.1%. An eager chunk loses nothing to Python; it is GPU-bound.
- **Pipelining NCCL collectives on a side stream**: no gain on the judge (-0.7%), most likely because a GEMM running
  beside a collective slows by 1.2 to 1.85x (measured on the rig), which eats the overlap. Pulling rows over CUDA
  IPC is what worked.
- **Caches on the request path** (tokenization, chat template): no effect; from the later-turn TTFT, the harness
  evidently sends token ids.
- **Decode-side kernel work late in the week** (replica rows, JIT norm, dropped broadcast): real in H100 benches,
  not visible in the judge's decode step.
- **Harder batching of later turns**: gates of 20 and up lose at 32 users in the calibrated model, because the
  decode batch shrinks faster than the prefill saving grows; at 16 users a gate of 20 gains under 1%, and only at
  the edge of the TTFT limit.
- **Longer draft blocks.** Tried twice. On Nov 12 with a simple n-gram lookup: more tokens per step but slower
  overall. On Nov 20 with the final lookup, on real weights: 16-token blocks cut verify steps by 26% (24 v 32,
  29 v 34, 19 v 31 on three turns), but a 16-row step is modelled at 1.31x on a judge rank, mostly because our fused
  verify attention handles exactly 8 rows and more experts are touched per rank. Break-even at best (0.97 on our
  copy-heavy turns, about 1.07 on judge-like traffic), so not submitted. This is the clearest next step: a 16-row
  verify kernel, or longer blocks only for rows where the lookup has a long match.
- **A race in the lookup's first builds.** In Triton a scalar load runs in every warp of a block; our apply kernel
  loaded a cell and then cleared it, so a slow warp could read the cleared value and leave its row unsubstituted on
  one rank only. Two audits read past it. One of our unit tests failed once in six runs, stress tests then
  characterised it (6 wrong results in 100,000 graph replays in one build, 1 to 13% of stress sequences in
  another), our co-researcher model named the mechanism, and a barrier between the load and the store closed it.
- **Sized but not built** for lack of days and bytes: verifying past 8 tokens where the lookup's match is long
  (about +3%), sharing verify rows across requests (about +2%), prefill riding the decode step (about +1%).

## 7. Local rig, judge twin and simulators, and how well they predicted

One H100 80 GB against a node of eight H200s. `notes/summary/rig.md` lists every prediction we registered beside
the judge's number (56 pairs). What we had:

- **Single-rank models with one judge rank's shapes** (16 query heads, 2 KV heads, 32 local experts). Per-kernel
  times are valid; whole-step composition is not.
- **Multi-rank dummy models on the one GPU** (4 ranks time-slicing). Functional tests only: wall times came in
  discrete 1x / 2x / 3x levels and misled us three times before we stopped reading them. Dummy weights make the
  experts output zeros, so anything touching expert values needed a real-format variant.
- **A paged real-weights server** (`rig/real/`): the real model on one GPU with experts paged from disk, about 7
  minutes per turn. It gave exactness checks, real drafter outputs for offline replay, and the only real
  acceptance numbers.
- **A "judge twin"** mode that times each rank's segment alone on the GPU, combined with collective costs measured
  from the judge's startup logs.
- **A scheduler simulator** calibrated on judge runs, and an exact model of the score (`tools/`).
- **A memory calibration** that replays a recorded allocation trace at the judge's sizes.

How they did:

| instrument | right | wrong |
|---|---|---|
| score model | reproduces a board score within 0.2% from its rungs | - |
| scheduler simulator | 16-user rung within 1%; admission gate optimum; time shares (predicted +2.5 / +3.3 / +5 / +6% for a 10% shorter first wave, got +3.9 / +3.0 / +5.6 / +7.9%) | low loads (1 user modelled at 0.66 of the judge) |
| pipeline timeline model | unpipelined passes | pipelined passes: predicted 6.7-6.9 ms per layer-chunk, judge 8.5-9.0; about a quarter of each pass is not compute and was never explained |
| memory calibration | fresh one-load checks within about 1.7 GB | the growth over a full ladder: +1.4 GB in a check, +13.5 in the scored run |
| kernel benches, prefill | the experts kernel and lending transferred in full | - |
| kernel benches, decode | - | 2 to 4% predicted for the last decode pieces, none seen |
| recorded routing and text | mechanisms and exactness | fitted gains transferred at about a third; our text was friendlier to the lookup than the judge's |
| final forecast | 2.79 to 2.81 registered, 2.8166 scored; the three checks projected 2.79 | - |

H100 against H200: memory-bound kernels scale by about 0.7 (3.35 against 4.8 TB/s; we used x0.72 for the expert
operation), so that operation is about 9.1 us per touched expert locally and an estimated 6.4-7.0 us on the H200.
Collectives could only be measured on the judge (through timing lines our build printed at startup): a 32 MiB
all-gather takes 0.76 ms and a 128 MiB CUDA-IPC pull from each peer 2.7 ms. The power-cap behaviour was measured on
the H100 only.

## 8. Third-party code and attribution

- **SGLang** is Apache-2.0; the patch is a modification of it. Two pieces follow upstream SGLang pull requests that
  were not in the pinned commit: #45015 (column-split pre- and post-expert projections on Hopper) and #45895 (the
  DFlash context projection split over the ranks). The changed sync default has upstream precedent in #48111.
- **The two large kernels are our own**, moved from our kernel-track entries: the experts kernel from
  `muse_moe_w4a16/kernels/moe_persistent.cu`, the verify attention from `muse_attention_decode`.
- **One small overlap to disclose.** We compared the patch's added lines with the two participants' repositories we
  had cloned and the two MIT repositories below (`tools/export/third_party_compare.py`). Of the 125 small helper
  functions the patch adds, five one-line wrappers of an intrinsic or a PTX instruction (`bmul2l`, `bmul2h`,
  `smem_u32`, `wg_commit`, `wg_fence`; 798 characters in all) are identical, up to whitespace, to helpers in
  alygg77/okc-muse-spark-kernels (Apache-2.0, which retains portions Copyright vjeux, vjeux/okc-2026, and helpers
  following Matsvei's posted code), and 18 more such wrappers (`mbar_*`, `cp_async*`, `wg_wait`, ...) share a name
  with a different body. They came with our kernel-track kernels, which were developed beside that code.
  `licenses/` therefore holds the Apache-2.0 text and alygg77's NOTICE, as in `muse_moe_w4a16`. The comparison found
  no other shared code.
- **Arithmetic reproduced, not code.** The JIT RMSNorm repeats the operation order of PyTorch's fused layer-norm
  kernel; the verify attention keeps FlashAttention-3's rounding points.
- **Not included in this folder:** clones of facebookresearch/sgl-muse-mega and z-lab/dflash (both MIT; read for
  ideas, no code taken), upstream pull-request dumps, downloaded reference sources, and the SGLang trees. The files
  under `rig/kt/` in the archive are copies of our kernel-track MoE submission, which embeds the Apache-2.0 kernel
  named above with its notices.

## 9. How to reproduce

1. Check out SGLang at `297e54fd` (v0.5.23) and apply the patch: `git apply final/patch-PL9q31.diff`.
2. In the judge's image (`lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`)
   install it with `pip install -e sglang/python --no-deps`.
3. Start the server on 8xH200 with the organisers' launch line (model `meta-models/Muse-Spark-Open-816B-A42B-NVFP4`,
   drafter `RadixArk/Muse-Spark-Open-DFlash2`, `--tp-size 8 --ep-size 8`, DFlash with 8 draft tokens) changed by
   the flags in `final/flags.txt`.
4. Load: SGLang's own `bench_serving` with the agentic trace dataset is the public analogue of the judge's harness.

Locally, `rig/launch.sh` starts the rig server (number of ranks, number of layers, a source tree), `rig/real/`
the paged real-weights server, `rig/tests/` holds the functional ladder and the twin runs, and `tools/` the score
model, the simulators, the benches and the lookup's tests and stress harnesses. `tools/export/` built this folder.

## 10. Integrity notes

- **Nov 16, the hang** (job `da946602`). The patch had passed a 32-user check that night; in the full run the
  judge's scheduler watchdog stopped the server with no exception and no rung reported. From the timing, the hang
  began after the 1-user rung, probably inside the 4-user rung. We never established the cause and could not
  reproduce it on four local ranks. The best lead was CUDA's lazy kernel loading serialising against running
  kernels; from the next patch on our kernels are compiled and the routing and norm kernels and the collectives
  warmed at load time, CUDA modules load eagerly, and every later scored run completed. From then on we also checked
  loads other than 32 users before scoring: on Nov 17 on the base tree (the scored patch itself only at 32 users),
  and from Nov 18 on the submitted tree at three loads.
- **Nov 17, the memory reading** (job `e9e77289`). The judge passed and scored it (2.6070), but its peak memory was
  13.5 GB over stock against the +2 GB rule; the same patch and flags had read +1.4 GB in a one-load check. The
  allocator's cache grew with the variety of pass sizes over the full ladder. We did not count that run as a best
  and built the next patch around a per-pass bound (-6.8 GB the next day). It is listed with the judge's own
  verdict in `results/submissions.csv`. The organisers' published dataset also lists it among our scored runs, with
  that score and no memory column; our best (2.8166, the run in PR #55) does not depend on it.
- **Audits.** 28 read-only audits against the rules (26 written by fresh agents, two recorded only in the log),
  plus reviews by a second model before the last runs; none returned a blocker (`notes/audits/`,
  `notes/summary/integrity.md`). They missed the lookup race above. Their findings that still apply to the final
  patch:
  - *Lending adds in BF16.* A rank that borrows experts adds their rounded BF16 output to its own BF16 partial sum:
    one more BF16 rounding than stock's single FP32-accumulated sum per rank. Same format, every route computed
    once, but not bit-identical to stock.
  - *Verify attention is not bit-identical in its probabilities.* It quantizes them to FP8 as stock's FA3 path
    does, with a different scaling group, so single values can round differently. Our notes twice described this
    too favourably ("never coarser", "fewer underflows"); the accurate statement is: same format and rounding, same
    relative error bound in the normal range, not bit-identical. The kernel is written to keep queries and new KV
    rows bit-identical to stock's chain; that was not tested separately.
  - *The sync default applies to every model*, not only this one. It is safe for greedy decoding by construction,
    and on four local ranks every rank's decision matched rank 0's in every call, but it was never measured on
    eight real ranks, and with it nothing would repair a rank that computed a different proposal.
  - *Several changes are on without a flag*: the experts kernel, the verify attention, the split draft fc, the
    lookup, the sync default, the Hopper column-split projections, the JIT RMSNorm, the routing JIT kernel, and the
    capture and warm-up hygiene. The lookup's token ring is allocated outside
    SGLang's memory planner (17 MB per rank at the judge's 32 requests, 1-2 GB at SGLang's default request cap).
- **What a strict reader could call tuned to the workload.** Nothing in the patch reads the load level, the prompt
  or the judge. But the lookup's gate constants were chosen on recordings of traffic shaped like the judge's
  (their neighbourhood is flat, and they cannot change an emitted token); several row and token thresholds were
  measured on this model's pass sizes; and the flags are tuned for this deployment, as the rules allow. The
  admission gate only acts near the server's request cap, which here means at 32 users.
- **Kept out on purpose:** a piece that skipped unread work in the last layer (it would have been skipped work
  beyond stock's), and the fitted expert placement.
- **Agreement with stock** is statistical for every build we ran, including the build that only fixed a block size
  (0.17): free-running replies match stock's stored replies for about 15% of their length on average (0.11 to 0.21
  over our runs), because greedy decoding diverges at near-ties under any change of numerics. The judge's
  teacher-forced agreement (0.95 to 0.97) and KL gates were unchanged from our first run to our last.

## Folder map

- `final/`: the final patch, its flags, `FINAL.md`.
- `milestones/`: the patch of each scored run that set a new best, and the table of all scored runs.
- `results/`: `submissions.csv` (every judge run) and the judge's result files.
- `rig/`: the local rig (launchers, shims, the paged real-weights server, tests).
- `tools/`: analysis, the score model and simulators, benches, patch builders, the lookup's tests and stress
  harnesses, the script that built this folder.
- `notes/`: the research log (`RESEARCH_LOG.md`), intel and idea files, deep-research reports, the co-researcher
  threads (`astra/`), audits, topic notes kept between sessions (`handoffs/`), the fact sheets behind this README
  (`summary/`), and the two instruction files. Other teams' scores and placings are removed from the deep-research
  report on public kernel-track solutions and from four lines elsewhere, and three handles from two lines. The
  instruction files are as used, less three lines that referred to another participant's public method, which the
  owner took out for publication.
- `licenses/`: Apache-2.0 and the NOTICE for the helper functions named in section 8.
- `archive/`: everything else of ours as plain files: the other patches, the numbered experiment folders
  (`research/bNN/`) and the rig's small logs. `archive/README.md` lists what was left out.

Some exported files differ in content from their sources, never in modification time: the redactions above, an
account id in one log, the token ids and reply excerpts of recorded workload turns in a few result files and logs,
the progress lines of the judge's text summaries, the start and finish times in the judge's result JSONs, the tool-log
lines in the co-researcher's transcripts, the line numbers the fact sheets cite in the research log (renumbered to the
exported log), and the passages of the notes that only concerned the logistics of the judge runs rather than the
research. `tools/export/CONTENT_CHANGES.txt` lists each file. In the names of 312 memory-replay logs a `:` is written `_`.
