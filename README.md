# OpenKernelChallenge

Our kernels, serving patches, experiments and research notes from the
[Muse Spark Open Kernel Challenge](https://openkernelchallenge.dev) (Oct 22 – Nov 19, 2026).

The challenge had two tracks.

- **Kernel track (Oct 22 – Nov 4).** Write faster CUDA kernels for pieces of the Muse Spark model's
  decode path. Each submission was timed on an H200 inside CUDA graphs, with a cold L2, against
  SGLang's own kernel, which is the 1.0x baseline. We worked on four problems in parallel, each driven
  by its own Claude Code agent, with a shared H100 for local development.
- **Serving track (Nov 12 – Nov 19).** Make SGLang serve the full Muse Spark Open model faster on an
  8×H200 node, as a lossless patch to SGLang v0.5.23 plus launch flags. Each run was scored by
  throughput at stock SGLang's per-user speed, over multi-turn agentic conversations at 1, 4, 16 and
  32 concurrent users. We had one local H100 and one scored run a day.

This repo holds both tracks: the final code, every version that set a new best, every judge run we
could trace, the research logs, and an archive of everything else we tried.

## Results

### Kernel track (final standings, after the organisers' review on Nov 11)

| Problem | What it is | Our entry vs SGLang | Rerun median ³ | Rank |
|---|---|---|---|---|
| [`muse_decode_layer`](muse_decode_layer/) | A whole decoder layer end to end: attention, routed MoE and dense projections. This board sets the overall rank. | 2.3329x ² | 2.3165x | 72 / 1296 |
| [`muse_moe_w4a16`](muse_moe_w4a16/) | Routed experts with 4-bit NVFP4 weights and BF16 activations | 2.5163x | 2.4812x | 56 / 1422 |
| [`muse_attention_decode`](muse_attention_decode/) | Gated attention decode over a paged KV cache, sliding and full windows | 2.8702x | 2.8027x | 35 / 1379 |
| [`muse_bf16_proj`](muse_bf16_proj/) | Dense BF16 projections at small batch (skinny GEMV / GEMM) and the router | 1.6052x | 1.5864x | 49 / 1740 ¹ |

**Overall: #76 in the final top 100.** The overall board follows the `muse_decode_layer` board.

¹ The board still displays an earlier 1.6056x run at rank 49. We withdrew that run, and our entry
is 1.6052x.

² At the close our entry was 2.3575x. That run used a third-party attention shortcut that guesses the
sequence length from the page table, so after a rules review we withdrew it on Nov 10. The SPEC-free
2.3329x run is our entry.

³ The organisers reran the top entries of each problem five times and published the results on Nov 28
([`overall.csv` and `reruns/`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/tree/kernels)).
Our decode, MoE and attention entries passed all five reruns; the medians are 0.7–2.4% below the board
scores.

Where the run on the board differs from the code we finished with, `final/` holds both:

| Problem | Board entry | Final code at the close |
|---|---|---|
| `muse_decode_layer` | 2.3329x (the 2.3575x entry with the attention shortcut was withdrawn) | same, without the shortcut and with the later verified improvements |
| `muse_moe_w4a16` | 2.5163x. Uses a fast tanh in SiLU on M 33–384 (allowed, below BF16 rounding at the output; see that folder's integrity notes). | 2.4756x. It differs only at d1 and M = 2–4; most of the gap is judge-node variance. |
| `muse_attention_decode` | 2.8702x | the same kernels; a later unscored candidate is also in `final/` |
| `muse_bf16_proj` | 1.6052x | 1.5911x, a clean configuration |

### Serving track

| | Score vs stock SGLang |
|---|---|
| [`serving`](serving/), final scored run (Nov 20, 03:16 UTC) | **2.8166x** (1 user 2.923x, 4 users 2.763x, 16 users 2.831x, 32 users 2.753x) |

Our scored runs, in order: 1.2605x, 1.5883x, 1.8649x, 2.2823x, a crashed run (a hang), 2.6070x
(flagged by the judge for GPU memory over the limit, so we don't count it), 2.5524x, 2.7543x, 2.8166x.
On Nov 28 the organisers published every participant's best serving patch as a pull request whose
title carries its score (ours is [PR #55](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/55)).
By those scores we are **#55 of 356**, provisionally: first place scored 4.494x, 10th 3.703x and 50th
2.906x. The final standings come after the organisers' reruns on held-out conversations and their
review, which was still open on Dec 6. Every scored run of both tracks is in their
[Hugging Face dataset](https://huggingface.co/datasets/paradigmxyz/muse-spark-open-kernel-challenge).

## What made the difference

Each folder's README ranks its gains with measured judge numbers. The largest were:

- **Decode layer.** A persistent MoE kernel from our MoE work (+16% on its own). A fused
  single-token MoE with routing inside the kernel. 12-bit lossless dense weights, at 0.758x the
  bytes. Kernels chained with programmatic dependent launch (PDL), so each kernel prefetches its
  weights while the previous one finishes.
- **MoE.** One persistent kernel that decodes the NVFP4 weights in registers. That took the score
  from 1.08x locally to 1.96x on the judge. Later steps: compact per-batch builds that cut the
  instruction footprint (+13.7% at batch 1), and a wgmma weight path fed by 3-D TMA.
- **Attention.** FP8 `wgmma` for Q·Kᵀ and P·V, with the V transpose done by the producer warps.
  Separate producer warpgroups for gathering and transposing, sized with `setmaxnreg`. One KV head
  per CTA for sliding windows. A one-pass final merge.
- **Projections.** An autotuner over several kernel families. A dedicated router kernel (m = 128:
  12.2 → 6.9 µs). A lossless 12-bit weight format whose rare exceptions travel inside the weight
  stream. cuBLASLt configurations pinned on the H200 for the larger batches.
- **Serving.** Our persistent NVFP4 expert kernel in place of Marlin. Sequence-parallel prefill on
  Hopper (+16.8% at 16 users). Pipelined prefill passes with CUDA-IPC pulls and expert lending
  between GPUs. Larger, three-part prefill passes (+7.9%). A request-local lookup that adds draft
  proposals from the conversation itself (+2.3%, 4.2–4.4 accepted tokens per verify step).

[`NOTES.md`](NOTES.md) collects the kernel-track findings that apply beyond one problem: H100 vs H200
behaviour, measurement traps such as ptxas dropping unread `wgmma` and cold instruction fetch after
an L2 flush, and the techniques that failed.

## How we worked

- **Kernel track: one agent per problem.** Each problem had its own Claude Code session. All four
  shared one local H100 80GB, and an `flock` GPU lock serialised timing runs.
- **A local harness that copies the judge.** [`harness/run.py`](harness/run.py) runs the
  correctness tests, then CUDA-graph replays with a cold L2, paired against SGLang. We used it to
  screen ideas before running them on the judge.
- **The decode layer reuses the component kernels.** Its MoE, attention and projection stages
  started from the best kernels of the other three problems and were then tuned inside the whole
  layer.
- **Serving track: one lead agent with helpers.** A Claude Code lead agent ran the serving work with
  Opus subagents for experiments, audits and research, and GPT-6.2 Astra (through the Codex plugin)
  as a co-researcher. With no 8-GPU node available, it built a local rig on the H100: a judge twin
  that runs one GPU's share of the model with recorded routing (the routing data itself is not
  included), and calibrated simulators of the node. `serving/README.md` reports how well they predicted.
- **Local and judge results differ.** The H100 has 3.35 TB/s of memory bandwidth and the H200 has
  4.8 TB/s, so memory-bound gains are larger on the judge, and some local wins lost there. Each
  folder's README records the local-to-judge correlation we measured.
- **In numbers:** 1,520 kernel-track judge runs across the four problems, 38 serving runs, and about
  28,600 archived files of other iterations and experiments.

## Repository layout

```
harness/        our local copy of the kernel judge: run.py (tests + paired CUDA-graph timing), prof.py
NOTES.md        engineering findings shared across the kernel problems (hardware, pitfalls, techniques)
<problem>/      one folder per kernel problem, and serving/ for the serving track
  README.md     write-up: problem, final architecture, time breakdown, what worked, what didn't,
                H100 vs H200, attribution, how to reproduce, integrity notes
  final/        the board entry (and the clean final, where it differs) + FINAL.md
  milestones/   every version that set a new best on the judge, in order, with an index
  kernels/      standalone CUDA / Triton sources (kernel problems)
  rig/          the local rig, judge twin and simulators (serving)
  tools/        our dev, benchmark, validation and profiling scripts
  results/      submissions.csv (every judge run we could trace) and judge outputs of key runs
  notes/        research log, workflow, handoffs, failed ideas
  licenses/     licences and notices of third-party code embedded in our files
  archive/      every other iteration and experiment, as plain files
```

The git history follows the challenge timeline. Each milestone is committed at the time its judge
run scored, each folder gets one summary commit per day of judge runs, and the archive's files are
committed day by day, at the time each day's files were last changed.

## Running the code

- **Kernel judge:** NVIDIA H200, container image `lmsysorg/sglang:dev-muse-spark-open` (torch 2.14,
  CUDA 13, Triton 3.8, FlashInfer 0.7, CUTLASS DSL, TileLang).
- **Serving judge:** a node of 8× H200 running SGLang v0.5.23 (commit `297e54fd`) in the challenge's
  pinned image, serving `meta-models/Muse-Spark-Open-816B-A42B-NVFP4` with the DFlash2 drafter.
- **Local:** one H100 80GB (SM90) running the same images.

The problem statements, reference implementations, test cases, serving rules and official judges
belong to the challenge organisers, so they aren't included here. Each kernel submission is
self-contained: it builds its CUDA at run time with `load_inline` and imports nothing else from this
repo. To run one, put the challenge's problem files (`reference.py`, `checks.py`, `cases.json`,
`baseline.py`, plus `nvfp4.py` where the problem has it) in a folder with it, then:

```bash
python harness/run.py <problem_dir> <problem_dir>/submission.py            # tests + timing
python harness/run.py <problem_dir> <problem_dir>/submission.py --no-bench # tests only
```

The serving patch applies to SGLang at commit `297e54fd`; `serving/README.md` gives the launch
flags and how to reproduce.

## Attribution

Some of our files embed third-party open-source code: public kernels from other participants,
under Apache-2.0 (alygg77/okc-muse-spark-kernels, which builds on vjeux/okc-2026 and follows helper
code posted by Matsvei; and keell0renz/muse-open-kernel-challenge) and MIT (Nathen Fernandes's public
muse_bf16_proj entry, used for comparison probes). The serving patch is a modification of SGLang
(Apache-2.0). Each folder's README names the source of everything we didn't write, and its
`licenses/` folder holds the licences and notices.

## License

[MIT](LICENSE), covering the code we wrote. Third-party code keeps its original licence.
