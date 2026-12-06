# OpenKernelChallenge

My code, experiments and research notes from the
[Muse Spark Open Kernel Challenge](https://openkernelchallenge.dev) (Oct 22 – Nov 19, 2026), a competition
to make Meta's Muse Spark Open model run faster on NVIDIA H200 GPUs. It had two tracks, and this repo
holds both: the final code, every version that set a new best, every judge run I could trace, the
research logs, and an archive of everything else I tried.

| Track | Result | Rank |
|---|---|---|
| [Serving](serving/): make SGLang serve the full model faster on 8×H200 | **2.8166x** stock SGLang | **#55** (provisional) |
| Kernels: four decode-path kernels against SGLang's own, on one H200 | **2.3329x** on the decode layer, the problem that sets the overall rank | **#76** overall (final) |

## Serving track (Nov 12 – Nov 19)

**The task.** Make SGLang serve the full Muse Spark Open model (816B parameters, NVFP4 experts) faster
on one node of 8×H200, as a lossless patch to SGLang v0.5.23 plus launch flags. Each scored run
replayed multi-turn agentic coding conversations at 1, 4, 16 and 32 concurrent users and measured
throughput at stock SGLang's per-user speed; the score is the geometric mean of the four ratios. I
had one local H100 and one scored run a day.

**The result.** My final scored run (Nov 20, 03:16 UTC) scored **2.8166x** stock SGLang:

| Concurrent users | 1 | 4 | 16 | 32 |
|---|---|---|---|---|
| Throughput vs stock | 2.923x | 2.763x | 2.831x | 2.753x |

My scored runs, in order: 1.2605x, 1.5883x, 1.8649x, 2.2823x, a crashed run (the server hung), 2.6070x
(its peak GPU memory was over the limit, so I don't count it), 2.5524x, 2.7543x, 2.8166x.

**The rank: #55, provisional.** After the challenge the organisers published every participant's best
serving patch as a pull request whose title carries its score. Mine is
[PR #55](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/55) (the PR number happens to
match the rank). Sorted by those scores, my entry is #55. The final standings come after the
organisers' reruns on held-out conversations and their review, which was still open on Dec 6, 2026.
Every scored run of both tracks is in their
[Hugging Face dataset](https://huggingface.co/datasets/paradigmxyz/muse-spark-open-kernel-challenge);
its rows for my runs match `serving/results/submissions.csv`.

**What made the difference** (`serving/README.md` ranks every gain with its judge numbers):

- My persistent NVFP4 expert kernel in place of SGLang's Marlin chain.
- Sequence-parallel prefill on Hopper (+16.8% at 16 users).
- Pipelined prefill passes whose GPUs exchange rows over CUDA IPC, with expert lending: the busiest
  GPUs lend experts to the idlest for each pass.
- Larger prefill passes of 49,152 tokens in three parts (+7.9%).
- A request-local lookup that proposes draft tokens from the conversation itself (+2.3%; 4.2–4.4
  accepted tokens per verify step).

**How I worked.** A Claude Code lead agent ran the serving work, with Opus subagents for experiments,
audits and research, and GPT-6.2 Astra (through the Codex plugin) as a co-researcher. With no 8-GPU
node available, I built a local rig on the H100: a judge twin that runs one GPU's share of the model
with recorded routing (the routing data itself is not included), and calibrated simulators of the
node. `serving/README.md` reports how well they predicted the judge.

## Kernel track (Oct 22 – Nov 4)

**The task.** Write faster CUDA kernels for pieces of the Muse Spark model's decode path. Each
submission was timed on an H200 inside CUDA graphs, with a cold L2, against SGLang's own kernel,
which is the 1.0x baseline. I worked on four problems in parallel, each driven by its own Claude Code
agent, with a shared H100 for local development.

**The results** (final standings, after the organisers' review on Nov 11):

| Problem | What it is | My entry vs SGLang | Rerun median ³ | Rank |
|---|---|---|---|---|
| [`muse_decode_layer`](muse_decode_layer/) | A whole decoder layer end to end: attention, routed MoE and dense projections. This board sets the overall rank. | 2.3329x ² | 2.3165x | 72 / 1296 |
| [`muse_moe_w4a16`](muse_moe_w4a16/) | Routed experts with 4-bit NVFP4 weights and BF16 activations | 2.5163x | 2.4812x | 56 / 1422 |
| [`muse_attention_decode`](muse_attention_decode/) | Gated attention decode over a paged KV cache, sliding and full windows | 2.8702x | 2.8027x | 35 / 1379 |
| [`muse_bf16_proj`](muse_bf16_proj/) | Dense BF16 projections at small batch (skinny GEMV / GEMM) and the router | 1.6052x | 1.5864x | 49 / 1740 ¹ |

**Overall: #76 in the final top 100.** The overall board follows the `muse_decode_layer` board.

¹ The board still displays an earlier 1.6056x run at rank 49. I withdrew that run, and my entry is
1.6052x.

² At the close my entry was 2.3575x. That run used a third-party attention shortcut that guesses the
sequence length from the page table, so after a rules review I withdrew it on Nov 10. The SPEC-free
2.3329x run is my entry.

³ The organisers reran the top entries of each problem five times and published the results on Nov 28
([`overall.csv` and `reruns/`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/tree/kernels)).
My decode, MoE and attention entries passed all five reruns; the medians are 0.7–2.4% below the board
scores.

Where the run on the board differs from the code I finished with, `final/` holds both:

| Problem | Board entry | Final code at the close |
|---|---|---|
| `muse_decode_layer` | 2.3329x (the 2.3575x entry with the attention shortcut was withdrawn) | same, without the shortcut and with the later verified improvements |
| `muse_moe_w4a16` | 2.5163x. Uses a fast tanh in SiLU on M 33–384 (allowed, below BF16 rounding at the output; see that folder's integrity notes). | 2.4756x. It differs only at d1 and M = 2–4; most of the gap is judge-node variance. |
| `muse_attention_decode` | 2.8702x | the same kernels; a later unscored candidate is also in `final/` |
| `muse_bf16_proj` | 1.6052x | 1.5911x, a clean configuration |

**What made the difference** (each folder's README ranks its gains with measured judge numbers):

- **Decode layer.** A persistent MoE kernel from my MoE work (+16% on its own). A fused single-token
  MoE with routing inside the kernel. 12-bit lossless dense weights, at 0.758x the bytes. Kernels
  chained with programmatic dependent launch (PDL), so each kernel prefetches its weights while the
  previous one finishes.
- **MoE.** One persistent kernel that decodes the NVFP4 weights in registers. That took the score from
  1.08x locally to 1.96x on the judge. Later steps: compact per-batch builds that cut the instruction
  footprint (+13.7% at batch 1), and a wgmma weight path fed by 3-D TMA.
- **Attention.** FP8 `wgmma` for Q·Kᵀ and P·V, with the V transpose done by the producer warps.
  Separate producer warpgroups for gathering and transposing, sized with `setmaxnreg`. One KV head per
  CTA for sliding windows. A one-pass final merge.
- **Projections.** An autotuner over several kernel families. A dedicated router kernel (m = 128:
  12.2 → 6.9 µs). A lossless 12-bit weight format whose rare exceptions travel inside the weight
  stream. cuBLASLt configurations pinned on the H200 for the larger batches.

[`NOTES.md`](NOTES.md) collects the kernel-track findings that apply beyond one problem: H100 vs H200
behaviour, measurement traps such as ptxas dropping unread `wgmma` and cold instruction fetch after an
L2 flush, and the techniques that failed.

**How I worked.**

- **One agent per problem.** Each problem had its own Claude Code session. All four shared one local
  H100 80GB, and an `flock` GPU lock serialised timing runs.
- **A local harness that copies the judge.** [`harness/run.py`](harness/run.py) runs the correctness
  tests, then CUDA-graph replays with a cold L2, paired against SGLang. I used it to screen ideas
  before running them on the judge.
- **The decode layer reuses the component kernels.** Its MoE, attention and projection stages started
  from the best kernels of the other three problems and were then tuned inside the whole layer.

## Local results and the judge

The H100 has 3.35 TB/s of memory bandwidth and the H200 has 4.8 TB/s, so memory-bound gains are larger
on the judge, and some local wins were lost there. Each folder's README records the local-to-judge
correlation I measured. In numbers: 38 serving judge runs, 1,520 kernel-track judge runs across the
four problems, and about 28,600 archived files of other iterations and experiments.

## Repository layout

```
serving/        the serving track
<problem>/      one folder per kernel problem
harness/        my local copy of the kernel judge: run.py (tests + paired CUDA-graph timing), prof.py
NOTES.md        engineering findings shared across the kernel problems (hardware, pitfalls, techniques)

Inside each track folder:
  README.md     write-up: problem, final architecture, time breakdown, what worked, what didn't,
                H100 vs H200, attribution, how to reproduce, integrity notes
  final/        the board entry (and the clean final, where it differs) + FINAL.md
  milestones/   every version that set a new best on the judge, in order, with an index
  kernels/      standalone CUDA / Triton sources (kernel problems)
  rig/          the local rig, judge twin and simulators (serving)
  tools/        my dev, benchmark, validation and profiling scripts
  results/      submissions.csv (every judge run I could trace) and judge outputs of key runs
  notes/        research log, workflow, handoffs, failed ideas
  licenses/     licences and notices of third-party code embedded in my files
  archive/      every other iteration and experiment, as plain files
```

The git history follows the challenge timeline. Each milestone is committed at the time its judge run
scored, each folder gets one summary commit per day of judge runs, and the archive's files are
committed day by day, at the time each day's files were last changed.

## Running the code

- **Serving judge:** a node of 8× H200 running SGLang v0.5.23 (commit `297e54fd`) in the challenge's
  pinned image, serving `meta-models/Muse-Spark-Open-816B-A42B-NVFP4` with the DFlash2 drafter.
- **Kernel judge:** NVIDIA H200, container image `lmsysorg/sglang:dev-muse-spark-open` (torch 2.14,
  CUDA 13, Triton 3.8, FlashInfer 0.7, CUTLASS DSL, TileLang).
- **Local:** one H100 80GB (SM90) running the same images.

The serving patch applies to SGLang at commit `297e54fd`; `serving/README.md` gives the launch flags
and how to reproduce.

The problem statements, reference implementations, test cases, serving rules and official judges
belong to the challenge organisers, so they aren't included here. Each kernel submission is
self-contained: it builds its CUDA at run time with `load_inline` and imports nothing else from this
repo. To run one, put the challenge's problem files (`reference.py`, `checks.py`, `cases.json`,
`baseline.py`, plus `nvfp4.py` where the problem has it) in a folder with it, then:

```bash
python harness/run.py <problem_dir> <problem_dir>/submission.py            # tests + timing
python harness/run.py <problem_dir> <problem_dir>/submission.py --no-bench # tests only
```

## Attribution

The serving patch is a modification of SGLang (Apache-2.0). Some of my files embed third-party
open-source code: public kernels from other participants, under Apache-2.0 (alygg77/okc-muse-spark-kernels,
which builds on vjeux/okc-2026 and follows helper code posted by Matsvei; and
keell0renz/muse-open-kernel-challenge) and MIT (Nathen Fernandes's public muse_bf16_proj entry, used
for comparison probes). Each folder's README names the source of everything I didn't write, and its
`licenses/` folder holds the licences and notices.

## License

[MIT](LICENSE), covering the code I wrote. Third-party code keeps its original licence.
