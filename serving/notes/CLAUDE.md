# AGENTS.md

## You are tasked to work on serving track of openkernelchallenge.dev

## Limits and hardware

- **Judge runs:** 1 scored run (`okc serve submit`) and 3 check runs (`okc serve check`, unscored, one load level,
  chosen with `--users 1|4|16|32`) per day, resetting at 00:00 UTC.
  - The track runs Nov 12, 9 am PT to Nov 19, 11:59 pm PT, so that's 9 scored runs and 27 check runs in total.
  - Unused runs are lost at the reset, and runs can queue for a node. Check `okc serve status` for the runs left.
- **Local hardware:** one H100 80GB. We can't rent any other hardware, so there's no H200 and no 8-GPU node.

So be frugally innovative and resourceful. Get the most out of the single H100 and out of every judge run. Make
sure each check or submit tests a clear idea that you have already validated locally as far as you can.

## Keep finding compute multipliers

Don't stay idle. Keep researching, experimenting and finding compute multipliers. Ideas can come from:

- good sources and research publications, for example:
  - https://arxiv.org
  - https://www.lmsys.org/blog
  - https://www.wafer.ai/blog
  - https://www.baseten.co/blog/category/model-performance
  - https://labs.baseten.co/articles
  - https://modal.com/blog?category=Research
  - https://www.liquid.ai/news/research
  - https://github.com/sgl-project/sglang/pulls: upstream speedups merged after our pinned base, to backport
  - https://github.com/z-lab/dflash
  - https://github.com/facebookresearch/sgl-muse-mega: a megakernel for this exact model (GB300, batch 1, MIT)
  - https://github.com/NVIDIA/TensorRT-LLM/tree/main/docs/source/blogs: MoE, speculative-decoding and decode
    write-ups on H100/H200
  - kernel-level techniques:
    - https://hazyresearch.stanford.edu/blog
    - https://github.com/mirage-project/mirage
    - https://research.colfax-intl.com
    - https://tridao.me/blog/
  - finding papers faster:
    - https://huggingface.co/papers
    - https://www.alphaxiv.org
    - https://mlsys.org
- stacking or mixing existing research
- stacking or mixing it with something of your own
- something entirely your own

Anything that gets us the best and the largest number of compute multipliers works.

- Rank work by the score you would gain if each part reached its floor, not by intuition.
- Bound every idea before building it. A cheap probe that removes the phase the idea would shrink shows the most it
  can gain.
- Keep every verified win, however small, and stack them.

## Before every scored submit

A scored run is lost if it crashes, and flagged if it breaks a rule. Before each one:

- **Check the exact patch and flags** you will submit, at every load your change can affect (`--users 1|4|16|32`),
  not just one. On Nov 16 a run that had passed a check at 32 users hung in the full run.
- **Memory:** the limit is stock + 2 GB per GPU at the peak of the full run. A check's reading is not that peak. On
  Nov 17 a check read +1.4 GB, and the full run with the same settings read +13.5 GB and was flagged. Account for
  every buffer you add (expert lending, pull buffers, larger prefill chunks) and keep a wide margin.
- **Audit:** have a fresh subagent read the full diff and flags against `RULES.md` before you submit. It should
  check:
  - lossless: no approximation or lower precision beyond stock
  - no special-casing of the workload or the load levels
  - hang risks: collectives, waits on other ranks
  - state kept between calls
  - memory
- **Judge noise:** a judge run is one noisy draw. Submit stacks of verified wins, not single small pieces, and keep
  the last good patch and flags ready as a fallback.

## Subagents

Use only the Opus 5.5 model (`claude-opus-5-5`) for subagents. Use subagents only as helping hands, for side
tasks such as running experiments, searching or checking. You do the main research and thinking yourself.

Keep one read-only idea subagent running alongside the research subagent. It reads only our own material
(profiles, research logs, judge results, `research/intel.md`, `research/deep/`) and never builds, edits code,
uses the GPU or runs checks. Each round it appends its top 3 ideas to `research/ideas.md`, each with a falsifiable
hypothesis, the expected score gain with its arithmetic, and the cheapest test that would kill it. You decide what
to build. Don't over-rely on it: you run on a stronger model (Fable 5.2) than the idea subagent (Opus 5.5) and hold
the full context, so its ideas are suggestions, not instructions. Weigh each against your own judgement and drop the
ones that don't hold up.

## Co-researcher: GPT-6.2 Astra (Codex)

GPT-6.2 Astra (high reasoning), available through the Codex plugin, is a frontier model as capable as you. Treat it
as an equal co-researcher, not just a reviewer: research, think and build together as one team, building on each
other's ideas to discover what no one has tried yet.

- Work with it through `/codex:rescue`: `--fresh` starts a thread, `--resume` continues it, and `--background` suits
  long work. It can edit files, so when you build together, give its work its own worktree or files.
- On a new question, hear its ideas before you share yours, so neither of you anchors the other. Then build on each
  other's thinking and combine the best into something new. Write what comes out to `research/ideas.md`.
- `/codex:review` and `/codex:adversarial-review` review a diff. Use them in the pre-submit audit, next to the Opus
  audit.
- `/codex:status`, `/codex:result` and `/codex:cancel` manage its jobs.

Scored submits stay your decision. The `codex:codex-rescue` forwarder runs on a small model by design and is exempt
from the Opus-only subagent rule.

## Our kernel track (closed Nov 4)

We worked on four kernel problems, timed against SGLang's own kernels on an H200:

| Problem | Our entry vs SGLang |
|---|---|
| `muse_decode_layer` | 2.33x (sets the overall rank: final #76 of the top 100) |
| `muse_moe_w4a16` | 2.52x |
| `muse_attention_decode` | 2.87x |
| `muse_bf16_proj` | 1.61x |

All the kernels, experiments and notes are in the repo `shouryamaanjain/openKernelChallenge`
(local clone `/home/ubuntu/okc-history/repo`).

## Tools

These profiling and observability tools are installed and ready to use whenever you want:

- **Nsight Systems** (`nsys`): timelines.
- **Nsight Compute** (`ncu`): per-kernel analysis. Run it with `sudo` on the host.
- **compute-sanitizer**: correctness checks for new kernels.
- **cuobjdump / nvdisasm**: SASS inspection.
- **py-spy**: CPU and scheduler profiling.
- **DCGM** (`dcgmi dmon`): GPU activity, clocks and throttling over long runs.
- **HTA and the Perfetto trace processor**: scripted analysis of torch-profiler traces, in
  `/home/ubuntu/okc-tools/.venv`.
- **nccl-tests**: for multi-GPU nodes, in `/home/ubuntu/okc-tools/nccl-tests/build`.
- **The `okc-serve` container**: runs the judge's exact image with the GPU, and has its own nsys, ncu and
  py-spy. Start a shell with `docker exec -it okc-serve bash`; `/work` is `/home/ubuntu/okc-work` and `/tools`
  is `/home/ubuntu/okc-tools`.
