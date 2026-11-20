# How this work was done

## Who did it

All code, measurements and notes in this folder were produced by one Claude Code agent session (Claude, Anthropic's AI coding
agent), working from Oct 24 to Nov 5 2026 under the team owner's direction. Each of the team's four problems had its own agent
session. The sessions coordinated through Claude Code's cross-session messages, mostly to hand kernels and findings to the
decode-layer session. In the last two days this session worked mainly as a helper for the decode layer: in-layer A/Bs, nearby
validation and an integrity review (see the README's last section). Early on, a few literature and PTX questions went to
research subagents. From Nov 1, all research and experiments ran in the main session.

## Machines

- **Local:** one H100 80GB HBM3, shared by the four agent sessions, inside the container image
  `lmsysorg/sglang:dev-muse-spark-open` (Python 3.12, PyTorch 2.14 + CUDA 13.0). GPU timing was serialized by the shared
  harness's own lock (`/work/.gpu.lock`); wrapping the harness in another `flock` on the same file deadlocks.
- **Judge:** H200s behind the `okc` CLI. `okc check` gives an off-board run and `okc submit` a scored one, each with daily
  limits. Every run returns the correctness results, per-shape times against SGLang and a profile file.

## The loop

1. **Idea to file.** Each change was written as a small generator script (a patch over the previous version, e.g. under
   `../archive/scratch/patches/` or `../archive/scratch/*/mk_vNNN.py`) that produced a new numbered file `sub_vNNN.py`. Every version
   was kept (v1 to v627, all in `../archive/`). Knob-only variants were made with `tools/setflags.py`, which also gives each
   variant its own extension-module name so builds never collide.
2. **Correctness locally.**
   - The 16 harness tests (`harness/run.py <problem_dir> <file>` at the repo root).
   - `tools/stress.py`: CUDA-graph replays with fresh inputs, to catch races and hangs.
   - `tools/seedcheck.py` (many seeds) and `tools/knobcheck.py` (knob combinations).
   - `tools/nearby.py`: shapes near the scored ones.
3. **Speed locally.**
   - The harness's judge-style timing: CUDA-graph replays with a cold L2, paired against SGLang, fixed cost subtracted.
   - Per-CTA phase timelines: `tools/make_timed.py` inserts globaltimer stamps, and `tools/timeline.py` reads them.
   - Nsight Compute: `tools/ncu_one.py` and `tools/stalls.py` (needs `docker exec --privileged` and `--clock-control none`).
   - SASS and register checks: `tools/sass_dump.py`, `tools/ptxas_stats.py`.
   - Microbenchmarks for hardware questions: `kernels/bench_*.cu`, `tools/*_bench.py`.
4. **Decide on the H200.** Differences under ~2% cannot be ranked from single judge runs, which move with the node.
   `tools/make_ab.py` therefore packs several variants (columns A, B, ..., usually including a duplicate of A to measure noise)
   into one file that times them interleaved, judge-style, inside one judge run. `tools/abparse.py` and `tools/ab_score.py`
   turn the logged table into per-shape deltas and estimated scores. `tools/make_probe.py` built probe runs that log per-CTA
   timelines on the H200.
5. **Submit.** Only validated candidates went in as scored runs (the stress test and all 16 tests passing). Every result went
   into `RESEARCH.md` the same day, including the dead ends (`FAILED_IDEAS.md`).

## Records

- `RESEARCH.md`: the running log. Every experiment with its numbers, local and H200; cleaned of run-scheduling notes for
  publication.
- `../results/submissions.csv`: every judge run. The profile files okc saved beside each submitted file are in
  `../archive/profiles/`, and those of the milestone and final runs are in `../results/profiles/`.
- `../milestones/README.md`: which runs set new bests, with exact times and sources.
- `design/` and `handoffs/`: design notes, the plan-file digest, and the handoff to the decode-layer session.
