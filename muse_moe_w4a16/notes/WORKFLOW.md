# How this problem was worked

## The agent setup

- **Who did the work:** a Claude Code agent session (Anthropic's Claude Opus models), directed by the team owner. It ran
  mostly as one long session from Oct 25 to Nov 5, using context compaction. The first day's judge runs (Oct 24) came
  from an earlier session on another machine, and their code was not kept. The owner set the goals: research and
  experiment on the local H100, replicate the judge's conditions locally, and confirm the best candidates on the judge's
  H200.
- **No research subagents:** by the owner's instruction, the investigation, kernels and measurements were done in the
  session itself.
- **Coordination:** other Claude Code sessions worked the team's other problems (decode layer, attention, BF16
  projections), and a separate session handled team-level tasks such as the repository export. They exchanged
  cross-session messages. Several results moved between problems that way:
  - this problem's A path, D1_CRED and FINPP went into the decode layer's MoE;
  - the decode-layer work's moe8 kernel and its in-layer A/Bs came back here.

  See notes/decode_layer_contributions.md.
- **Memory:** the session kept short persistent notes, one lesson per file, that survived context resets. Those are
  notes/LESSONS.md. The running research log is notes/RESEARCH.md.

## Machines and environment

- **Local:** one H100 80 GB SXM, shared with the other problems' sessions through a file lock (`/work/.gpu.lock`).
  It runs the judge's container image `lmsysorg/sglang:dev-muse-spark-open` (torch 2.14, CUDA 13), mounted at `/work`.
- **Judge:** an H200 through the `okc` CLI. `okc check` makes an unscored run and `okc submit` a scored one. Each run
  returns per-shape times, a kernel profile and the tail of the printed log, saved per job (archive: `profiles/`).

## Building variants

- **Versions:** each version is a complete submission file, `sub_vNNN.py`. The CUDA sources are embedded as strings
  and JIT-compiled with `torch.utils.cpp_extension.load_inline` in `prepare()`.
- **Features as flags:** most features are compile-time `-D` flags (EXTRA_FLAGS, _D1K_FLAGS, ...). That way one file
  can build both sides of an A/B, and production builds stay byte-identical when a flag is off.
- **Patch tools:** `tools/patch_*.py` (127 scripts) apply a feature to a base file with exact-anchor replacements and
  assert that every anchor matched. They produce the next `sub_*` file or a lab variant. The patch tools for the decode
  layer's files are in `tools/decode_layer/`.
- **Builders:** `tools/mkhybrid.py` builds the hybrid with the external Apache-2.0 kernel, and `tools/mkfinal.py` /
  `tools/mkcombo.py` build final-candidate combinations.

## Correctness gates (before any judge run)

- **`harness/run.py <problem dir> <file> --no-bench`:** the shared local stand-in for the judge's tests.
- **`tools/hybcheck.py`:** 96 cases (batch sizes 1-512 × 3 seeds × normal / skewed routing) against `reference.py`.
  `hybcheck_bs.py` covers odd batch sizes, and `hybcheck_l.py` runs inside the GPU lock with a watchdog.
- **`tools/freshstress.py`:** captures `kernel_fn` once, then replays the graph with fresh inputs copied in before
  every replay, as the judge does. This catches state that leaks between calls.
- **Held-out seeds and bitwise checks:** changes that must not alter results (layout, scheduling, decode rewrites)
  were compared bitwise with the previous build.
- **Build hygiene:** `ptxas -v` / `cuobjdump -res-usage` confirm STACK 0 and no spills.
- **Sanitizers:** compute-sanitizer memcheck / synccheck on new synchronization; LESSONS.md lists two legal patterns
  that synccheck flags.

## Local timing

- **`harness/run.py` (bench mode):** paired CUDA-graph timing against SGLang with a cold L2.
- **`tools/judge_local.py`:** a local replica of the judge's method (fresh judge-like routing per repetition, paired
  with SGLang, cold L2).
  - `--grid 80` caps the kernel at 80 CTAs, which gives the H100 roughly the H200's bytes per SM-cycle.
  - That emulation ranks W-path compute changes like the H200 does, but overstates start-up, tail and gather changes.
- **Paired A/B scripts:** for example `tools/mkd1ab.py`, and the archive's `scratch/d1pair.py` and `scratch/apair.py`.
  - Variants are compiled into one process and replayed alternately on the same inputs.
  - Every comparison carries a same-code null copy, because memory placement alone moves results by ~1.5%.
- **Microbenchmarks** in `tools/bench/`:
  - `tma_stream*.py` and `bwss.py`: streaming bandwidth;
  - `pipes*.py`: instruction pipes;
  - `wgsrep.py`: a replica of the external kernel's stage loop;
  - `dqwide.py`: decode variants.
- **Profiling:**
  - in-kernel trace stamps (TRACE / TRACE_SMEM builds; `tools/mkft.py` makes a start-up-trace copy);
  - CUPTI through torch.profiler;
  - Nsight Compute;
  - SASS reading (`cuobjdump -sass`).

## H200 labs

The H100 is DRAM-bound where the H200 is consumer-bound, so most decisions were made on the H200 with "lab" runs. A lab
is a submission whose untimed `prepare()` also compiles a set of variants and times them graph-to-graph on judge-like
routings with a cold L2. It prints paired ratios, while `kernel_fn` still runs the production path.

- **Lab builders:**
  - `tools/mklab.py` + `tools/lab_template.py`: the A path and the persistent kernel;
  - `tools/mkxlab.py`: the external W-path kernel;
  - `tools/mkd1lab.py` / `tools/mkd1ab.py`: D1K;
  - `tools/mkprobe.py`: launch, exchange and start-up probes.
- **Dry run first:** `tools/runlab_local.py` runs a lab's `prepare()` locally to catch crashes before it goes to the
  judge.
- **Lab rules learned along the way:**
  - a null copy and two copies of each variant;
  - judge against the null, not the production module;
  - replicate any large win before shipping it, because two big lab wins turned out to be per-process artifacts;
  - variants that change buffer sizes must be the lab base.
- **Logs:** results came back in the job's log tail and were recorded in notes/RESEARCH.md and
  notes/lab_log_extract.md.

## From idea to the board

The decision ladder was: idea → local correctness gates → local H100 and grid-80 timing → H200 lab against a null
(paired) → scored run.

- **Why labs, not scored runs, decided:** single scored runs vary by ±1-2% per shape, and one judge node ran about 2%
  faster than the rest. Scored runs confirmed the lab results rather than deciding.
- **`tools/runfactor.py`** fits per-shape effects across several scored runs.
- **Records:** results/submissions.csv holds every judge run. milestones/ holds each new best, with its job ID and UTC
  time.

## Records kept during the work

- **notes/RESEARCH.md:** the research log, written as the work went (cleaned of operational text for publication).
- **notes/LESSONS.md:** the persistent lesson notes.
- **notes/lab_log_extract.md:** the technical lines of the working job log.
- **notes/FAILED_IDEAS.md:** the dead ends.
- **archive/:** every iteration, lab, probe, scratch script and log, with the judge's per-job result files
  (`profiles/`).
