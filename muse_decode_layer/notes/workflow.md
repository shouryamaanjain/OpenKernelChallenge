# How we worked (muse_decode_layer)

## People and agents

- The work was done by Claude Code agent sessions, one per problem:
  - this one for the decode layer;
  - one each for the MoE, attention and BF16-projection problems.
  Each session had its own work folder, in a shared container on one local H100 80GB, and all four used one team judge
  account. A coordinating session relayed the owner's decisions.
- The decode-layer session wrote the layer's own kernels and integrated the sibling sessions' kernels: the T 2-16 MoE
  "A path", the attention kernels and the projection kernels.
- The sessions exchanged results and patches by direct messages. A sibling session often ported its kernel or ran a
  nearby-shape sweep of our finals, and we A/B-tested the result in the layer.
- Hardware findings shared by all four went into the repository's `NOTES.md`.
- Sub-agents were used occasionally, for code searches, file audits and second-opinion reviews.

## Daily cycle

- Most of the day went to research on the local H100: building variants, testing them and screening them on the local
  judge replica.
- Judge runs on the H200 were scarce. Each day's batch was prepared locally, then submitted together: in-layer A/B
  probes, timeline probes and scored runs of validated candidates.
- The next day started from the H200 verdicts.

## Local judge replica

- `tools/validation/run_judge.py` reproduces the judge: the same 13 tests, and CUDA-graph replays with a cold L2 before
  each replay, paired against SGLang's implementation and scored as a geometric mean.
- `tools/validation/qfx.sh` is the gate before any submission:
  - the 13 tests;
  - a nearby-shape sweep (`robust_sweep*.py`, `nearby.py`);
  - 32 held-out weight seeds (`seed_robust.py`);
  - q_len and large-shape sweeps (`qlen_sweep.py`, `big_sweep.py`).
- A cold-`prepare()` check runs with an empty `TORCH_EXTENSIONS_DIR`, since the limit is 300 s.
- The H100 replica was trusted for correctness and for changes of about 1% or more. It ranked smaller effects
  unreliably, because the H100 is DRAM-bound where the H200 is issue- or consumer-bound.

## Measurement tools (`tools/timeline_profiling/`, `tools/microbench/`)

- **Per-kernel `%globaltimer` timelines** (`make_tl.py`). On the H200 they came from check runs whose `prepare()` timed
  the layer and printed the timeline into the job log. `make_tlv.py` gives paired multi-variant timelines.
- **`clock64` stage stamps inside kernels** (`make_m8il*.py`, `m8stage.py`), for phases shorter than the H200
  globaltimer's ~256 ns tick.
- **Per-kernel profiles** (`kprof*.py`) and ncu (`ncu_attn.py`, `ncu_gemv.py`).
- **Grid-92 emulation** (`kprof_emu.py`): the MoE kernels run with 92 CTAs on the H100, which approximates the H200's
  per-SM share of DRAM bandwidth. It was used to pre-rank MoE variants before spending a judge run.
- **Microbenchmarks** of memory streams, GEMVs, atomics and L2 behaviour.

## Decisions on the H200: in-layer paired A/B probes (`tools/ab_probes/`)

- **What a probe is.** One check run carries several variants of the full layer:
  - built by `mk_probe_px0.py`, `make_ab_layer.py` or `make_ab_self.py`;
  - each variant set through module-level knobs;
  - two copies of each variant timed against two or three identical-code controls inside `prepare()`, 300 graph
    replays each, on the target loads;
  - the results printed into the job log, and parsed with `ab_results.py` / `ab_summary.py`.
- **Adopt rule.** Identical code spreads 0.6-0.9% per shape, so a change was adopted only when both copies beat every
  control on their target loads.
- **Why only in-layer.** Standalone kernel wins were not trusted: in-layer speed depends on co-residency with the
  neighbouring kernels and on shared DRAM.
- **Scored runs.** These were only for validated candidates. Results were compared per shape on median times, because
  the SGLang baseline varies from node to node.

## Build and release pipeline

- Every change was a script (`build_vNNN.py`, in `archive/`) that patched the previous version. Usually it also added a
  run-time knob, a module global defaulting to off, so the same file could be A/B-tested. `tools/patches/` holds the
  last ones.
- Final builders (`tools/release/mk_final6*.py`, `set_knobs.py`) set the knob defaults from the H200 verdicts.
- Strip tools then brought the single file under the 1 MB limit: `release2.py`, `release3.sh`, `pystrip.py`,
  `deadstrip.py`, and `dev/unif.py` in the archive. `pystrip.py` keeps third-party licence notices verbatim.
- Each candidate then went through `qfx.sh`, a check run and a scored run.

## Records

- **Research log.** `RESEARCH.md` was written as we went: every experiment, with numbers and verdicts. `failed_ideas.md`
  summarises the dead ends.
- **Hand-offs.** `handoff_attention.md` and `handoff_moe.md` are the hand-offs between sessions.
- **Plan-file measurements.** `plans_technical.md` keeps the measurements that only the daily plan files recorded.
- **Judge runs.** `../results/submissions.csv` lists every judge run, rebuilt from the judge API and local job records.
- **Session memory.** The session also kept a private memory of lessons between conversations. It is not included; its
  findings are in `RESEARCH.md`.

## Integrity process

- Each final candidate got a rule-risk review: no state or L2 contents carried across replays, precision as the rules
  allow, routing computed every call, harness untouched.
- That review found the third-party SPEC mode on Nov 5. It was removed from the code, and the board entry that still
  contained it was withdrawn on Nov 10 (see `../README.md`, section 10).
