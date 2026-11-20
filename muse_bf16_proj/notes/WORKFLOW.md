# How the muse_bf16_proj work was done

One Claude Code agent session did the work, from Oct 24 to Nov 5 2026. A short multi-agent phase came in the middle,
and the last two days went to helping the decode-layer session. Paths below are relative to the original project
folder; the folder shows where each tool ended up in this repo.

| What | Where in this repo |
|---|---|
| Notes | `notes/` |
| Tools | `tools/` |
| Everything else | `archive/` |

## Environment
- **Hardware:** one local H100 SXM inside the challenge container (`lmsysorg/sglang:dev-muse-spark-open`).
- **The judge:** an H200, reached through the `okc` CLI.
- **Two kinds of judge run:**
  - Scored runs (`okc submit`) go on the board.
  - Check runs (`okc check`) are the same run kept off the board.
- **Shared GPU:** several agent sessions shared the H100, so every timing script took a file lock
  (`flock /work/.gpu.lock`).
- **Local harness:** the shared harness (`harness/run.py` at the repo root) replicates the judge: it runs the tests,
  then paired, cold-L2 CUDA-graph replays against SGLang's kernel.

## Development loop
1. **Kernels.** Each kernel is a CUDA template embedded in the submission and compiled at `prepare()` with
   `torch.utils.cpp_extension.load_inline` (sm_90a). Standalone sources live in `src/`, now `kernels/`. Generator
   scripts (`mk_*.py`, `scratch/runs3x/`) build each submission variant by patching templates, codes and the candidate
   lists (`CANDS`).
2. **Validation before any judge run.** Every gate is a script:
   - the problem's 9 tests (`run.py --no-bench`);
   - `candcheck` (`tools/pp/candcheck.py`): every candidate kernel of the build against an FP64 reference, on probe
     rows aimed at escape columns. It must be exact or within FP32 order;
   - `nearcheck` (`tools/pp/nearcheck.py`): the judge's own checker at off-bucket token counts;
   - extra weight and input seeds;
   - a register-spill audit (`-Xptxas=-v`, no stack frames);
   - the 1 MB size limit.
3. **In-prepare tuner.**
   - `prepare()` builds every candidate of every (layer, token-count bucket) and checks each against an FP64
     reference.
   - It times them as CUDA-graph replays with a cold L2 on the GPU it runs on, in several rounds (the top-k are
     re-timed), and dispatches the fastest. cuBLAS is the fallback.
   - In the last builds, judge-measured incumbents (the H200's best route per shape, collected from earlier check runs) are
     kept unless a challenger beats them by a margin (`TUNE_MARGIN`).
4. **H200 probes.** Most check runs were probes: builds that print `[tune]` / `[diag]` timings, per-CTA timelines
   and per-shape tables from `prepare()`, so one check run measured many variants on the judge GPU. Probe builders
   are `mk_probe_*.py`. Triage scripts turned the outputs into verdicts:
   - `triage.sh`, `ratios.py`, `families.py`, `tune_delta.py`;
   - `route_judge*.py`, `judge_topk.py`, `incumbents2.py`;
   - `build_level.py`, which gives the judge-evidence level of each build from its incumbent configuration.
5. **H100-to-H200 transfer.** The local H100 is DRAM-bound and hides the H200's limits, so three techniques
   reproduced them:
   - shrunk grids reproduce its per-CTA limits (`percta.py`);
   - L2-resident weights reproduce its consumer-bound regime;
   - per-CTA `%globaltimer` / `clock64` stamps showed where the time goes.

   Nsight Compute profiles were used where the counters were accessible.
6. **Records.**
   - `RESEARCH.md` is the running log: every measurement, verdict and closed idea, by session.
   - `LESSONS_*` / `SUMMARY_*` condense it.
   - Judge results are in `results/submissions.csv`, with profiles in `results/profiles/`.

## Agents
- **Oct 28-29: parallel sub-agents.** Each one owned a shape family in its own `scratch/agent_*` folder with a
  `NOTES.md`:
  - `agent_m32`: decode-32 loads;
  - `agent_m128b`: unpooler m=128;
  - `agent_m256`: verify-32;
  - `agent_router*`: router m=128 / 256;
  - `agent_o`, `agent_fl` and others.

  The main session merged their winning kernels and stopped the setup after Oct 29. Their notes are in
  `notes/agents/`.
- **Nov 4-5: helper for the decode-layer session.** The layer chains these projections, so this session ported its
  kernels into the layer and wrote patches as scripts (`tools/*/dl_*_patch.py`). It ran local A/Bs and timelines,
  built H200 stamp probes, and validated each final layer candidate (`tools/val62/validate.sh`: a renamed cold copy,
  74 nearby shapes, held-out seeds). The layer session ran the H200 A/Bs and the submissions. See `notes/NOTES_NOV5.md`
  and README section 11.

## Rules kept throughout
- Lossless weights, asserted in `prepare()`.
- FP32 or exact fixed-point accumulation.
- No caching of anything derived from the inputs.
- No timing or harness access.
- No copying of other teams' code: public kernels were measured for comparison only.
