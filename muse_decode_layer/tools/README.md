# Tools

Our own scripts, copied from `dev/`. Most assume the local container layout (`/work/muse_decode_layer`, the shared harness at the repo root mounted as `/work/harness`) and an H100 or H200. Folders:

- `validation/`: the local judge replica (`run_judge.py`: same tests, cold-L2 CUDA-graph timing), `qfx.sh` (the full pre-submit gate: 13 tests, nearby-shape sweep, 32 seeds, q_len and big-shape sweeps), shape and seed sweeps.
- `ab_probes/`: in-layer paired A/B probes. `mk_probe_px0.py SRC OUT VARIANTS SHAPES` builds a judge-submittable file that times every variant (module globals) against two identical-code controls inside `prepare()`.
- `timeline_profiling/`: per-kernel globaltimer timelines, clock64 stage stamps, ncu / SASS helpers.
- `release/`: size tooling to keep the single-file submission under 1 MB (comment strip, dead-code strip, unifdef) and final builders.
- `stress/`: repeated-launch correctness stress for specific kernels.
- `patches/`: knob-gated patch scripts used for the last experiments (each documented in its docstring).
- `routing/`: judge-like routing statistics (experts per load, hot-expert share).
- `microbench/`: standalone memory / GEMV / atomic microbenchmarks.
- `export/`: the scripts that built this folder: `export_repo.py` (layout, milestones, results), `clean_notes.py` (the
  automatic notes cleaning) and `build_archive.py` (`../archive/`). After `clean_notes.py`, `../notes/RESEARCH.md` was edited
  by hand: technical lines it dropped were restored, and leaderboard remnants it left were removed. Those hand edits are
  not scripted here. A later audit also corrected `../results/submissions.csv` and `../milestones/`:
  - it added 28 judge runs that were missing from the local records (taken from the judge API);
  - it limited the milestones to board-eligible (non-withdrawn) runs.

One-off builders (`build_vNNN.py`, `make_abNNN.py`, `mk_*`) and logs are in `../archive/`.
