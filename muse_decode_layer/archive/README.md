# Archive

Everything from the working directory that is not in the other folders, as plain files with their working-directory
paths and original modification times: all ~1,550 `sub_*.py` iterations (A/B probes, timeline probes, candidates),
early probes, the one-off builders and patch scripts in `dev/`, local test logs, H200 probe result logs, judge profiles
(`profiles/`) and csv / json results. `dev/research_prompt.md` is its cleaned copy (the same text as
`../notes/research_prompt.md`).

Also here:

- the ncu source-level csv exports (`dev/ncu/src_*.csv`);
- the judge outputs of the two comparison checks of the public alygg77 layer (`profiles/aly_layer.*.status.json`,
  `dev/ext/profiles/`; no third-party code);
- the local test logs of the two final files (`dev/repo_verify/*.log`) and the local judge completion markers (`*.done`);
- the dropped keell0renz port: `dev/dead_keell/`, 54 builds (`sub_v345`-`sub_v355` and their variants,
  `sub_final6*.py`, the A/B probes `sub_ab138`-`sub_ab143` and the timeline probes `sub_tl348`-`sub_tl355`), and the
  builders `dev/build_v345.py`, `v346`, `v347`, `v348`, `v351` and `v353`. They port code from
  keell0renz/muse-open-kernel-challenge (Apache License 2.0; licence and NOTICE in `../licenses/`), and the team dropped
  them on Nov 1. `build_v346.py` adds our own bnd7 boundaries on top of v345. See `../README.md`, section 8.

Left out (`skipped_categories.txt` counts them): the organisers' files, build output and binaries (`.so`, `.o`,
`.pyc`, ninja files), the binary Nsight Compute reports (`*.ncu-rep`), SASS dumps, cached routing tensors (`*.pt`),
third-party copies, leaderboard snapshots, and operational files (submission schedules, plans and job lists;
`../results/submissions.csv` has every judge run, and `../notes/plans_technical.md` keeps the plans' measurements).

The research log for all of this is `../notes/RESEARCH.md`; most file names (`sub_vNNN.py`, `sub_abNNN.py`,
`sub_tlNNN.py`, `sub_finalNN.py`) are referenced there.
