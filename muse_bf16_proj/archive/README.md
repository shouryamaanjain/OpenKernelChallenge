# archive/

Every other iteration, probe, script and log of the muse_bf16_proj work, as plain files with paths relative to the
original project folder and their original modification times:

- `sub_v*.py`: all submission iterations.
- `probe*`: judge probe builds and their profiles.
- `src/`: CUDA sources, including the `*_pre_*` snapshots taken before each change.
- `scratch/`: experiments, generators, tuner logs, validation logs and small csv/json.

Also here:

- our comparison tools, logs and ncu data from `scratch/smallm_cmp/` and `scratch/cpssm_cmp/`, and kernel sources from
  two agents' `build/` folders (`scratch/agent_m128b/build/`, `scratch/agent_m256/build/`);
- the Nov 5 test logs of `final/submission.py` and `final/v183_clean.py`, run from the team repo with its harness
  (9/9 each): `scratch/repocheck/`;
- our build, test and probe files from the Nov 4-5 decode-layer helper work: layer copies, o-proj / wgemmc / PDL
  variants, validation and timeline copies, and `scratch/pxpdl/wqx_src.cu` (in `scratch/oproj/`, `wgemmc/`, `pxpdl/`,
  `val62/`, `ofkp/`, `m8probe/`, `h200probe/`, `ovt/`, `tl62/` and a few more). They embed Apache-2.0 code from
  alygg77/okc-muse-spark-kernels (with portions from vjeux/okc-2026 and code following Matsvei), with the licence and
  attribution notices retained at each embedded section. The licence texts and NOTICE are in `../licenses/`; see
  README section 8;
- our comparison probes and scripts against the public muse_bf16_proj entry by Nathen Fernandes (MIT, attributed in
  each header; licence text in `../licenses/`):
  - self-contained probe builds that embed its kernels: the H200 check-run probes `probe/probe32.py`, `probe40.py`
    and `probe41.py`, and the local copies `scratch/smallm_cmp/probe40_local.py` and `probe41_local.py`;
  - generators and comparison scripts: `scratch/smallm_cmp/{gen_probe40,gen_probe41,cmp,cmp_router,build_test,ncu_one}.py`,
    `scratch/cpssm_cmp/{gen_probe32,cmp,ncu_one}.py`, `scratch/ext_nathen/bench_sm.py` and `scratch/rw/rwtest.py`.
    These 11 load a standalone copy of the public code that is not included (`smallm_cmp/theirs/` or
    `theirs_port.py`, `cpssm_cmp/cpssm_theirs.cu` and `cps_port.py`, `ext_nathen/nathen_sub.py`,
    `rw/rw_128_public.cu`). They do not run without it.

Left out:

- Organiser files.
- Build output and binaries: `__pycache__`, `.o`, `.so`, `.ptx` / `.s`, cubin / SASS dumps, compiled microbenchmarks.
- Binary profiler data: Nsight Compute and Nsight Systems reports, the timeline's sqlite export and per-CTA tensor
  dumps (`.pt`). Their text and csv exports are kept.
- Standalone third-party code: copies or ports of other teams' public kernels (`scratch/smallm_cmp/theirs/` and
  `theirs_port.py`, `scratch/cpssm_cmp/cpssm_theirs.cu` and `cps_port.py`, `scratch/ext_nathen/nathen_sub.py`,
  `scratch/rw/rw_128_public.cu`).
- Leaderboard dumps, submission-window planning and launch-scheduling files.
- The raw notes. Their cleaned versions are in `../notes/`.
