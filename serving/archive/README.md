# Archive

Everything of ours from the serving track's working directory that is not in the other folders, as plain files with
their working-directory paths (`research/...`, `rig/...`, patches at the top) and original modification times: every
other `patch-*.diff` (candidates, intermediate builds, the patches of the crashed and the flagged scored runs), the
numbered experiment folders `research/bNN/` (scripts, small results, logs), the rig's small logs, and the 7 per-line
csv exports of our Nsight Compute reports (`rig/stage_b/ncu_*.csv`).

`skipped_categories.txt` counts what was left out on purpose: SGLang trees (the checkout and every directory with
`python/sglang`: our changes are the patches), model weights, recordings and dumps, the organisers' files, third-party
clones and upstream pull-request dumps, compiled code, build output, disassembly and other compiler listings, fetched
web pages, marker and empty files, and the files that only served to send runs to the judge
(`../results/submissions.csv` has every judge run).

Binary files are left out as well: the Nsight Systems and Nsight Compute reports and their sqlite exports, the `.npy`,
`.npz`, `.pkl` and `.pt` measurement data (bench tables, plans, allocator traces, gate-search grids, expert outputs),
the torch-profiler traces, and the 12 recorded expert-routing arrays (4.17 GB, int16 [tokens, 62 layers, 8], made by
`../rig/real/analysis/export_*.py` from our recordings) that the placement and lending measurements and the judge twin
read. The scripts that made and read all of them are here.

Single-file copies of SGLang files that carry our changes (22 files, variants of 9 upstream files such as
`kernels/ops/speculative/dflash.py`, `srt/layers/layernorm_sp.py` and `srt/models/muse_spark.py`) are kept as
`<name>.vs-base.diff`, a diff against the pinned SGLang commit, not as whole files.
Disassembly and other compiler listings are left out (.sass, .ptx, .cubin, .nvdisasm, SASS tables, ELF dumps, Triton
IR). The annotated excerpt that shows the race in the lookup kernels is kept (`research/b127/nondet/asm-evidence.txt`).
A few files differ from their sources in content (never in modification time): `../tools/export/CONTENT_CHANGES.txt`
lists them.
In 312 file names a `:` is written `_` here (the memory-replay logs `rig/logs/replay-*-soft_<x>-*.out`, which the
scripts wrote as `...-soft:<x>-...`), so that the folder can be checked out on every file system.

The research log for all of this is `../notes/RESEARCH_LOG.md`; folder and patch names (`bNN`, `patch-PL9qNN.diff`)
are referenced there.
