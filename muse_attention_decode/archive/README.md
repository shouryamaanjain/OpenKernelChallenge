# Archive: every other iteration of the attention work

Everything from the working directory that is not in the other folders, as plain files with their working-directory
paths and original modification times: all `sub_v*.py` versions (v1 to v627), the same-run A/B files (`sub_ab*.py`),
H200 probe files (`sub_probe*.py`), the scratch tree (patch generators, microbenchmarks, standalone kernel sources,
timeline / ncu / stress tooling, logs, small csv / json results) and the judge's per-run profile files.

Also here:

- the 59 decode-layer file copies used for the in-layer tests (`scratch/layer*/`). They embed Apache-2.0 code from
  alygg77/okc-muse-spark-kernels, vjeux/okc-2026 and Matsvei's kernarc posts, with each project's notice kept in the
  file. Also `scratch/out_v273.txt` (NUL padding stripped) and `scratch/h200_digest.sh`;
- 15 per-SASS-instruction Nsight Compute exports of our kernels with warp-stall samples and memory metrics
  (`scratch/*_sass.csv`; two of them only hold ncu's export error).

Left out on purpose: organiser-provided files (TASK.md, AGENTS.md, reference.py, baseline.py, checks.py, cases.json,
the starter), build output and binaries (`__pycache__`, `.so`, `.o`, cubins, SASS disassembly dumps, compiled
microbenchmarks), the binary Nsight Compute reports (`*.ncu-rep`), third-party copies (a vjeux/okc-2026 comparison
probe), the raw research log (its cleaned version is `../notes/RESEARCH.md`), and run-scheduling notes.
