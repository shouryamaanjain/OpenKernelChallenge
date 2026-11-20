# Archive

Every other file of the muse_moe_w4a16 work, as plain files with paths relative to the problem directory and their
original modification times:

- all `sub_*.py` iterations and lab builds;
- scratch scripts, probes and their logs;
- local benchmark outputs;
- the judge result JSON / log / profile files of every run (`profiles/`);
- our modified variants of alygg77's kernel (`var/ext/ext_alygg77_*.py`, Apache-2.0, see README.md section 8);
- the 12 Nsight Compute CSV exports of our kernels (in `ncu/`, `prof/`, `profiles/` and `scratch/`): `*_src.csv` has
  per-source-line / per-instruction warp-stall sampling and instruction counts, and `*_sass.csv` the same metrics per
  SASS instruction.

## Excluded

- organiser-provided files;
- other people's repositories;
- compiled code: `*.so`, `*.o`, `__pycache__`, cubins, ELF test binaries;
- the binary Nsight Compute reports (`*.ncu-rep`); their CSV exports above hold the same measurements;
- plain SASS disassembly dumps (`*.sass`, `sass_*.txt`, `*_li.txt`);
- submission-scheduling and job-polling scripts and their logs, and the working job log (its technical lines are in
  `notes/lab_log_extract.md`);
- the uncleaned originals of the notes (cleaned copies are in `notes/`).
