# Judge runs (H200)

`submissions.csv` lists every judge run of this problem that could be recovered: 371 runs (124 scored submits,
247 off-board checks), 2026-10-24 to 2026-11-05. Recovered from the per-run profile files okc saves beside the submitted
file, the job lists kept during the work, the saved `okc` outputs and the agent session transcripts: every 16-hex id found
anywhere was looked up through the judge API (`GET /jobs/{id}`), and the ones belonging to this problem are listed.

Columns: `job_id`, `kind` (submit = scored run, check = off-board run), `file` (local file that was submitted), `utc_time`
(job creation), `speedup` (judge score, geomean over the 6 loads; empty for failed runs), `passed` (all correctness tests),
`withdrawn` (taken off the board afterwards), `note`.

Notes on the data:
- Early runs were submitted from the working copy `submission.py`, whose content changed over time; the milestone files in
  `../milestones/` are the matching versions (exact backups of the working copy where they exist).
- "same-run A/B check abNNN" runs carry several kernel variants as columns in one file (built by `tools/make_ab.py`); their
  score is the score of column A, and the per-variant results are in `../notes/RESEARCH.md`.
- 11 runs did not pass: 4 refunded infrastructure errors, 4 duplicates of an earlier identical file ("duplicate, no
  result"), 3 build or test failures. 9 runs were withdrawn (see the README's integrity notes).
- "file unknown": the first runs on Oct 24 were made from early working copies that were not kept, so their file
  cannot be identified.
- Best scored run: 2.8719. The final entry (on the board at the close and after the review): 393a452965c14678 (2.8702).

`profiles/` holds the judge's per-shape profile text for each milestone job and for the final entry.
