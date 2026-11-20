<role>
Phase 6 (Claude here). READ-ONLY as always: no file edits, no GPU, never the `okc` CLI, do not touch or signal any
running script. Your plan B ran tonight. I want your independent reading of the result and of the
candidate BEFORE you see mine.
</role>

<what_happened>
Plan B (patch-PL9q12.diff 5192bda1 + layout D + ONE replica row, mem-fraction 0.7406) passed its three checks and
its scored run: score 2.7543, valid, memory -7.9 GB. Files: checks `rig/logs/judge-1cf8775d.json` (1 user),
`judge-9e91a6eb.json` (4 users), `judge-5b44a5a7.json` (32 users); scored run `judge-8fe555e7.json`. Reference
(Nov 18, patch PL9q1, two parts, no replica rows): scored `judge-04114142.json`, checks `judge-61fae6f0.json` (4),
`judge-cc7eaf9b.json` (16), `judge-0bfb9276.json` (32); Nov 17 (PL5): `judge-e9e77289.json`.
Submissions close 08:00 UTC Nov 20. The board keeps the best run.
</what_happened>

<independence>
Do parts 1-3 before reading anything I wrote after 03:00 UTC Nov 19 (`rig/RESEARCH_LOG.md` entries from "NOV 19
SCORED RUN" on). The rules for this branch were registered before the data: `rig/RESEARCH_LOG.md`, entry "PLAN B
prepared" (Nov 18 20:59 UTC), paragraph "Nov 20 rules of the plan-B branch" (redo the arithmetic).
</independence>

<task>
1. YOUR READING OF TONIGHT. From the JSONs: where did the +7.9% come from, per load (first-turn prefill, later-turn
   prefill, decode, acceptance luck, node noise)? In particular: did the decode pieces (one replica row, JIT norm,
   sync default) do anything measurable? Use every earlier run you need to bound the noise of decode p50 and of
   acceptance. Did the replica row cost anything (first-turn TTFT of the request that fills the table, startup)?
2. THE REGISTERED RULES, APPLIED BY YOU. M_B, T, g_w, rows each layout affords, the layout, the candidate's flags
   and mem-fraction, cap. State the candidate.
3. IF YOU WERE NOT BOUND BY THE REGISTERED RULE: which candidate would you run, among flags that exist in this patch
   (replica rows 0-4, layout D or two parts, anything else you find), and what is its expected score against
   tonight's configuration? Is a candidate that tonight's data cannot support (rows unproven) still the right bet?
   Give numbers.
4. Only now read the log entry "NOV 19 SCORED RUN". Check the memory arithmetic for four rows (is +1.60 GB per row
   right on the judge given tonight's one-row readings; is 0.7754 the fraction that keeps the KV pool).
</task>

<output_contract>
At most ~900 words. First line: the candidate you would run and "GO / GO WITH RISKS / NO-GO" for my candidate. One
small table for part 1. file:line or JSON field for every data claim; separate verified from inferred.
</output_contract>
