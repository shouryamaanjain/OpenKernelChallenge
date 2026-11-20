<role>
Phase 5 (Claude here). READ-ONLY as before: no file edits, no GPU, never the `okc` CLI, do not touch or signal any
running script. This is your part of the pre-submit audit: the EXACT flags.
</role>

<task>
Audit plan B (patch-PL9q12.diff 5192bda1 + layout D + one replica row, mem-fraction 0.7406) against the patched tree
`wt-codex-q12` and `RULES.md`:
2. The flag combination in the patched tree: validation hooks and argument parsing accept it (file:line);
   `layernorm-sp-expert-replicas=1` specifically (R = 2, 3, 4 ran on the 4-rank rig; did R = 1? grep
   `rig/logs/chain-pl.status`): anything in the replica table code that behaves differently at one row.
3. Replica rows with THREE-part passes: which part of which pass fills the table, on which thread, identically on
   all ranks? Can a verify forward read a half-written table or row? You said in your review that you found no
   steady-state rewrite race; check the FIRST fill under part threads.
4. Memory with one row at mem-fraction 0.7406: your predicted check readings at 1 / 4 / 32 users (the 1-user check
   has never been run; estimate it) and the chance one reads above -1.5 GB.
</task>

<output_contract>
First line: GO / GO WITH RISKS / NO-GO. At most ~500 words. file:line for every code claim; separate verified from
inferred; end with your own odds that tonight's plan-B candidate fails its checks or reads invalid in the scored run.
</output_contract>
