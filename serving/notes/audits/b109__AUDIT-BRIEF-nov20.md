# Brief for the fresh pre-submit audit of the scored run (fill the blank, then hand to a new Opus helper)

Written Nov 18 20:08 UTC by the main thread.

You are a fresh auditor. You have not seen this work before; do not trust any summary, read the material.

**Exact submission**
- Patch: `/home/ubuntu/okc-work/serving/patch-PL9q12.diff`, sha256 must start `5192bda1bf1dc3cf` (399,821 B). The same
  content as uncommitted changes of the git worktree `/home/ubuntu/okc-work/serving/wt-codex-q12` (base 297e54fd).
- Flags: BLANK (paste them here). Rules: `/home/ubuntu/okc-work/serving/RULES.md`; the judge's fixed flags:
  `/home/ubuntu/okc-work/serving/flags`.

**Already reviewed (read, then look for what they missed; do not repeat them)**
- Opus audits of the patch: `research/b90/AUDIT-PL9q12.md`, `research/b90/AUDIT-PL9q12-final.md`.
- GPT-6.2 Astra's adversarial review of the patch + my adjudication: `research/astra/REVIEW-nov20-PL9q12.md`.
- Byte / feature inventory: `research/b107/INVENTORY.md`.

**What only this audit can check: the exact FLAGS against tonight's data**
1. Memory. Limit: stock + 2 GB per GPU at the peak of the full run. Take the readings of the Nov 19 checks and
   scored run and redo the memory arithmetic by hand for the chosen layout and replica rows: reading of the
   candidate = tonight's reading (same layout) or tonight's + layout change, + the patch correction (-2.35 for
   three-part passes, -4.1 for two parts), + 1.60 per replica row; `mem-fraction-static` = base + 0.004 + 0.0116 per
   row. Is the result <= the Rule 2 cap - 0.5 GB? A check reads below the full run (Nov 17: +1.4 GB in a check,
   +13.5 GB in the full run): is the margin enough?
2. Every flag: spelled as the judge accepts it (compare with the flags of the Nov 19 runs, which ran),
   no flag that is not in the patch's `python/sglang/srt/arg_groups/`, `layernorm-sp-expert-replicas` within 1-4 and
   with `layernorm-sp-lend-experts`, `layernorm-sp-pipeline-part-tokens` = 16384 (NEVER lower: part slots are sized
   for the largest pass), `chunked-prefill-size` = `max-prefill-tokens`.
3. Rules: lossless (no lower precision, approximation or skipped work beyond stock), nothing keyed to the workload
   or to the load levels (the flags are the same at every load), hang risks (waits on other ranks: what happens
   on the judge if one rank fails an allocation), state kept between calls, patch size and line length.

**Report**: GO / GO WITH RISKS / NO-GO in the first line; then findings ranked by (odds on the judge) x (cost), each
with file:line or the exact flag, and your own estimate of the odds that the scored run is invalid or lost. Read-only:
no edits outside `research/b109/`, no GPU, never the `okc` CLI. Return the report as your final message too.
