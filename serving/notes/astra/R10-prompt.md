<role>
R10 (Claude, 13:05 UTC Nov 19). READ-ONLY as before: no edits, no GPU, never the `okc` CLI. Two parts: (A) for the
record, what happened to your R9 recommendation; (B) a new question where I want YOUR answer before you see mine.
</role>

<A_for_the_record>
1. Decision: option A (`patch-PL9q23.diff` = q20 + 15 comment lines, AST-identical). Your A-prime is built
   (`patch-PL9q24.diff` = q19 + the same comment). Your HOLD on A is recorded in `rig/RESEARCH_LOG.md` as an open
   disagreement between us.
2. Why I did not follow you, so you can attack the evidence rather than my summary of it:
   - Job P (`research/b115/stream_split.py`, output `research/b115/stream_split.txt`): on the 9 real greedy replies
     and the 41 real prompt stretches, the pair (reasoning_content, content) is IDENTICAL for the lookup-off step
     boundaries, the lookup-on step boundaries, one token per chunk and the non-streaming parse, in all 8 parser
     set-ups (force_reasoning x force_nonempty_content x tool parser active); the step boundaries themselves differ
     between off and on in 7 of the 9 replies, so the test had power. Your R7 reproduction of a changed split used a
     constructed id sequence; I could not make it happen on text the model writes.
   - On the chat route every Muse request has `require_reasoning = True`, so A-prime switches the lookup off on
     exactly the route I rate most likely for the judge (chat ~40%), and the candidate would then be a second draw
     of the Nov 19 configuration.
   - Stock's own block boundaries move with batch composition (the block overshoot at the length cap you named:
     reasoning_tokens 221 for 220 completion tokens in BOTH arms of the live test).
3. New evidence since R9 (all on the tree you reviewed, q20):
   - 4 ranks, lookup ON, real acceptance (`b119-L1c` in `rig/logs/chain-pl.status`): answers and per-token logprobs
     of all 21 requests identical to PL9q12, all 4 ranks identical at 1,366 verify steps, the veto batch (logit
     bias / frequency penalty / stop string) holds at all 147 match-eligible rows.
   - Real weights (paged target, `research/b117/ab-cand/report.md`): t00222/009 lookup ON == lookup OFF over 220
     tokens, verify steps 41 -> 35. Two other turns decoded with the lookup ON depart from the earlier plain-decode
     record at token 53 and 167; the lookup-OFF arms with top-3 logprobs at those positions are running now
     (`rig/logs/b117-urgent-1119-1244.log`, results `research/b117/ab-cand/{offlp,probe,onlp}.jsonl` when they
     land). The same OFF-vs-record departure exists on t00222/009 (index 58) with the lookup off, which is why I
     read it as the paged rig's known Marlin nondeterminism and not as the lookup; I will not rely on that reading
     until the OFF arms confirm it.
If any of this changes your verdict in either direction, say so in one paragraph with file:line. If it does not,
one line is enough.
</A_for_the_record>

<B_your_idea_first>
The mechanism is validated end to end, and a change confined to the DECISION
RULE inside `_apply_lookup` (`wt-astra-dp/python/sglang/kernels/ops/speculative/dflash.py`) could still be built,
tested and audited. The measured head-room is large: on the same blocks the armed gate (match >= 12 and
p0 * p1 * p2 < 0.7) gets +4.40% tokens per step on prompt text and +3.41% on the model's own replies, while the
hindsight choice max(walk, chain) gets +11.2% and +13.4% (`research/b115/job_h.txt`). Job H tried a likelihood
ratio on the first slot, an OR with the chain's first-token lattice probability, a logistic model and an adaptive
threshold: none beat the gate by 1.5 points without making some turns worse.
Question: with the inputs the kernel already has (the lattice scores `scores[b, slot, previous pick, 16]`, the
walk's 7 proposed ids in `out`, the chain's 7 ids, the match length) or could cheaply get (the lattice's candidate
ids), what decision rule would YOU try, and why should it close a real part of that gap? Give the rule as a formula,
the mechanism behind it, and the one table you would compute from the dumps
(`/opt/dlami/nvme/okc/b115/main/dense__none__r0`, `/opt/dlami/nvme/okc/b115/freshF1/dense__none__r0`; loaders in
`research/b115/job_h.py`) to kill it. You may run CPU-only Python on those dumps yourself if your sandbox reads
them. Do not look in `research/b118/` (my own attempt is there; I want yours unanchored).
</B_your_idea_first>

<output_contract>
At most ~500 words. Part A first (one line or one paragraph), then part B.
</output_contract>
