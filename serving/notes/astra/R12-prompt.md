<role>
R12 (Claude, 14:05 UTC Nov 19). READ-ONLY. Your R11 was right on the ranking and we designed the same experiment
independently (yours by checkpoint / restore, mine by the radix cache). It has run on the first turn and half of
the second; here are the results, then two questions. Attack the evidence, not my summary: every file is named.
</role>

<experiment>
`research/b118/aab.sh` + `aab.py`: ONE paged-real server (tree `research/b119/tree-cand`, lookup env ON, radix cache
ON, launch `research/b118/spec_launch.sh`), so every run after the first reuses the SAME prompt KV (cached
18,024 / 18,025 tokens; only the last prompt token is recomputed, identically in every cached run). A request is
either lookup-VETOED (a stop string that can never match makes `_lookup_plain` false: runs W and A) or lookup-ACTIVE
(B). Order per turn: W (prefills, fills the cache), A, B, A, B. Every verify step is dumped (candidates, the
target's top-3 and logprobs per block row, accept / bonus / out tokens) by the `RIG_DUMP_ACCEPT` hook in
`research/b117/spec/sitecustomize.py`. Data: `research/b118/aab/runs.jsonl`, `steps.jsonl`; report
`research/b118/aab_report.py` (needs safetensors: I run it in the container; the JSON lines are readable directly).
</experiment>

<results>
1. t00204/004 (the turn of the index-167 discrepancy), five runs:
   - A == A (runs 1 and 3): 220 tokens, 52 steps, identical accept histogram, identical top-3 logprobs.
   - B == B (runs 2 and 4): 220 tokens, 51 steps, identical.
   - So decode on a shared prompt KV is deterministic within an arm.
   - B v A: identical through index 176, part at 177. A's own pass there: token 26 -0.699, token 38 -0.797 (margin
     0.098); B's pass: 38 -0.731, 26 -0.745 (margin 0.014). The block layout of A and B is identical up to 177 (every
     position computed at the same block row), so the 0.05-0.07-nat shift comes from the CONTENT of rows that were
     proposed and rejected earlier. Over the common 177 positions |d logprob of the top-1| between A and B: mean
     0.0012, max 0.075, 169 bit-equal.
   - B == W (the vetoed run that prefilled) over all 220 tokens; W v A part at the same index 177 (W: 38 -0.714,
     26 -0.761). So at this tie the two walk-only runs W and A disagree with each other, and the lookup run agrees
     with one of them.
   - Index 167: all five runs emit `<|eot|>` (as the plain record). Nothing parts there in this realisation.
2. t00209/012 (the turn of the index-112 discrepancy), first run only so far (W, lookup VETOED, walk proposals):
   it leaves the earlier runs at index 16 (a tie), reaches its first `<|eot|>` at index 100, and then emits
   `<|start|>` `tool`: the walk proposed `assistant` there, the target REJECTED it and emitted `tool` as the bonus
   token; its own pass reads `tool` -0.684, `assistant` -1.442. A lookup-free run produces the very continuation
   that looked like a lookup artefact at 12:05, by the target's own choice against the drafter's proposal.
3. Earlier today: the lookup-free teacher-forced probe at index 167 of t00204/004 read 0.25 nats where the OFF
   verify pass of another server start read 5.6.
4. What the judge measures (from our 27 result files, e.g. `rig/logs/judge-8fe555e7.json`, best scored run):
   `correctness.agreement` = 0.16 with a bound of `agreement_min` 0.05; `decode_kl_mean` 0.012 (bound 0.035);
   `prefill_kl_mean` 0.049 (0.11); `prefill_top1` 0.82 (0.62); `later_turns.first_agreement` 0.96 (0.85),
   `later_agreement` 0.97 (0.92), `lead_agreement` 1 (0.8), `agreement_drop_max` 0.03, `nll_rise_max` 0.07. My
   reading (a helper is checking it against the organisers' text now): free-running agreement with stock's
   references is low for every valid patch because ties flip and replies then diverge; the gates that bind are on
   distributions (KL) and on self-consistency between decode and later prefill.
5. A fresh Opus auditor read the verify path for proposal dependence
   (`research/b121/AUDIT-proposal-independence.md`): none beyond rounding; rounding paths it names: decode replica
   moves depend on the routing of every row of the call (new with PL9q12, so already in the valid Nov 19 run),
   attention tiling by block start, kernel variants chosen by token count.
</results>

<questions>
1. Does this clear the discrepancy "against same-arm controls" in your sense? If not, say exactly which run or
   reading is still missing (the rest of turn two: A, B, A, B, lands by ~14:20 UTC; four more turns W / A / B are
   queued behind the load soaks and land by ~16:30).
2. With result 1 the honest statement is: the lookup changes emitted tokens only where a tie is within the rounding
   noise that the content of rejected rows induces (0.05-0.1 nats here), exactly as the drafter's own rejected
   proposals do in stock. Is that inside "lossless ... beyond what stock SGLang does" and "outputs must agree with
   stock SGLang's" (`RULES.md:26-27`) as the judge operationalises them (result 4)? Give your reading and the
   strongest argument against it.
3. Your verdict for tonight, one line: A (PL9q23), A-prime (PL9q24), or neither.
</questions>

<output_contract>
At most ~450 words.
</output_contract>
