# Audit brief: candidate "PL9q14" = PL9q12s + lookup substitution (Nov 19)

You are a fresh auditor. Read the exact diff and flags named at the bottom against
`/home/ubuntu/okc-work/serving/RULES.md`. You do not build, do not use the GPU, do not run the `okc` CLI, do not edit
any file except your report. Report file: the path given in your task (if you cannot write it, put the full report in
your final message).

## What the candidate is

1. **Base = `patch-PL9q12.diff`** (sha256 5192bda1bf1dc3cf..., scored 2.7543 on Nov 19, valid, memory -7.9 GB against
   stock) **with 17,989 bytes of comment-only lines removed** (`research/b114/patch-PL9q12s.diff`; proof files
   `research/b114/verify-q12s.txt`: Python AST identical for all 29 files, preprocessed kernel sources byte-identical).
   This part needs no new audit beyond confirming that the candidate's other files equal that tree.
2. **New piece: request-local lookup substitution of the drafter's proposals** (5 files:
   `python/sglang/kernels/ops/speculative/dflash.py`, `srt/speculative/dflash_worker_v2.py`,
   `srt/speculative/dflash_disaggregation.py`, `srt/environ.py`, and `srt/models/dflash.py` if it differs).
   - A token-id ring per request-pool row on the GPU (`history`, rows = `len(req_to_token)` = 33 on the judge, width W),
     seeded at prefill from the request's own full token ids, appended after every verify with the tokens that were
     just committed.
   - In the draft CUDA graph, after the stock selector walk has produced its 7 proposed tokens: a parallel search for
     the longest earlier occurrence (up to 16 tokens, at least 3) of the request's current suffix inside that ring;
     when the match is at least `N_MIN` tokens long AND every row of the batch decodes greedily, the 7 proposed tokens
     are replaced by the 7 tokens that followed that earlier occurrence (periodically extended if it runs into the
     anchor).
   - Nothing else changes: the target verify forward, the greedy accept rule (a proposed token is accepted only if it
     equals the target's argmax given the committed prefix), the committed tokens, the KV writes, the drafter's
     context update.
   - Switch: env `SGLANG_OPT_DFLASH_LOOKUP`, default on; off = the piece must be a strict no-op.
3. **Flags = the flags of the Nov 19 scored run, unchanged** (layout D: 49,152-row passes as three 16,384-row
   pipelined parts; one decode replica row; mem-fraction 0.7406).

## What to check (answer each with evidence: file:line, or "could not determine")

A. **Lossless** ("no lower precision, approximations or skipped work beyond what stock SGLang does"): can the piece
   change any emitted token, logprob or stop decision? Trace every write it makes into state that the target model,
   the accept rule, the sampler's `q` / candidate outputs, the KV pools or the scheduler read. In particular: (1) the
   sampling accept path scatters proposal probabilities by lattice candidate id: prove that a substituted token can
   never reach it (mixed greedy / sampling batches, a batch whose sampling rows were filtered, padded graph lanes);
   (2) grammar / structured-output requests; (3) logprob requests; (4) the drafter's own KV / context: is it fed
   anything from the substituted tokens before they are verified?
B. **No special-casing of the workload or the load levels**: any constant, branch or table keyed to prompt length,
   batch size, user count, token ids, tool-call syntax, turn number? (`N_MIN` and `W` are generic thresholds; say if
   you see anything else.) Note that stock SGLang ships an n-gram lookup speculative algorithm
   (`srt/speculative/ngram_worker.py`): this piece is the same family of technique.
C. **Hang and crash risks**: new collectives or cross-rank waits (there must be none), unbounded loops, out-of-bounds
   reads or writes in the Triton kernels (ring index arithmetic with W a power of two; positions below the window
   start; `end - match_end` = 0; history rows for request-pool row 0, the padding row; tokens outside int32), kernel
   compilation at first use on the serving path (a Triton kernel compiled lazily in the middle of a request stalls
   that request: which kernels are warmed at startup and which are not?), anything that throws inside graph capture,
   and behaviour when the draft graph cannot run (eager path).
D. **State kept between calls**: the ring is per request-pool row and rows are reused. For each path that starts or
   restarts a request (new request, later turn with a cached prefix, chunked prefill over several passes, a request
   prefilled in the same batch as running decodes, retraction / preemption and re-admission, abort, the disaggregated
   prefill path), show that the ring is rewritten before the first decode step reads it, or show the path where it is
   not. A stale ring cannot change an output (see A) but must be reported. Also: is any of this state shared between
   requests, between TP ranks (each rank has its own copy: can two ranks ever disagree on the proposals, and what
   happens downstream if they did)?
E. **Memory**: bytes allocated by the piece on every rank (ring, `best`, scratch inside the graph), pinned host
   memory at prefill, and anything proportional to prompt length or batch size. The run's limit is stock + 2 GB per GPU
   at the peak of the full run; the Nov 19 run read -7.9 GB with these flags.
F. **Performance traps** (not a rule, but say if you see one): host-side work added per decode step (Python, eager
   kernel launches, syncs such as `.item()` / `.cpu()` / `.tolist()`), work added per prefill pass, the cost of the
   search at 32 requests.
G. **The patch as a file**: at most 400,000 bytes, only source / JSON under `python/sglang/` and nothing under
   `srt/model_loader/`, no added line over 400 characters, made with the same diff options as PL9q12 (not `-U1`).

Give a verdict per letter (PASS / FAIL / CONCERN) and one overall line: "submit as is", "submit after fixing: ..." or
"do not submit: ...". Rank your findings by (likelihood) x (cost to the run). A finding without a file:line or a
concrete input that triggers it counts as a question, not a finding; label it so.

## Exact artifacts (filled in when the candidate is frozen)

- Patch: `/home/ubuntu/okc-work/serving/patch-PL9q14.diff` (= `research/b119/patch-cand.diff`)
- sha256: `fc6dc650d18ae6920bb9b77cdd3c0a5238efe4c7804e5ca04ddfc24e3d3804c6`, size 394,900 B
- Tree: `research/b119/tree-cand` (base checkout 297e54fd + patch); reference trees: `wt-codex-q12` (PL9q12),
  `research/b114/tree-q12s` (PL9q12 with comments stripped).
- Flags: `--flag swa-full-tokens-ratio=0.15 --flag "no enable-hierarchical-cache" --flag enable-layernorm-sp --flag cuda-graph-max-bs-prefill=2048 --flag mem-fraction-static=0.7406 --flag min-free-slots-delay=12 --flag layernorm-sp-lend-experts --flag layernorm-sp-pipeline-pull --flag layernorm-sp-pipeline-part-tokens=16384 --flag chunked-prefill-size=49152 --flag max-prefill-tokens=49152 --flag layernorm-sp-expert-replicas=1`
- Judge's fixed flags: `/home/ubuntu/okc-work/serving/flags` and RULES.md.
- Constants in `kernels/ops/speculative/dflash.py`: `W = 131072`, `N_MIN = 12`, `CONF_MAX = 0.7`, `CONF_SLOTS = 3`. The
  gate added after this brief was first written: substitution also requires the stock walk's own confidence (product
  of the T=1 softmax probabilities of its first 3 greedy picks, recomputed from the step's lattice scores inside the
  apply kernel) to be below 0.7. The lattice scores are exposed by `_SelectorDraftSampler.__call__` now returning
  them (the only change to stock-class code besides the new subclass).
- Edits made by Claude on top of Astra's U6 build (all in `kernels/ops/speculative/dflash.py`): constants `W` 16384 ->
  131072, `N_MIN` 16 -> 12, `CONF_MAX` 0.5 -> 0.7; `_apply_lookup`'s `BS` is a runtime argument instead of a constexpr
  and `ROWS` is `max(128, next_power_of_2(bs))`, so that one kernel variant serves every graph bucket (fewer Triton
  compiles at startup). The 27 unit tests were rerun after these edits (`/tmp/b116-lookup-test5.out`).
- Validation results so far: unit tests `wt-astra-dp/ASTRA_NOTES/test_lookup.py` 27 of 27 pass in the judge image
  (`/tmp/b116-lookup-test5.out`), incl. latency (search + apply inside a graph: 3-24 us per step, 112 us worst case at
  32 requests on periodic text); policy evidence `research/b115/fresh_F1.txt`, `research/b115/chooser_grid.txt`,
  `research/b115/job_h.txt`; shape / identity checks `rig/logs/b119-L0.out`. Rig ladder (pair against PL9q12, per-rank
  proposals, rungs, soak) and the live replay are running while you audit: `rig/logs/b119-*.out`, status lines
  prefixed `b119-` and `b115-L` in `rig/logs/chain-pl.status`.

## Addendum (Nov 19 10:10 UTC): two fixes after Astra's review R2 (`research/astra/R2b.raw`), applied in `wt-astra-dp`

The frozen PL9q14 (fc6dc650...) does NOT contain them; the candidate will be rebuilt once as PL9q15 after the Opus
audit reports, and every ladder step reruns on that tree.

1. **Ids outside the vocabulary** (R2 finding: a match followed by multimodal padding ids, or by ring slots never
   written, could be proposed and reach the embedding lookup): the ring is allocated filled with -1
   (`new_full`), `_seed_lookup` writes -1 for every id outside [0, vocab) BEFORE narrowing to int32, and
   `_apply_lookup` keeps the stock proposal when any of the 7 copied ids is negative.
2. **Verify logits that depend on request history** (R2 finding 1: custom logit processors, and by the same argument
   penalties and masks, see one request state at every row of a verify block, so with them the emitted text depends on
   what is proposed; true of stock's own proposals too): substitution is vetoed for the whole batch unless the verify
   is a plain greedy argmax. New worker predicate `_lookup_plain(batch)` (same conditions as stock's
   `_can_skip_verify_logits` except the logprob and selector-sample ones: all greedy, no grammar, no custom logit
   processor, no penalties, no logit bias, no sampling mask); the graph path stages tag 2 instead of 1 for every row
   when it is false, the eager path skips the substitution call.
Tests: `wt-astra-dp/ASTRA_NOTES/test_lookup_guard.py` (13 new) + `test_lookup.py` (27): 40 pass in the judge image
(`/tmp/b116-lookup-test9.out`).
Astra's other verdicts: state PASS, kernels PASS with fix 1, startup / hangs PASS on inspection, memory PASS (ring
17.3 MB per rank), rank agreement CONCERN (the gate compares a float with a constant; my answer: the stock sampling
walk already compares rank-local probabilities with a shared uniform, the lattice inputs are identical on all ranks
after the collectives, the judge has run this tree's unsynchronised greedy path for days without a split, and the
ladder's step L1b compares all four ranks' proposals at every verify step with the lookup on).

## Addendum 2 (Nov 19 10:36 UTC): FINAL build PL9q17

`patch-PL9q17.diff`, sha256 0a54632d698105ca844c2b368c37d0720fa37a77ea89680c3adddb4c2d29b265, 397,609 B; tree
`research/b119/tree-cand` (rebuilt 10:34 UTC). Chain of deltas, each reviewed: PL9q14 -> q15
(`delta/q14-to-q15.diff`: out-of-vocabulary ids; plain-greedy veto) -> q16 (`delta/q15-to-q16.diff`: stop strings /
regexes; materialised penalties) -> q17 (`delta/q16-to-q17.diff`: no lookup under a reasoning parser or for requests
with `require_reasoning`). Tests after each step: 40 pass in the judge image (`/tmp/b116-lookup-test11.out`).
Live replay (b115): PL9q14 and PL9q15 builds: kernel == offline rule on 22,292 of 22,292 steps, 658 substitutions,
outputs exact 50 / 50 with the lookup on and off, +3.41% (fresh replies) / +4.38% (prompt text) tokens per step;
logit-bias request: 0 substitutions where the gate was met at 4 steps. Rerun on PL9q17 (cand3) and the rig ladder
(b119) pending.

## Addendum 3 (Nov 19 10:56 UTC): FINAL build PL9q20 (supersedes Addendum 2)

`patch-PL9q20.diff`, sha256 7c7eba34669160b2e1387bfd9154bb6028ab284e36e16df0d1d8418459b2f761, 397,344 B; tree
`research/b119/tree-cand` (rebuilt 10:51 UTC). Review chain: q14 -> q15 (out-of-vocabulary ids; plain-greedy veto)
-> q16 (stop strings / regexes; materialised penalties) -> q17 (server-level reasoning-parser gate: WRONG, the
parser defaults to 'muse' for this model, the gate would have disabled the lookup on the judge; caught by Astra and
by helpers b114 and b115) -> q18 (per-request `require_reasoning` + session veto) -> q19 (self-opened detector veto)
-> **q20 = q16 + session veto only**. Why the reasoning vetoes were dropped: on Muse every `/v1/chat/completions`
request has `require_reasoning` (auditor's Addendum 4), the judge's route is unknown (token ids proven, route not),
and the only thing those vetoes protect is the `reasoning_tokens` usage counter's overshoot at the length cap, which
moves with block boundaries that stock itself does not hold fixed (batch-dependent lattice numerics). The veto covers
what can change emitted tokens or text: non-plain verify logits, stop strings / regexes, sessions.
Evidence on the builds: unit tests 40 pass on the q20 source (`/tmp/b116-lookup-test14.out`); live replay (b115)
cand1-cand3: kernel == rule on 22,292 / 22,292 steps, 658 substitutions, outputs exact 50 / 50 on and off, lookup
alive with `reasoning_parser = muse`, logit-bias and stop-string vetoes block 4 steps each; cand4 on q20 with a
chat-route check and the rig ladder (b119 chain4: L1f, L1e, L1b, L1c, compares, L2r, L2s) are running.
