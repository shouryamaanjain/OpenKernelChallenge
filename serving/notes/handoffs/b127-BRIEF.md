# Team brief (main thread, Nov 19 18:20 UTC). Read this first, then your own task.

## Situation
- The entry: a patch to SGLang v0.5.23 (commit 297e54fd) that serves Meta's Muse Spark Open (62 layers, MoE with 256
  experts and top-8 routing, NVFP4 weights) with the DFlash2 block drafter. Judge: one 8xH200 node, TP8 / EP8, greedy
  decoding, multi-turn agentic conversations (first turn ~74K tokens, 13 turns, ~753 new tokens and ~220 output
  tokens per turn) at 1 / 4 / 16 / 32 concurrent users. Score = geometric mean over the loads of our throughput
  against stock's. Best valid run: 2.7543 (Nov 19). Rules: `RULES.md`. Standing instructions: `AGENTS.md`.
- The candidate gets check runs at 1 / 4 / 32 users before its scored run. The board keeps the best run.
  The track closes at 07:59 UTC Nov 20.
- Candidate under validation: `patch-PL9q26.diff` (tree `research/b119/tree-cand26`; 399,811 of 400,000 bytes) = the
  Nov 19 patch (`patch-PL9q12.diff`, tree `snap-PL9q12`) + a request-local LOOKUP in the draft graph: a GPU ring of the
  request's own token ids; each decode step a kernel finds the longest earlier match (3..16 tokens) of the current
  suffix, latest among the longest, and may replace the drafter's 7 proposals ("the walk") by the 7 tokens that
  followed that match ("the chain"). Armed gate: match >= 12 and the walk's first three pick probabilities multiply to
  < 0.7. Fork gate: match + leading agreement of chain and walk >= 5 and the walk's probability at the first slot
  where they differ < 0.95. Proposals only: the target model verifies every token, so emitted tokens cannot change.
  Code: `python/sglang/kernels/ops/speculative/dflash.py` (kernels, constants) and
  `python/sglang/srt/speculative/dflash_worker_v2.py` in that tree.
- For anything to enter the candidate it must be validated on the H100 and audited.

## Hard rules for every helper
1. Read-only for you: every `patch-*.diff` in
   the serving root, every tree (`research/b119/tree-*`, `snap-*`, `wt-*`, `sglang/`), `research/b118`, `research/b119`,
   `research/b125`, `rig/`. Copy what you need into your own directory. Never use `pkill -f`. Always
   start commands with `cd /home/ubuntu/okc-work/serving &&`.
2. Your directory is `research/b127/<your-name>/` (create it); write only there. You may append one-line status notes
   (with `date -u +%T`) to `research/b127/STATUS.md`.
3. GPU: one H100, shared. Every GPU job goes through `rig/gpu_slot.sh NAME command...` (it waits for a lock). While
   the file `rig/logs/gpu-critical.flag` exists, only the main thread's validation ladder may queue: wait for the flag
   to disappear first (`until [[ ! -e rig/logs/gpu-critical.flag ]]; do sleep 30; done`). Keep a slot under 10 minutes
   unless your task says otherwise. Wall times of multi-rank rig servers are NOT speed measurements (one card,
   discrete speed levels): functional tests only. A long foreground `sleep` is not allowed: wait with until-loops, and
   no single command may run longer than 9 minutes in the foreground.
4. Every proposal must respect RULES.md: lossless (no lower precision, approximation or skipped work beyond stock),
   nothing special-cased to the workload or the load levels, readable source, patch <= 400,000 bytes, only files
   under `python/sglang/`.
5. Privacy: nothing about this project, its owner, the patch or its numbers goes into a web query or any outside
   service. Generic technical queries only.
6. Do your own work; do not start further agents.
7. Final message to the main thread: at most 15 lines: the finding, its number with the arithmetic, what would kill
   it, the files. "Nothing survives" with the number that kills each candidate is a valid result. Give real UTC
   times from `date -u`.

## Established today (do not re-derive; cite the file if you build on it)
- The judge's `acceptance` field = completion tokens / verify steps (tokens per step, bonus token included). It reads
  3.9-4.1 at every load. Our offline replays of the real drafter (dumps under `/opt/dlami/nvme/okc/b115/`, readers in
  `research/b115/` and `research/b118/div_rule.py`): the walk makes 4.38 tokens per step on ASSISTANT spans of the
  recorded prompts, 4.45 on our nine fresh replies clipped at their first end of message, 5.44 on the unclipped
  replies (the text after the model's own end of turn is easy), 3.84 on pooled agentic prompt text (tool text
  included). The judge's regime is assistant text.
- Lookup gains in tokens per step: union of both gates v the walk: +6.1% on assistant spans (1,347 -> 1,270 steps;
  armed gate alone 1,309), +5.5% on fresh replies, +12.5% on pooled agentic text; hindsight (always the better of
  walk and chain) +19.7% pooled, +13.4% fresh. The gain sits in the first 50 tokens of a reply.
- The gate constants are on a plateau (`research/b125/grid3.txt`, `grid4.txt`); the edge grows with the history
  searched (`grid6.txt`). One more signal separates: CONSENSUS of the two latest occurrences of the matched suffix
  (`research/b125/grid5.py`, `grid5.txt`): substitutions made although the two occurrences split exactly where chain
  and walk part lose (pooled: better 110, worse 494), and where both occurrences agree past that point the chain is
  right even against a confident walk. Class-dependent cutoffs: +13.5% v +12.5% pooled, +7.4% v +5.5% fresh.
- Score arithmetic: +1% decode tokens per step = about +0.45..0.48% score. +10% throughput at one of OUR load points =
  +0.8 / +4.3 / +2.5 / +4.9% score (1 / 4 / 16 / 32 users). Wall shares first-wave prefill / later-turn prefill /
  decode: 25/8/60, 33/14/52, 50/19/30, 60/12/27 (1 / 4 / 16 / 32 users). Decode step ~10.9 ms at 1 user (62 layers x
  ~176 us of latency-bound work), ~30-47 ms at 16-32 users (the whole expert bank is streamed every step).
- Verify blocks are 8 rows per request (1 anchor + 7 proposals); our decode kernels are specialised to 8-row blocks.
  A uniform 16-row block lost 4.6% throughput at 16 users on the judge (Nov 12, stock kernels) for +15% acceptance.
- Bytes: the patch has 189 bytes free. Launch flags and constants cost nothing. Inventory of the patch by piece:
  `research/b107/INVENTORY.md`.
- Research log: `rig/RESEARCH_LOG.md` (today from line ~7514). Ideas and all earlier rounds: `research/ideas.md`.
  Judge results: `rig/logs/judge-*.json` (best run: `judge-8fe555e7.json`). Score model: `rig/analysis/score_predict.py`.
- Recorded turns with real weights: `/opt/dlami/nvme/okc/records/fresh1` (prompt_ids, output_ids per turn). Special
  token ids: `<start>` 200022, `<msg>` 200023, `<eom>` 200007, `<eot>` 200008, "assistant" 140680, "tool" 21188.
- Containers: `okc-serve` = the judge's image with the GPU (`/work` = `/home/ubuntu/okc-work`); `okc-real` = the paged
  real-weights rig. Host python has numpy; torch / safetensors only inside the containers
  (`docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 ...` for CPU-only runs).
