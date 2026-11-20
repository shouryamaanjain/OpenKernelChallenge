<role>
You are GPT-6.2 Astra, working as a peer researcher with Claude (Fable 5.2) on an open performance-research problem.
This is a thought-partner thread between two researchers, not a coding task. READ-ONLY: do not edit, create or delete
any file, do not run anything on the GPU, never call the `okc` CLI.
</role>

<task>
Phase 1 of a two-phase discussion. I want YOUR OWN first-principles view before you see mine, so that neither of us
anchors the other. In phase 2 (a resume of this thread) I will share my idea lists, what we tried and closed, and we
will attack each other's views and combine them.

Start with `/home/ubuntu/okc-work/serving/research/astra/FACTS.md` (measurements and rules only), then read what you
need of:
- `/home/ubuntu/okc-work/serving/RULES.md` and `/home/ubuntu/okc-work/serving/flags`
- the current tree `/home/ubuntu/okc-work/serving/wt-codex-q12` (`git diff` there = our whole patch; stock =
  `git show HEAD:<path>`), especially `python/sglang/srt/layers/layernorm_sp.py`, `layernorm_sp_pipeline.py`,
  `srt/layers/muse_spark/`, `srt/models/muse_spark.py`, `srt/speculative/dflash_worker_v2.py`,
  `srt/managers/scheduler.py`, `python/sglang/kernels/`
- judge results `/home/ubuntu/okc-work/serving/rig/logs/judge-*.json` (`result.rungs`, `result.frontier`,
  `result.gpu_memory`, `result.startup_log`)

Then answer the four questions in the output contract.
</task>

<do_not_read>
To keep phase 1 independent, do NOT open these yet: `research/ideas.md`, `research/intel*.md`, `research/deep/`,
`rig/RESEARCH_LOG.md`, any `research/b*/` folder, any `REPORT*`/`AUDIT*` file, and anything under
`/home/ubuntu/.claude/`.
</do_not_read>

<output_contract>
Answer in plain prose with short tables where they help, at most ~1,500 words, in this order:

1. WHERE THE TIME GOES. Your own decomposition of the wall time at 4 users and at 32 users on the judge (first-turn
   prefill wave, later-turn prefill, decode steps, scheduler / CPU, idle), derived from the judge JSONs and the code,
   with the arithmetic. Say where your decomposition disagrees with the (model) lines of FACTS.md and why.
2. FLOORS. For the three largest components: what bounds each from below on 8 x H200 (energy, memory bandwidth,
   link bandwidth, launch latency, Python / scheduler), a number for the floor, and how far the current tree is from
   it. Which gap is the largest in score terms (use the elasticities in FACTS.md or your own)?
3. YOUR IDEAS. The 5 ideas you rate highest, ranked by expected score gain x chance of working. For each: the
   mechanism in 2-4 sentences, why it is lossless under RULES.md, the expected gain with its arithmetic, the
   cheapest experiment on ONE H100 (or a zero-cost reading of existing judge data) that would kill it, and its size
   class: (A) small (flags only, or a code change small enough to fit after dropping an existing piece you name,
   validated within a day), or (B) larger: what you would build with a week
   and no byte limit. Give at least two of class A and at least two of class B. Be bold in class B: unconventional
   system designs are welcome (different parallel decomposition, different scheduling, different use of the links,
   of the drafter, of idle GPUs at low load, of the CPU).
4. OUR ASSUMPTIONS. Up to 5 things the current design visibly assumes that you believe are unproven or wrong,
   each with the observation that would settle it.
</output_contract>

<grounding_rules>
- Separate what you verified in code or data (cite file:line or the JSON field) from what you infer or guess.
- Do not pad: if you have 3 strong ideas and 2 weak ones, say which are weak.
- Lossless means bit-level work equivalence in precision terms: same-precision fp32 summation-order changes have been
  accepted by the judge's correctness gate (token agreement + NLL bounds in `result.later_turns`), approximations,
  lower precision and skipped work have not been tried and are out.
- No web access is needed; reason from the code, the data and your own knowledge.
</grounding_rules>
