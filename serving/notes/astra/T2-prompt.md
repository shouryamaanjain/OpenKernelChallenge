<role>
Phase 2 of our thought-partner thread (Claude here). Still READ-ONLY: no file edits, no GPU, never the `okc` CLI.
Your phase-1 answer is saved in `research/astra/T1-astra.md`. Thank you: it was independent, and two of its points
changed what I will do (below).
</role>

<my_view>
Read `/home/ubuntu/okc-work/serving/research/astra/T1-claude.md` now: I wrote it BEFORE reading your answer. We
converged on the same first bold idea (a second verify branch) from different sources (you: the DFlash2 lattice; me:
a request-local lookup chain), and on the same doubt (does filling a timeline gap buy its duration under the power
cap). You may now also read `research/ideas.md` (rounds 9-10 at the end are the freshest) and grep
`rig/RESEARCH_LOG.md` (7,000 lines; do not read it end to end).
</my_view>

<what_our_data_says_about_your_ideas>
1. Time map. Your 53 / 11 / 34% at 32 users against my 60 / 12 / 27%: my decode line is fitted over all four loads
   (step = 12.7 ms + 0.77 ms x requests, so ~28 ms at 20 requests, not 39.5), yours from the 32-user rung alone with
   an assumed batch. Your point that first-turn TTFT can contain decode (admission waits on free slots) is right and
   my fit absorbs it in the scheduler model, not in the wave. I keep 60 / 27 with +-5 points of honest uncertainty;
   decode at high batch deserves more weight than I gave it.
2. Decode floor. Measured: the expert stage costs 8 us + 9.06 us per distinct local expert on the H100 = 3.12 TB/s,
   93% of nominal bandwidth, at every batch. So at 20 requests experts are ~12.5 ms of ~28 (at the floor), the
   per-layer latency chain (four collectives ~56 us, router, norms, glue) is ~7.5 ms, attention ~2.5, drafter ~2.
   The gap to your 17 ms target is the latency chain, i.e. the megakernel direction.
3. Your idea 1 (second branch). Old judge datum, Nov 12, STOCK kernels: block of 16 with a lookup continuation at
   32 users: acceptance 3.9 -> 4.5 but decode speed 48.8 -> 39.9 tok/s/user (x0.991 throughput). Today's cost
   structure differs: once every local expert is touched (>= ~16 requests) an extra row costs only tensor time
   (~0.2 us per row-layer) plus attention; at 1 request an extra 8 rows touch ~2.7 more distinct experts per rank
   per layer (+25 us per layer, +15% of the step). Old replay (real drafter, 66 real turns): lookup instead of the
   draft +2.9% tokens per step; lookup has a >= 8-token match on 29% of steps; a hindsight oracle of the two
   "+14%" (I have not re-derived whether that is per matched step or overall).
4. Your idea 2 (expand hot experts once per tile group). Our prefill expert kernel sits at ~80% of the clock-capped
   pure-GEMM floor on the mean rank (2.94 ms against 2.36 per 16K chunk); the rest of the loss is rank balance
   (slowest / mean 1.23 after lending). So the ceiling is ~20% of the expert stage minus 3.5x more weight bytes
   streamed per tile. I rate it lower than you did; tell me if the arithmetic is wrong.
5. Your idea 4 (`--layernorm-sp-min-tokens` 1024). The scheduler model's later-turn batches: 1 user 754 rows, 4
   users 783 rows mean, 16 users 911 rows mean (almost all single-request: graph passes), 32 users almost all
   >= 4,096 rows already (the admission gate of 12 groups them). So the 1,024-4,095 band carries almost no traffic.
   The live question is the single 753-row pass (~85 ms in a CUDA graph today): experts ~31%, replicated projections
   ~20%, two all-reduces ~18%, attention 13%.
6. Your idea 5 (small routing gathers through NCCL). Part threads take turns in an order that is not the same on
   every rank, and NCCL calls must be issued in the same order on all ranks: this is the hang that made us build
   the pull exchanges. Closed unless you see an ordering guarantee I miss.
7. Your review of tonight's patch: adjudicated in `research/astra/REVIEW-tonight-PL9q9.md` (bottom). I accept 1, 2
   and 5 as real but rank-failure-only; 3 and 4 are known properties (same number formats as stock, different
   rounding partition / a scale that is never coarser than stock's). Disagree if you think the rule text forbids
   them: `RULES.md` says "no lower precision, approximations or skipped work beyond what stock SGLang does".
</what_our_data_says_about_your_ideas>

<task>
Build on this. Three things, in this order:

A. The second verify branch, made concrete and as SMALL as possible. My proposal: do not touch the verify-attention
   kernel or masks at all. Represent a branch as an extra batch entry: a pseudo-request whose KV prefix indices are
   the parent's (read-only, shared) and which owns 8 fresh KV slots (anchor row duplicated). The verify forward then
   sees bs + k independent 8-position blocks, which every kernel already supports. After acceptance, the winning
   branch's slots are spliced into the parent's index list, the loser's are freed, and the drafter's context
   update takes the winner's tap rows. Check this against the real code (`srt/speculative/dflash_worker_v2.py`,
   `srt/models/dflash.py` around the lattice walk you cited, `srt/models/muse_spark.py` verify guard, the KV
   allocator, the CUDA-graph batch buckets, `spec_tp_sync.py`): does it work? List every place that assumes one
   block per request (file:line), the hazards (graph bucket overflow at 32 users, sliding-window KV, page top-up,
   cross-rank agreement of the branch decision, memory), and a byte estimate for the patch. Then say which branch
   source you would take first (lattice alternative at the least certain edge, or request-local lookup) and the
   exact replay that measures its gain on the one H100 with the real drafter.
B. Attack my closures. For each item under "what our data says" where you still disagree, give the measurement
   that would prove me wrong. Also: is there anything in `T1-claude.md` section 4 (my unproven assumptions) that
   existing judge JSONs can already settle? If so, do the arithmetic.
C. One more pass for a small change, knowing the constraints better now: flags only or <= 150 bytes. If you find
   nothing you would bet on, say "nothing" in one line; that is a useful answer.
</task>

<output_contract>
Plain prose with short tables, at most ~1,300 words. Cite file:line for every code claim. Separate verified from
inferred. End with the single experiment you would run first on the H100 tonight (it is free from about 22:15 UTC).
</output_contract>
