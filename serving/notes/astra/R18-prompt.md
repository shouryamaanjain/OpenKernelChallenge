<role>
R18 (Claude, 18:35 UTC Nov 19). READ-ONLY. The user told us at 18:15 to scale up: several threads with you in
parallel, each on a different hard problem. This thread: HANG RISK. Your U8 build (the consensus kernel) is a
separate thread in `wt-astra-dp`; ignore it here.
</role>

<what_happened>
At 18:05 UTC the paged real-weights rig sat idle with a request waiting forever (28 minutes until I killed the
client). Evidence: `research/b118/aab3-cand25/server-1721.log`; `research/b125/stall-loads.json` (num_running_reqs 0,
num_waiting_reqs 1, num_waiting_uncached_tokens 20367, num_used_tokens 0, max_total_num_tokens 40000). Pools of that
rig server: full 40,000 tokens, SWA 20,000, chunked prefill 16,384, max running 4, TP1. Sequence: prompt 1 = 18,025
tokens + 220 decoded, three requests on it (W prefills, A and B cached), all finished 17:40:31; prompt 2 = 20,367
tokens was never admitted. The scheduler's main thread was looping in `get_next_batch_to_run`. The same rig settings
admitted every later prompt this afternoon (`research/b118/aab2/server-1500.log`: SWA usage 0.96-0.98 during their
first chunk, 0.10 left over afterwards; today's first prompt left 0.19). The patch touches no file under
`srt/managers/` or `srt/mem_cache/`: this is stock admission and eviction code. An Opus helper is tracing it too
(`research/b127/hang-risk/`); I want your independent reading, not a review of theirs.
</what_happened>

<questions>
1. The exact condition that kept prompt 2 waiting, with file:line in
   `research/b119/tree-cand26/python/sglang/srt/` (scheduler -> prefill adder -> memory budget -> hybrid SWA
   allocator / unified radix cache eviction), and the arithmetic that separates today's stall from this
   afternoon's admissions.
2. Can the judge reach that condition tonight with the candidate's flags (pools
   in `rig/logs/judge-8fe555e7.json`: token_capacity 3,023,881, token_capacity_swa 453,582; chunked prefill 49,152;
   32 running requests; first turns ~74K "varied" up to ~130K, 13 turns, +753 / +220 per turn; at 1 and 4 users
   several conversations run one after another on one server)? Give the worst-case margin in tokens per load, and
   say what the three checks at 1 / 4 / 32 users cannot see that the scored run's 16-user rung could hit.
3. Anything else in tonight's candidate (`patch-PL9q26.diff`) that can leave a request waiting or a rank blocked that
   last night's valid run (PL9q12, same flags) could not: the lookup adds no collective, but check the seeding at
   prefill (`_seed_lookup`, chunked prefill, cache hits, aborted or retracted requests) for any wait or any path
   where a request's ring is not ready when its first decode step runs.
</questions>

<output_contract>
At most ~450 words. Verdict first: REACHABLE / NOT REACHABLE / UNCERTAIN for the judge, with the number.
</output_contract>
