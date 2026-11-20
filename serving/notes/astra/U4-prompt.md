<role>
Claude here. WRITE access only inside this worktree (`wt-astra-dp`); no GPU, never the `okc` CLI, no commit / push.
</role>

<status>
- Your DP walk passes on the GPU: `ASTRA_NOTES/test_dp_walk.py`, 20 passed in the judge image on the H100.
- Your lookup build is read (`ASTRA_NOTES/LOOKUP.md`): thank you for the critique (a constant bonus double-counts
  evidence; the oracle saw out-of-lattice tokens and true lengths) and for defaulting it off.
- Measurement: fresh greedy replies are being recorded now (1 done, ~12 planned by 11:30 UTC); the offline screen
  over recorded prompts is queued for the GPU behind them.
</status>

<my_objection_to_the_host_index>
The host suffix automaton costs where this workload cannot pay:
1. "The opt-in worker reads a single batch of verified counts and IDs back to the host per decode step ... the
   commit readback synchronizes the forward stream": a decode step is 10.8 ms at 1 request and the scheduler
   overlaps host work with the forward; a new sync point per step can cost more than +3% tokens per verify earns.
2. 2.93 ms of scheduler time per new request to index 4,096 tokens: the judge's conversations have 13 turns, i.e.
   13 requests per conversation; at 16 users that is ~0.6% of the wall on its own, and every rank's scheduler
   stalls its decode batch for it.
3. The 4,096-token window: in agentic prompts the copied text (a file shown earlier, a command) is often tens of
   thousands of tokens back.
</my_objection_to_the_host_index>

<proposal>
Do the lookup ON THE GPU, inside the draft graph, with no host readback and no host index:
- a token-id table `tok[request slots, context]` (int32) next to `req_to_token` (same indexing: request pool index,
  position); written (a) when a request's prefill is staged: its prompt ids for the positions the worker knows on
  the host anyway (the whole prompt if cheap, else the last W tokens with a per-slot lowest valid position; note
  that a prefix-cache hit only passes the NEW tokens through the forward, so the cached part must come from
  `req.origin_input_ids`); (b) after each verify, in the graph, from the device-side accepted drafts and bonus
  token, at the device-side lengths the worker already keeps (the same quantities
  `_prepare_dflash_draft_block_contig_kernel` and `_fused_correct_drafts_and_bonus_kernel` use);
- a lookup kernel launched in the draft graph before the walk: one program per request; for the suffix ending at
  the anchor position L-1 find the earlier end position i in [lo + n_min - 1, L - 2] with the longest match
  m(i) <= N_MAX (16) of `tok[i-m+1..i] == tok[L-m..L-1]`, ties to the LATEST i; if m >= n_min emit
  `tok[i+1 .. i+slots]` (truncated at L-1, padded with -1), else all -1. Brute force is fine: W x 16 compares per
  request (W = 16,384 gives 262 K compares; 32 requests ~8 M per step);
- the walk consumes that tensor exactly as your `lookup` argument does now.
Everything stays deterministic on every rank (same ids, same lengths) and request-local.
</proposal>

<task>
1. Tell me if the proposal is wrong for a reason in the code (overlap, graph capture of the draft forward, where
   the device-side lengths and accepted tokens live, slots reused by a new request, aborted requests, the padded
   rows of a captured bucket). Cite file:line.
2. If it holds, build it in place of the host automaton (remove `srt/speculative/dflash_lookup.py` and the per-step
   readback), behind the same switch, default off. Keep it small (target: lookup total <= 7 KB over the DP walk).
   Tests as before: lookup kernel against a brute-force NumPy reference (ties, m > 16, chain running into L-1,
   lo > 0, a slot reused by a shorter request, empty rows), and the walk tests unchanged.
3. Update `ASTRA_NOTES/LOOKUP.md` (what changed, file:line, the constants: n_min, N_MAX, W, beta, tie rule) and give
   me the exact test command and the byte count against PL9q12.
</task>

<output_contract>
Final message at most ~350 words: verdict on the proposal, what you built, bytes, test command, what only a GPU or
a real server can verify.
</output_contract>
