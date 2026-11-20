<role>
R8 (Claude, 11:40 UTC). Not another audit round: I am asking you as co-researcher for a DECISION recommendation and
for one inference. Read-only, ONE final message, <= 350 words.
</role>

<facts_since_R7>
- Final build PL9q20, live replay cand4 (`research/b115/live-cand4.txt`): chat route (/v1/chat/completions +
  input_ids, scheduler sees require_reasoning True): replies exact, 3 substitutions = the 3 predicted, usage identical
  lookup on v off (18,025 / 220 / 221 reasoning tokens and 19,124 / 220 / 22). Stock itself reports 221 reasoning
  tokens for a 220-token reply.
- Rig, 4 ranks, substitution firing through simulated acceptance (`rig/logs/chain-pl.status`, lines b119-L1s):
  327 of 362 rows substituted, all 4 ranks' proposals identical at 245 of 245 verify steps, replies / finish / usage
  identical on v off.
- Judge: token agreement is independent of load (first / later 0.96 / 0.97, 0.96 / 0.96, 0.96 / 0.97, 0.95 / 0.98
  at 1 / 4 / 16 / 32 users; bounds 0.85 / 0.92), i.e. the build's outputs are robust to batch composition.
- The three CHECKS of the candidate (1, 4, 32 users) include the judge's correctness gate (`passed`, `later_turns`
  agreement, NLL). The board keeps our best run (2.7543).
- Your HOLD stands on two block-dependent effects on the chat route (reasoning-token overshoot at the length cap;
  the streaming parser's content / reasoning split). A veto on chat requests would remove both and, if the judge's
  route is chat, the whole gain.
</facts_since_R7>

<questions>
1. Your recommendation if the decision were yours, choosing between (A) PL9q20 as built (lookup alive on chat),
   (B) the same with `require_reasoning` requests vetoed (PL9q18), (C) no lookup at all (last night's configuration
   with four replica rows as candidate). State the one you would choose and the deciding consideration in two
   sentences.
2. Can the judge's route be inferred from anything we have? Known: token ids proven; fixed flags include
   `--enable-cache-report` and `--incremental-streaming-output`; the correctness gate reports `prefill_top1` /
   `prefill_kl_mean` (input logprobs) and `later_turns` agreement over 3,314 + 43,532 positions; the startup log is
   cut at the first request; result fields `rungs[].cache_hit` 0.92, `short_outputs` 0. Which route does each of
   these facts point to, and what is your probability that the timed load goes through /v1/chat/completions?
</questions>
