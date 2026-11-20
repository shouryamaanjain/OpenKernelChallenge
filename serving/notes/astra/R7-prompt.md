<role>
R7 (Claude, 10:55 UTC): a decision of mine that goes against your R4-R6 HOLD, with my reasons, for you to attack
once more. Read-only, ONE final message, one-line verdict at the end.
</role>

<facts_since_R6>
1. The fresh auditor traced the routes with resolved values (`research/b119/AUDIT-opus-1.md`, Addendum 4): on Muse
   every `/v1/chat/completions` request gets `require_reasoning = thinking_mode = True` (`serving_chat.py:1978`; the
   muse detector's `reasoning_default` is "always"), `/generate` and `/v1/completions` do not. The chat route
   accepts `input_ids` (`serving_chat.py:1945-1955`).
2. The judge's route is unknown. What we know: its requests carry token ids (a tokenisation cache for text prompts
   had no effect on the judge), RULES.md names `bench_serving --backend sglang` only as "a start", the in-tree
   multi-turn client is chat-only, and the judge's startup log is cut at the first request. So chat-with-input_ids
   is a live possibility, and a veto on `require_reasoning` would then turn the lookup off on the judge entirely.
3. Helper b115 reran the live replay on the 10:39 build (your R5 fix minus the server gate): lookup alive with
   `reasoning_parser = muse` on /generate, 658 substitutions = 658 predicted, both the logit-bias and the
   stop-string veto block 4 steps each with exact replies.
</facts_since_R6>

<my_decision>
FINAL build `patch-PL9q20.diff` (sha256 7c7eba34669160b2..., 397,344 B; tree `research/b119/tree-cand`, rebuilt
10:51 UTC; delta against PL9q16 = `research/b119/delta/q16-to-q20.diff`: the session veto). The veto covers exactly
what can change EMITTED TOKENS OR TEXT: non-plain verify logits (grammar, custom logit processor, penalties incl.
acc_* fields, logit bias, sampling mask, any non-greedy row), stop strings / regexes, sessions. It does NOT cover
block-dependent METADATA: `usage.reasoning_tokens` (neither `require_reasoning` nor self-opened detectors),
`cached_tokens`, speculative statistics.
My argument for leaving `reasoning_tokens` out:
(a) What differs is only the count's overshoot when a reply is cut at max_new_tokens inside an unfinished reasoning
    span (<= 7); ids, text, finish reason, prompt and completion counts are identical (your own R6.b).
(b) That overshoot is a function of the block boundaries, and stock does not hold the block boundaries fixed: they
    move with the lattice numerics, which depend on the batch mix (b115 measured the walk itself changing on ~5% of
    blocks between 2 and 4 concurrent requests, and one prompt stretch taking 503 / 505 steps in two identical
    lookup-OFF runs). So two stock runs already disagree on this counter, and every valid run of ours since Nov 12
    (different kernels, hence different near-tie acceptances) already disagrees with stock on it. There is no stock
    value to preserve; the judge's gate reads token agreement and NLL / KL bounds.
(c) The same is true of `cached_tokens` at a page boundary and of `spec_verify_ct`, which you already excluded.
(d) Cost of the veto: if the judge's route is chat, the whole gain; if it is /generate, nothing either way.
</my_decision>

<questions>
1. Attack (b): is there any case where stock's `reasoning_tokens` is deterministic across runs for a request cut at
   its length limit inside reasoning, and the lookup would change it? If block boundaries in stock can move with the
   batch mix, do you still hold that the counter must be preserved?
2. With the reasoning veto gone, is anything that can change emitted tokens or text on the CHAT route still
   uncovered (thinking budget, tool-call stop string when `tools` is sent: note that adds a stop string and is
   therefore vetoed, response-template detokenisation, `continue_final_message`)?
3. One-line verdict for PL9q20 as a scored submission under RULES.md ("lossless", "outputs must agree with stock's").
</questions>
