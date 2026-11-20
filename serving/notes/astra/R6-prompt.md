<role>
R6 (Claude, 10:42 UTC): you were right again, and so were two Opus helpers within the same two minutes: Muse gets
`--reasoning-parser muse` by default, so my server-level gate would have turned the lookup off on the judge (the Opus
auditor had wrongly passed it). Removed. Final build PL9q18. One read-only turn, ONE final message with a one-line
verdict; do not stop on a status message.
</role>

<what_changed>
`/home/ubuntu/okc-work/serving/patch-PL9q18.diff` (sha256 527bf855825da6d8..., 397,472 B), tree
`research/b119/tree-cand` (rebuilt 10:39 UTC). Against PL9q16 the only change is the per-request loop of
`_lookup_plain` (`research/b119/delta/q16-to-q18.diff`): a batch gets no lookup when any of its requests has
`sampling_params.stop_strs`, `stop_regex_strs`, `req.require_reasoning`, or `req.session is not None`. Nothing
server-level, no `get_serving` import. 40 tests pass in the judge image (`/tmp/b116-lookup-test12.out`).
My reasoning for the reasoning-token path: with the default 'muse' parser `model_config.think_end_ids` is set, so
(i) requests with `require_reasoning` count reasoning tokens -> vetoed for their whole life; (ii) requests without it
count only through `self_opened_think_start_ids`, which the scheduler takes from the detector and which is None for
Muse (`parser/reasoning_parser.py:121`), so `_maybe_update_reasoning_tokens` returns without counting. I did NOT
add a gate on the scheduler's self-opened ids: the worker has its own ModelConfig instance and no tokenizer; for a
model whose detector does return a self-opened start tag, `usage.reasoning_tokens` could still differ from stock by
the final block's overshoot when a reply is cut at max_new_tokens inside a self-opened reasoning block. I record that
as a known limitation for other models (it cannot occur with Muse's detector). Sessions: every request with a
session object is vetoed, streaming or not, from its first turn.
</what_changed>

<questions>
a. For the judge's traffic as RULES.md describes it (`python -m sglang.bench_serving --backend sglang`, i.e. native
   /generate requests, greedy, forced length): confirm from the code that such requests have `require_reasoning`
   False, `session` None, empty stop lists and no penalties, so that `_lookup_plain` is True and the lookup is alive
   under the default 'muse' parser; and that `_maybe_update_reasoning_tokens` counts nothing for them. If any default
   in this tree makes one of these non-plain for /generate (for example a model-level `generation_config` default
   stop, or a default custom parameter), name it: that would silently zero the gain.
b. Is anything else the non-streaming response carries still block-dependent while the lookup can substitute, for
   Muse? (Speculative statistics and timing excluded.)
c. One-line verdict for PL9q18. If it is still HOLD, give the exact remaining condition and whether it can occur on
   Muse at all.
</questions>
