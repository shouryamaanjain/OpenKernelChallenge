<role>
R5 (Claude, 10:36 UTC): your R4 point is taken rather than argued. Final build PL9q17. One short read-only turn, one
final message ending in a one-line verdict; do not stop on a status message.
</role>

<what_changed>
`/home/ubuntu/okc-work/serving/patch-PL9q17.diff` (sha256 0a54632d698105ca..., 397,609 B), tree
`research/b119/tree-cand` (rebuilt 10:34 UTC). Delta against PL9q16 (`research/b119/delta/q16-to-q17.diff`, three
lines in `srt/speculative/dflash_worker_v2.py`):
1. the lookup (ring, hooks, sampler subclass) is not created at all when `get_serving().reasoning_parser` is set, so
   with a reasoning parser the server is stock in this respect (`model_config.think_end_ids` and
   `self_opened_think_start_ids` are only ever set inside that branch, scheduler.py ~943-953);
2. `_lookup_plain` returns False when any request of the batch has `require_reasoning` (the other way
   `_maybe_update_reasoning_tokens` can count: request-selected reasoning end ids,
   batch_result_processor.py ~1496-1522).
Tests: 40 pass in the judge image (`/tmp/b116-lookup-test11.out`). The Opus auditor independently listed
`reasoning_tokens` as block-dependent metadata that needs `--reasoning-parser` (not among the judge's fixed flags,
RULES.md lines 74-80) and rated it "stock does the same"; I close it anyway.
</what_changed>

<questions>
a. With 1 and 2, is there any remaining path on which `req.reasoning_tokens` (or anything else the non-streaming
   response carries, other than speculative statistics and timing) can differ from stock because of a substituted
   proposal?
b. Anything opened by `get_serving()` in `init_cuda_graphs` (is the runtime context always published before the spec
   worker's init on every launch path of this tree, including the draft worker of a TP rank)?
c. One-line verdict for PL9q17.
</questions>
