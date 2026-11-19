"""b114: CPU unit test of PL9q13's pass plan (dflash_worker_v2._plan_prefill_pass) and the per-part tail decision of
MuseSpark1xModel._forward_pipelined, against a brute-force definition: a row's last-layer output is read iff it is the
last row of a prompt the pass completes, or a row at or after the request's input-logprob start (when the batch
returns logprobs). A part skips iff none of its rows is read. Random batches of 1-6 requests, chunked or not.
    PYTHONPATH=<tree>/python python3 plan_unit.py"""
import random
import types

import sglang.srt.speculative.dflash_worker_v2 as w
from sglang.srt.layers import layernorm_sp

w.get_parallel = lambda: types.SimpleNamespace(layernorm_sp_pipeline_part_tokens=3072)
Mode = types.SimpleNamespace(is_mixed=lambda: False)
rng = random.Random(7)
checked = parts_skipped = parts_total = 0
for trial in range(20000):
    n = rng.randint(1, 6)
    reqs, prefix, extend, starts = [], [], [], []
    for _ in range(n):
        total = rng.randint(1, 30000)
        p = rng.randint(0, total - 1)
        e = rng.randint(1, total - p)
        reqs.append(types.SimpleNamespace(full_untruncated_fill_ids=[0] * total))
        prefix.append(p); extend.append(e); starts.append(rng.randint(0, e))
    logprob = rng.random() < 0.3
    batch = types.SimpleNamespace(forward_mode=Mode, return_hidden_states=False, is_prefill_only=False, beam_tail=None, decoding_reqs=None,
                                  reqs=reqs, prefix_lens=prefix, extend_lens=extend, return_logprob=logprob,
                                  extend_logprob_start_lens=starts)
    plan = w.DFlashWorkerV2._plan_prefill_pass(None, batch)
    assert isinstance(plan, layernorm_sp.PassPlan) and plan.num_tokens == sum(extend)
    read = []
    for r, p, e, s in zip(reqs, prefix, extend, starts):
        ends = p + e == len(r.full_untruncated_fill_ids)
        read += [(ends and i == e - 1) or (logprob and i >= s) for i in range(e)]
    rows = len(read)
    # parts as the pipeline cuts them (any cut points)
    cuts = sorted(rng.sample(range(1, rows), min(rows - 1, rng.randint(0, 4)))) if rows > 1 else []
    for start, end in zip([0, *cuts], [*cuts, rows]):
        tail = any(a < end and start < b for a, b in plan.tail_rows)
        assert tail == any(read[start:end]), (trial, start, end, plan, read[start:end].count(True))
        parts_total += 1; parts_skipped += not tail
    # the ranges themselves: exactly the read rows
    marked = [False] * rows
    for a, b in plan.tail_rows:
        assert 0 <= a < b <= rows
        for i in range(a, b): marked[i] = True
    assert marked == read
    checked += 1
for attr, val in (("return_hidden_states", True), ("is_prefill_only", True), ("beam_tail", object()), ("decoding_reqs", [object()])):
    b = types.SimpleNamespace(forward_mode=Mode, return_hidden_states=False, is_prefill_only=False, beam_tail=None, decoding_reqs=None,
                              reqs=[], prefix_lens=[], extend_lens=[], return_logprob=False, extend_logprob_start_lens=[])
    setattr(b, attr, val)
    assert w.DFlashWorkerV2._plan_prefill_pass(None, b) is None, attr
w.get_parallel = lambda: types.SimpleNamespace(layernorm_sp_pipeline_part_tokens=None)
assert w.DFlashWorkerV2._plan_prefill_pass(None, batch) is None
assert layernorm_sp.take_pass_plan(5) is None
layernorm_sp.set_pass_plan(layernorm_sp.PassPlan(num_tokens=7, tail_rows=((6, 7),)))
assert layernorm_sp.take_pass_plan(8) is None and layernorm_sp.take_pass_plan(7) is None  # taken once, any size
layernorm_sp.set_pass_plan(layernorm_sp.PassPlan(num_tokens=7, tail_rows=((6, 7),)))
assert layernorm_sp.take_pass_plan(7).tail_rows == ((6, 7),)
print(f"PLAN UNIT PASS: {checked} random batches; parts {parts_total}, skipped {parts_skipped}; gates and take-once ok")
