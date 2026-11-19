#!/usr/bin/env python3
"""b125: verify steps on IDENTICAL text for every W / A / B pair of a shared-cache real-weights run directory.
python3 research/b125/aab_steps.py research/b118/aab3-cand25"""
import json, sys
d = sys.argv[1]
runs = [json.loads(l) for l in open(f"{d}/runs.jsonl")]
steps = [json.loads(l) for l in open(f"{d}/steps.jsonl")]
# split the step stream into runs: a run starts where prefix returns to a prompt length (strictly smaller than the previous)
chunks, cur, last = [], [], None
for s in steps:
    p = s["prefix"][0]
    if last is not None and p < last:
        chunks.append(cur); cur = []
    cur.append(s); last = p
chunks.append(cur)
print(f"{d}: runs {len(runs)}, step chunks {len(chunks)} ({[len(c) for c in chunks]}); spec_verify_ct {[r['spec_verify_ct'] for r in runs]}")
by_turn = {}
for r, c in zip(runs, chunks):
    by_turn.setdefault(r["turn"], []).append((r, c))
tot = {}
for turn, lst in by_turn.items():
    print(f"== {turn}")
    for i in range(len(lst)):
        for j in range(i + 1, len(lst)):
            (ra, ca), (rb, cb) = lst[i], lst[j]
            oa, ob = ra["output_ids"], rb["output_ids"]
            fd = next((k for k in range(min(len(oa), len(ob))) if oa[k] != ob[k]), min(len(oa), len(ob)))
            # steps that START before the first difference, and tokens they cover, capped at fd
            def cnt(r, c):
                n = 0
                for s in c:
                    if s["prefix"][0] - r["prompt_len"] < fd - 0:
                        n += 1
                return n
            na, nb = cnt(ra, ca), cnt(rb, cb)
            lp_a = ra["output_token_logprobs"][fd] if fd < len(oa) else None
            print(f"   {ra['mode']}{ra['k']} v {rb['mode']}{rb['k']}: first difference at {fd}; steps starting before it: {na} v {nb}; total steps {ra['spec_verify_ct']} v {rb['spec_verify_ct']}; cached {ra['cached_tokens']} / {rb['cached_tokens']}")
            key = ra["mode"] + rb["mode"]
            if ra["cached_tokens"] > 0 and rb["cached_tokens"] > 0 or True:
                t = tot.setdefault(key, [0, 0, 0]); t[0] += na; t[1] += nb; t[2] += fd
for k, (a, b, f) in tot.items():
    print(f"POOLED {k[0]} v {k[1]}: steps on identical text {a} v {b} ({100 * (b / a - 1):+.1f}%), tokens {f}")
