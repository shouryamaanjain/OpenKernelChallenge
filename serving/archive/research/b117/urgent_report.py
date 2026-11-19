#!/usr/bin/env python3
"""b117 urgent report (run inside okc-real; needs the tokenizer):
    python -I /work/serving/research/b117/urgent_report.py [/work/serving/research/b117/ab-cand]
Reads on.jsonl / off.jsonl (slot A), offlp.jsonl / onlp.jsonl (logprob runs) and probe.jsonl (teacher-forced prefill
probes) and prints, per turn: replies v the fresh1 record and v each other (first differing index + decoded text),
verify steps, and at the ON run's first divergence index the emitted token, its logprob and the top-3 in every run
that carries logprobs plus the probe (the target's non-speculative distribution at that position).
"""
import json
import os
import sys

from safetensors import safe_open
from transformers import AutoTokenizer

D = sys.argv[1] if len(sys.argv) > 1 else "/work/serving/research/b117/ab-cand"
REC = "/nvme/records/fresh1"
tok = AutoTokenizer.from_pretrained("/nvme/muse")


def load(name):
    out = {}
    p = os.path.join(D, name + ".jsonl")
    if os.path.exists(p):
        for line in open(p):
            r = json.loads(line)
            out.setdefault(r["turn"], []).append(r)
    return out


runs = {k: load(k) for k in ("on", "off", "onlp", "offlp")}
probes = load("probe")


def ref_ids(t):
    conv, turn = t.split("/")
    with safe_open(os.path.join(REC, conv, turn, "record.safetensors"), "np") as f:
        return f.get_tensor("output_ids").tolist()


def first_diff(a, b):
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if i is None and len(a) != len(b):
        i = min(len(a), len(b))
    return i


def txt(ids):
    return repr(tok.decode(ids))


def top3(entry):
    if not entry:
        return "-"
    return ", ".join(f"{tok.decode([e[1]])!r} {e[0]:.3f}" for e in entry)


turns = sorted(set().union(*[set(r) for r in runs.values()]))
for t in turns:
    ref = ref_ids(t)
    print(f"\n=== {t}")
    arms = {k: runs[k][t][-1] for k in runs if t in runs[k]}
    for k, r in arms.items():
        d = first_diff(r["output_ids"], ref)
        ctx = "" if d is None else (f": record {txt(ref[max(0, d - 6):d + 8])} | run {txt(r['output_ids'][max(0, d - 6):d + 8])}")
        print(f"  {k:6} v record: {'identical' if d is None else f'differs at {d}'}; verify steps {r['spec_verify_ct']}, "
              f"{r['tokens_per_step']} tok/step, {r['wall_s']} s{ctx}")
    names = list(arms)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = arms[names[i]]["output_ids"], arms[names[j]]["output_ids"]
            d = first_diff(a, b)
            ctx = "" if d is None else f": {names[i]} {txt(a[max(0, d - 4):d + 8])} | {names[j]} {txt(b[max(0, d - 4):d + 8])}"
            print(f"  {names[i]} v {names[j]}: {'identical' if d is None else f'differs at {d}'}{ctx}")
    # divergence index of the first ON run from the record
    if "on" in arms:
        d_on = first_diff(arms["on"]["output_ids"], ref)
    elif "onlp" in arms:
        d_on = first_diff(arms["onlp"]["output_ids"], ref)
    else:
        d_on = None
    if d_on is None:
        continue
    print(f"  at index {d_on} (first ON divergence): record token {tok.decode([ref[d_on]])!r} ({ref[d_on]})")
    for k in ("onlp", "offlp"):
        if k in arms and arms[k].get("output_top_logprobs"):
            r = arms[k]
            em = r["output_ids"][d_on]
            lp = r["output_token_logprobs"][d_on]
            tp = r["output_top_logprobs"][d_on]
            same_prefix = r["output_ids"][:d_on] == ref[:d_on]
            top1 = tp[0][1] if tp else None
            flag = "" if top1 == em else "   <== EMITTED TOKEN IS NOT THE TOP-1 OF ITS OWN TOP-3: VERIFICATION BUG"
            rec_lp = next((e[0] for e in tp if e[1] == ref[d_on]), None)
            print(f"  {k}: prefix identical to record up to {d_on}: {same_prefix}; emitted {tok.decode([em])!r} "
                  f"logprob {lp[0]:.4f}; top-3 [{top3(tp)}]; record token in top-3: "
                  f"{'no' if rec_lp is None else f'{rec_lp:.4f}'}{flag}")
    for pr in probes.get(t, []):
        lo, start = pr["reply_lo"], pr["logprob_start_len"]
        itl, itp = pr["input_token_logprobs"] or [], pr["input_top_logprobs"] or []
        run_ids = pr["run_ids"]
        # align: find offset o with itl[j][1] == run_ids[j - o] for all valid j
        off = None
        for o in range(-2, 3):
            ok = [itl[j][1] == run_ids[j - o] for j in range(len(itl)) if 0 <= j - o < len(run_ids)]
            if ok and all(ok):
                off = o
                break
        if off is None:
            print(f"  probe@{pr['probe_idx']}: could not align input logprobs (start {start})")
            continue
        j = pr["probe_idx"] - lo + off
        if 0 <= j < len(itp) and itp[j]:
            em = pr["run_ids"][pr["probe_idx"] - lo]
            rec = pr["fresh1_ids"][pr["probe_idx"] - lo]
            got = {e[1]: e[0] for e in itp[j]}
            print(f"  PROBE (teacher-forced prefill of prompt + {pr['src']} reply[:{pr['reply_hi']}], no speculation) at "
                  f"index {pr['probe_idx']}: top-3 [{top3(itp[j])}]; ON token {tok.decode([em])!r} logprob "
                  f"{itl[j][0]:.4f}; record token {tok.decode([rec])!r} "
                  f"{'in top-3 at ' + format(got[rec], '.4f') if rec in got else 'not in top-3'}")
            # neighbourhood: does the run's token sit at top-1 everywhere around?
            bad = [lo + k - off for k in range(len(itp)) if itp[k] and 0 <= k - off < len(run_ids)
                   and itp[k][0][1] != run_ids[k - off]]
            print(f"    positions {lo}..{pr['reply_hi'] - 1} where the {pr['src']} run's token is NOT the probe's top-1: {bad or 'none'}")
