#!/usr/bin/env python3
"""b118: read an A/A/B folder (runs.jsonl from aab.py + steps.jsonl from the RIG_DUMP_ACCEPT shim hook) and report
  - per turn: pairwise first differences of the replies, with the margins of BOTH runs at that index;
  - per pair of runs, over their common prefix: for every predicted position the logprob of the emitted token and
    the top-1 / top-2 margin as each run's own verify pass computed it, the block row it was computed at, and the
    largest disagreements (layout dependence of the target's logits under a SHARED prompt KV);
  - for B runs: the steps whose proposals equal the request-local lookup chain (substituted) and whether a
    substituted proposal was ever accepted with a low logprob.
    python3 research/b118/aab_report.py [research/b118/aab]
"""
import json
import os
import sys

import numpy as np
from safetensors import safe_open

D = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/okc-work/serving/research/b118/aab"
REC = "/nvme/records/fresh1" if os.path.isdir("/nvme/records") else "/opt/dlami/nvme/okc/records/fresh1"
SP = {200001: "<eot_text>", 200007: "<eom>", 200008: "<eot>", 200022: "<start>", 200023: "<msg>", 140680: "assistant",
      21188: "tool"}


def name(t):
    return SP.get(t, str(t))


def chain_at(seq, a, cap=16):
    """longest suffix match (<= cap, >= 3) ending at a, latest earlier occurrence; 7-token LZ77-extended chain."""
    best_m, best_i = 0, -1
    last = seq[a]
    cand = np.nonzero(seq[:a] == last)[0]
    for i in cand[::-1]:
        m = 1
        while m < cap and i - m >= 0 and seq[i - m] == seq[a - m]:
            m += 1
        if m > best_m:
            best_m, best_i = m, int(i)
            if m == cap:
                break
    if best_m < 3:
        return best_m, None
    q = a - best_i
    c = []
    for j in range(7):
        c.append(int(seq[best_i + 1 + j]) if j < q else c[j - q])
    return best_m, c


runs = [json.loads(l) for l in open(os.path.join(D, "runs.jsonl"))]
steps = [json.loads(l) for l in open(os.path.join(D, "steps.jsonl"))] if os.path.exists(os.path.join(D, "steps.jsonl")) else []
# attach steps to runs by time (requests are sequential, bs = 1)
runs.sort(key=lambda r: r["t_start"])
for i, r in enumerate(runs):
    t1 = runs[i + 1]["t_start"] if i + 1 < len(runs) else 1e18
    r["steps"] = [s for s in steps if r["t_start"] <= s["t"] < t1]

by_turn = {}
for r in runs:
    by_turn.setdefault(r["turn"], []).append(r)

for t, rs in by_turn.items():
    conv, turn = t.split("/")
    with safe_open(os.path.join(REC, conv, turn, "record.safetensors"), framework="np") as f:
        prompt = f.get_tensor("prompt_ids").astype(np.int64)
        ref = f.get_tensor("output_ids").tolist()
    P0 = len(prompt)
    print(f"=== {t}: prompt {P0} tokens, {len(rs)} runs")
    for r in rs:
        out = r["output_ids"]
        eots = [(i, [name(x) for x in out[i:i + 3]]) for i, x in enumerate(out) if x in (200008, 200001)]
        print(f"  run {r['k']} {r['mode']}: cached {r['cached_tokens']}/{r['prompt_tokens']} steps {r['spec_verify_ct']} "
              f"hist {r['hist']} wall {r['wall_s']}s dump steps {len(r['steps'])} first diff v record "
              f"{r['first_diff_vs_fresh1']} eot events {eots}")
    # per-position table from the step dump: pos (reply index being predicted) -> info
    for r in rs:
        tab = {}
        subs = 0
        elig = 0
        low = []
        seq = np.concatenate([prompt, np.array(r["output_ids"], dtype=np.int64)])
        for s in r["steps"]:
            if s["bs"] != 1 or "top_ids" not in s:
                continue
            p = s["prefix"][0]  # absolute position of the anchor (row 0)
            acc = s["accept"][0]
            cand = s["cand"][0]
            base = p + 1 - P0  # reply index predicted by row 0
            m, ch = chain_at(seq[: p + 1], p) if 0 <= p < len(seq) else (0, None)
            is_sub = ch is not None and m >= 12 and cand[1:8] == ch
            elig += int(ch is not None and m >= 12)
            subs += int(is_sub)
            for row in range(acc + 1):
                q = base + row
                ids, lps = s["top_ids"][0][row], s["top_lp"][0][row]
                tab[q] = dict(row=row, top=ids, lp=lps, kind="draft" if row < acc else "bonus", step=s["step"],
                              sub=is_sub, m=m, cand_lp=s["cand_lp"][0][row] if row < 7 else None,
                              cand=cand[row + 1] if row < 7 else None)
                if row < acc and s["cand_lp"][0][row] < -0.7:
                    low.append((q, name(cand[row + 1]), s["cand_lp"][0][row], "sub" if is_sub else "walk"))
        r["tab"] = tab
        r["anchor0"] = min((s["prefix"][0] for s in r["steps"] if s["bs"] == 1), default=None)
        print(f"  run {r['k']} {r['mode']}: first anchor position {r['anchor0']} (prompt {P0}); steps with a match >= 12: "
              f"{elig}; proposals == lookup chain there: {subs}; accepted drafts with own logprob < -0.7: {low[:8]}")
    for i in range(len(rs)):
        for j in range(i + 1, len(rs)):
            a, b = rs[i], rs[j]
            oa, ob = a["output_ids"], b["output_ids"]
            d = next((x for x, (u, v) in enumerate(zip(oa, ob)) if u != v), None)
            n = d if d is not None else min(len(oa), len(ob))
            line = f"  run {a['k']} {a['mode']} v run {b['k']} {b['mode']}: first diff {d}"
            diffs = []
            for q in range(n + (1 if d is not None else 0)):
                ta, tb = a["tab"].get(q), b["tab"].get(q)
                if ta is None or tb is None:
                    continue
                ma, mb = ta["lp"][0] - ta["lp"][1], tb["lp"][0] - tb["lp"][1]
                same_top = ta["top"][0] == tb["top"][0]
                diffs.append((abs(ta["lp"][0] - tb["lp"][0]) if same_top else 99.0, q, ta, tb, ma, mb))
            if diffs:
                arr = np.array([x[0] for x in diffs if x[0] < 99])
                rowdiff = sum(1 for x in diffs if x[2]["row"] != x[3]["row"])
                line += (f"; positions compared {len(diffs)} (computed at a different block row in {rowdiff}); "
                         f"|d logprob of top-1|: max {arr.max():.4f} mean {arr.mean():.5f} exact-equal "
                         f"{int((arr == 0).sum())}/{len(arr)}")
            print(line)
            for x in sorted(diffs, key=lambda z: -z[0])[:4]:
                _, q, ta, tb, ma, mb = x
                print(f"      idx {q}: run {a['k']} row {ta['row']} {ta['kind']}{' sub' if ta['sub'] else ''} top "
                      f"{[(name(u), v) for u, v in zip(ta['top'], ta['lp'])]} | run {b['k']} row {tb['row']} {tb['kind']}"
                      f"{' sub' if tb['sub'] else ''} top {[(name(u), v) for u, v in zip(tb['top'], tb['lp'])]}")
            if d is not None:
                for r_, o_ in ((a, oa), (b, ob)):
                    tq = r_["tab"].get(d)
                    if tq:
                        print(f"      AT {d}: run {r_['k']} {r_['mode']} emitted {name(o_[d])} as {tq['kind']} at row "
                              f"{tq['row']} of step {tq['step']} (match {tq['m']}, substituted {tq['sub']}); its pass: "
                              f"{[(name(u), v) for u, v in zip(tq['top'], tq['lp'])]}; proposed there {name(tq['cand']) if tq['cand'] is not None else None} "
                              f"(lp {tq['cand_lp']})")
