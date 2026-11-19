#!/usr/bin/env python3
"""b117: table + pooled result of an A/B directory written by ab_lookup.sh / ab_driver.py (host, no torch).
    python3 research/b117/ab_report.py research/b117/ab-tree-cand [--baseline replay_steps.json]
--baseline: optional JSON {"t00204/004": verify_steps, ...} (e.g. the stock walk from the replay harness) used as
the baseline for turns without a lookup-off run on the real rig.
"""
import json
import os
import sys


def load(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            out[r["turn"]] = r
    return out


d = sys.argv[1]
base_extra = {}
if "--baseline" in sys.argv:
    base_extra = json.load(open(sys.argv[sys.argv.index("--baseline") + 1]))
on, off = load(os.path.join(d, "on.jsonl")), load(os.path.join(d, "off.jsonl"))
turns = sorted(set(on) | set(off))


def fd(r):
    if r is None:
        return "-"
    return "identical" if r["identical_to_fresh1"] else f"differs at {r['first_diff_vs_fresh1']}"


print(f"# b117 real-model A/B ({d})\n")
print("| turn | prompt tok | reply tok | ON vs fresh1 | ON steps | ON tok/step | ON s | OFF vs fresh1 | OFF steps | OFF tok/step | OFF s | ON vs OFF |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for t in turns:
    a, b = on.get(t), off.get(t)
    r = a or b
    onoff = "-"
    if a and b:
        x, y = a["output_ids"], b["output_ids"]
        i = next((k for k, (p, q) in enumerate(zip(x, y)) if p != q), None)
        onoff = "identical" if x == y else f"differs at {i if i is not None else min(len(x), len(y))}"

    def g(rr, k):
        return "-" if rr is None or rr.get(k) is None else rr[k]

    print(f"| {t} | {r['prompt_len']} | {r['n_out']} | {fd(a)} | {g(a, 'spec_verify_ct')} | {g(a, 'tokens_per_step')} | "
          f"{g(a, 'wall_s')} | {fd(b)} | {g(b, 'spec_verify_ct')} | {g(b, 'tokens_per_step')} | {g(b, 'wall_s')} | {onoff} |")

both = [t for t in turns if t in on and t in off and on[t]["spec_verify_ct"] and off[t]["spec_verify_ct"]]
if both:
    s_on = sum(on[t]["spec_verify_ct"] for t in both)
    s_off = sum(off[t]["spec_verify_ct"] for t in both)
    print(f"\nPooled on {len(both)} turns with both arms on the real rig: steps with lookup / steps baseline = "
          f"{s_on} / {s_off} = {s_on / s_off:.3f}")
ext = [t for t in on if on[t]["spec_verify_ct"] and (t in off or t in base_extra)]
if base_extra and ext:
    s_on = sum(on[t]["spec_verify_ct"] for t in ext)
    s_b = sum(off[t]["spec_verify_ct"] if t in off else base_extra[t] for t in ext)
    print(f"Pooled on {len(ext)} turns (baseline = real-rig OFF where run, else --baseline): {s_on} / {s_b} = {s_on / s_b:.3f}")
for lab, rr in (("ON", on), ("OFF", off)):
    v = [r for r in rr.values() if r["spec_verify_ct"]]
    if v:
        print(f"{lab}: {len(v)} turns, {sum(r['n_out'] for r in v)} tokens in {sum(r['spec_verify_ct'] for r in v)} verify steps "
              f"= {sum(r['n_out'] for r in v) / sum(r['spec_verify_ct'] for r in v):.2f} tokens/step; "
              f"identical to fresh1: {sum(r['identical_to_fresh1'] for r in v)}/{len(v)}")
