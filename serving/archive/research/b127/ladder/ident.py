#!/usr/bin/env python3
"""ladder helper (b127): verify steps on IDENTICAL text, A v B (and W v A), with steps attached to runs BY TIME (robust
for multi-turn dirs, where research/b125/aab_steps.py's prefix-based split can merge runs).
    python3 -I research/b127/ladder/ident.py DIR [DIR ...] [--turn DIR:TURN ...]
A step counts for a run if its anchor's reply index (prefix - prompt_len) < first difference of the pair (same rule as
aab_steps.py). Pooled over all given dirs at the end. With --only-turn DIR=TURN a dir is restricted to that turn."""
import json
import sys


def load(d):
    runs = sorted((json.loads(l) for l in open(f"{d}/runs.jsonl")), key=lambda r: r["t_start"])
    steps = [json.loads(l) for l in open(f"{d}/steps.jsonl")]
    for i, r in enumerate(runs):
        t1 = runs[i + 1]["t_start"] if i + 1 < len(runs) else 1e18
        r["st"] = [s for s in steps if r["t_start"] <= s["t"] < t1 and s.get("bs") == 1]
    return runs


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    only = {}
    for a in sys.argv[1:]:
        if a.startswith("--only-turn="):
            d, t = a.split("=", 1)[1].split("@")
            only[d] = t
    tot = {}
    for d in args:
        runs = load(d)
        by = {}
        for r in runs:
            if d in only and r["turn"] != only[d]:
                continue
            by.setdefault(r["turn"], {})[r["mode"]] = r
        for t, m in by.items():
            for x, y in (("A", "B"), ("W", "A"), ("W", "B")):
                if x not in m or y not in m:
                    continue
                ra, rb = m[x], m[y]
                oa, ob = ra["output_ids"], rb["output_ids"]
                fd = next((k for k in range(min(len(oa), len(ob))) if oa[k] != ob[k]), min(len(oa), len(ob)))
                na = sum(1 for s in ra["st"] if s["prefix"][0] - ra["prompt_len"] < fd)
                nb = sum(1 for s in rb["st"] if s["prefix"][0] - rb["prompt_len"] < fd)
                print(f"{d} {t} {x} v {y}: first diff {fd}; steps on identical text {na} v {nb}; total "
                      f"{ra['spec_verify_ct']} v {rb['spec_verify_ct']} (dump {len(ra['st'])} v {len(rb['st'])})")
                v = tot.setdefault(x + y, [0, 0, 0])
                v[0] += na; v[1] += nb; v[2] += fd
    for k, (na, nb, f) in tot.items():
        print(f"POOLED {k[0]} v {k[1]}: {na} v {nb} ({100 * (nb / na - 1):+.1f}%) over {f} tokens")


if __name__ == "__main__":
    main()
