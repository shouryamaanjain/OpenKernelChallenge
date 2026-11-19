#!/usr/bin/env python3
"""ladder helper (b127): step-level check of an aab directory's per-verify-step dump (steps.jsonl, RIG_DUMP_ACCEPT).
    python3 -I research/b127/ladder/stepcheck.py research/b118/aab3-cand25
For every bs == 1 step attached (by time) to a run of runs.jsonl: each accepted draft cand[row + 1] (row < accept)
must equal top_ids[row][0] of its own verify row, and the bonus must equal top_ids[accept][0] (exact ties between top-1
and top-2 are reported separately). Also checks that the dumped tokens (accepted drafts + bonus) of a run, in order,
reproduce the run's output_ids."""
import json
import sys


def main():
    d = sys.argv[1]
    runs = sorted((json.loads(l) for l in open(f"{d}/runs.jsonl")), key=lambda r: r["t_start"])
    steps = [json.loads(l) for l in open(f"{d}/steps.jsonl")]
    tot_bad, tot_rows = 0, 0
    for i, r in enumerate(runs):
        t1 = runs[i + 1]["t_start"] if i + 1 < len(runs) else 1e18
        st = [s for s in steps if r["t_start"] <= s["t"] < t1 and s.get("bs") == 1 and "top_ids" in s]
        bad, ties, rows, emitted = [], 0, 0, []
        for s in st:
            acc, cand, ids, lps = s["accept"][0], s["cand"][0], s["top_ids"][0], s["top_lp"][0]
            for row in range(acc + 1):
                tok = cand[row + 1] if row < acc else s["bonus"][0]
                rows += 1
                emitted.append(tok)
                if ids[row][0] != tok:
                    if lps[row][0] == lps[row][1] and ids[row][1] == tok:
                        ties += 1
                    else:
                        bad.append((s["step"], row, tok, ids[row][:2], lps[row][:2]))
        out = r["output_ids"]
        # the first output token comes from prefill (no verify step); compare the dumped stream with out[1:]
        n = min(len(emitted), len(out) - 1)
        rep = next((k for k in range(n) if emitted[k] != out[k + 1]), None)
        print(f"{r['turn']} run {r['k']} {r['mode']}: dump steps {len(st)}, emitted rows {rows}; emitted != own row top-1: "
              f"{len(bad)} {bad[:3]}; exact ties {ties}; dump stream v output_ids[1:]: "
              f"{'equal over ' + str(n) if rep is None else 'FIRST MISMATCH at ' + str(rep)}")
        tot_bad += len(bad)
        tot_rows += rows
    print(f"TOTAL emitted rows {tot_rows}, emitted against own verify row top-1: {tot_bad}")


if __name__ == "__main__":
    main()
