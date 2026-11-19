#!/usr/bin/env python3
"""b115: is the dumped lattice the serving lattice? Compare two b115 dump dirs position by position.

    python3 research/b115/compare.py DIR_REF DIR_OTHER [--policy-other model|dp:1|dense]

For every stretch present in both: positions in common, candidate ids equal, max |score diff|, greedy-walk
tokens equal, and (when OTHER is a sequential model / dp run) whether OTHER visited exactly the block starts
that the offline sequential simulation over REF predicts, with the same accepted counts (read from its jsonl).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import dp_idx, greedy_idx, lead, tokens_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("other")
    ap.add_argument("--policy-other", default="dense")
    args = ap.parse_args()
    tot = dict(common=0, cand_eq=0, path_eq=0, scores_bitwise=0, maxdiff=0.0, visits_ok=0, visits=0, acc_ok=0,
               stretches=0)
    for f in sorted(glob.glob(os.path.join(args.other, "*.npz"))):
        name = os.path.basename(f)
        name_ref = name.split("~")[0] + (".npz" if "~" in name else "")
        fr = os.path.join(args.ref, name_ref)
        if not os.path.exists(fr):
            # same stretch but different ctx-keep suffix etc.
            cands = glob.glob(os.path.join(args.ref, name.split("@")[0] + "@*.npz"))
            if not cands:
                continue
            fr = cands[0]
        a, b = np.load(fr), np.load(f)
        tot["stretches"] += 1
        ia = {int(p): i for i, p in enumerate(a["pos"])}
        common = [(ia[int(p)], j) for j, p in enumerate(b["pos"]) if int(p) in ia]
        if not common:
            continue
        ra = np.array([c[0] for c in common])
        rb = np.array([c[1] for c in common])
        ce = (a["cand"][ra] == b["cand"][rb]).all((1, 2))
        ga = tokens_of(a["cand"][ra].astype(np.int64), greedy_idx(a["scores"][ra]))
        gb = b["drafts"][rb]  # the worker's own walk in OTHER
        pe = (ga == gb).all(1)
        d = np.abs(a["scores"][ra].astype(np.float64) - b["scores"][rb].astype(np.float64)).max((1, 2, 3))
        tot["common"] += len(common)
        tot["cand_eq"] += int(ce.sum())
        tot["path_eq"] += int(pe.sum())
        tot["scores_bitwise"] += int((d == 0).sum())
        tot["maxdiff"] = max(tot["maxdiff"], float(d.max()))
        if args.policy_other != "dense":
            # offline sequential prediction from REF
            t7 = a["true7"]
            if args.policy_other == "model":
                idx = greedy_idx(a["scores"])
            else:
                T = float(args.policy_other.split(":")[1])
                idx, _ = dp_idx(a["scores"], T)
            acc = lead(tokens_of(a["cand"].astype(np.int64), idx), t7)
            jl = f[:-4] + ".jsonl"
            steps = [json.loads(l) for l in open(jl)]
            steps = [s for s in steps if not s.get("overrun") and "accepted" in s]
            s_pred = int(a["pos"][0])
            for s in steps:
                if int(s["pos"]) not in ia or (t7[ia[int(s["pos"])]] < 0).any():
                    break
                tot["visits"] += 1
                if int(s["pos"]) == s_pred:
                    tot["visits_ok"] += 1
                    k = ia[s_pred]
                    tot["acc_ok"] += int(int(acc[k]) == int(s["accepted"]))
                    s_pred = s_pred + int(acc[k]) + 1
                else:
                    s_pred = int(s["pos"])  # resync
    print(json.dumps(tot, indent=1))


if __name__ == "__main__":
    main()
