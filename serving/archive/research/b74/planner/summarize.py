"""b74 planner: compact tables from stepset_study.json (Q1, Q2 with the null-replicate noise band).

    python3 /home/ubuntu/okc-work/serving/research/b74/planner/summarize.py
"""
import json
import os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
NULLS = ("S0-rg1", "S0-rg2", "S0-rg3", "S0-sh2", "S0-sh4")
BS = (1, 4, 16, 32)
BX = (2, 8, 24)


def main():
    s = json.load(open(OUT + "stepset_study.json"))
    rows, ent, n = s["rows"], s["entries"], s["n_conv"]

    def get(name, R, B):
        return rows[f"{name} R={R} B={B}"]

    print(f"{n} conversations. Diff = rule - S0, mean over conversations; SE = SD over conversations / sqrt(n).")
    print("Noise band = max |mean diff| of the 5 null replicates of S0 (3 random request groupings, source shifted 2 / 4 rows).")
    for R in (2, 3, 4):
        print(f"\n-- R={R}")
        print(f"{'':10s}" + "".join(f"{'B=' + str(B):>22s}" for B in BS + BX))
        print(f"{'none':10s}" + "".join(f"{s['none'][str(B)]:22.3f}" for B in BS + BX))
        print(f"{'S0':10s}" + "".join(f"{get('S0', R, B)['mean']:22.3f}" for B in BS + BX))
        band = {B: max(abs(get(nm, R, B)["diff"]) for nm in NULLS) for B in BS + BX}
        nsd = {B: np.mean([get(nm, R, B)["sd_conv"] for nm in NULLS]) for B in BS + BX}
        print(f"{'noise':10s}" + "".join(f"{'band ' + format(band[B], '.3f') + ' sd ' + format(nsd[B], '.3f'):>22s}"
                                         for B in BS + BX))
        for name in ("S1", "S2", "S1-graph", "S1-equal", "G20-equal", "S0-plain", "S1-plain") + NULLS:
            cells = []
            for B in BS + BX:
                r = get(name, R, B)
                se = r["sd_conv"] / np.sqrt(n)
                flag = "*" if abs(r["diff"]) > max(band[B], 2 * se) and name not in NULLS else " "
                cells.append(f"{r['diff']:+.3f}±{se:.3f} {r['wins']:2d}/{r['losses']:2d}{flag}".rjust(22))
            print(f"{name:10s}" + "".join(cells))
    print("\n* = |diff| above both the null band and 2 SE.  wins/losses = conversations where the rule is lower/higher.")
    print("\nEntries (expert, host) differing from S0 [fraction; expert-set only]")
    for name in ("S1", "S2", "S1-graph", "S1-equal", "G20-equal", "S0-plain", "S1-plain") + NULLS:
        cells = []
        for R in (2, 3, 4):
            e = ent[f"{name} R={R}"]
            cells.append(f"R={R}: {e['diff_expert_host']:5d}/{e['entries']} {e['diff_expert_host'] / e['entries']:5.1%}"
                         f" [{e['diff_expert'] / e['entries']:5.1%}]")
        print(f"{name:10s}" + "   ".join(cells))


if __name__ == "__main__":
    main()
