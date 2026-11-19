#!/usr/bin/env python3
"""b127 vote-rule: fixed (unfitted) vote rules v consensus on the five sets, with paired bootstrap intervals. CPU only.

    cd /home/ubuntu/okc-work/serving && python3 -B research/b127/vote-rule/vote_fixed.py [--boot 4000]

Rules are given as family,K,mode,theta,FORK_AGREE,FORK_SPLIT (see vote_eval.py). Intervals: tokens/step gain v
consensus, 95% paired bootstrap over records (set 4 spans and sets 1/2) or over replies (sets 3/5).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vote_eval as VE  # noqa: E402
from vote_eval import CR  # noqa: E402

RULES = [
    ("astra-X2 (all occ >= L2, 2/3, .999/.5)", ("astra", 512, "chain", 0.67, 0.999, 0.5)),
    ("astra K=5 (2/3, .999/.5)", ("astra", 5, "chain", 0.67, 0.999, 0.5)),
    ("astra K=3 (2/3, .999/.5)", ("astra", 3, "chain", 0.67, 0.999, 0.5)),
    ("astra K=2 (2/3, .999/.5)", ("astra", 2, "chain", 0.67, 0.999, 0.5)),
    ("same K=3 chain (2/3, .999/.5)", ("same", 3, "chain", 0.67, 0.999, 0.5)),
    ("same K=5 chain (2/3, .999/.5)", ("same", 5, "chain", 0.67, 0.999, 0.5)),
    ("same all chain (2/3, .999/.5)", ("same", 512, "chain", 0.67, 0.999, 0.5)),
    ("same K=3 cut (2/3, .999/.5)", ("same", 3, "cut", 0.67, 0.999, 0.5)),
    ("same K=3 cut (all agree, .999/.5)", ("same", 3, "cut", 1.0, 0.999, 0.5)),
    ("same K=3 cut (any agree, .999/.5)", ("same", 3, "cut", 0.01, 0.999, 0.5)),
    ("same all cut (2/3, .999/.5)", ("same", 512, "cut", 0.67, 0.999, 0.5)),
    ("mixed K=3 chain (2/3, .999/.5)", ("mixed", 3, "chain", 0.67, 0.999, 0.5)),
    ("mixed K=4 chain (2/3, .999/.5)", ("mixed", 4, "chain", 0.67, 0.999, 0.5)),
    ("astra-X2 at >= 2/3 exactly", ("astra", 512, "chain", 0.66, 0.999, 0.5)),
    ("astra K=3 at >= 2/3 exactly", ("astra", 3, "chain", 0.66, 0.999, 0.5)),
    ("mixed K=3 chain at >= 2/3 exactly", ("mixed", 3, "chain", 0.66, 0.999, 0.5)),
    ("same K=3 chain at >= 2/3 exactly", ("same", 3, "chain", 0.66, 0.999, 0.5)),
    ("same K=3 cut at >= 1/2 (1 of 2 others)", ("same", 3, "cut", 0.5, 0.999, 0.5)),
    ("mixed K=3 chain fitted-aligned (.67, 2.0/.5)", ("mixed", 3, "chain", 0.67, 2.0, 0.5)),
    ("astra K=5 fitted (1, 2.0/0)", ("astra", 5, "chain", 1.0, 2.0, 0.0)),
    ("same K=5 chain fitted (1, 2.0/0)", ("same", 5, "chain", 1.0, 2.0, 0.0)),
]


def seq_aligned(acc, k0, L):
    p, steps, vis = 0, 0, []
    while p < L - 1:
        vis.append(k0 + p)
        steps += 1
        p += 1 + int(acc[k0 + p])
    return steps, L, vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()
    P, F = VE.load()
    S, sp = CR.make_sets(P, F)
    keys = {k.split(" ")[0]: k for k in S}
    # 4a: the same 76 spans ALIGNED to a real reply: `<start>assistant` is prefilled, the first output token (" to")
    # comes free from prefill and anchors the first verify; tokens = L - 2; scored like the clipped replies.
    k4 = keys["4"]
    S["4a aligned spans"] = [(u[0], (lambda acc, s=s_: seq_aligned(acc, s["k0"] + 3, s["L"] - 2)), u[2])
                             for u, s_ in zip(S[k4], sp)]
    keys["4a"] = "4a aligned spans"
    spa = [dict(k0=s["k0"] + 3) for s in sp]
    order = ["4", "4a", "5", "3", "1", "2"]
    run = lambda accf: {k: VE.score_units(S[keys[k]], accf, sp if k == "4" else spa if k == "4a" else None)  # noqa: E731
                        for k in order}
    cons, union = run(VE.cons_acc), run(VE.union_acc)

    def line(nm, xs):
        out = [f"{nm:<44}"]
        for k in order:
            b, x = cons[k], xs[k]
            g = 100 * (b[:, 0].sum() / x[:, 0].sum() - 1)
            cl = [u[2] for u in S[keys[k]]] if k in ("4", "4a", "1", "2") else None
            lo, hi = CR.boot_steps(b, x, clusters=cl, n=args.boot)
            bw = f"{int((x[:, 0] < b[:, 0]).sum())}/{int((x[:, 0] > b[:, 0]).sum())}"
            out.append(f"s{k} {int(x[:, 0].sum()):>5} {g:+5.2f}% [{lo:+5.2f},{hi:+5.2f}] {bw:>5}")
            if k in ("4", "4a"):
                g50 = 100 * (b[:, 3].sum() / x[:, 3].sum() - 1)
                out.append(f"f50 {int(x[:, 3].sum())} {g50:+5.2f}%")
        print(" | ".join(out), flush=True)

    print("tokens/step gain v CONSENSUS (steps, gain, 95% paired bootstrap, units better/worse); s4 = 76 assistant spans "
          "(f50 = steps in their first 50 tokens), s4a = the same spans aligned to a real reply (role prefilled, first "
          "output token free), s5 = 9 clipped replies, s3 = 9 fresh replies, s1 = 25 agentic records, "
          "s2 = 16 general records")
    line("union (q26)", union)
    line("consensus (tonight)", cons)
    for nm, c in RULES:
        line(nm, run(lambda r, c=c: VE.rule_acc(r, *c)))


if __name__ == "__main__":
    main()
