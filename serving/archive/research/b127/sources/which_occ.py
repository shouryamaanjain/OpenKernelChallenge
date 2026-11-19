#!/usr/bin/env python3
"""sources (b127): WHICH occurrence of the longest match should feed the chain? latest (ours) v earliest (SAM-Decoding
min_endpos, CopySpec / HF prompt lookup 'first match') v majority path (SuffixDecoding: follow the most frequent child,
ties -> latest). Gate = q26 union (armed gate | fork gate with the alternative's own agreement). Sequential replay."""
import sys
import numpy as np
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/sources")
import common_copy as C  # noqa
import online_fb as O  # noqa


def cont(seq, o, a):
    q = a - o
    c = [0] * 7
    for j in range(7):
        c[j] = int(seq[o + 1 + j]) if j < q else c[j - q]
    return c


def alt_fields(r):
    seq, pos = r["seq"], r["pos"]
    A = len(pos)
    out = {k: (r["chain"].copy(), r["agree"].copy()) for k in ("latest", "earliest", "majority", "second")}
    chk = 0
    for k in range(A):
        e = r["occ"][k]
        if e is None:
            continue
        gks, hks, dists = e
        a = int(pos[k])
        true = [int(seq[a + 1 + j]) if a + 1 + j < len(seq) else -3 for j in range(7)]
        conts = [cont(seq, a - d, a) for d in dists]
        leads = []
        for c in conts:
            L = 0
            while L < 7 and c[L] == true[L]:
                L += 1
            leads.append(L)
        if leads[0] != r["chain"][k] and r["valid"][k] if "valid" in r else False:
            chk += 1
        # majority path
        alive = list(range(len(conts)))
        for j in range(7):
            cnt = {}
            for t in alive:
                cnt[conts[t][j]] = cnt.get(conts[t][j], 0) + 1
            best = max(cnt.values())
            # tie -> token of the latest alive occurrence among the tied
            tok = next(conts[t][j] for t in alive if cnt[conts[t][j]] == best)
            alive = [t for t in alive if conts[t][j] == tok]
        tm = alive[0]
        for name, t in (("latest", 0), ("earliest", len(conts) - 1), ("majority", tm), ("second", 1 if len(conts) > 1 else 0)):
            out[name][0][k] = leads[t]; out[name][1][k] = hks[t]
    return out, chk


def main():
    P, F = C.load()
    sets = {"spans": [(r, "span", a) for r in P for a in C.spans_of(r)],
            "fresh": [(r, "fresh", r["n_out"]) for r in F], "clip": [(r, "clip", C.clip_len(r)) for r in F],
            "pooled-agentic": None}
    alts = {}
    bad = 0
    for r in P + F:
        alts[id(r)], c = alt_fields(r); bad += c
    print(f"latest-occurrence lead mismatches v feat.pkl chain: {bad}")

    def rule_for(name):
        def f(r):
            lead_c, a = alts[id(r)][name]
            m = r["m"]
            fk = (a < 7) & (m >= 3) & (m + a >= 5) & (C.window1(r["pw"], a) < 0.95)
            use = C.gate(r) | fk
            return use, lead_c
        return f

    def run(U, name):
        S = []
        for r, kind, arg in U:
            use, lead_c = rule_for(name)(r)
            r2 = dict(r); r2["chain"] = lead_c
            S.append(O.traverse(kind, arg, r2, lambda i, st, u=use: bool(u[i])))
        return np.array([s for s, _ in S], dtype=float)

    def run_pooled(name):
        S = 0
        for r in P:
            if r["group"] != "agentic":
                continue
            use, lead_c = rule_for(name)(r)
            acc = np.where(use, lead_c, r["walk"])
            s, t, _ = C.seq_prompt(acc, r["valid"]); S += s
        return S

    rng = np.random.default_rng(11)
    for nm, U in sets.items():
        if U is None:
            b = run_pooled("latest")
            print(f"{nm}: " + "  ".join(f"{alt} {100*(b/run_pooled(alt)-1):+.2f}%" for alt in ("earliest", "majority", "second")))
            continue
        Sb = run(U, "latest")
        parts = []
        for alt in ("earliest", "majority", "second"):
            Sa = run(U, alt)
            idx = rng.integers(0, len(U), size=(4000, len(U)))
            ci = np.percentile(100 * (Sb[idx].sum(1) / Sa[idx].sum(1) - 1), [2.5, 97.5])
            parts.append(f"{alt} {100*(Sb.sum()/Sa.sum()-1):+.2f}% [{ci[0]:+.2f},{ci[1]:+.2f}]")
        print(f"{nm} (latest = q26 union: {int(Sb.sum())} steps): " + " | ".join(parts))


if __name__ == "__main__":
    main()
