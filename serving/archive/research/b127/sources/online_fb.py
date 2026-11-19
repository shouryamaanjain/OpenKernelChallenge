#!/usr/bin/env python3
"""sources (b127): request-local ONLINE feedback for the walk-v-chain choice (HedgeSpec / BanditSpec idea:
after each verify the emitted tokens reveal who would have won, for the draft NOT taken too: full information).
State per request (one reply = one unit, reset per unit): wins of chain v walk at past fork events
(chain exists, m >= 3, differs from walk). Policies modulate the consensus union rule (union_cons):
  veto  : base says chain, but this request's record so far favours the walk  -> keep walk
  boost : base keeps walk on an eligible fork, but the record favours the chain -> take chain
CPU only; reads research/b127/policy-search/feat.pkl (read-only). Run: python3 -I -B online_fb.py"""
import sys, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/sources")
import common_copy as C  # noqa


def traverse(kind, arg, r, decide):
    """sequential replay with a stateful chooser. decide(p, state) -> bool (take chain). returns steps, tokens."""
    walk, chain, a, m = r["walk"], r["chain"], r["agree"], r["m"]
    st = {"cw": 0, "ww": 0, "ew": 0.5, "n": 0}
    steps = 0
    if kind == "span":
        k0, n = arg; p = 0; end = n; off = k0; toks = n
    elif kind in ("fresh", "clip"):
        k0, n = 0, arg; p = 0; end = n - 1; off = 0; toks = n
    else:
        raise ValueError(kind)
    while p < end:
        i = off + p
        use = decide(i, st)
        acc = chain[i] if use else walk[i]
        steps += 1
        # full-information feedback (known after this verify)
        if a[i] < 7 and m[i] >= 3:
            if chain[i] > walk[i]:
                st["cw"] += 1; st["ew"] = LAM * st["ew"] + (1 - LAM)
            elif walk[i] > chain[i]:
                st["ww"] += 1; st["ew"] = LAM * st["ew"]
            st["n"] += 1
        p += 1 + int(acc)
    return steps, toks


LAM = 0.7


def policy(r, mode, th_lo=0.0, th_hi=1.1, kmin=1, score="lap", veto_cls="all"):
    base = C.union_cons(r)
    a, m, g = r["agree"], r["m"], r["g2"]
    elig = (a < 7) & (m >= 3) & (m + a >= 5)
    if veto_cls == "noagree":
        vetoable = ~(g > a)
    else:
        vetoable = np.ones(len(a), dtype=bool)

    def sc(st):
        if score == "lap":
            return (st["cw"] + 1.0) / (st["cw"] + st["ww"] + 2.0)
        return st["ew"]

    def decide(i, st):
        b = bool(base[i])
        if st["cw"] + st["ww"] < kmin:
            return b
        s = sc(st)
        if b and mode in ("veto", "both") and vetoable[i] and s < th_lo:
            return False
        if (not b) and mode in ("boost", "both") and elig[i] and s > th_hi:
            return True
        return b
    return decide


def run_set(units, mk):
    S = T = 0.0
    for r, kind, arg in units:
        s, t = traverse(kind, arg, r, mk(r))
        S += s; T += t
    return S, T


def main():
    t0 = time.time()
    P, F = C.load()
    sets = {}
    sets["spans"] = [(r, "span", a) for r in P for a in C.spans_of(r)]
    sets["fresh"] = [(r, "fresh", r["n_out"]) for r in F]
    sets["clip"] = [(r, "clip", C.clip_len(r)) for r in F]
    print(f"units: spans {len(sets['spans'])}, fresh {len(sets['fresh'])}, clip {len(sets['clip'])}  ({time.time()-t0:.0f}s)")

    def static(rule):
        return lambda r: (lambda i, st, b=rule(r): bool(b[i]))

    ref = {}
    for nm, U in sets.items():
        ref[nm] = {k: run_set(U, static(f)) for k, f in
                   (("walk", C.walk_only), ("union", C.union), ("ucons", C.union_cons), ("hind", C.hind))}
    print("reference tokens/step and steps:")
    for nm in sets:
        line = "  " + nm + ": " + "  ".join(f"{k} {T/S:.3f} ({int(S)})" for k, (S, T) in ref[nm].items())
        print(line)
    print("gain in % tokens per step v union_cons (v union in brackets); spans / fresh / clip")
    rows = []
    global LAM
    for score in ("lap", "ewma"):
        for lam in ((0.5, 0.7, 0.85) if score == "ewma" else (None,)):
            if lam is not None:
                LAM = lam
            for mode in ("veto", "boost", "both"):
                for th_lo in ((0.2, 0.3, 0.4, 0.5) if mode in ("veto", "both") else (0.0,)):
                    for th_hi in ((0.5, 0.6, 0.7, 0.8) if mode in ("boost", "both") else (1.1,)):
                        for kmin in (1, 2, 3):
                            for vc in (("all", "noagree") if mode != "boost" else ("all",)):
                                mk = lambda r, mode=mode, a=th_lo, b=th_hi, k=kmin, s=score, v=vc: policy(r, mode, a, b, k, s, v)
                                out = []
                                for nm, U in sets.items():
                                    S, T = run_set(U, mk)
                                    Su, _ = ref[nm]["ucons"]; Sn, _ = ref[nm]["union"]
                                    out.append((100 * (Su / S - 1), 100 * (Sn / S - 1)))
                                tag = f"{score}{'' if lam is None else lam} {mode:<5} lo {th_lo:.2f} hi {th_hi:.2f} k {kmin} {vc:<7}"
                                rows.append((out[0][0] + out[2][0], tag, out))
    rows.sort(key=lambda x: -x[0])
    for _, tag, out in rows[:40]:
        print(f"  {tag} | " + " / ".join(f"{u:+5.2f} [{n:+5.2f}]" for u, n in out))
    print("worst 5:")
    for _, tag, out in rows[-5:]:
        print(f"  {tag} | " + " / ".join(f"{u:+5.2f} [{n:+5.2f}]" for u, n in out))
    print(f"(total {time.time()-t0:.0f}s, {len(rows)} policies)")


if __name__ == "__main__":
    main()
