"""Reference (numpy) for the route-major "rows" layout of the expert kernel, plus property tests.

Layout under test (the coordinator's, Batch 22 A):
  cnt[t] in 0..KMAX local routes of token t; s = exclusive cumsum; R = total; G = MAXM - (KMAX - 1)
  launch(t) = s[t] // G; t_first[l] = searchsorted(s, l * G, left) for l = 0..L, t_first[L] := T
  base[l] = s_ext[t_first[l]] (s_ext = s with R appended); P[t] = launch(t) * MAXM + s[t] - base[launch(t)]
  rows of token t: P[t] .. P[t] + cnt[t] - 1 (slot order)
Run: python3 -I layout_ref.py   (CPU only; exit code 0 = every property held)
"""

import itertools
import sys

import numpy as np

KMAX = 8  # routing slots per token


def l_coordinator(T, G):
    return -(-KMAX * T // G) + 1  # ceil(8 T / G) + 1


def l_impl(T, G):
    return -(-KMAX * T // G)  # ceil(8 T / G): what wt-b's _route_rows uses (num_launches)


def l_min(T, G):
    # every s[t] <= KMAX * (T - 1); the all-KMAX input reaches it, so this is also necessary
    return (KMAX * (T - 1)) // G + 1 if T > 0 else 1


def layout(cnt, MAXM, L, force_last=True):
    cnt = np.asarray(cnt, dtype=np.int64)
    T = cnt.size
    G = MAXM - (KMAX - 1)
    s = np.zeros(T, dtype=np.int64)
    if T > 1:
        s[1:] = np.cumsum(cnt)[:-1]
    R = int(cnt.sum())
    launch = s // G
    t_first = np.searchsorted(s, np.arange(L + 1, dtype=np.int64) * G, side="left")
    if force_last:
        t_first[L] = T
    s_ext = np.append(s, R)
    base = s_ext[t_first]
    lc = np.minimum(launch, L)  # (an out-of-range launch is reported by the checker)
    P = lc * MAXM + (s - base[lc])
    return dict(T=T, G=G, s=s, R=R, launch=launch, t_first=t_first, base=base, P=P, cnt=cnt, L=L, MAXM=MAXM)


def check(lay):
    """Return a list of violated properties (empty = fine) and the slack (min unused rows at a launch end)."""
    T, L, MAXM = lay["T"], lay["L"], lay["MAXM"]
    s, cnt, P, launch, t_first = lay["s"], lay["cnt"], lay["P"], lay["launch"], lay["t_first"]
    bad = []
    if T and launch.max() >= L:
        bad.append(f"P3 launch {launch.max()} >= L={L}")
        return bad, None
    # P1: every token's rows inside its launch
    lo, hi = launch * MAXM, (launch + 1) * MAXM
    if T and not np.all((P >= lo) & (P + cnt <= hi)):
        t = int(np.argmax(~((P >= lo) & (P + cnt <= hi))))
        bad.append(f"P1 token {t} rows [{P[t]},{P[t] + cnt[t]}) outside launch {launch[t]}")
    # P2: token ranges partition [0, T) and agree with launch(t)
    if t_first[0] != 0 or t_first[L] != T or np.any(np.diff(t_first) < 0):
        bad.append("P2 t_first is not a partition")
    rng = np.searchsorted(t_first, np.arange(T), side="right") - 1  # range holding t
    if T and not np.array_equal(rng, launch):
        t = int(np.argmax(rng != launch))
        bad.append(f"P2 token {t}: launch {launch[t]} but in range {rng[t]}")
    # P4: second-searchsorted definition of launch(t) is the same function
    # P5: rows disjoint and in (token, slot) order
    nz = cnt > 0
    if np.any(np.diff(P[nz]) < cnt[nz][:-1]):
        bad.append("P5 rows overlap or out of token order")
    slack = None
    if T and nz.any():
        ends = P[nz] + cnt[nz]
        slack = int(np.min((launch[nz] + 1) * MAXM - ends))
    return bad, slack


def run_case(cnt, MAXM, Lfun, force_last=True):
    T = len(cnt)
    G = MAXM - (KMAX - 1)
    lay = layout(cnt, MAXM, Lfun(T, G), force_last)
    return check(lay)


def adversarial(MAXM, rng):
    G = MAXM - (KMAX - 1)
    out = [[], [0], [8], [0] * 50, [8] * 50, [8, 0] * 30, [0, 8] * 30, [1] * 70]
    for k in range(1, 6):  # a token of 8 starting at s = k G - 1 (the tightest offset), then trailing zeros
        out.append([1] * (k * G - 1) + [8] + [0] * 7)
        out.append([1] * (k * G) + [0] * 9 + [8])  # ties: zero tokens exactly at s = k G
        out.append([8] * (k * G // 8) + [0] * 5)  # R near a multiple of G, trailing zeros
        out.append([1] * (k * G) + [0] * 3)  # R exactly k G: trailing zeros land in a launch with no rows
    for _ in range(200):
        T = int(rng.integers(1, 120))
        p = rng.random()
        out.append(list(np.where(rng.random(T) < p, rng.integers(0, KMAX + 1, T), 0)))
    return out


def main():
    rng = np.random.default_rng(1)
    fails = 0
    worst_slack = {}
    for MAXM in (16, 17, 24, 32, 64):
        for name, Lfun in (("coordinator", l_coordinator), ("impl", l_impl), ("min", l_min)):
            n = 0
            for cnt in adversarial(MAXM, rng):
                bad, slack = run_case(cnt, MAXM, Lfun)
                n += 1
                if bad:
                    fails += 1
                    print("FAIL", MAXM, name, cnt, bad)
                if slack is not None:
                    worst_slack[MAXM] = min(worst_slack.get(MAXM, 10**9), slack)
            # exhaustive: every cnt vector of length <= 5 over 0..8, and length 8 over {0, 1, 7, 8}
            vecs = itertools.chain(
                *(itertools.product(range(KMAX + 1), repeat=T) for T in range(1, 6)),
                itertools.product((0, 1, 7, 8), repeat=8),
            )
            for cnt in vecs:
                bad, slack = run_case(cnt, MAXM, Lfun)
                n += 1
                if bad:
                    fails += 1
                    if fails < 20:
                        print("FAIL", MAXM, name, cnt, bad)
                if slack is not None:
                    worst_slack[MAXM] = min(worst_slack.get(MAXM, 10**9), slack)
            print(f"MAXM={MAXM:3d} G={MAXM - 7:3d} L={name:11s}: {n} inputs checked")
    print("worst slack (unused rows after the last row of a launch, over all inputs):", worst_slack)
    # tightness: G one larger breaks P1 (the 8-route token starting at s = G - 1)
    MAXM = 16
    G1 = MAXM - 6
    cnt = [1] * (G1 - 1) + [8]
    T = len(cnt)
    s = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    off = s[-1] - 0  # launch 0, base 0
    print(f"tightness: with G = MAXM - 6 = {G1}, token {T - 1} (cnt 8, s = {s[-1]}) needs rows "
          f"[{off}, {off + 8}) of a {MAXM}-row launch -> {'BREAKS' if off + 8 > MAXM else 'fits'}")
    # L: the coordinator's formula vs the minimum, and the 24-bit packing limit (P | cnt << 24)
    G = 8192 - 7
    for T in (1024, 1025, 2048, 4096, 8185, 16384, 32768, 131072):
        print(f"T={T:6d}: L_coord={l_coordinator(T, G):4d} L_impl={l_impl(T, G):4d} L_min={l_min(T, G):4d}")
    for nm, Lfun in (("coordinator", l_coordinator), ("impl", l_impl), ("min", l_min)):
        lo, hi = 1, 1 << 26  # largest T with L * 8192 <= 2^24 (every padded row index fits 24 bits)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if Lfun(mid, G) * 8192 <= (1 << 24):
                lo = mid
            else:
                hi = mid - 1
        print(f"24-bit P limit with L_{nm}: T <= {lo}")
    # the second-searchsorted definition of launch(t) equals s // G (checked per case via P2); done
    print("RESULT:", "ALL PROPERTIES HOLD" if fails == 0 else f"{fails} FAILURES")
    return 0 if fails == 0 else 1




def tie_demo():
    """searchsorted side matters: side='right' moves a token with s[t] == l * G into the previous range."""
    MAXM, G = 16, 9
    cnt = np.array([1] * 9 + [0, 2])
    s = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    launch = s // G
    for side in ("left", "right"):
        tf = np.searchsorted(s, np.arange(3) * G, side=side)
        rng = np.searchsorted(tf, np.arange(cnt.size), side="right") - 1
        bad = np.nonzero(rng != launch)[0]
        print(f"side={side:5s}: t_first={tf.tolist()} tokens whose range != s // G: {bad.tolist()}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ties":
        tie_demo()
    else:
        sys.exit(main())
