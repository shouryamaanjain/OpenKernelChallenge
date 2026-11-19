"""per-anchor feature table for the rows of a set (span rows, pooled rows, fresh rows)."""
import numpy as np
import common as C


def table(r):
    N = len(r["m"]); ar = np.arange(N)
    a = r["agree"]; j = np.minimum(a, 6)
    pw = r["pw"]
    d = {}
    d["m"] = r["m"]; d["a"] = a; d["ma"] = r["m"] + a
    d["d"] = r["chain"] - r["walk"]
    d["walk"] = r["walk"]; d["chain"] = r["chain"]
    d["rew"] = r["rew"]; d["c2l"] = r["c2l"]; d["c64l"] = r["c64l"]
    d["pf"] = np.where(a < 7, pw[ar, j], 1.0)
    d["entf"] = np.where(a < 7, r["ent"][ar, j], 0.0)
    d["margf"] = np.where(a < 7, r["marg"][ar, j], 1.0)
    d["pcdf"] = np.where(a < 7, r["pcd"][ar, j], 0.0)
    d["rankf"] = np.where(a < 7, r["rank"][ar, j], 99)
    # min pw from the fork on, and over all slots
    tail = np.where(np.arange(7)[None, :] >= a[:, None], pw, 1.0)
    d["minpw_tail"] = tail.min(1)
    d["minpw_all"] = pw.min(1)
    low = pw < 0.9
    fl = np.where(low.any(1), low.argmax(1), 7)
    d["firstlow_rel"] = fl - a
    # lattice joint, window k from the fork
    for k in (1, 2, 3, 7):
        cw = np.ones(N); cc = np.ones(N)
        for t in range(k):
            jj = a + t; ok = jj < 7; jj6 = np.minimum(jj, 6)
            cw *= np.where(ok, pw[ar, jj6], 1.0)
            cc *= np.where(ok, r["cpp"][ar, jj6], 1.0)
        d[f"lw{k}"] = cw; d[f"lc{k}"] = cc
    d["inlat_rel"] = r["inlat"] - a
    d["Ew"] = r["Ew"]; d["Ec"] = r["Ec"]
    d["dist"] = r["dist"]; d["g2"] = r["g2"]; d["g3"] = r["g3"]; d["nocc"] = r["nocc"]
    d["nagree_past"] = r["nagree_past"]; d["nwalk_sup"] = r["nwalk_sup"]
    d["frac_agree"] = np.where(r["nocc"] > 1, r["nagree_past"] / np.maximum(r["nocc"] - 1, 1), -1.0)
    d["mext"] = r["mext"]; d["m64"] = r["m64"]
    d["c2walk"] = r["c2tok_eq_walk"]
    d["u_union"] = C.union(r); d["u_cons"] = C.union_cons(r)
    d["live"] = (r["m"] >= 3) & (a < 7)
    return d


def rows_of(units):
    """concatenate tables over the rows covered by units (span rows, or all valid rows for pooled/fresh)."""
    cols = {}
    for r, kind, arg in units.units:
        t = r.get("_tab")
        if t is None:
            t = table(r); r["_tab"] = t
        if kind == "span":
            k0, n = arg; sel = np.arange(k0, k0 + n)
        elif kind == "pooled":
            sel = np.nonzero(r["valid"])[0]
        elif kind == "fresh":
            sel = np.arange(min(arg, len(r["m"])))
        elif kind == "clip":
            sel = np.arange(min(arg, len(r["m"])))
        for k, v in t.items():
            cols.setdefault(k, []).append(v[sel])
        cols.setdefault("rid", []).append(np.full(len(sel), r.get("rid", -1)))
        cols.setdefault("half", []).append(np.full(len(sel), r.get("half", -1)))
    return {k: np.concatenate(v) for k, v in cols.items()}
