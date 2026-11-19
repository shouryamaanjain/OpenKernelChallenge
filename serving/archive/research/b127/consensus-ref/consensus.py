#!/usr/bin/env python3
"""b127 consensus-ref (Nov 19): NumPy reference of the U8 occurrence-consensus fork rule + evaluation. CPU only.

    cd /home/ubuntu/okc-work/serving && python3 research/b127/consensus-ref/consensus.py [--boot 5000] [--rebuild]

Rule (text of research/astra/U8-prompt.md <rule>), per verify step (anchor a = last accepted token):
  m, i1   = longest suffix match (3..16, capped at 16) of the history ending at a, latest among the longest
            (kernel key1 = max over candidate positions of m_pos * W + pos);
  chain   = 7-token LZ77 continuation after i1 (period q = a - i1);   walk = drafter's 7 greedy picks;
  agree a = leading agreement of chain and walk (0..7);  p_fork = walk's own pick probability at slot a (FP64);
  i2      = second occurrence = the latest position below i1 with the SAME match length m (kernel key2 = largest key
            strictly below key1, has2 iff key2 // W == m); has2 also needs no negative id among chain2's 7 tokens;
  chain2  = 7-token LZ77 continuation after i2 (period a - i2);  g = leading agreement of chain2 with chain (0..7);
  cutoff  = FORK_AGREE if has2 and g > a;  FORK_SPLIT if has2 and g <= a;  FORK_LIMIT (0.95) otherwise;
  fork    = cutoff > 0 and m + a >= FORK_MATCH (5) and p_fork < cutoff;
  armed   = m >= 12 and p0 * p1 * p2 < 0.7 (unchanged);
  substitute (propose the chain) iff (armed or fork) and a < 7 and m >= 3.
FORK_AGREE = FORK_SPLIT = 0.95 is the q26 union rule exactly (asserted below on every set).
Scoring: research/b118/div_rule2.py / research/b125/grid3.py (pooled tokens per step; sequential); spans and clipped
replies from spans.py (definitions that reproduce Astra R17: 76 spans 5,903 tokens walk 1,347; clipped 467 / 105).
"""
import argparse
import glob
import itertools
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b118")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
from analyze import load as load_prompt_dumps  # noqa: E402
from chooser_grid import CAP, lead, prev_occurrence, seq_fresh, seq_prompt, slow_match  # noqa: E402
from div_rule import FRESH, PROMPT, RECORDS, feats, window_conf  # noqa: E402
from fresh_report import read_ids  # noqa: E402
from lookup_analyze import read_prompt_ids  # noqa: E402
import spans as SP  # noqa: E402

FORK_LIMIT, FORK_MATCH, N_MIN, CONF_MAX, CONF_SLOTS, SLOTS = 0.95, 5, 12, 0.7, 3, 7


# ----------------------------------------------------------------------------------------------- reference: lookup
def lz77(seq, i, a):
    """7-token continuation after position i for anchor a (period q = a - i), as the kernel's chain."""
    q = a - i
    c = []
    for j in range(SLOTS):
        c.append(int(seq[i + 1 + j]) if j < q else c[j - q])
    return c


def match_len(seq, i, a, cap=CAP):
    n = 0
    while n < cap and i - n >= 0 and seq[i - n] == seq[a - n] and seq[i - n] >= 0:
        n += 1
    return n


def lookup(seq, anchors):
    """Per anchor: m (0 if < 3 is NOT applied here: m as found, 0 = none), chain [7], has2, chain2 [7], g.
    Vectorised via per-length previous-occurrence arrays (chooser_grid.prev_occurrence), every match verified."""
    prev = prev_occurrence(seq)
    A = len(anchors)
    m = np.zeros(A, dtype=np.int64)
    i1 = np.full(A, -1, dtype=np.int64)
    for n in range(1, CAP + 1):
        p = prev[n][anchors]
        ok = p >= 0
        m[ok] = n
        i1[ok] = p[ok]
    ch = np.full((A, SLOTS), -2, dtype=np.int64)
    ch2 = np.full((A, SLOTS), -2, dtype=np.int64)
    has2 = np.zeros(A, dtype=bool)
    g = np.full(A, -1, dtype=np.int64)
    i2s = np.full(A, -1, dtype=np.int64)
    fixes = 0
    for k in range(A):
        a = int(anchors[k])
        if m[k] == 0:
            continue
        mk, i = int(m[k]), int(i1[k])
        if match_len(seq, i, a) < mk:  # hash collision: direct search
            fixes += 1
            mk, i = slow_match(seq, a)
            m[k], i1[k] = mk, i
            if mk == 0:
                continue
        ch[k] = lz77(seq, i, a)
        j2 = int(prev[mk][i])
        if j2 >= 0 and match_len(seq, j2, a) < mk:  # collision on the second search
            fixes += 1
            j2 = slow_second(seq, a, mk, i)
        if j2 < 0:
            continue
        c2 = lz77(seq, j2, a)
        if min(c2) < 0:
            continue
        has2[k] = True
        i2s[k] = j2
        ch2[k] = c2
        gg = 0
        while gg < SLOTS and c2[gg] == ch[k, gg]:
            gg += 1
        g[k] = gg
    return dict(m=m, i1=i1, chain=ch, has2=has2, i2=i2s, chain2=ch2, g=g, fixes=fixes)


def slow_second(seq, a, mk, i1):
    for i in range(i1 - 1, -1, -1):
        if match_len(seq, i, a) >= mk:
            return i
    return -1


def brute_keys(seq, a, W=131072, lo=3, cap=CAP):
    """Literal kernel semantics on one anchor: key = mlen(pos) * W + pos over pos < a (window W), mlen in lo..cap.
    Returns (key1, key2) with key2 = largest key strictly below key1 (or -1)."""
    start = max(0, a - W + 1)
    pos = np.arange(start, a)
    mlen = np.zeros(len(pos), dtype=np.int64)
    alive = np.ones(len(pos), dtype=bool)
    for d in range(cap):
        ok = alive & (pos - d >= start) & (seq[np.maximum(pos - d, 0)] == seq[a - d])
        mlen += ok
        alive = ok
    keys = np.where(mlen >= lo, mlen * W + pos, -1)
    if keys.max() < 0:
        return -1, -1
    k1 = int(keys.max())
    below = keys[keys < k1]
    k2 = int(below.max()) if len(below) and below.max() >= 0 else -1
    return k1, k2


# ----------------------------------------------------------------------------------------------- reference: rule
def rule_use(r, fork_agree=FORK_LIMIT, fork_split=FORK_LIMIT, fork_limit=FORK_LIMIT, fork_match=FORK_MATCH,
             n_min=N_MIN, conf_max=CONF_MAX, conf_slots=CONF_SLOTS, armed_on=True, fork_on=True):
    """Boolean [A]: propose the chain instead of the walk (U8 rule). r needs m, agree, pw, has2, g."""
    m, a, pw, has2, g = r["m"], r["agree"], r["pw"], r["has2"], r["g"]
    armed = (m >= n_min) & (np.prod(pw[:, :conf_slots], axis=1) < conf_max) if armed_on else np.zeros(len(m), bool)
    pf = window_conf(pw, a, 1)
    cutoff = np.where(has2 & (g > a), fork_agree, np.where(has2, fork_split, fork_limit))
    fork = (cutoff > 0) & (m + a >= fork_match) & (pf < cutoff) if fork_on else np.zeros(len(m), bool)
    return (a < SLOTS) & (m >= 3) & (armed | fork)


def proposals(r, use):
    """[A, 7] token proposals of the rule (needs chain / drafts tokens kept in r)."""
    return np.where(use[:, None], r["chain_tok"], r["drafts"])


# ----------------------------------------------------------------------------------------------- data
def build():
    P, F = [], []
    for r in load_prompt_dumps(PROMPT):
        rec = r["name"].split("_000@")[0].replace("__", "/")
        ids = read_prompt_ids(rec)
        L = lookup(ids, r["pos"])
        pw, _, agree, mm = feats(r["cand"].astype(np.int64), r["scores"], r["drafts"], L["chain"])
        assert mm == 0, r["name"]
        P.append(dict(name=r["name"], rec=rec, group=r["group"], kind="prompt", valid=r["valid"], pos=r["pos"],
                      walk=lead(r["drafts"], r["true7"]), chain=lead(L["chain"], r["true7"]), m=L["m"], pw=pw,
                      agree=agree, has2=L["has2"], g=L["g"], drafts=r["drafts"].astype(np.int64),
                      chain_tok=L["chain"], fixes=L["fixes"]))
    for f in sorted(glob.glob(os.path.join(FRESH, "*.npz"))):
        name = os.path.basename(f)[:-4]
        conv_part, turn = name.rsplit("_", 1)
        conv = conv_part.split("__", 1)[1]
        rec = read_ids(os.path.join(RECORDS, conv, turn, "record.safetensors"))
        z = np.load(f)
        seq = np.concatenate([rec["prompt_ids"], rec["output_ids"]])
        o = np.argsort(z["pos"])
        pos, t7 = z["pos"][o], z["true7"][o]
        L = lookup(seq, pos)
        pw, _, agree, mm = feats(z["cand"][o].astype(np.int64), z["scores"][o], z["drafts"][o], L["chain"])
        assert mm == 0, name
        F.append(dict(name=f"{conv}/{turn}", group="fresh", kind="fresh", n_out=len(rec["output_ids"]), pos=pos,
                      walk=lead(z["drafts"][o], t7), chain=lead(L["chain"], t7), m=L["m"], pw=pw, agree=agree,
                      has2=L["has2"], g=L["g"], drafts=z["drafts"][o].astype(np.int64), chain_tok=L["chain"],
                      fixes=L["fixes"], seq_len=len(seq)))
    return P, F


def load_cached(rebuild=False):
    path = os.path.join(HERE, "features.pkl")
    if os.path.exists(path) and not rebuild:
        with open(path, "rb") as f:
            return pickle.load(f)
    P, F = build()
    with open(path, "wb") as f:
        pickle.dump((P, F), f)
    return P, F


# ----------------------------------------------------------------------------------------------- sets
def make_sets(P, F):
    """Each set = list of units; a unit = (record dict, scorer(acc) -> (steps, tokens, visited), cluster id)."""
    AG = [r for r in P if r["group"] == "agentic"]
    GE = [r for r in P if r["group"] != "agentic"]
    byname = {r["name"]: r for r in P}
    fresh = {r["name"]: r for r in F}
    S = {}
    S["1 agentic records (25)"] = [(r, (lambda acc, r=r: seq_prompt(acc, r["valid"])), r["name"]) for r in AG]
    S["2 general records (16)"] = [(r, (lambda acc, r=r: seq_prompt(acc, r["valid"])), r["name"]) for r in GE]
    S["3 fresh replies unclipped (9)"] = [(r, (lambda acc, r=r: seq_fresh(acc, r["n_out"])), r["name"]) for r in F]
    sp = SP.prompt_spans()
    S[f"4 assistant spans ({len(sp)})"] = [(byname[s["name"]], (lambda acc, s=s: SP.seq_span(acc, s["k0"], s["L"])),
                                           s["rec"]) for s in sp]
    cl = SP.fresh_clip_lengths()
    S["5 fresh replies clipped (9)"] = [(fresh[n], (lambda acc, L=L: SP.seq_clip(acc, L)), n) for n, L in cl.items()]
    spg = SP.prompt_spans(group="general")
    S[f"4g general to=user spans ({len(spg)})"] = [(byname[s["name"]], (lambda acc, s=s: SP.seq_span(acc, s["k0"], s["L"])),
                                                 s["rec"]) for s in spg]
    spc = SP.prompt_spans(mode="content")
    S[f"4c assistant spans, content only ({len(spc)})"] = [(byname[s["name"]], (lambda acc, s=s: SP.seq_span(acc, s["k0"], s["L"])),
                                                         s["rec"]) for s in spc]
    return S, sp


def score(units, rule):
    """[U, 3]: steps, tokens, substitutions on visited steps."""
    cache = {}
    out = []
    for r, sc, _ in units:
        key = id(r)
        if key not in cache:
            use = rule(r)
            cache[key] = (use, np.where(use, r["chain"], r["walk"]))
        use, acc = cache[key]
        s, t, vis = sc(acc)
        out.append((s, t, int(use[np.array(vis, dtype=np.int64)].sum()) if vis else 0))
    return np.array(out, dtype=np.float64)


RNG = np.random.default_rng(127)


def boot_steps(a, b, clusters=None, n=5000):
    """95% interval of 100 * (sum steps a / sum steps b - 1), paired resampling of units (or of clusters)."""
    if clusters is None:
        idx = RNG.integers(0, len(a), size=(n, len(a)))
        sa, sb = a[idx, 0].sum(1), b[idx, 0].sum(1)
    else:
        cl = sorted(set(clusters))
        ci = np.array([cl.index(c) for c in clusters])
        A = np.array([a[ci == k, 0].sum() for k in range(len(cl))])
        B = np.array([b[ci == k, 0].sum() for k in range(len(cl))])
        idx = RNG.integers(0, len(cl), size=(n, len(cl)))
        sa, sb = A[idx].sum(1), B[idx].sum(1)
    return np.percentile(100 * (sa / sb - 1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    P, F = load_cached(args.rebuild)
    print(f"features: {len(P)} prompt records, {len(F)} fresh replies; hash fixes {sum(r['fixes'] for r in P + F)} "
          f"({time.time() - t0:.0f}s)")
    S, sp = make_sets(P, F)

    # brute-force check of the second search against the literal kernel key semantics on sampled anchors
    nb = bad = 0
    rng = np.random.default_rng(5)
    for r in [x for x in P if x["group"] == "agentic"][:6] + F[:3]:
        seq = read_prompt_ids(r["rec"]) if r["kind"] == "prompt" else None
        if seq is None:
            conv, turn = r["name"].split("/")
            rr = read_ids(os.path.join(RECORDS, conv, turn, "record.safetensors"))
            seq = np.concatenate([rr["prompt_ids"], rr["output_ids"]])
        live = np.nonzero((r["m"] >= 3))[0]
        for k in rng.choice(live, size=min(40, len(live)), replace=False):
            a = int(r["pos"][k])
            k1, k2 = brute_keys(seq, a)
            m1 = k1 // 131072
            has2 = k2 >= 0 and k2 // 131072 == m1
            nb += 1
            ok = (m1 == r["m"][k]) and (has2 == bool(r["has2"][k]))
            if ok and has2:
                c1 = lz77(seq, k1 % 131072, a)
                c2 = lz77(seq, k2 % 131072, a)
                gg = 0
                while gg < 7 and c1[gg] == c2[gg]:
                    gg += 1
                ok = gg == r["g"][k] and c1 == r["chain_tok"][k].tolist()
            bad += not ok
    print(f"brute-force kernel-key check (key1/key2 over all positions, window 131072): {nb - bad}/{nb} anchors agree")

    walk = lambda r: np.zeros(len(r["m"]), dtype=bool)  # noqa: E731
    armed = lambda r: rule_use(r, fork_on=False)  # noqa: E731
    union = lambda r: rule_use(r)  # noqa: E731
    # identity: FORK_AGREE = FORK_SPLIT = FORK_LIMIT reproduces the q26 union (div_rule gate | div 5/1/0.95/eff)
    import div_rule as DR
    g0, d0 = DR.rule_gate(), DR.rule_div(5, 1, 0.95, "eff")
    for r in P + F:
        u_old = g0(r) | d0(r)
        a_ = np.where(u_old, r["chain"], r["walk"])
        b_ = np.where(union(r), r["chain"], r["walk"])
        assert (a_ == b_).all(), r["name"]
    print("identity: consensus(0.95, 0.95) == union (div_rule) accepted lengths on every anchor of every record: OK")

    FA = [0.95, 0.99, 0.999, 2.0]
    FS = [0.0, 0.3, 0.5, 0.8, 0.95]
    res = {}
    base = {}
    for sname, units in S.items():
        cl = [u[2] for u in units]
        base[sname] = dict(walk=score(units, walk), armed=score(units, armed), union=score(units, union))
        for fa, fs in itertools.product(FA, FS):
            res[(sname, fa, fs)] = score(units, lambda r, fa=fa, fs=fs: rule_use(r, fa, fs))

    def tps(x):
        return x[:, 1].sum() / x[:, 0].sum()

    for sname, units in S.items():
        cl = [u[2] for u in units]
        b = base[sname]
        w, u = b["walk"], b["union"]
        print(f"\n== set {sname}: tokens {int(w[:, 1].sum())}; walk {int(w[:, 0].sum())} steps ({tps(w):.3f} tok/step); "
              f"armed {int(b['armed'][:, 0].sum())} ({tps(b['armed']):.3f}, {100 * (tps(b['armed']) / tps(w) - 1):+.2f}% v walk); "
              f"union {int(u[:, 0].sum())} ({tps(u):.3f}, {100 * (tps(u) / tps(w) - 1):+.2f}% v walk)")
        print("   FORK_AGREE FORK_SPLIT | steps  tok/step  v walk  | steps v union [95% units]" +
              (" [95% records]" if sname.startswith("4") else "") + " | units better/worse v union | sub% of steps")
        for fa, fs in itertools.product(FA, FS):
            x = res[(sname, fa, fs)]
            lo, hi = boot_steps(x, u, n=args.boot)
            extra = ""
            if sname.startswith("4"):
                l2, h2 = boot_steps(x, u, clusters=cl, n=args.boot)
                extra = f" [{l2:+5.2f},{h2:+5.2f}]"
            better = int((x[:, 0] < u[:, 0]).sum())
            worse = int((x[:, 0] > u[:, 0]).sum())
            print(f"   {fa:<10} {fs:<10} | {int(x[:, 0].sum()):>6} {tps(x):7.3f}  {100 * (tps(x) / tps(w) - 1):+6.2f}% | "
                  f"{100 * (x[:, 0].sum() / u[:, 0].sum() - 1):+6.2f}% [{lo:+5.2f},{hi:+5.2f}]{extra} | {better:>3}/{worse:<3} | "
                  f"{100 * x[:, 2].sum() / x[:, 0].sum():4.1f}")

    # recommendation: best (fewest steps) on set 4, not worse than union on sets 3 and 5, grid neighbours same sign
    s3 = [k for k in S if k.startswith("3 ")][0]
    s4 = [k for k in S if k.startswith("4 ")][0]
    s5 = [k for k in S if k.startswith("5 ")][0]
    s1 = [k for k in S if k.startswith("1 ")][0]
    st = lambda s, fa, fs: res[(s, fa, fs)][:, 0].sum()  # noqa: E731
    un = {s: base[s]["union"][:, 0].sum() for s in (s1, s3, s4, s5)}
    print("\n== recommendation scan (set 4 steps v union; sets 3 / 5 steps v union; neighbours' set-4 sign)")
    cands = []
    for i, fa in enumerate(FA):
        for j, fs in enumerate(FS):
            d4 = st(s4, fa, fs) - un[s4]
            d3 = st(s3, fa, fs) - un[s3]
            d5 = st(s5, fa, fs) - un[s5]
            nb_ = [(FA[i + di], FS[j + dj]) for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1))
                   if 0 <= i + di < len(FA) and 0 <= j + dj < len(FS)]
            nsign = [st(s4, a, b) - un[s4] for a, b in nb_]
            agree = all(v < 0 for v in nsign) if d4 < 0 else False
            ok = d4 < 0 and d3 <= 0 and d5 <= 0 and agree
            d1 = st(s1, fa, fs) - un[s1]
            cands.append((d4, fa, fs, d3, d5, nsign, ok, d1))
            print(f"   ({fa}, {fs}): set4 {d4:+.0f}  set3 {d3:+.0f}  set5 {d5:+.0f}  neighbours set4 {[int(v) for v in nsign]}  "
                  f"{'ELIGIBLE' if ok else ''}")
    # tie-break on set 4: clipped replies (5), then unclipped replies (3), then agentic records (1)
    el = sorted([c for c in cands if c[6]], key=lambda c: (c[0], c[4], c[3], c[7]))
    if el:
        print("   eligible, best first: " + "; ".join(f"({c[1]}, {c[2]}) {c[0]:+.0f}/{c[4]:+.0f}/{c[3]:+.0f}/{c[7]:+.0f}" for c in el[:6])
              + "   (set 4 / 5 / 3 / 1 steps v union)")
        d4, fa, fs, d3, d5, _, _, _ = el[0]
        print(f"RECOMMEND FORK_AGREE={fa} FORK_SPLIT={fs}: set4 {d4:+.0f} steps v union, set3 {d3:+.0f}, set5 {d5:+.0f}")
    else:
        print("RECOMMEND: no cell beats the union on assistant spans under the guard: do not ship the consensus kernel")

    # position split on set 4 (charged where the verify starts; q = 0 is the anchor before <start>)
    print("\n== set 4 by position (verify charged where it starts; first 50 tokens v later)")
    units = S[s4]
    rows = [("walk", walk), ("armed", armed), ("union", union)] + [
        (f"cons({fa},{fs})", (lambda r, fa=fa, fs=fs: rule_use(r, fa, fs))) for fa, fs in
        ((0.999, 0.5), (0.99, 0.5), (2.0, 0.5), (0.999, 0.0), (0.999, 0.3), (0.99, 0.3), (2.0, 0.0))]
    tok50 = sum(min(s["L"], 50) for s in sp)
    print(f"   tokens first 50: {tok50}, later: {sum(s['L'] for s in sp) - tok50}")
    for nm, rule in rows:
        f50 = lat = 0
        for (r, _, _), s in zip(units, sp):
            use = rule(r)
            acc = np.where(use, r["chain"], r["walk"])
            _, _, vis = SP.seq_span(acc, s["k0"], s["L"])
            q = np.array(vis) - s["k0"]
            f50 += int((q < 50).sum())
            lat += int((q >= 50).sum())
        print(f"   {nm:<18} first 50: {f50:>5}   later: {lat:>5}   total {f50 + lat}")

    # per-anchor: where cons(0.999, 0.5) decides differently from the union, who is right (accepted length)
    print("\n== per anchor, cons(0.999, 0.5) v union where they differ (anchors inside the set's units; chain - walk "
          "accepted drafts)")
    for sname in (k for k in S if k[:2] in ("1 ", "2 ", "3 ", "4 ", "5 ")):
        agg = {}
        seen = set()
        for idx, (r, sc, _) in enumerate(S[sname]):
            if sname.startswith("4 "):
                mask = np.zeros(len(r["m"]), bool)
                mask[sp[idx]["k0"]: sp[idx]["k0"] + sp[idx]["L"]] = True  # the span's anchors
            elif sname.startswith("5 "):
                mask = np.zeros(len(r["m"]), bool)
                mask[: sc(r["walk"])[1]] = True  # anchors of the clipped reply
            else:
                if id(r) in seen:
                    continue
                seen.add(id(r))
                mask = np.ones(len(r["m"]), bool)
            uu, cc = union(r), rule_use(r, 0.999, 0.5)
            d = r["chain"].astype(int) - r["walk"].astype(int)
            cls = np.where(r["has2"] & (r["g"] > r["agree"]), "agree", np.where(r["has2"], "split", "unique"))
            for nm, sel in (("added", cc & ~uu), ("vetoed", uu & ~cc)):
                for c in ("agree", "split", "unique"):
                    s_ = sel & (cls == c) & mask
                    e = agg.setdefault((nm, c), [0, 0, 0, 0])
                    e[0] += int(s_.sum())
                    e[1] += int((s_ & (d > 0)).sum())
                    e[2] += int((s_ & (d < 0)).sum())
                    e[3] += int(d[s_].sum())
        print(f"   {sname}: " + "; ".join(f"{nm} [{c}]: n {v[0]}, chain better {v[1]} / worse {v[2]}, net {v[3]:+d}"
                                     for (nm, c), v in agg.items() if v[0]))
    print(f"(total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
