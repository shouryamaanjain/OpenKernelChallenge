#!/usr/bin/env python3
"""extfb summary (rig-only). Run inside okc-real:
    python /work/serving/rig/replay/fb.py [--root /nvme/replay] [--window-check N:min_n]
Per (N, min_n): tokens per verify step (completion tokens / verify steps), verify steps, share of steps where
the lookup supplied the extension, accepted tokens beyond position 7 (lookup-supplied vs drafter kept),
per-turn spread vs flag-only `model` at the same N and at N=8. Best setting: split by reply position and by
whether its first 7 drafts were all accepted. --window-check recomputes the best setting's lookup offline with
the match restricted to the last W tokens of the stream and reports how many steps' proposals change.
"""
import argparse
import glob
import json
import os
import sys

BUCKETS = [(1, 50), (50, 100), (100, 150), (150, 220)]


def load(d):
    turns = {}
    for p in sorted(glob.glob(os.path.join(d, "t*_*.jsonl"))):
        turns[os.path.basename(p)[:-6]] = [e for e in map(json.loads, open(p)) if not e.get("overrun")]
    drv = {}
    if os.path.exists(os.path.join(d, "driver.jsonl")):
        for l in open(os.path.join(d, "driver.jsonl")):
            x = json.loads(l)
            drv[f"{x['conv']}_{x['turn']}"] = x
    errs = sum(len(json.loads(l)["errors"]) for l in open(os.path.join(d, "turns.jsonl")))
    return turns, drv, errs


def per_turn(turns):
    return {k: (1 + sum(e["emitted"] for e in st)) / len(st) for k, st in turns.items()}


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def stats(turns, drv, errs, ref_n, ref_8):
    pt = per_turn(turns)
    V = sum(len(st) for st in turns.values())
    C = sum(1 + sum(e["emitted"] for e in st) for st in turns.values())
    sup = full_sup = 0
    beyond = {"lookup": [], "drafter": []}
    beyond_reached = {"lookup": [], "drafter": []}
    graph = 0
    for st in turns.values():
        for e in st:
            a = min(e["accepted"], len(e["true"]))
            src = "lookup" if e["ext_attempted"] else "drafter"
            sup += e["ext_attempted"]
            full_sup += e["ext_lookup_len"] == e["nd"] - 7
            beyond[src].append(max(0, a - 7))
            if e["acc_d8"] == 7:
                beyond_reached[src].append(max(0, a - 7))
            graph += bool(e.get("draft_graph"))
    m = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    return dict(
        mean=sum(pt.values()) / len(pt), pooled=C / V, steps=V,
        exact=sum(x["exact"] for x in drv.values()), n_drv=len(drv),
        srv=sum(drv[k]["spec_verify_ct"] == len(turns[k]) for k in turns), errs=errs, graph=graph,
        sup=sup / V, full_sup=full_sup / V,
        beyond_lookup=m(beyond["lookup"]), beyond_drafter=m(beyond["drafter"]),
        beyond_lookup_reached=m(beyond_reached["lookup"]), n_lookup_reached=len(beyond_reached["lookup"]),
        beyond_drafter_reached=m(beyond_reached["drafter"]), n_drafter_reached=len(beyond_reached["drafter"]),
        min=min(pt.values()), median=med(pt.values()), max=max(pt.values()),
        worse_than_model_N=sum(pt[k] < ref_n[k] - 1e-12 for k in pt),
        worst_vs_model_N=min(pt[k] - ref_n[k] for k in pt),
        worse_than_8=sum(pt[k] < ref_8[k] - 1e-12 for k in pt),
        worst_vs_8=min(pt[k] - ref_8[k] for k in pt),
        pt=pt,
    )


def splits(turns):
    b = {k: [0, 0] for k in BUCKETS}
    r = {True: [0, 0], False: [0, 0]}
    for st in turns.values():
        for e in st:
            for lo, hi in BUCKETS:
                if lo <= e["g"] < hi:
                    b[(lo, hi)][0] += 1
                    b[(lo, hi)][1] += e["emitted"]
            k = e["acc_d8"] == 7
            r[k][0] += 1
            r[k][1] += e["emitted"]
    return b, r


def window_check(turns, min_n, records, windows):
    sys.path.insert(0, "/work/serving/rig/replay")
    import replay as R
    from safetensors import safe_open

    changed = {w: 0 for w in windows}
    n = mism = 0
    for key, st in turns.items():
        conv, turn = key.split("_")
        with safe_open(os.path.join(records, conv, turn, "record.safetensors"), framework="np") as f:
            seq = f.get_tensor("prompt_ids").tolist() + f.get_tensor("output_ids").tolist()
        idx = R.Index(R.LOOKUP_NS)
        for e in sorted(st, key=lambda e: e["pos"]):
            P, k = e["pos"], e["nd"] - 7
            while len(idx.seq) < P + 1:
                idx.append(seq[len(idx.seq)])
            d7 = e["draft"][:7]
            full = R.with_appended(idx, d7, lambda: R.lookup_fallback(idx, min_n, k, None))
            n += 1
            mism += (full[0] != (e["ext_n"] or 0)) or (full[0] and full[1] != e["ext"][: len(full[1])])
            for w in windows:
                if R.with_appended(idx, d7, lambda: R.lookup_fallback(idx, min_n, k, w)) != full:
                    changed[w] += 1
    return n, mism, changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/nvme/replay")
    ap.add_argument("--records", default="/nvme/records/night1")
    ap.add_argument("--window-check", default=None, help="N:min_n of the setting to recompute (default: best)")
    args = ap.parse_args()
    ref8 = per_turn(load(os.path.join(args.root, "blk8", "model__none__r0"))[0])
    res = {}
    print(" N min_n | exact srv_ct err graph | tok/step mean pooled steps | lookup supplied (all k) | "
          "accepted beyond pos 7: lookup / drafter kept [given first 7 all right: lookup (n) / drafter (n)] | "
          "per turn min median max | worse than model@N (worst) | worse than N=8 (worst)")
    for N in (12, 14, 16):
        refN = per_turn(load(os.path.join(args.root, f"blk{N}", "model__none__r0"))[0])
        for mn in (3, 5, 8):
            d = os.path.join(args.root, f"fb{N}", f"extfb-{mn}__none__r0")
            if not os.path.isdir(d):
                continue
            turns, drv, errs = load(d)
            s = stats(turns, drv, errs, refN, ref8)
            res[(N, mn)] = (s, turns)
            print(f"{N:2d} {mn:5d} | {s['exact']:2d}/{s['n_drv']} {s['srv']:2d}/66 {s['errs']:3d} {s['graph']}/{s['steps']} | "
                  f"{s['mean']:6.3f} {s['pooled']:6.3f} {s['steps']:5d} | {s['sup']:5.1%} ({s['full_sup']:5.1%}) | "
                  f"{s['beyond_lookup']:.3f} / {s['beyond_drafter']:.3f} [{s['beyond_lookup_reached']:.3f} ({s['n_lookup_reached']}) / "
                  f"{s['beyond_drafter_reached']:.3f} ({s['n_drafter_reached']})] | "
                  f"{s['min']:.3f} {s['median']:.3f} {s['max']:.3f} | {s['worse_than_model_N']:2d} ({s['worst_vs_model_N']:+.3f}) | "
                  f"{s['worse_than_8']:2d} ({s['worst_vs_8']:+.3f})")
    best = max(res, key=lambda k: res[k][0]["mean"])
    print(f"\nbest by mean per turn: N={best[0]} min_n={best[1]}")
    for key in sorted({best, (best[0], 3), (best[0], 8)} & set(res)):
        b, r = splits(res[key][1])
        print(f"  N={key[0]} min_n={key[1]}: by reply position " +
              "  ".join(f"[{lo}-{hi - 1}] {v[1] / max(1, v[0]):.2f} ({v[0]})" for (lo, hi), v in b.items()) +
              f" | first 7 all accepted: {r[True][1] / max(1, r[True][0]):.2f} tok/step ({r[True][0]} steps), "
              f"not: {r[False][1] / max(1, r[False][0]):.2f} ({r[False][0]} steps)")
    wk = tuple(int(x) for x in args.window_check.split(":")) if args.window_check else best
    n, mism, changed = window_check(res[wk][1], wk[1], args.records, [4096, 16384, 65536])
    print(f"\nwindow check on N={wk[0]} min_n={wk[1]} ({n} steps; offline recompute vs logged proposal mismatches: {mism}):")
    for w, c in changed.items():
        print(f"  W={w:6d}: extension proposal changes on {c} steps ({c / n:.1%})")


if __name__ == "__main__":
    main()
