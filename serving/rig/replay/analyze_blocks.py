#!/usr/bin/env python3
"""Block-length experiment summary (rig-only):
    python3 analyze_blocks.py /opt/dlami/nvme/okc/replay/blk8 /opt/dlami/nvme/okc/replay/blk12 ... [--ref8 <dir of N=8 model step logs>]
Per (N, policy): accept len (completion tokens / verify steps) per turn and pooled, verify steps, tokens
emitted per step, and for positions 8..N-1 ("extension"): attempted (non-filler), reached (the 7 drafts
before them all correct), fully accepted (all N-1 accepted), accepted extension tokens.
"""
import argparse
import collections
import glob
import json
import os


def steps_of(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "t*_*.jsonl"))):
        out[os.path.basename(p)[:-6]] = [e for e in map(json.loads, open(p)) if not e.get("overrun")]
    return out


def driver_of(d):
    r = {}
    p = os.path.join(d, "driver.jsonl")
    if os.path.exists(p):
        for l in open(p):
            x = json.loads(l)
            r[f"{x['conv']}_{x['turn']}"] = x
    return r


def errors_of(d):
    p = os.path.join(d, "turns.jsonl")
    return sum(len(json.loads(l)["errors"]) for l in open(p)) if os.path.exists(p) else None


def summarize(d):
    S = steps_of(d)
    drv = driver_of(d)
    per_turn, emit = {}, collections.Counter()
    nd = None
    ext = collections.Counter()
    ext_acc_attempted = []
    ext_acc_reached = []
    for k, st in S.items():
        em = 1 + sum(e["emitted"] for e in st)
        per_turn[k] = (em, len(st))
        for e in st:
            nd = e["nd"]
            emit[e["emitted"]] += 1
            a = min(e["accepted"], len(e["true"]))
            if e.get("used") == "dense":
                continue
            if "ext_attempted" in e:
                attempted, reached = e["ext_attempted"], e["acc_d8"] == 7
            else:  # model / lookup policies: positions 8.. are the proposal's own
                attempted, reached = nd > 7, a >= 7
            if nd <= 7:
                continue
            ext["steps"] += 1
            ext["attempted"] += attempted
            ext["reached"] += reached
            ext["reached_and_attempted"] += reached and attempted
            ext["full"] += a == nd
            if attempted:
                ext_acc_attempted.append(max(0, a - 7))
                if reached:
                    ext_acc_reached.append(max(0, a - 7))
    C = sum(v[0] for v in per_turn.values())
    V = sum(v[1] for v in per_turn.values())
    exact = [x["exact"] for x in drv.values()]
    srv = [drv[k]["spec_verify_ct"] == per_turn[k][1] for k in per_turn if k in drv]
    return dict(
        N=nd + 1 if nd else None, turns=len(per_turn),
        mean_al=sum(c / v for c, v in per_turn.values()) / max(1, len(per_turn)), pooled_al=C / max(1, V), steps=V,
        emitted={i: emit[i] for i in sorted(emit)},
        exact=f"{sum(exact)}/{len(exact)}", srv_ct=f"{sum(srv)}/{len(srv)}", shim_errors=errors_of(d),
        ext=dict(ext), ext_mean_acc_when_attempted=(sum(ext_acc_attempted) / len(ext_acc_attempted)) if ext_acc_attempted else None,
        ext_mean_acc_when_attempted_and_reached=(sum(ext_acc_reached) / len(ext_acc_reached)) if ext_acc_reached else None,
        per_turn={k: round(c / v, 4) for k, (c, v) in per_turn.items()},
    ), S


def conditional_acceptance(S):
    """P(draft j correct | drafts 1..j-1 correct), j = 1..N-1, from the drafter's own proposals."""
    num, den = collections.Counter(), collections.Counter()
    for st in S.values():
        for e in st:
            a, n = e["acc_model"], len(e["true"])
            for j in range(1, n + 1):
                if a >= j - 1:
                    den[j] += 1
                    num[j] += a >= j
    return {j: (num[j] / den[j], den[j]) for j in sorted(den)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ref8", default=None, help="N=8 model step logs to compare the dense table with")
    args = ap.parse_args()
    res = {}
    print(f"{'N':>2} {'policy':22s} turns exact  srv_ct err mean_AL pooled_AL steps | ext steps attempted reached full  "
          f"acc_ext|att acc_ext|att+reached | emitted per step 1..N")
    for run in args.runs:
        for d in sorted(glob.glob(os.path.join(run, "*__*__r*"))):
            tag = os.path.basename(d)
            s, S = summarize(d)
            res[f"{os.path.basename(run)}/{tag}"] = s
            x = s["ext"]
            em = " ".join(str(s["emitted"].get(i, 0)) for i in range(1, (s["N"] or 8) + 1))
            ea = s["ext_mean_acc_when_attempted"]
            er = s["ext_mean_acc_when_attempted_and_reached"]
            print(f"{s['N']:>2} {tag:22s} {s['turns']:5d} {s['exact']:6s} {s['srv_ct']:6s} {s['shim_errors']:3d} "
                  f"{s['mean_al']:6.3f}  {s['pooled_al']:6.3f}  {s['steps']:5d} | "
                  f"{x.get('steps', 0):5d} {x.get('attempted', 0):5d} {x.get('reached', 0):5d} {x.get('full', 0):5d}  "
                  f"{'' if ea is None else f'{ea:.3f}':>7s} {'' if er is None else f'{er:.3f}':>7s} | {em}")
            if tag.startswith("model__") and s["N"] and s["N"] > 8:
                ca = conditional_acceptance(S)
                res[f"{os.path.basename(run)}/{tag}"]["conditional_acceptance"] = ca
                print(f"     drafter P(pos j ok | 1..j-1 ok): " + " ".join(f"{j}:{p:.2f}({n})" for j, (p, n) in ca.items()))
            if tag.startswith("dense__") and args.ref8:
                dense = {k: {e["pos"]: e["draft"] for e in st} for k, st in S.items()}
                ref = steps_of(args.ref8)
                n = same = 0
                for k, st in ref.items():
                    for e in st:
                        if e["pos"] in dense.get(k, {}):
                            n += 1
                            same += dense[k][e["pos"]] == e["draft"]
                print(f"     dense drafter-8 table vs N=8 model run at the same positions: {same}/{n} identical")
                res[f"{os.path.basename(run)}/{tag}"]["dense_vs_ref8"] = (same, n)
            if tag.startswith("ext"):
                n = same = 0
                acc_n = acc_8 = 0
                for st in S.values():
                    for e in st:
                        n += 1
                        same += e["draft"][:7] == e["d8"]
                        acc_n += min(e["acc_model"], 7)
                        acc_8 += e["acc_d8"]
                print(f"     N-block drafter's first 7 == block-8 drafter's 7 on {same}/{n} steps; "
                      f"mean accepted of first 7: N-block {acc_n / max(1, n):.3f} vs block-8 {acc_8 / max(1, n):.3f}")
    out = os.path.join(args.runs[-1], "..", "blocks_summary.json")
    try:
        json.dump(res, open(out, "w"), indent=1)
    except PermissionError:
        pass


if __name__ == "__main__":
    main()
