#!/usr/bin/env python3
"""Summaries of a replay run (rig-only; plain JSON, runs on the host or in okc-real):
    python3 analyze.py /opt/dlami/nvme/okc/replay/<run> [--json out.json]
Reads <run>/<tag>/{driver.jsonl,turns.jsonl,<conv>_<turn>.jsonl} for every tag (policy__corrupt__rN).
Accept len = completion tokens / verify steps (the server's definition), per turn and pooled.
"""
import argparse
import collections
import glob
import json
import os

BUCKETS = [(1, 50), (50, 100), (100, 150), (150, 221)]


def load_tag(d):
    turns = {}
    for p in sorted(glob.glob(os.path.join(d, "t*_*.jsonl"))):
        key = os.path.basename(p)[:-6]
        turns[key] = [json.loads(l) for l in open(p)]
    drv = {}
    if os.path.exists(os.path.join(d, "driver.jsonl")):
        for l in open(os.path.join(d, "driver.jsonl")):
            r = json.loads(l)
            drv[f"{r['conv']}_{r['turn']}"] = r  # last one wins
    summ = {}
    if os.path.exists(os.path.join(d, "turns.jsonl")):
        for l in open(os.path.join(d, "turns.jsonl")):
            r = json.loads(l)
            summ[f"{r['conv']}_{r['turn']}"] = r
    return turns, drv, summ


def real_steps(steps):
    return [s for s in steps if not s.get("overrun")]


def tag_stats(turns, drv, summ):
    per_turn = {}
    hist = collections.Counter()
    pos = {b: [0, 0, 0] for b in BUCKETS}  # steps, emitted, accepted
    n_lookup = n_steps = 0
    graph = collections.Counter()
    for k, steps in turns.items():
        st = real_steps(steps)
        emitted = 1 + sum(s["emitted"] for s in st)
        per_turn[k] = (emitted, len(st), emitted / len(st))
        for s in st:
            a = min(s["accepted"], len(s["true"]))
            hist[a] += 1
            n_steps += 1
            n_lookup += s["used"] == "lookup"
            graph[s.get("draft_graph")] += 1
            for b in BUCKETS:
                if b[0] <= s["g"] < b[1]:
                    pos[b][0] += 1
                    pos[b][1] += s["emitted"]
                    pos[b][2] += a
    C = sum(v[0] for v in per_turn.values())
    V = sum(v[1] for v in per_turn.values())
    exact = [r["exact"] for r in drv.values()]
    srv_match = [drv[k]["spec_verify_ct"] == per_turn[k][1] for k in per_turn if k in drv]
    errors = sum(len(r.get("errors", [])) for r in summ.values())
    return dict(
        turns=len(per_turn),
        mean_accept_len=sum(v[2] for v in per_turn.values()) / max(1, len(per_turn)),
        pooled_accept_len=C / max(1, V),
        steps=V,
        lookup_share=n_lookup / max(1, n_steps),
        hist={i: hist[i] for i in range(8)},
        by_pos={f"{b[0]}-{b[1] - 1}": (pos[b][0], pos[b][1] / max(1, pos[b][0]), pos[b][2] / max(1, pos[b][0])) for b in BUCKETS},
        exact=f"{sum(exact)}/{len(exact)}",
        server_mean_accept_len=sum(r["spec_accept_length"] or 0 for r in drv.values()) / max(1, len(drv)),
        server_verify_ct_matches=f"{sum(srv_match)}/{len(srv_match)}",
        shim_errors=errors,
        draft_graph=dict(graph),
        per_turn={k: round(v[2], 4) for k, v in per_turn.items()},
        wall_s=[summ[k]["wall_s"] for k in summ],
        latency_s=[drv[k]["latency_s"] for k in drv],
    )


def same_drafts(a, b):
    """Per-step identity of two runs of the same policy: (turns identical, steps compared, steps differing)."""
    same_turns = n = diff = 0
    for k in a:
        if k not in b:
            continue
        sa, sb = real_steps(a[k]), real_steps(b[k])
        ok = len(sa) == len(sb)
        for x, y in zip(sa, sb):
            n += 1
            if (x["pos"], x["draft"], x["accepted"]) != (y["pos"], y["draft"], y["accepted"]):
                diff += 1
                ok = False
        same_turns += ok
    return same_turns, n, diff


def crosstab(turns, min_n=8):
    groups = {f"lookup n>={min_n}": lambda s: s["lookup_n"] >= min_n,
              f"lookup 3<=n<{min_n}": lambda s: 0 < s["lookup_n"] < min_n,
              "no lookup match": lambda s: s["lookup_n"] == 0}
    out = {}
    for name, f in groups.items():
        hm, hl = collections.Counter(), collections.Counter()
        joint = collections.Counter()
        n = 0
        for steps in turns.values():
            for s in real_steps(steps):
                if not f(s):
                    continue
                n += 1
                hm[s["acc_model"]] += 1
                if s["acc_lookup"] is not None:
                    hl[s["acc_lookup"]] += 1
                    joint[(s["acc_model"], s["acc_lookup"])] += 1
        out[name] = dict(
            steps=n,
            drafter=[hm[i] for i in range(8)],
            lookup=[hl[i] for i in range(8)] if hl else None,
            drafter_mean=sum(i * c for i, c in hm.items()) / max(1, n),
            lookup_mean=(sum(i * c for i, c in hl.items()) / max(1, sum(hl.values()))) if hl else None,
            lookup_better=sum(c for (m, l), c in joint.items() if l > m),
            drafter_better=sum(c for (m, l), c in joint.items() if m > l),
            tie=sum(c for (m, l), c in joint.items() if m == l),
            joint={f"{m},{l}": c for (m, l), c in sorted(joint.items())},
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    tags = sorted(os.path.basename(d) for d in glob.glob(os.path.join(args.run, "*__*__r*")))
    data = {t: load_tag(os.path.join(args.run, t)) for t in tags}
    stats = {t: tag_stats(*data[t]) for t in tags}
    res = {"stats": stats}

    print("== per setting (accept len = completion tokens / verify steps) ==")
    print(f"{'setting':34s} turns exact  srv_ct  err  mean_AL srv_AL  pooled_AL lookup%  accepted-drafts hist 0..7")
    for t in tags:
        s = stats[t]
        h = " ".join(f"{s['hist'][i]:4d}" for i in range(8))
        print(f"{t:34s} {s['turns']:5d} {s['exact']:6s} {s['server_verify_ct_matches']:6s} {s['shim_errors']:3d}  "
              f"{s['mean_accept_len']:6.3f} {s['server_mean_accept_len']:6.3f}  {s['pooled_accept_len']:6.3f}  {100 * s['lookup_share']:5.1f}  {h}")
    print("\n== by position in reply (bucket of g = index of the first drafted reply token): steps / tokens per step / accepted drafts per step ==")
    for t in tags:
        s = stats[t]
        print(f"{t:34s} " + "  ".join(f"[{b}] {v[0]:4d} {v[1]:5.2f} {v[2]:5.2f}" for b, v in s["by_pos"].items()))

    if "model__none__r0" in data:
        a = data["model__none__r0"][0]
        print("\n== identity checks vs model__none__r0 (turns identical / steps compared / steps differing) ==")
        for t in tags:
            if t != "model__none__r0" and t.startswith("model__"):
                r = same_drafts(a, data[t][0])
                res.setdefault("identity", {})[t] = r
                print(f"{t:34s} {r}")
        ct = crosstab(a, 8)
        res["crosstab_model_run"] = ct
        print("\n== model run: drafter vs lookup accepted drafts (0..7), by lookup match length ==")
        for name, v in ct.items():
            print(f"{name:22s} steps {v['steps']:5d}  drafter {v['drafter']} mean {v['drafter_mean']:.2f}")
            if v["lookup"]:
                print(f"{'':22s}              lookup  {v['lookup']} mean {v['lookup_mean']:.2f}   "
                      f"lookup better {v['lookup_better']}, drafter better {v['drafter_better']}, tie {v['tie']}")
    lat = [x for t in tags for x in stats[t]["latency_s"]]
    wall = [x for t in tags for x in stats[t]["wall_s"]]
    if lat:
        lat.sort()
        wall.sort()
        print(f"\nper-turn HTTP latency s: median {lat[len(lat) // 2]:.2f} max {lat[-1]:.2f}; "
              f"shim open->finish median {wall[len(wall) // 2]:.2f} ({len(lat)} turns)")
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
