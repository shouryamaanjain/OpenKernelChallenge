# Same-run tuner deltas vs the incumbent for every candidate, across several check/run JSONs.
#   python3 scratch/runs34/tune_delta.py <json> [<json> ...]   (uses the last-round times each candidate reached)
import json, re, sys, collections, statistics as st
rows = collections.defaultdict(list)
for fn in sys.argv[1:]:
    d = json.load(open(fn)); r = d.get('result') or {}
    for line in (r.get('log_tail') or '').splitlines():
        mm = re.match(r"\[tune\] (\w+) m=(\d+): (.*)", line)
        if not mm: continue
        layer, m, body = mm.group(1), int(mm.group(2)), mm.group(3)
        parts = body.split(' | ')
        r1 = []; rounds = []
        for p in parts:
            if p.startswith('2nd:') or p.startswith('3rd:'):
                rounds.append([float(v) for v in re.findall(r"[0-9.]+", p.split(':', 1)[1].split('->')[0])])
            else:
                mm2 = re.match(r"(\(.*\)) ([0-9.]+)", p.strip())
                if mm2: r1.append((mm2.group(1), float(mm2.group(2))))
        inc = re.search(r"inc -> (\(.*\))", body)
        pick = re.search(r"-> (\(.*\))$", body)
        inc_c = inc.group(1) if inc else (pick.group(1) if pick else None)
        # round-1 order: candidates sorted by time; round 2 = first len(r2) of them, round 3 = top 3 of round 2
        best = {c: t for c, t in r1}
        if rounds:
            top2 = [c for c, _ in r1[:len(rounds[0])]]
            for c, t in zip(top2, rounds[0]): best[c] = t
        if len(rounds) > 1:
            order2 = sorted(zip(rounds[0], top2))
            top3 = [c for _, c in order2[:len(rounds[1])]]
            for c, t in zip(top3, rounds[1]): best[c] = t
        if inc_c not in best: continue
        for c, t in best.items():
            rows[(layer, m, c)].append(t - best[inc_c])
for (layer, m, c), v in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[0][1], st.mean(kv[1]))):
    if len(v) >= 1 and st.mean(v) < 0.05:
        print(f"{layer:8s} m={m:3d} n={len(v)} mean {st.mean(v):+.2f} us  {c}")
