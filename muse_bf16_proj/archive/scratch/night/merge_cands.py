# Merge [tune] lines of several H200 runs (okc status JSONs: the scored v72 run + sweep checks) into a candidate dict:
# per shape, the K best candidates by first-pass time (each run's times are only compared within that run: a candidate
# keeps its best rank across runs, ties broken by its time minus that run's best for the shape).
# usage: merge_cands.py K base_cands.txt out_cands.txt status1.json [status2.json ...]
import ast, json, re, sys
K, base, outp, paths = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
score = {}   # (layer, m) -> {cand: (rank, delta, t, run)}
for path in paths:
    d = json.load(open(path))
    res = d.get('result') or d
    for line in (res.get('log_tail') or '').split('\n'):
        mm = re.match(r'^\[tune\] (\S+) m=(\d+): (.*?)( \| 2nd: [0-9. ]+)? -> (.*)$', line)
        if not mm:
            continue
        layer, m, body = mm.group(1), int(mm.group(2)), mm.group(3)
        items = []
        for part in body.split(' | '):
            k = part.rfind(' ')
            try:
                items.append((ast.literal_eval(part[:k]), float(part[k + 1:])))
            except (ValueError, SyntaxError):
                pass
        if not items:
            continue
        items.sort(key=lambda t: t[1])
        best = items[0][1]
        for r, (c, t) in enumerate(items):
            old = score.setdefault((layer, m), {}).get(c)
            new = (r, t - best, t, path.split('/')[-1])
            if old is None or new[:2] < old[:2]:
                score[(layer, m)][c] = new
s = open(base).read()
cands = ast.literal_eval(s[s.index('{'):s.rindex('}') + 1])
for key, cs in sorted(score.items()):
    top = sorted(cs.items(), key=lambda kv: kv[1][:2])[:K]
    print(f"{key[0]:9s} m={key[1]:<3d} " + " | ".join(f"{c} r{v[0]} +{v[1]:.1f} ({v[3][:12]})" for c, v in top))
    cands[key] = [c for c, _ in top]
out = 'CANDS = {\n' + ''.join(f'    {k!r}: {v!r},\n' for k, v in cands.items()) + '}\n'
open(outp, 'w').write(out)
print('wrote', outp)
